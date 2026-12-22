"""CURB on recurrent communication.

In ``RecurrentTarMAC`` the received aggregate feeds a GRU state from which the next messages are read, so a
gate changes every later message and state. A stored sample is therefore a whole observation prefix
(``SampleSet.prefix``), and every quantity is computed by **replaying** that prefix under the gates:

* ``logits`` / ``pi`` / ``logp_actions`` (hence ``D_tv``, ``X_values`` and the certificate): the replayed
  policy at the sampled step (one static gate per channel, applied at every step of the prefix);
* ``form``: the Gauss-Newton Fisher of those logits with respect to the gates at the given gates
  (``JacTeam.form``, forward-mode autodiff through the replay);
* ``euclid_gram`` / ``message_norm`` / ``alpha_bar``: the same Jacobian for the aggregate at the sampled
  step, and the transmitted message norm / attention there, for the comparators;
* ``rec_tv_refine``: the TV refinement through the replay.

Virtual coordinates (V = 2), added to the aggregate at every step: the receiver's own message read off its
own state, and the stored mean aggregate. Samples are sorted by prefix length so that a chunk is padded
only to its own longest prefix.
"""
from __future__ import annotations

import numpy as np
import torch

from .jacteam import JacTeam
from .stage0.common import CERT, SEARCH, Instance
from .virtual import estimate_mean_h

__all__ = ['RecTeam', 'RecInstance', 'PrefixBatch', 'replay', 'rec_tv_refine']


class PrefixBatch:
    """Zero-padded observation prefixes ``pre`` (n, T, N, D) with their lengths ``tlen`` (n,)."""

    def __init__(self, pre, tlen):
        self.pre, self.tlen = pre, tlen
        self.shape = (pre.shape[0],)

    def __getitem__(self, s):
        tl = self.tlen[s]
        T = int(tl.max()) if tl.numel() else 1
        return PrefixBatch(self.pre[s][:, :T], tl)


def plain_step(pol, obs, state, M, c_prev, GV=None):
    """``RecurrentTarMAC.step`` with a plain gated sum (differentiable in the gates, also at zero)."""
    B, N = obs.shape[0], pol.N
    x = pol.embed(obs)
    ns = pol.gru(torch.cat([x, c_prev], dim=-1).reshape(B * N, -1), state.reshape(B * N, -1)).reshape(B, N, -1)
    alpha, msg = pol._alpha_messages(ns)
    alpha = alpha * pol.adj.to(obs.device)
    psi = alpha.unsqueeze(-1) * msg
    c = (M.unsqueeze(0).unsqueeze(-1) * psi).sum(dim=2)
    if GV is not None:
        c = c + (GV.unsqueeze(0).unsqueeze(-1) * pol.virtual_psi(obs, ns)).sum(dim=2)
    return pol.logits_from(ns, c), ns, psi, alpha, c


def replay(pol, pb, M, GV=None):
    """Replay every prefix under the gates; returns (logits, aggregate, psi, alpha) at each sample's last step."""
    pre, tlen = pb.pre, pb.tlen
    B, T = pre.shape[0], pre.shape[1]
    state = pre.new_zeros(B, pol.N, pol.d_e)
    c = pre.new_zeros(B, pol.N, pol.d_m)
    out = None
    for t in range(T):
        lg, state, psi, alpha, c = plain_step(pol, pre[:, t], state, M, c, GV)
        cur = (lg, c, psi, alpha)
        if out is None:
            out = cur
        else:
            sel = tlen == t + 1
            out = tuple(torch.where(sel.view((B,) + (1,) * (a.dim() - 1)), a, b) for a, b in zip(cur, out))
    return out


class RecTeam(JacTeam):
    jac_chunk = 128          # length-sorted chunks: short prefixes are not padded to the longest one

    def precompute(self, S, key=0, live_only=True):
        if S.prefix is None:
            raise ValueError('RecTeam needs samples collected with store_prefix=True')
        if getattr(S, 'mask', None) is not None:
            raise NotImplementedError('RecTeam: action masks are not supported')
        live = np.where(S.live)[0]
        ln = np.array([len(S.prefix[i]) for i in live], dtype=np.int64)
        order = np.argsort(ln, kind='stable')
        idx, ln = live[order], ln[order]
        N, D = S.obs.shape[1], S.obs.shape[2]
        pre = np.zeros((len(idx), int(ln.max()) if len(ln) else 1, N, D), dtype=np.float32)
        for r, i in enumerate(idx):
            pre[r, :ln[r]] = S.prefix[i]
        pb = PrefixBatch(torch.as_tensor(pre, device=self.device).to(self.dtype),
                         torch.as_tensor(ln, device=self.device))
        c = dict(idx=idx, S=S, mask=None, obs=pb)
        self._cache[key] = c
        return c

    def forward_t(self, gt, pb):
        M, GV = self._mats(gt)
        return replay(self.policy, pb, M, GV)[0]

    def _replay_const(self, g_vec, key, which):
        pb = self._get(key)['obs']
        M, GV = self._mats(self._gt(g_vec))
        with torch.no_grad():
            return torch.cat([replay(self.policy, pb[s:s + self.chunk], M, GV)[which]
                              for s in range(0, pb.shape[0], self.chunk)])

    def h(self, g_vec, key=0):
        return self._replay_const(g_vec, key, 1)

    def euclid_gram(self, key=0):
        """``E[J_c^T J_c]``, ``J_c = d c / d g`` at ``g = 1``: the aggregate at the sampled step."""
        pb = self._get(key)['obs']
        gt = self._gt(self.ones())
        m = len(self.chan)
        G = torch.zeros(m, m, dtype=torch.float64, device=self.device)
        for s in range(0, pb.shape[0], self.jac_chunk):
            ob = pb[s:s + self.jac_chunk]

            def f(g_, ob=ob):
                M, GV = self._mats(g_)
                return replay(self.policy, ob, M, GV)[1]
            J = torch.func.jacfwd(f)(gt).double()
            G += torch.einsum('bndm,bndk->mk', J, J)
        G = (G / pb.shape[0]).cpu().numpy()
        return 0.5 * (G + G.T)

    def tv_refine(self, S, key=0, g0=None, iters=150, lr=0.05):
        return rec_tv_refine(self, S, key=key, g0=g0, iters=iters, lr=lr)[0]

    def _chan_mean(self, key, which, fn):
        A = fn(self._replay_const(self.ones(), key, which)).double().mean(dim=0).cpu().numpy()
        out = np.zeros(len(self.chan))
        out[:len(self.base_chan)] = A[self.base_chan.recv, self.base_chan.send]
        return out

    def message_norm(self, key=0):
        """``E||psi_ij||`` at the sampled step of the unmodified team."""
        return self._chan_mean(key, 2, lambda p: p.norm(dim=-1))

    def alpha_bar(self, key=0):
        return self._chan_mean(key, 3, lambda a: a)


def rec_tv_refine(team, S, key=0, g0=None, iters=150, lr=0.05):
    """``jac_tv_refine`` with the loss accumulated over length-sorted chunks (same objective and rule)."""
    pb = team._get(key)['obs']
    n = pb.shape[0]
    ref = team.pi(team.ones(), key).detach()
    m = len(team.chan)
    g = team.ones() if g0 is None else np.asarray(g0, dtype=np.float64).copy()
    msk = np.ones(m)
    msk[np.asarray(S, dtype=int)] = 0.0
    g = g * msk
    mt = torch.as_tensor(msk, device=team.device).to(team.dtype)
    free = torch.tensor(g, dtype=team.dtype, device=team.device, requires_grad=True)
    opt = torch.optim.Adam([free], lr=lr)
    best, best_g, hist = float('inf'), g.copy(), []
    ch = 512
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        v = 0.0
        for s in range(0, n, ch):
            q = torch.softmax(team.forward_t(free * mt, pb[s:s + ch]), dim=-1)
            loss = (ref[s:s + ch] - q).clamp(min=0).sum(-1).sum(-1).sum() / n
            loss.backward()
            v += float(loss.detach())
        opt.step()
        hist.append(v)
        if v < best:
            best, best_g = v, (free.detach() * mt).cpu().numpy().astype(np.float64)
    return best_g, dict(history=hist, best=best, iters=iters)


class RecInstance(Instance):
    """``Instance`` for a recurrent policy: prefix-storing samples and a ``RecTeam``. The parent constructor
    builds the cached-psi team once (its values are not used); the mean aggregate of virtual coordinate 1
    is then re-estimated from the replay of the unmodified team on the search split."""

    def __init__(self, *a, **kw):
        kw['store_prefix'] = True
        super().__init__(*a, **kw)
        if self.virtual > 2:
            raise NotImplementedError('RecInstance: V <= 2')
        self.policy.reset_state()
        self.policy.mean_h.zero_()
        t = RecTeam(self.policy, device=self.device, virtual=self.virtual)
        t.precompute(self.S_sea, key=SEARCH)
        t.precompute(self.S_cert, key=CERT)
        self.team = t
        self.chan = t.chan
        self._ref_logp = {}
        if self.virtual:
            estimate_mean_h(t, SEARCH)
