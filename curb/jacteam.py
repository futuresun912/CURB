"""CURB on gate maps that are not affine, e.g. several rounds of message passing.

``GatedTeam`` caches ``psi`` once and treats ``h = sum_j g_ij psi_ij`` as the gate map. With more than
one round of message passing ``psi`` itself depends on the gates. ``JacTeam`` keeps the interface and
routes every quantity through the *true* forward pass of the frozen policy:

* ``logits`` / ``pi`` / ``logp_actions`` (hence ``D_tv``, ``X_values`` and the certificate): the policy
  evaluated under the gates;
* ``form``: the Gauss-Newton Fisher of the logits with respect to the gates **at the given gates**,
  ``G(g) = E sum_i J_i^T (diag pi_i - pi_i pi_i^T) J_i``, ``J = d logits / d g`` (forward-mode autodiff).
  It is dense: with two rounds a receiver's logits depend on other receivers' gates. For a one-round
  policy it equals the closed form (``curb/tests/test_jacteam.py``);
* ``euclid_gram``: ``E[J_h^T J_h]`` of the last-round aggregate (the SparseGPT-style metric with the same
  Jacobian);
* ``jac_tv_refine``: the TV refinement through the true forward pass.
"""
from __future__ import annotations

import numpy as np
import torch

from .model import GatedTeam
from .stage0.common import CERT, SEARCH, Instance

__all__ = ['JacTeam', 'JacInstance', 'jac_tv_refine']


class JacTeam(GatedTeam):
    affine = False           # the gates do not act affinely on the head input
    jac_chunk = 2048

    def precompute(self, S, key=0, live_only=True):
        c = super().precompute(S, key, live_only)
        if c.get('mask') is not None:
            raise NotImplementedError('JacTeam: action masks are not supported')
        c['obs'] = torch.as_tensor(S.obs[c['idx']], device=self.device).to(self.dtype)
        return c

    # -- flat gate vector (torch, differentiable) -> the policy's gate arguments -----------------------
    def _index(self):
        if not hasattr(self, '_ix'):
            N, dev = self.N, self.device
            real = torch.as_tensor(self.base_chan.recv * N + self.base_chan.send, device=dev)
            lin = vq = None
            if self.virtual:
                items = list(self.chan.virt_of.items())
                lin = torch.as_tensor([i * self.virtual + v for (i, v), _ in items], device=dev)
                vq = torch.as_tensor([q for _, q in items], device=dev)
            self._ix = (real, lin, vq)
        return self._ix

    def _mats(self, gt):
        real, lin, vq = self._index()
        N, n = self.N, len(self.base_chan)
        M = gt.new_zeros(N * N).index_copy(0, real, gt[:n]).view(N, N)
        GV = None
        if self.virtual:
            GV = gt.new_zeros(N * self.virtual).index_copy(0, lin, gt[vq]).view(N, self.virtual)
        return M, GV

    def forward_t(self, gt, obs):
        """Logits (B, N, A) under the flat gate tensor ``gt`` (gradients flow to ``gt``)."""
        M, GV = self._mats(gt)
        return self.policy(obs, M, GV)

    def _gt(self, g_vec):
        return torch.as_tensor(np.asarray(g_vec, dtype=np.float64), device=self.device).to(self.dtype)

    def logits(self, g_vec, key=0):
        obs = self._get(key)['obs']
        gt = self._gt(g_vec)
        with torch.no_grad():
            return torch.cat([self.forward_t(gt, obs[s:s + self.chunk]) for s in range(0, obs.shape[0], self.chunk)])

    def h(self, g_vec, key=0):
        rf = getattr(self.policy, 'rounds_forward', None)
        if rf is None:
            return super().h(g_vec, key)
        obs = self._get(key)['obs']
        M, GV = self._mats(self._gt(g_vec))
        with torch.no_grad():
            return torch.cat([rf(obs[s:s + self.chunk], M, GV)[4] for s in range(0, obs.shape[0], self.chunk)])

    # -- forms -------------------------------------------------------------------------------------------
    def form(self, g_vec, key=0, route='auto', temperature=1.0, weights=None, pi_mix=0.0):
        if weights is not None or pi_mix:
            raise NotImplementedError('JacTeam.form: weights / pi_mix are not supported')
        obs = self._get(key)['obs']
        gt = self._gt(g_vec)
        m = len(self.chan)
        G = torch.zeros(m, m, dtype=torch.float64, device=self.device)
        T = float(temperature)
        for s in range(0, obs.shape[0], self.jac_chunk):
            ob = obs[s:s + self.jac_chunk]

            def f(g_, ob=ob):
                z = self.forward_t(g_, ob) / T
                return z, z
            J, z = torch.func.jacfwd(f, has_aux=True)(gt)             # (B, N, A, m), (B, N, A)
            J, pi = J.double(), torch.softmax(z.detach().double(), dim=-1)
            Jp = torch.einsum('bnam,bna->bnm', J, pi)
            G += torch.einsum('bnam,bna,bnak->mk', J, pi, J) - torch.einsum('bnm,bnk->mk', Jp, Jp)
        G = (G / obs.shape[0]).cpu().numpy()
        return 0.5 * (G + G.T)

    def euclid_gram(self, key=0):
        """``E[J_h^T J_h]``, ``J_h = d h / d g`` at ``g = 1`` (the last-round aggregate)."""
        obs = self._get(key)['obs']
        gt = self._gt(self.ones())
        rf = getattr(self.policy, 'rounds_forward', None)
        if rf is None:
            raise NotImplementedError('euclid_gram needs a policy with rounds_forward')
        m = len(self.chan)
        G = torch.zeros(m, m, dtype=torch.float64, device=self.device)
        for s in range(0, obs.shape[0], self.jac_chunk):
            ob = obs[s:s + self.jac_chunk]

            def f(g_, ob=ob):
                M, GV = self._mats(g_)
                return rf(ob, M, GV)[4]
            J = torch.func.jacfwd(f)(gt).double()                     # (B, N, d, m)
            G += torch.einsum('bndm,bndk->mk', J, J)
        G = (G / obs.shape[0]).cpu().numpy()
        return 0.5 * (G + G.T)

    def tv_refine(self, S, key=0, g0=None, iters=150, lr=0.05):
        """Refined gate vector of the removal set ``S`` (TV refinement through the true forward pass)."""
        return jac_tv_refine(self, S, key=key, g0=g0, iters=iters, lr=lr)[0]

    def message_norm(self, key=0):
        """``sum_r E||psi^r_ij||`` at ``g = 1`` (every round's transmitted message)."""
        rf = getattr(self.policy, 'rounds_forward', None)
        if rf is None:
            return super().message_norm(key)
        obs = self._get(key)['obs']
        tot = torch.zeros(self.N, self.N, dtype=torch.float64, device=self.device)
        vg, self.policy.virtual_gates = self.policy.virtual_gates, None
        try:
            with torch.no_grad():
                for s in range(0, obs.shape[0], self.chunk):
                    for p in rf(obs[s:s + self.chunk])[1]:
                        tot += p.norm(dim=-1).double().sum(0)
        finally:
            self.policy.virtual_gates = vg
        M = (tot / obs.shape[0]).cpu().numpy()
        out = np.zeros(len(self.chan))
        out[:len(self.base_chan)] = M[self.base_chan.recv, self.base_chan.send]
        return out


def jac_tv_refine(team, S, key=0, g0=None, iters=150, lr=0.05):
    """``direct_tv_repair`` through the true forward pass: Adam on the surviving gates and the virtual
    coordinates, objective = the per-receiver TV to the unmodified team on the split ``key``; the best
    iterate is returned (loss measured before the step, iterate recorded after it, as in ``curb.repair``)."""
    obs = team._get(key)['obs']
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
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        q = torch.softmax(team.forward_t(free * mt, obs), dim=-1)
        loss = (ref - q).clamp(min=0).sum(-1).sum(-1).mean()
        loss.backward()
        opt.step()
        v = float(loss.detach())
        hist.append(v)
        if v < best:
            best, best_g = v, (free.detach() * mt).cpu().numpy().astype(np.float64)
    return best_g, dict(history=hist, best=best, iters=iters)


class JacInstance(Instance):
    """``Instance`` whose team is a ``JacTeam``. The parent constructor still builds the cached-psi team
    once: for a multi-round policy ``policy.psi`` is the last round of the unmodified team, which is what
    the constant mean aggregate (virtual coordinate 1) is estimated from."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.virtual > 3:
            raise NotImplementedError('JacInstance: V <= 3')
        t = JacTeam(self.policy, device=self.device, virtual=self.virtual)
        t.precompute(self.S_sea, key=SEARCH)
        t.precompute(self.S_cert, key=CERT)
        self.team = t
        self.chan = t.chan
        self._ref_logp = {}
