"""Post-hoc comparators from the pruning literature (PH-6 .. PH-9).

All of them act on the same frozen policy, the same gate interface and the same
search split as CURB, and are scored on the same certification split and
rollouts. Definitions are fixed in advance.

PH-6  OBS / WoodFisher on the gate vector. Hessian = the **empirical** Fisher of
      the log-likelihood of the stored actions, ``E[s s^T]`` with
      ``s_j = d log pi(a_stored | tau) / d g_j``. OBS group saliency and the OBS
      compensating update are exactly CURB's Schur cost and projection with this
      matrix in place of the pullback; classical OBS keeps one Hessian and
      downdates it (``T_re = inf``) and has no temperature.
PH-7  SparseGPT / OBC-style reconstruction: Hessian = ``E[psi_ij^T psi_ik]``, the
      unweighted Gram of each receiver's per-channel contributions to ``h_i`` --
      the layer-input Gram SparseGPT uses, with gates as the weights.
PH-8  Hard-Concrete (L0) gates learned on the search split against realised KL.
PH-9  Fine-tune the policy weights by behavioural cloning after pruning.

Why PH-6 is the closest ancestor, stated once here so the comparison can be
read correctly: at a history the pullback CURB uses is
``E_{a ~ pi}[s s^T]`` -- the *expected* Fisher -- while PH-6 uses the stored
action, ``s(a_stored) s(a_stored)^T``. With on-policy stored actions the second
is an unbiased Monte-Carlo estimate of the first, so PH-6 differs from CURB's
*metric* only by sampling noise; what else differs is everything CURB adds on
top (tempering, the regime rule, re-anchoring, virtual coordinates, exact
repair). PH-6 therefore measures how much of CURB is "OBS with the right
Fisher".
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .fisher import assemble_blocks
from .repair import _h_of


# ---------------------------------------------------------------------------
# Gram matrices for PH-6 and PH-7
# ---------------------------------------------------------------------------
def _phi_blocks(team, key):
    c = team._get(key)
    Wh = team.policy.head_Wh()
    if Wh is None:
        raise ValueError('PH-6/PH-7 need a linear head')
    return c, Wh


def euclid_gram(team, key=0):
    """``G^E_jk = E[psi_ij . psi_ik]`` per receiver, virtual columns included."""
    c, _ = _phi_blocks(team, key)
    psi = c['psi_all']
    blocks = {}
    for i in range(team.chan.n_agents):
        idx = team.chan.blocks[i]
        if idx.size == 0:
            continue
        p = psi[:, i, team.chan.col[idx], :].detach().double()  # (n, m_i, d)
        blocks[i] = torch.einsum('nmd,nkd->mk', p, p).div(p.shape[0]).cpu().numpy()
    return assemble_blocks(blocks, team.chan)


def empirical_fisher(team, key=0, g=None):
    """Empirical Fisher of the stored-action log-likelihood w.r.t. the gates.

    ``s_j = phi_j . (e_a - pi)`` with ``phi_j = W_h psi_ij`` for a linear head --
    the per-sample score whose expectation over ``a ~ pi`` gives CURB's form.
    """
    c, Wh = _phi_blocks(team, key)
    Wh = Wh.detach()
    gv = team.ones() if g is None else g
    pi = team.pi(gv, key).detach().double()                      # (n, N, A)
    S = c['S']
    act = torch.as_tensor(np.asarray(S.action)[c['idx']], device=pi.device).long()
    onehot = torch.nn.functional.one_hot(act, pi.shape[-1]).double()
    resid = onehot - pi                                          # (n, N, A)
    psi = c['psi_all']
    blocks = {}
    for i in range(team.chan.n_agents):
        idx = team.chan.blocks[i]
        if idx.size == 0:
            continue
        phi = torch.einsum('nmd,ad->nma', psi[:, i, team.chan.col[idx], :].double(),
                           Wh[i].double())
        s = torch.einsum('nma,na->nm', phi, resid[:, i, :])
        blocks[i] = (s.T @ s).div(s.shape[0]).cpu().numpy()
    return assemble_blocks(blocks, team.chan)


def decouple_virtual(G, chan):
    """Freeze the virtual coordinates out of a repair.

    OBS and SparseGPT compensate on the surviving *weights* only; CURB's virtual
    coordinates are its own addition. Zeroing their couplings to the real
    channels makes ``Ainv`` block-diagonal between the two, so the projection's
    displacement on a virtual coordinate is exactly zero while every real-channel
    cost and update is unchanged.
    """
    G = np.array(G, dtype=np.float64, copy=True)
    virt = getattr(chan, 'virtual', np.array([], dtype=int))
    if len(virt) == 0:
        return G
    real = np.setdiff1d(np.arange(G.shape[0]), virt)
    scale = float(np.mean(np.diag(G)[real])) or 1.0
    G[np.ix_(virt, real)] = 0.0
    G[np.ix_(real, virt)] = 0.0
    G[np.ix_(virt, virt)] = scale * np.eye(len(virt))
    return G


# ---------------------------------------------------------------------------
# PH-8: Hard-Concrete L0 gates
# ---------------------------------------------------------------------------
HC_GAMMA, HC_ZETA, HC_BETA = -0.1, 1.1, 2.0 / 3.0


def _groups(chan, action_type):
    """Map each real channel to a gate group (itself, or its sender)."""
    real = getattr(chan, 'real', np.arange(len(chan)))
    base = getattr(chan, 'base', chan)
    if action_type == 'edge':
        return np.arange(len(real)), len(real)
    if action_type == 'send':
        return np.asarray(base.send[real]), int(base.n_agents)
    raise ValueError(action_type)


L0_LAMBDAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)


def l0_gates(team, key=0, action_type='edge', lambdas=L0_LAMBDAS,
             steps=400, lr=0.05, seed=0, batch=4096):
    """Learn Hard-Concrete gates against realised KL to the original team.

    Returns one record per ``lambda``: the final ``log_alpha`` per group, the
    expected number of open groups, and the deterministic gate values. Budgets
    are met afterwards by :func:`l0_gate_at`. Everything is on the search split.
    All ``lambda`` runs are optimised side by side (independent parameters,
    independent noise, one shared minibatch per step), which costs one pass per
    step instead of one per ``lambda``.
    """
    from .repair import logits_many
    c = team._get(key)
    dev = c['psi'].device
    dt = c['psi'].dtype
    grp, n_grp = _groups(team.chan, action_type)
    grp_t = torch.as_tensor(grp, device=dev)
    m = len(team.chan)
    n_real = len(grp)
    L = len(lambdas)
    lam_t = torch.as_tensor(lambdas, device=dev, dtype=dt)
    ref_pi = team.pi(team.ones(), key).detach().to(dt)
    n = ref_pi.shape[0]
    gen = torch.Generator(device=dev).manual_seed(seed)
    t0 = time.time()
    log_a = torch.full((L, n_grp), 2.0, device=dev, dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([log_a], lr=lr)
    ar = torch.arange(n_real, device=dev)
    for _ in range(steps):
        u = torch.rand(L, n_grp, generator=gen, device=dev, dtype=dt).clamp(1e-6, 1 - 1e-6)
        s_ = torch.sigmoid((u.log() - (1 - u).log() + log_a) / HC_BETA)
        z = (s_ * (HC_ZETA - HC_GAMMA) + HC_GAMMA).clamp(0, 1)
        g_t = torch.zeros(L, m, device=dev, dtype=dt).index_copy(1, ar, z[:, grp_t])
        sel = torch.randint(0, n, (min(batch, n),), generator=gen, device=dev)
        cc = {k: (v[sel] if torch.is_tensor(v) and v.shape[:1] == (n,) else v)
              for k, v in c.items()}
        # virtual coordinates stay closed (g = 0): PH-8 is the native method
        logq = torch.log_softmax(logits_many(team, cc, g_t, None, None,
                                             cc.get('mask')), -1) \
            if not team.virtual else _l0_logq_virtual(team, cc, g_t)
        p = ref_pi[sel].unsqueeze(0)
        kl = (p * (torch.log(p + 1e-30) - logq)).sum(-1).sum(-1).mean(-1)   # (L,)
        p_open = torch.sigmoid(log_a - HC_BETA * np.log(-HC_GAMMA / HC_ZETA))
        loss = (kl + lam_t * p_open.sum(-1)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p_open = torch.sigmoid(log_a - HC_BETA * np.log(-HC_GAMMA / HC_ZETA))
        zbar = (torch.sigmoid(log_a) * (HC_ZETA - HC_GAMMA) + HC_GAMMA).clamp(0, 1)
    out = [dict(lam=float(lambdas[r]), log_alpha=log_a[r].detach().cpu().numpy(),
                expected_open=float(p_open[r].sum()), zbar=zbar[r].cpu().numpy())
           for r in range(L)]
    return dict(runs=out, groups=grp, n_groups=n_grp, steps=int(steps) * L,
                seconds=time.time() - t0)


def _l0_logq_virtual(team, cc, g_t):
    """With virtual coordinates enabled on the team their gates are zero here,
    so they contribute nothing; evaluate through the batched head all the same
    (the index arrays are needed only for shape)."""
    from .repair import _virt_index, logits_many
    lin, vq = _virt_index(team, g_t.device)
    return torch.log_softmax(logits_many(team, cc, g_t, lin, vq, cc.get('mask')), -1)


def l0_gate_at(l0, team, beta):
    """The PH-8 gate at budget ``beta``: the ``lambda`` whose expected open count
    is closest from above to the target (search split only), thresholded to
    exactly the target by ``log alpha``; survivors keep their learned values."""
    grp, n_grp = l0['groups'], l0['n_groups']
    k = int(np.floor(beta * n_grp + 1e-9))
    runs = l0['runs']
    above = [r for r in runs if r['expected_open'] >= k]
    run = (min(above, key=lambda r: r['expected_open']) if above
           else max(runs, key=lambda r: r['expected_open']))
    keep = np.argsort(-run['log_alpha'])[:k]
    zg = np.zeros(n_grp)
    zg[keep] = run['zbar'][keep]
    g = np.zeros(len(team.chan))
    g[:len(grp)] = zg[grp]
    removed = np.where(g[:len(grp)] == 0.0)[0]
    return g, removed, run['lam']


# ---------------------------------------------------------------------------
# PH-9: fine-tune the weights after pruning
# ---------------------------------------------------------------------------
def bc_finetune(policy, S, gate_matrix, ref_policy, device='cuda',
                checkpoints=(100, 1000, 10000), lr=1e-4, batch=1024, seed=0,
                mask=None, vgate=None):
    """KL(pi^0 || pi_theta^mask) on stored histories; yields fine-tuned copies.

    ``S`` is the search split. The original team's distributions are computed
    once with every channel open. A copy of the policy is trained with the
    pruned gate fixed; a deep copy is taken at each checkpoint. Returns
    ``[(steps, policy_copy, seconds)]``.
    """
    torch.manual_seed(seed)
    obs = torch.as_tensor(np.asarray(S.obs), dtype=torch.float32, device=device)
    live = np.where(S.live)[0]
    obs = obs[live]
    msk = None
    if mask is not None:
        msk = torch.as_tensor(np.asarray(mask)[live], dtype=torch.float32,
                              device=device)
    N = obs.shape[1]
    with torch.no_grad():
        ref_policy.eval()
        if msk is not None:
            ref_policy.action_mask = msk
        ref_logp = []
        for s in range(0, obs.shape[0], 8192):
            if msk is not None:
                ref_policy.action_mask = msk[s:s + 8192]
            ref_logp.append(torch.log_softmax(ref_policy(obs[s:s + 8192]), -1))
        ref_logp = torch.cat(ref_logp)
        ref_policy.action_mask = None
    pol = copy.deepcopy(policy).to(device)
    # ``vgate`` (N, V): the repaired gate's zero-bandwidth coordinates, fixed
    # during fine-tuning (fine-tuning from CURB's repaired operating point)
    pol.virtual_gates = (None if vgate is None else
                         torch.as_tensor(np.asarray(vgate), dtype=torch.float32, device=device))
    pol.train()
    for q in pol.parameters():            # frozen checkpoints load with grads off
        q.requires_grad_(True)
    G = torch.as_tensor(np.asarray(gate_matrix), dtype=torch.float32, device=device)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    gen = torch.Generator(device=device).manual_seed(seed)
    out, t0, done = [], time.time(), 0
    for target in sorted(checkpoints):
        while done < target:
            sel = torch.randint(0, obs.shape[0], (min(batch, obs.shape[0]),),
                                generator=gen, device=device)
            if msk is not None:
                pol.action_mask = msk[sel]
            logq = torch.log_softmax(pol(obs[sel], G.expand(len(sel), N, N)), -1)
            p = ref_logp[sel].exp()
            loss = (p * (ref_logp[sel] - logq)).sum(-1).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            done += 1
        pol.action_mask = None
        snap = copy.deepcopy(pol).eval()
        out.append((int(target), snap, time.time() - t0))
    return out
