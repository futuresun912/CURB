"""Repair of the surviving gates.

The paper gives a *closed-form* repair: the minimiser of the
second-order model of the behavioural divergence subject to ``g_S = 0``.  That
is exactly one Newton step of the constrained problem

    minimise   L(g) = E_tau [ sum_i KL( pi^0_i(.|tau) || pi^g_i(.|tau) ) ]
    subject to g_S = 0

taken from ``g = 1``, where the gradient vanishes and the Hessian is ``G``.
Switching a gate from 1 to 0 is not a small move, so one Newton step is not the
minimiser of the *exact* objective, and empirically it can even increase the
realised divergence (see the paper).

``fisher_scoring_repair`` iterates the same step: at the current ``g`` the
gradient is no longer zero, the Fisher form ``G(g)`` is the Gauss--Newton
Hessian, and a damped Newton step with a backtracking line search on the exact
objective is guaranteed to descend.  It uses no environment interaction and no
policy-parameter updates -- only the stored search split -- and its first
iterate *is* the closed form, so it is a strict refinement rather than a
different method.
"""
from __future__ import annotations

import numpy as np
import torch

from .linalg import ridge_lambda, safe_inv_spd

__all__ = ["exact_divergence", "divergence_grad", "fisher_scoring_repair"]


def _h_of(team, c, g_t):
    """Differentiable ``h`` as a function of the (torch) gate vector, including
    the zero-bandwidth virtual coordinates when they are enabled."""
    n = len(team.base_chan)
    M = torch.zeros(team.N, team.N, dtype=g_t.dtype, device=g_t.device)
    M[team.base_chan.recv, team.base_chan.send] = g_t[:n]
    h = team.policy.aggregate(c["psi"], M, c["alpha"])
    if team.virtual:
        V = team.virtual
        cols = torch.zeros(team.N, V, dtype=g_t.dtype, device=g_t.device)
        for (i, v), q in team.chan.virt_of.items():
            cols = cols + torch.zeros_like(cols).index_put(
                (torch.tensor([i], device=g_t.device),
                 torch.tensor([v], device=g_t.device)), g_t[q])
        h = h + (cols.unsqueeze(0).unsqueeze(-1) * c["vpsi"]).sum(dim=2)
    return h


def exact_divergence(team, g, key=0, ref_pi=None, kind="kl"):
    """``E_tau[ sum_i KL(pi^0_i || pi^g_i) ]`` (or the TV surrogate)."""
    c = team._get(key)
    if ref_pi is None:
        ref_pi = team.pi(team.ones(), key)
    with torch.no_grad():
        q = team.pi(np.asarray(g), key)
        if kind == "kl":
            v = (ref_pi * (torch.log(ref_pi + 1e-30) - torch.log(q + 1e-30))).sum(-1)
            return float(v.sum(-1).mean())
        raise ValueError(kind)


def divergence_grad(team, g, key=0, ref_pi=None):
    """Gradient of the exact objective w.r.t. the gate vector."""
    c = team._get(key)
    if ref_pi is None:
        ref_pi = team.pi(team.ones(), key)
    gt = torch.as_tensor(np.asarray(g), dtype=c["psi"].dtype,
                         device=c["psi"].device).requires_grad_(True)
    h = _h_of(team, c, gt)
    logits = team.logits_from_h(h, key)
    logq = torch.log_softmax(logits, dim=-1)
    L = (ref_pi.detach() * (torch.log(ref_pi.detach() + 1e-30) - logq)).sum(-1).sum(-1).mean()
    grad, = torch.autograd.grad(L, gt)
    return float(L.detach()), grad.detach().cpu().numpy().astype(np.float64)


def fisher_scoring_repair(team, S_removed, key=0, g0=None, kappa=1e-3,
                          eps_G=1e-12, iters=25, tol=1e-10, max_backtrack=20,
                          trust=None, verbose=False):
    """Constrained Fisher scoring on the exact divergence.

    Returns ``(g, info)``.  ``info['history']`` records the exact objective at
    every iterate, so the first entry is the value achieved by the manuscript's
    closed-form repair.
    """
    m = len(team.chan)
    S = np.asarray(S_removed, dtype=int)
    surv = np.setdiff1d(np.arange(m), S)
    ref_pi = team.pi(team.ones(), key)
    g = team.ones() if g0 is None else np.asarray(g0, dtype=np.float64).copy()
    g[S] = 0.0
    hist = []
    L, _ = divergence_grad(team, g, key, ref_pi)
    hist.append(L)
    for it in range(iters):
        G = team.form(g, key)
        lam = ridge_lambda(G, kappa, eps_G)
        A = G[np.ix_(surv, surv)] + lam * np.eye(surv.size)
        L, grad = divergence_grad(team, g, key, ref_pi)
        step = -np.linalg.solve(A, grad[surv])
        if trust is not None:
            nrm = np.linalg.norm(step)
            if nrm > trust:
                step = step * (trust / nrm)
        t = 1.0
        ok = False
        for _ in range(max_backtrack):
            gt = g.copy()
            gt[surv] = g[surv] + t * step
            Lt = exact_divergence(team, gt, key, ref_pi)
            if np.isfinite(Lt) and Lt < L - 1e-14:
                ok = True
                break
            t *= 0.5
        if not ok:
            break
        g = gt
        hist.append(Lt)
        if verbose:
            print(f"   it {it:2d} L={Lt:.6f} |step|={np.linalg.norm(t*step):.4f}")
        if abs(L - Lt) <= tol * max(1.0, abs(L)):
            break
    return g, dict(history=hist, iters=len(hist) - 1,
                   L_final=hist[-1], L_start=hist[0])


# ---------------------------------------------------------------------------
# direct minimisation of the quantity the certificate consumes
# ---------------------------------------------------------------------------
def tv_objective(team, c, g_t, ref_pi, key=0):
    """``E_tau[ TV(pi^0(.|tau), pi^g(.|tau)) ]`` for a *product* policy.

    The joint TV of a product distribution has no closed form over ``|A|^N``,
    but the certificate's estimator is unbiased for it and the *per-agent* sum
    of TVs is a differentiable upper bound (sub-additivity of TV over
    independent coordinates), which is what we minimise.

    ``key`` names the split whose action mask applies; it is needed because the
    head is evaluated on cached histories rather than on a live rollout.
    """
    h = _h_of(team, c, g_t)
    q = torch.softmax(team.logits_from_h(h, key), dim=-1)
    return (ref_pi - q).clamp(min=0).sum(-1).sum(-1).mean()


def direct_tv_repair(team, S_removed, key=0, g0=None, iters=300, lr=0.05,
                     l2=0.0, verbose=False):
    """Refine the survivors by minimising the realised behavioural distance.

    The closed-form projection repair is the initialiser; this walks
    the same ``|E|``-dimensional space downhill on the objective the certificate
    actually consumes, using only the *search* split.  No environment
    interaction, no policy parameters touched.
    """
    m = len(team.chan)
    S = np.asarray(S_removed, dtype=int)
    surv = np.setdiff1d(np.arange(m), S)
    c = team._get(key)
    ref_pi = team.pi(team.ones(), key).detach()
    g = team.ones() if g0 is None else np.asarray(g0, dtype=np.float64).copy()
    g[S] = 0.0
    free = torch.tensor(g[surv], dtype=c["psi"].dtype, device=c["psi"].device,
                        requires_grad=True)
    fixed = torch.zeros(m, dtype=c["psi"].dtype, device=c["psi"].device)
    idx = torch.as_tensor(surv, device=c["psi"].device)
    opt = torch.optim.Adam([free], lr=lr)
    best, best_g = float("inf"), g.copy()
    hist = []
    for t in range(iters):
        opt.zero_grad(set_to_none=True)
        gt = fixed.clone().index_copy(0, idx, free)
        loss = tv_objective(team, c, gt, ref_pi, key)
        if l2:
            loss = loss + l2 * (free - 1.0).pow(2).sum()
        loss.backward()
        opt.step()
        v = float(loss.detach())
        hist.append(v)
        if v < best:
            best = v
            gg = g.copy()
            gg[surv] = free.detach().cpu().numpy()
            best_g = gg
    return best_g, dict(history=hist, best=best, iters=iters)


def _virt_index(team, dev):
    """Flat (receiver, slot) positions and gate indices of the virtual coords."""
    if not team.virtual:
        return None, None
    items = list(team.chan.virt_of.items())
    lin = torch.as_tensor([i * team.virtual + v for (i, v), _ in items], device=dev)
    vq = torch.as_tensor([q for _, q in items], device=dev)
    return lin, vq


def logits_many(team, c, gt, lin, vq, mask):
    """Head logits for a (K, m) batch of gate vectors on cached data ``c``.

    ``h`` is linear in the gates, so K gate settings share one pass over the
    cached ``psi``; row k equals what ``_h_of`` + ``logits_from`` give for
    ``gt[k]``. ``mask`` is the action mask belonging to ``c`` (a minibatch of a
    split has its own)."""
    K = gt.shape[0]
    N, n = team.N, len(team.base_chan)
    M = gt.new_zeros(K, N * N).index_copy(
        1, torch.as_tensor(team.base_chan.recv * N + team.base_chan.send,
                           device=gt.device), gt[:, :n]).view(K, N, N)
    h = torch.einsum('bijd,kij->kbid', c["psi"], M)
    if team.virtual:
        V = team.virtual
        cols = gt.new_zeros(K, N * V).index_copy(1, lin, gt[:, vq]).view(K, N, V)
        h = h + torch.einsum('kiv,bivd->kbid', cols, c["vpsi"])
    aux = c["aux"].unsqueeze(0).expand(K, *c["aux"].shape)
    prev = getattr(team.policy, 'action_mask', None)
    team.policy.action_mask = mask
    try:
        return team.policy.logits_from(aux, h)
    finally:
        team.policy.action_mask = prev


def _tv_many(team, c, gt, ref_pi, key, lin, vq):
    """Per-row ``tv_objective`` for a (K, m) batch of gate vectors."""
    q = torch.softmax(logits_many(team, c, gt, lin, vq, c.get("mask")), dim=-1)
    return (ref_pi.unsqueeze(0) - q).clamp(min=0).sum(-1).sum(-1).mean(-1)


def direct_tv_repair_many(team, S_list, key=0, g0_list=None, iters=300, lr=0.05,
                          max_bytes=1.5e9, box=None):
    """``direct_tv_repair`` for many removal sets at once.

    Adam is elementwise and the loss is the sum of the per-row objectives, so
    every row follows exactly the trajectory the single-set call would
    (``curb/tests/test_repair_many.py``); batching only saves kernel launches.
    Returns ``[(best_g, info), ...]`` in the order of ``S_list``.

    ``box = (idx, lo, hi)``: after every Adam step the coordinates ``idx`` are projected
    onto ``[lo, hi]`` (projected gradient; the default ``None`` is the unconstrained method).
    """
    if getattr(team.policy, 'state_renorm', False):
        if box is not None:
            raise ValueError('box is not implemented with state_renorm')
        return [direct_tv_repair(team, S, key=key, iters=iters, lr=lr,
                                 g0=None if g0_list is None else g0_list[k])
                for k, S in enumerate(S_list)]
    m = len(team.chan)
    c = team._get(key)
    dev, dt = c["psi"].device, c["psi"].dtype
    ref_pi = team.pi(team.ones(), key).detach()
    K = len(S_list)
    G0 = np.stack([team.ones() if g0_list is None or g0_list[k] is None
                   else np.asarray(g0_list[k], dtype=np.float64).copy()
                   for k in range(K)]) if K else np.zeros((0, m))
    MASK = np.ones((K, m))
    for k, S in enumerate(S_list):
        MASK[k, np.asarray(S, dtype=int)] = 0.0
    G0 *= MASK
    lin, vq = _virt_index(team, dev)
    B, N = c["psi"].shape[0], team.N
    per_row = B * N * (c["psi"].shape[-1] + c["aux"].shape[-1] + 4 * team.A) \
        * torch.finfo(dt).bits / 8 * 4
    step = max(1, int(max_bytes // max(per_row, 1)))
    out, s = [], 0
    while s < K:
        try:
            res = _repair_chunk(team, c, G0[s:s + step], MASK[s:s + step], ref_pi,
                                key, lin, vq, iters, lr, dt, dev, box=box)
        except torch.cuda.OutOfMemoryError:
            # shared GPU: another process's model load can take the memory
            # mid-run; halve the chunk and wait rather than die
            torch.cuda.empty_cache()
            if step == 1:
                import time as _t
                _t.sleep(60)
            step = max(1, step // 2)
            continue
        out += res
        s += len(res)
    return out


def _repair_chunk(team, c, G0, MASK, ref_pi, key, lin, vq, iters, lr, dt, dev, box=None):
    """One batched Adam run over the rows of ``G0`` (see the caller)."""
    g0 = torch.tensor(G0, dtype=dt, device=dev)
    msk = torch.tensor(MASK, dtype=dt, device=dev)
    free = g0.clone().requires_grad_(True)
    opt = torch.optim.Adam([free], lr=lr)
    best = torch.full((free.shape[0],), float('inf'), dtype=dt, device=dev)
    best_g = g0.clone()
    hist = []
    for t in range(iters):
        opt.zero_grad(set_to_none=True)
        gt = free * msk
        loss = _tv_many(team, c, gt, ref_pi, key, lin, vq)
        loss.sum().backward()
        opt.step()
        if box is not None:
            with torch.no_grad():
                bi = torch.as_tensor(np.asarray(box[0], dtype=np.int64), device=dev)
                free[:, bi] = free[:, bi].clamp(float(box[1]), float(box[2]))
        # as in ``direct_tv_repair``: the loss is measured before the step and
        # the iterate recorded after it (kept for exact reproduction)
        with torch.no_grad():
            better = loss < best
            best = torch.where(better, loss, best)
            best_g[better] = (free * msk)[better]
        hist.append(loss.detach())
    H = torch.stack(hist, 1).cpu().numpy() if hist else np.zeros((len(g0), 0))
    bg, bv = best_g.cpu().numpy(), best.cpu().numpy()
    return [(G0[r].copy() if not np.isfinite(bv[r]) else bg[r].astype(np.float64),
             dict(history=list(H[r]), best=float(bv[r]), iters=iters))
            for r in range(len(g0))]
