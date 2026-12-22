"""CURB and CURB+, end to end.

    from curb.stage0.common import Instance
    from curb.method import run_curb, run_curb_plus
    inst = Instance('hallway_ov', 'tarmac', 0, n_episodes=20000, device='cpu', virtual=2)
    out = run_curb(inst)                # dict: config, V_star, points (one per budget)
    out = run_curb_plus(inst)           # CURB+, from an instance at virtual=2

CURB -- steps (all on the stored *search* split of one frozen team; no rollouts, no retraining):

1. **Regime rule** (``select.select_config``): the score -- the Schur removal cost of the
   tempered Fisher pullback form, or its first-order TV analogue on near-deterministic
   policies -- and the scoring temperature T*.
2. **Virtual basis** (``v_star``): V* = 4 zero-bandwidth repair coordinates when a
   learnable predictor of each receiver's aggregate explains clearly more than the
   2-coordinate basis (headroom >= H0), else V* = 2.
3. **Path** (``paths_api.curb_path``) for each action type (``edge``: single channels;
   ``send``: all of one sender's channels): greedy removal by the score, with the
   closed-form projection repair of the survivors at every step (re-anchored form).
4. **TV refinement** (``repair.direct_tv_repair_many``): each operating point's gates are
   refined from the closed form by Adam on the realised behavioural TV (best iterate).
5. **Action type per budget (C2)**: the type whose refined point has the lower
   search-split TV.

CURB+ adds the receiver's own learned prediction h^_i ~ E[h_i | tau_i]
(``learned_basis.fit_h_pred``, a small network on the receiver's embedding, fitted on the search
split) to the repair span as an on-board coordinate with reference gate value zero, then runs the
same steps 1, 3-5. It is installed only if its held-out R^2 on the search split exceeds the fixed
basis's by at least H0; otherwise CURB+ reduces to CURB. Nothing extra is transmitted and the
certificate applies unchanged.

Teams whose gates do not act affinely on the head input (several rounds of message passing,
recurrent communication) use the same ``run_curb`` on a ``JacInstance`` / ``RecInstance``
(``build_instance`` picks the class). There the form is the Fisher pullback of the true Jacobian,
the score is always the Schur cost (the first-order score needs an affine map), and the basis is V = 2.

``budgets`` may be any descending list; ``curb.validation.fine_budgets`` gives the finer path used
for return certificates.
"""
from __future__ import annotations

import numpy as np
import torch

from .config import PROTOCOL
from .model import GatedTeam
from .path import greedy_path
from .paths_api import curb_path
from .repair import direct_tv_repair_many
from .select import regime_of, select_config
from .stage0.common import CERT, SEARCH
from .learned_basis import fit_h_pred
from .virtual import estimate_h_pcs, estimate_mean_h
from .weights import select_temperature

GRID = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)     # budgets: fraction of channels kept
H0 = 0.07                                   # V-rule threshold on the headroom


def build_instance(env, backbone, seed, **kw):
    """The ``Instance`` class that matches the backbone: ``RecInstance`` for recurrent communication,
    ``JacInstance`` for several rounds of message passing, ``Instance`` otherwise."""
    from .backbones import REGISTRY
    cls = REGISTRY[backbone]
    if backbone == 'rtarmac':
        from .recteam import RecInstance as Cls
    elif getattr(cls, 'rounds', 1) > 1:
        from .jacteam import JacInstance as Cls
    else:
        from .stage0.common import Instance as Cls
    return Cls(env, backbone, seed, **dict(dict(virtual=2), **kw))


def configure(inst, seed=None):
    """Regime rule and temperature for ``inst``; sets ``inst.temperature`` and returns the config."""
    if inst.team.affine:
        cfg = select_config(inst, SEARCH)
    else:
        T, table = select_temperature(inst, SEARCH, n_sets=100, seed=inst.seed if seed is None else seed)
        H = float(inst.summary().get('entropy', float('nan')))
        cfg = dict(score='curb', temperature=float(T), regime=regime_of(H), entropy=H,
                   why='the gate map is not affine: Schur cost of the Jacobian pullback form',
                   T_grid={str(k): float(v) for k, v in dict(table).items()})
    inst.temperature = float(cfg['temperature'])
    return cfg


def point_at_or_below(path, target):
    """The path's operating point with the largest kept fraction <= ``target``."""
    pts = [p for p in path.points if p.beta <= target + 1e-12]
    return max(pts, key=lambda p: p.beta) if pts else path.points[-1]


# ---------------------------------------------------------------------------------------
# V-rule: does a richer zero-bandwidth basis have headroom?
# ---------------------------------------------------------------------------------------
def _r2(Y, P):
    ss_res = float(((Y - P) ** 2).sum())
    ss_tot = float(((Y - Y.mean(0, keepdims=True)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-30)


def _ridge_fit(X, Y, lam=1e-3):
    """Closed-form ridge fitted on the first half, scored on the second."""
    cut = len(X) // 2
    Xa1 = np.concatenate([X[:cut], np.ones((cut, 1))], 1)
    Xb1 = np.concatenate([X[cut:], np.ones((len(X) - cut, 1))], 1)
    W = np.linalg.solve(Xa1.T @ Xa1 + lam * np.eye(Xa1.shape[1]), Xa1.T @ Y[:cut])
    return _r2(Y[cut:], Xb1 @ W)


def _mlp_fit(X, Y, hidden=128, iters=1500, lr=3e-3, device='cpu', seed=0):
    """A small MLP, fitted on the first half, scored on the second."""
    torch.manual_seed(seed)
    cut = len(X) // 2
    Xa = torch.as_tensor(X[:cut], dtype=torch.float32, device=device)
    Ya = torch.as_tensor(Y[:cut], dtype=torch.float32, device=device)
    Xb = torch.as_tensor(X[cut:], dtype=torch.float32, device=device)
    Yb = torch.as_tensor(Y[cut:], dtype=torch.float32, device=device)
    mu, sd = Xa.mean(0, keepdim=True), Xa.std(0, keepdim=True) + 1e-6
    ymu, ysd = Ya.mean(0, keepdim=True), Ya.std(0, keepdim=True) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, Y.shape[1])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        ((net((Xa - mu) / sd) - (Ya - ymu) / ysd) ** 2).mean().backward()
        opt.step()
    with torch.no_grad():
        P = (net((Xb - mu) / sd) * ysd + ymu).cpu().numpy()
    return _r2(Yb.cpu().numpy(), P)


def ceiling_and_basis(inst, seed=0):
    """(ceiling R^2, basis R^2), averaged over receivers, on the search split with V = 2:
    the ceiling of predicting each receiver's aggregate h_i from its own observation (best of
    ridge / MLP, held-out half), and the R^2 of the 2-coordinate virtual basis."""
    c = inst.team._get(SEARCH)
    with torch.no_grad():
        h = inst.team.h(inst.team.ones(), SEARCH).double().cpu().numpy()
    obs = np.asarray(c['S'].obs[c['idx']], dtype=np.float64)
    with torch.no_grad():
        o = torch.as_tensor(obs, dtype=torch.float32, device=inst.device)
        _, aux, _ = inst.policy.psi(o)
        vp = inst.policy.virtual_psi(o, aux).double().cpu().numpy()      # (n, N, V, d)
    ceil, base = [], []
    for i in range(inst.team.N):
        Y, Xi, B = h[:, i, :], obs[:, i, :], vp[:, i, :, :]
        ceil.append(max(_ridge_fit(Xi, Y), _mlp_fit(Xi, Y, device=inst.device, seed=seed)))
        cut = len(Y) // 2
        M = B[:cut].reshape(cut, B.shape[1], -1)
        A = np.einsum('nvd,nwd->vw', M, M)
        a_hat = np.linalg.solve(A + 1e-8 * np.eye(A.shape[0]), np.einsum('nvd,nd->v', M, Y[:cut]))
        base.append(_r2(Y[cut:], np.einsum('v,nvd->nd', a_hat, B[cut:])))
    return float(np.mean(ceil)), float(np.mean(base))


def headroom(inst, seed=0):
    """Ceiling R^2 minus the 2-coordinate basis R^2 (``ceiling_and_basis``)."""
    c, b = ceiling_and_basis(inst, seed)
    return c - b


def v_star(inst, seed=0):
    return 4 if headroom(inst, seed) >= H0 else 2


def set_virtual_basis(inst, V, h_pred=None):
    """Rebuild the gated team with ``V`` virtual repair coordinates on the same splits;
    ``h_pred`` (CURB+) fills coordinate v = 2 with the learned prediction."""
    pol = inst.policy
    pol.virtual_basis = V
    pol.h_pred = h_pred
    team = GatedTeam(pol, device=inst.device, virtual=V)
    team.precompute(inst.S_sea, key=SEARCH)
    estimate_mean_h(team, SEARCH)
    if V > 3:
        estimate_h_pcs(team, SEARCH, n_pc=V - 3)
        team.precompute(inst.S_sea, key=SEARCH)
        estimate_mean_h(team, SEARCH)
    team.precompute(inst.S_cert, key=CERT)
    inst.team, inst.virtual, inst.chan, inst.m = team, V, team.chan, len(team.chan)
    inst._ref_logp = {}


# ---------------------------------------------------------------------------------------
# CURB and CURB+
# ---------------------------------------------------------------------------------------
def reset_basis(inst):
    """Back to the V = 2 basis if an earlier call left a larger one (one-round teams)."""
    if inst.team.affine and inst.virtual != 2:
        set_virtual_basis(inst, 2)


def c2_points(inst, gates_by_type, budgets=GRID):
    """C2: per budget, the action type whose gate has the lower search-split TV."""
    out = []
    for j, b in enumerate(budgets):
        at = min(gates_by_type, key=lambda t: inst.D_tv(gates_by_type[t][j]['g'], SEARCH))
        out.append(dict(gates_by_type[at][j], action_type=at, target_beta=b))
    return out


def refine_gates(inst, S_list, g0_list, iters=150, lr=0.05, gate_cap=None):
    """TV-refined gate vectors of several removal sets, started from ``g0_list``.

    ``gate_cap`` (one-round teams): keep every transmitted channel's gate in [0, gate_cap]."""
    if not inst.team.affine:
        if gate_cap is not None:
            raise NotImplementedError('gate_cap is implemented for one-round teams only')
        return [inst.team.tv_refine(S, key=SEARCH, g0=g0, iters=iters, lr=lr) for S, g0 in zip(S_list, g0_list)]
    box = None
    if gate_cap is not None:
        real = np.asarray(getattr(inst.chan, 'real', np.arange(len(inst.chan))))
        g0_list = [np.array(g, dtype=float) for g in g0_list]
        for g in g0_list:
            g[real] = np.clip(g[real], 0.0, gate_cap)
        box = (real, 0.0, float(gate_cap))
    return [f[0] for f in direct_tv_repair_many(inst.team, S_list, key=SEARCH, g0_list=g0_list,
                                                iters=iters, lr=lr, box=box)]


def curb_points(inst, cfg, repair_iters=150, types=('edge', 'send'), budgets=GRID, gate_cap=None):
    """The operating points of CURB / CURB+ at the instance's current basis and temperature."""
    by_type = {}
    for at in types:
        p = curb_path(inst, at, score=cfg['score'], repair='projection')
        pts = [point_at_or_below(p, b) for b in budgets]
        todo = [k for k, pt in enumerate(pts) if len(pt.S)]
        fits = refine_gates(inst, [np.asarray(pts[k].S, int) for k in todo], [pts[k].g for k in todo],
                            iters=repair_iters, gate_cap=gate_cap)
        g_ref = dict(zip(todo, fits))
        by_type[at] = [dict(beta=float(pt.beta), S=np.asarray(pt.S, int), g_closed=pt.g.copy(),
                            g=g_ref.get(k, pt.g.copy())) for k, pt in enumerate(pts)]
    return c2_points(inst, by_type, budgets)


def run_curb(inst, seed=0, repair_iters=150, use_v_rule=True, budgets=GRID, gate_cap=None):
    """CURB: regime rule -> V-rule -> points. Starts from the V = 2 basis (``reset_basis``);
    on return ``inst`` carries the V* basis (gates are in that basis). ``gate_cap`` bounds the
    gates of the transmitted channels (one-round teams)."""
    reset_basis(inst)
    cfg = configure(inst)
    V = v_star(inst, seed) if use_v_rule and inst.team.affine else 2
    if V != 2:
        set_virtual_basis(inst, V)
    pts = curb_points(inst, cfg, repair_iters=repair_iters, budgets=budgets, gate_cap=gate_cap)
    return dict(config=cfg, V_star=V, points=pts)


def run_curb_plus(inst, seed=0, repair_iters=150, budgets=GRID, h0=H0):
    """CURB+: CURB with the receiver's learned prediction in the repair span.

    Starts from the V = 2 basis (``reset_basis``).
    The predictor is fitted on the search split; it is installed (basis: self-message, mean
    aggregate, learned prediction, first principal direction) if its held-out R^2 exceeds the
    fixed basis's R^2 by at least ``h0``; otherwise CURB+ is CURB. On return ``inst`` carries the
    basis the gates are in."""
    if not inst.team.affine:
        raise NotImplementedError('CURB+ is implemented for one-round teams only')
    reset_basis(inst)
    cfg = configure(inst)
    _, r2_basis = ceiling_and_basis(inst, seed)
    net, r2_pred = fit_h_pred(inst.team, SEARCH, seed=seed)
    installed = bool(r2_pred - r2_basis >= h0)
    if installed:
        set_virtual_basis(inst, 4, h_pred=net)
        pts = curb_points(inst, cfg, repair_iters=repair_iters, budgets=budgets)
        out = dict(config=cfg, V_star=4, points=pts)
    else:
        out = run_curb(inst, seed=seed, repair_iters=repair_iters, budgets=budgets)
    out.update(installed=installed, r2_pred=float(r2_pred), r2_basis=float(r2_basis),
               n_params=int(sum(p.numel() for p in net.parameters())))
    return out


# ---------------------------------------------------------------------------------------
# static baselines used in the demo (C2 views, at V = 2)
# ---------------------------------------------------------------------------------------
def baseline_points(inst, name, budgets=GRID, seed=0):
    """``random`` | ``diag_fisher`` | ``sparsegpt``: each built on both action types and
    combined per budget by C2, as the static baselines in the paper."""
    from .paths_api import score_path_from_channel
    from .proposers import reconstruction_gram
    by_type = {}
    rng = np.random.default_rng(9000 + seed)
    sc = rng.random(inst.m)
    G_euc = reconstruction_gram(inst) if name == 'sparsegpt' else None
    for at in ('edge', 'send'):
        if name == 'random':
            p = score_path_from_channel(inst, sc, at)
        elif name == 'diag_fisher':
            p = curb_path(inst, at, score='diag', repair='none')
        elif name == 'sparsegpt':
            p = greedy_path(inst.chan, lambda g: G_euc, action_type=at, kappa=PROTOCOL['kappa'],
                            eps_G=PROTOCOL['eps_G'], score='curb', repair='projection', T_re=np.inf,
                            alpha_bar=inst.team.alpha_bar(SEARCH), g0=inst.ones())
        else:
            raise ValueError(name)
        by_type[at] = [dict(beta=float(pt.beta), S=np.asarray(pt.S, int), g=pt.g.copy())
                       for pt in (point_at_or_below(p, b) for b in budgets)]
    return c2_points(inst, by_type, budgets)
