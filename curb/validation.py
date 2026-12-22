"""Return certificates: which pruned configurations keep the return within a tolerance?

Three tools, from the least to the most data. All are valid for a path of configurations that was
frozen before the data were drawn, and all test the path in a fixed order (lightest pruning first),
stopping at the first failure, so the whole path is covered at level ``eta`` without a union bound.

``stored_data_validation``
    Episodes of the *original* team only; no pruned team is ever executed. The loss is bounded by
    ``E_0[(G - G_min)(1 - min(w, c))]`` with ``w`` the trajectory likelihood ratio (valid for every
    clip level ``c >= 1`` because ``min(w, c) <= w`` and the return is shifted to be non-negative).
    ``c`` must be fixed in advance; the default is 4.
``certified_validation_rollouts(..., paired=False)``
    The pruned teams run on validation episodes. An upper bound on the original team's return is
    compared with a lower bound on the pruned team's, each at level ``eta / 2``.
``certified_validation_rollouts(..., paired=True)``
    As above when the simulator can replay initial states and noise: every configuration sees the same
    initial states and random stream, and the bound is on the mean per-episode *difference*, which
    needs fewer episodes when pairing reduces the variance. Environments state whether they support it
    (``BatchedEnv.make_replayable``); StarCraft II does not.

A finer path (``fine_budgets``) costs nothing in this order of testing and makes light pruning
certifiable where the first coarse step is already too costly.
"""
from __future__ import annotations

import numpy as np
import torch

from .certify import empirical_bernstein_upper
from .config import make_env
from .method import GRID
from .stage0.common import SEARCH
from .trajcert import certified_validation, collect_episodes, episode_logw, return_bounds, trajectory_ucb

__all__ = ['fine_budgets', 'path_to_test', 'fixed_sequence', 'paired_certified_validation',
           'first_episode_returns', 'rollout_returns', 'certified_validation_rollouts',
           'stored_data_validation', 'validation_indicator', 'INDICATOR_THRESHOLD']

#: ``validation_indicator`` at or below this value predicts that certified validation will license some
#: pruning at a 10 % tolerance (fitted on one half of the study's policies; balanced accuracy 0.81 on the other).
INDICATOR_THRESHOLD = 0.0542


# ---------------------------------------------------------------------------------------
# the path to be tested
# ---------------------------------------------------------------------------------------
def fine_budgets(n_channels, grid=GRID, start=0.75):
    """One-channel steps ``1 - k / n_channels`` while above ``start``, then ``grid`` (below 1)."""
    m = int(n_channels)
    fine = [1.0 - k / m for k in range(1, m + 1) if 1.0 - k / m > start + 1e-9]
    return tuple(fine + [b for b in grid if b < 1.0])


def path_to_test(points):
    """Points in testing order: those that remove nothing or repeat an earlier gate are dropped."""
    out = []
    for p in points:
        if len(p['S']) and not any(np.array_equal(p['g'], q['g']) for q in out):
            out.append(p)
    return out


def fixed_sequence(bounds, tol):
    """Index of the last point certified by fixed-sequence testing (-1: none)."""
    last = -1
    for k, U in enumerate(bounds):
        if not U <= tol:               # also stops at a NaN bound
            break
        last = k
    return last


# ---------------------------------------------------------------------------------------
# certified validation from rollouts
# ---------------------------------------------------------------------------------------
def paired_certified_validation(R0, Rk_list, g_min, g_max, eta, tol):
    """Fixed-sequence test on paired returns: ``R0[i]`` and ``Rk[i]`` share initial state and noise.

    ``D = R0 - Rk`` lies in ``[-span, span]``; point k is certified if the empirical-Bernstein upper
    bound on ``E[D]`` at level ``eta`` is at most ``tol`` and every earlier point is certified. The pairs
    must be i.i.d. across i. Returns (index of the last certified point or -1, bounds)."""
    span = float(g_max - g_min)
    R0 = np.asarray(R0, float)
    bounds = []
    for Rk in Rk_list:
        z = (R0 - np.asarray(Rk, float) + span) / (2.0 * span)
        bounds.append(float((2.0 * empirical_bernstein_upper(np.clip(z, 0.0, 1.0), eta)[0] - 1.0) * span))
    return fixed_sequence(bounds, tol), bounds


def first_episode_returns(env_name, policy, gate, vgate, n_copies, env_seed, roll_seed, device='cpu', paired=False):
    """Discounted return of the first episode of each of ``n_copies`` environment copies.

    The environment, its random stream and the action noise depend only on the two seeds. With
    ``paired=True``, two calls with the same seeds give paired episodes: copy i of both calls sees the same
    noise whatever the other copies do (``ValueError`` if the environment cannot promise it). One episode
    per copy keeps the pairs i.i.d. and does not favour short episodes.
    Returns (returns, (G_min, G_max), initial observations)."""
    env = make_env(env_name, seed=env_seed, batch=n_copies)
    if paired and not env.make_replayable():
        if hasattr(env, 'close'):
            env.close()
        raise ValueError(f'{env_name}: the simulator cannot replay its noise copy by copy; use paired=False')
    env.rng = np.random.default_rng(roll_seed)
    torch.manual_seed(roll_seed)
    env.reset()
    obs = env._obs()
    obs0 = np.array(obs, copy=True)
    tile = lambda M: torch.as_tensor(np.broadcast_to(np.asarray(M, np.float32), (n_copies,) + np.shape(M)).copy(),
                                     device=device)
    G, V = tile(gate), None if vgate is None else tile(vgate)
    reset_state = getattr(policy, 'reset_state', None)
    masked = getattr(env, 'last_mask', None) is not None
    prev_mask = getattr(policy, 'action_mask', None)
    acc, disc, ret = np.zeros(n_copies), np.ones(n_copies), np.full(n_copies, np.nan)
    running = np.ones(n_copies, dtype=bool)
    if reset_state is not None:
        reset_state()
    policy.eval()
    with torch.no_grad():
        for _ in range(4 * env.spec.max_steps + 8):
            if masked:
                policy.action_mask = torch.as_tensor(np.asarray(env.last_mask, np.float32), device=device)
            logits = policy(torch.as_tensor(obs, dtype=torch.float32, device=device), G, V)
            a = torch.distributions.Categorical(logits=logits).sample()
            obs, r, d, _ = env.step(a.cpu().numpy())
            d = np.asarray(d, dtype=bool)
            if reset_state is not None:
                reset_state(d)
            acc += disc * r
            disc *= env.spec.gamma
            end = running & d
            ret[end] = acc[end]
            running &= ~end
            if not running.any():
                break
    policy.action_mask = prev_mask
    if reset_state is not None:
        reset_state()
    if running.any():
        raise RuntimeError('an episode did not terminate')
    bounds = return_bounds(env.spec, env)
    if hasattr(env, 'close'):
        env.close()
    return ret, bounds, obs0


def rollout_returns(inst, gates, n_episodes=10000, env_seed=None, roll_seed=5160, paired=True):
    """Returns of the original team and of every gate vector: ([R0, R1, ...], (G_min, G_max)).

    ``paired=True`` reuses the seeds across arms (common random numbers); otherwise the arms are
    independent."""
    base = 500000 + inst.seed if env_seed is None else int(env_seed)
    out, ref = [], None
    for k, g in enumerate([inst.ones()] + list(gates)):
        shift = 0 if paired else 1000003 * k
        r, gb, obs0 = first_episode_returns(inst.env_name, inst.policy, inst.gate_matrix(g), inst.virtual_matrix(g),
                                            n_episodes, base + shift, roll_seed + shift, inst.device, paired=paired)
        if ref is None:
            ref = obs0
        elif paired and not np.array_equal(ref, obs0):
            raise RuntimeError('arms did not start from the same initial states; use paired=False')
        out.append(r)
    return out, gb


def certified_validation_rollouts(inst, points, tolerance=0.1, eta=0.05, n_episodes=10000, paired=True, **kw):
    """Run and test a path (``points`` as returned by ``run_curb``) at the tolerance ``tolerance * |J0|``.

    ``J0`` comes from a separate rollout of the original team (``reference_return``), so the tolerance does
    not depend on the validation data. Returns a dict with the tested points (``points``), one row per tested
    point (``rows``) and the deepest certified point (``point``, None if none; ``beta`` = 1 then)."""
    pts = path_to_test(points)
    R, (g_min, g_max) = rollout_returns(inst, [p['g'] for p in pts], n_episodes=n_episodes, paired=paired, **kw)
    tol = tolerance * reference_return(inst)
    test = paired_certified_validation if paired else certified_validation
    last, bounds = test(R[0], R[1:], g_min, g_max, eta, tol)
    return _report(pts, bounds, last, tol, returns=[float(np.mean(r)) for r in R], n_episodes=int(n_episodes),
                   paired=bool(paired))


# ---------------------------------------------------------------------------------------
# stored episodes of the original team only
# ---------------------------------------------------------------------------------------
def stored_data_validation(inst, points, tolerance=0.1, eta=0.05, n_episodes=10000, clip=4.0, episodes=None,
                           env_seed=None, batch=500):
    """Test a path from episodes of the original team alone. ``episodes`` (an ``EpisodeSet``) reuses stored
    ones, which must be independent of the search split; otherwise ``n_episodes`` are collected."""
    if getattr(inst.policy, 'recurrent', False):
        raise NotImplementedError('stored_data_validation: recurrent teams are not supported')
    pts = path_to_test(points)
    seed = 750000 + inst.seed if env_seed is None else int(env_seed)
    env = make_env(inst.env_name, seed=seed, batch=min(batch, n_episodes))
    g_min, g_max = return_bounds(env.spec, env)
    E = episodes if episodes is not None else collect_episodes(env, inst.policy, n_episodes, device=inst.device, seed=seed)
    lw = episode_logw(inst.team, E, [p['g'] for p in pts]) if pts else []
    bounds = [trajectory_ucb(l, E.G, g_min, g_max, eta, clip=clip)[0] for l in lw]
    tol = tolerance * reference_return(inst)
    return _report(pts, bounds, fixed_sequence(bounds, tol), tol, n_episodes=int(E.n), clip=clip)


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def reference_return(inst):
    """``|J0|`` of the original team from its own rollout, on seeds no certificate uses (cached)."""
    if getattr(inst, '_J0_abs', None) is None:
        r, _, _ = first_episode_returns(inst.env_name, inst.policy, inst.gate_matrix(inst.ones()),
                                        inst.virtual_matrix(inst.ones()), 2048, 100000 + inst.seed, 4242, inst.device)
        inst._J0_abs = abs(float(r.mean()))
    return inst._J0_abs


def validation_indicator(inst, points, beta=0.75):
    """Search-split D^TV of the point at ``beta``: available before any certification data are collected.
    Values at or below ``INDICATOR_THRESHOLD`` predict that certified validation will license pruning."""
    p = max((q for q in points if q['target_beta'] <= beta + 1e-9), key=lambda q: q['target_beta'])
    return float(inst.D_tv(p['g'], SEARCH))


def _report(pts, bounds, last, tol, **extra):
    rows = [dict(beta=float(p['beta']), n_removed=int(len(p['S'])), bound=float(U), certified=bool(k <= last))
            for k, (p, U) in enumerate(zip(pts, bounds))]
    return dict(points=pts, rows=rows, tolerance=float(tol), last=int(last), point=pts[last] if last >= 0 else None,
                beta=float(pts[last]['beta']) if last >= 0 else 1.0, **extra)
