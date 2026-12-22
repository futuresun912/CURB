"""Trajectory-level, return-weighted certificate.

Let ``P0`` / ``Pk`` be the trajectory distributions of the frozen team and of an
operating point ``k`` in the same environment, ``G(tau)`` the episode's
discounted return with known bounds ``G_min <= G <= G_max``, and

    w(tau) = prod_t prod_i  pi^k_i(a_it | o_it) / pi^0_i(a_it | o_it).

Observations and dynamics cancel in the likelihood ratio because the gate only
changes action probabilities given the same observation (every backbone here
is feed-forward in the current observation). With ``G' = G - G_min >= 0``,

    J(pi^k) - G_min = E_Pk[G'] >= E_Pk[G' 1{P0 > 0}] = E_P0[G' w],

so  ``J(pi^0) - J(pi^k) <= E_P0[G' (1 - w)] <= E_P0[Y]`` with
``Y = G' (1 - w)_+ in [0, G_max - G_min]``. No absolute continuity, no
advantage bound and no ``(1 - gamma)^-2`` enter. ``Y`` is i.i.d. and bounded per
held-out episode, so the empirical-Bernstein bound applies with range
``G_max - G_min``; the union bound over every certified point is unchanged.

The ablation ``Y_TV = (G_max - G_min)(1 - w)_+`` bounds the loss through the
trajectory total variation (``E_P0[(1-w)_+] = TV(P0, Pk)``) and isolates the
return weighting.

Only stored observations, stored actions and re-evaluated action
probabilities are used; nothing here executes a modified policy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .certify import empirical_bernstein_upper
from .sampler import SampleSet

__all__ = ["EpisodeSet", "collect_episodes", "return_bounds", "episode_logw",
           "trajectory_ucb", "one_minus_w"]


@dataclass
class EpisodeSet:
    obs: np.ndarray        # (T_total, N, D) every step of every episode
    action: np.ndarray     # (T_total, N)
    episode: np.ndarray    # (T_total,) episode id in [0, n)
    G: np.ndarray          # (n,) discounted return of each episode
    metric: np.ndarray     # (n,) undiscounted task metric of each episode
    length: np.ndarray     # (n,)
    mask: np.ndarray | None = None   # (T_total, N, A) legal actions, or None

    @property
    def n(self):
        return len(self.G)

    def chunks(self, max_steps=200_000):
        """Yield (episode ids, SampleSet of their steps) in episode order."""
        starts = np.concatenate([[0], np.cumsum(self.length)])
        e0 = 0
        while e0 < self.n:
            e1 = e0
            while e1 < self.n and starts[e1 + 1] - starts[e0] <= max_steps:
                e1 += 1
            e1 = max(e1, e0 + 1)
            sl = slice(starts[e0], starts[e1])
            k = starts[e1] - starts[e0]
            S = SampleSet(self.obs[sl], self.action[sl], np.zeros(k, dtype=bool),
                          mask=None if self.mask is None else self.mask[sl])
            yield self.episode[sl], S
            e0 = e1


def collect_episodes(env, policy, n_episodes, device='cpu', seed=0):
    """``n_episodes`` complete episodes of ``pi^0`` with every step stored.

    Unbiased by construction: each of the ``B`` environment copies contributes
    its **first** ``n_episodes / B`` episodes (episodes within a copy are i.i.d.),
    rather than the first ``n`` to finish across copies, which would favour
    short episodes.
    """
    B = env.batch
    per = int(np.ceil(n_episodes / B))
    gamma = env.spec.gamma
    env.rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    env.reset()
    obs = env._obs()
    if getattr(policy, 'recurrent', False):
        raise NotImplementedError('collect_episodes: recurrent policies are not supported')
    has_mask = getattr(env, 'last_mask', None) is not None
    cur_o = [[] for _ in range(B)]
    cur_a = [[] for _ in range(B)]
    cur_m = [[] for _ in range(B)]
    G = np.zeros(B)
    M = np.zeros(B)
    disc = np.ones(B)
    done_eps = np.zeros(B, dtype=int)
    eps = []                                   # (copy, k, obs, act, mask, G, metric)
    policy.eval()
    with torch.no_grad():
        while (done_eps < per).any():
            o = torch.as_tensor(obs, dtype=torch.float32, device=device)
            msk = None
            if has_mask:
                msk = np.asarray(env.last_mask, dtype=np.float32)
                policy.action_mask = torch.as_tensor(msk, device=device)
            logits = policy(o, None)
            a = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
            for b in range(B):
                if done_eps[b] < per:
                    cur_o[b].append(obs[b])
                    cur_a[b].append(a[b])
                    if has_mask:
                        cur_m[b].append(msk[b])
            obs, r, d, info = env.step(a)
            G += disc * r
            M += info.get('success', r)
            disc *= gamma
            for b in np.where(d)[0]:
                if done_eps[b] < per:
                    eps.append((b, done_eps[b], np.stack(cur_o[b]), np.asarray(cur_a[b]),
                                np.stack(cur_m[b]) if has_mask else None,
                                float(G[b]), float(M[b])))
                    done_eps[b] += 1
                cur_o[b], cur_a[b], cur_m[b] = [], [], []
                G[b] = 0.0
                M[b] = 0.0
                disc[b] = 1.0
    policy.train()
    eps.sort(key=lambda e: (e[1], e[0]))       # deterministic order
    eps = eps[:n_episodes]
    L = np.array([len(e[3]) for e in eps])
    return EpisodeSet(
        obs=np.concatenate([e[2] for e in eps]).astype(np.float32),
        action=np.concatenate([e[3] for e in eps]).astype(np.int64),
        episode=np.repeat(np.arange(len(eps)), L),
        G=np.array([e[5] for e in eps]), metric=np.array([e[6] for e in eps]),
        length=L,
        mask=(np.concatenate([e[4] for e in eps]).astype(np.float32)
              if has_mask else None))


def spread_g_min(env):
    """A rigorous lower bound on Spread's discounted return.

    ``SimpleSpread`` does not clip positions, so an agent can leave the unit box
    and the landmark distance is **not** bounded by ``2 sqrt 2`` (the spec's
    ``ret_span`` assumes it is). Worst case from the physics:
    ``|F| <= SENS + (N-1) CONTACT_F (dmin + k log 2)``, ``v_s <= (1-DAMP) v_{s-1}
    + DT |F|``, the step-``t`` reward uses post-move positions, so the distance
    is at most ``2 sqrt 2 + sum_{s<=t+1} DT v_s``, and
    ``r_t >= -(N D_t + N(N-1))``.
    """
    N, gam, T = env.N, env.spec.gamma, env.spec.max_steps
    dmin, k = 2 * env.SIZE, env.CONTACT_M
    F = env.SENS + (N - 1) * env.CONTACT_F * (dmin + k * np.log(2.0))
    v, disp, G = 0.0, 0.0, 0.0
    for t in range(T):
        v = (1 - env.DAMP) * v + env.DT * F
        disp += env.DT * v
        D = 2.0 * np.sqrt(2.0) + disp
        G -= gam ** t * (N * D + N * (N - 1))
    return float(G)


def return_bounds(spec, env=None):
    """``(G_min, G_max)`` of the discounted episode return.

    Every environment here either pays non-negative rewards totalling at most
    ``ret_span`` per episode (Hallway, LBF, MPE predator-prey: ``[0, 1]``) or
    charges non-positive penalties whose discounted total is at least
    ``-ret_span`` (Traffic, IC3Net TJ/PP). Spread is the exception: its
    ``ret_span`` is not a valid bound, and ``spread_g_min`` gives one.
    """
    if env is not None and type(env).__name__ == 'SimpleSpread':
        return spread_g_min(env), 0.0
    span = float(spec.ret_span)
    name = spec.name.lower()
    penalty = any(k in name for k in ('traffic', 'spread', 'tj', 'junction',
                                      'predator', 'ic3', 'pp_'))
    if 'mpe' in name:
        penalty = False
    return (-span, 0.0) if penalty else (0.0, span)


def episode_logw(team, E: EpisodeSet, gates, key=99, max_steps=4_000):
    """``log w`` of every episode under every gate: (K, n).

    ``gates`` are flat gate vectors in ``team``'s channel index; the frozen
    team is ``team.ones()``. Computed chunk by chunk so that the cached message
    tensors never exceed ``max_steps`` steps. The chunk size changes the memory
    (tens to a few hundred MB at 4 000 steps, GBs at 200 000 on large teams), not
    the result. Recurrent teams are not supported here: their step likelihoods
    need the whole history (use ``curb.validation.certified_validation_rollouts``).
    """
    ones = team.ones()
    out = np.zeros((len(gates), E.n))
    for ep, S in E.chunks(max_steps):
        team.precompute(S, key=key, live_only=False)
        ref = team.logp_actions(S, ones, key).astype(np.float64).sum(1)
        for k, g in enumerate(gates):
            lp = team.logp_actions(S, g, key).astype(np.float64).sum(1)
            np.add.at(out[k], ep, lp - ref)
        team._cache.pop(key, None)
    return out


def episode_logw_fn(logp_fn, E: EpisodeSet, n_gates, max_steps=200_000):
    """Same as ``episode_logw`` for per-step gates: ``logp_fn(S) -> (K+1, T, N)``
    per-agent log-likelihoods, row 0 the frozen team (CURB-dyn, PH-5)."""
    out = np.zeros((n_gates, E.n))
    for ep, S in E.chunks(max_steps):
        L = np.asarray(logp_fn(S), dtype=np.float64).sum(-1)     # (K+1, T)
        for k in range(n_gates):
            np.add.at(out[k], ep, L[k + 1] - L[0])
    return out


def one_minus_w(logw):
    """``(1 - w)_+`` from ``log w``, numerically safe (saturates at 0 for w >= 1)."""
    return np.clip(1.0 - np.exp(np.clip(logw, -700.0, 50.0)), 0.0, 1.0)


def trajectory_ucb(logw, G, g_min, g_max, eta_K, weighted=True, clip=None):
    """Upper confidence bound on ``J(pi^0) - J(pi^k)`` for one operating point.

    ``weighted`` -> ``Y = (G - G_min)(1 - w)_+``; else ``Y_TV = span (1 - w)_+``.
    ``clip = c >= 1`` -> ``Y_c = (G - G_min)(1 - min(w, c))``, also a valid
    bound because ``min(w, c) <= w``; ``c = 1`` is the ``(1 - w)_+`` form. Its range
    is ``[-(c-1) span, span]``, so the Bernstein range is ``c span``.
    Returns ``(U, mean Y, var Y)`` in return units.
    """
    span = float(g_max - g_min)
    lw = np.asarray(logw, dtype=np.float64)
    Gp = np.clip(np.asarray(G, dtype=np.float64) - g_min, 0.0, span)
    if clip is not None:
        c = float(clip)
        w = np.exp(np.clip(lw, -700.0, np.log(c)))
        Y = Gp * (1.0 - np.minimum(w, c))
        Z = (Y + (c - 1.0) * span) / (c * span)
        U, mean, var = empirical_bernstein_upper(np.clip(Z, 0.0, 1.0), eta_K)
        return (U * c * span - (c - 1.0) * span, mean * c * span - (c - 1.0) * span,
                var * (c * span) ** 2)
    om = one_minus_w(lw)
    Y = Gp * om if weighted else span * om
    U, mean, var = empirical_bernstein_upper(Y / span, eta_K)
    return U * span, mean * span, var * span ** 2


def certified_validation(J0, Jk_list, g_min, g_max, eta, tol):
    """On-policy certified selection along a path (fixed-sequence testing).

    ``J0`` / ``Jk_list[k]``: per-episode discounted returns of the frozen team and
    of path point k (ordered from the largest beta downward, excluding beta = 1),
    from independent on-policy episodes. Point k is *certified* if
    ``UCB(J0) - LCB(J_k) <= tol``, each side an empirical-Bernstein bound at
    level ``eta / 2`` on returns rescaled to [0, 1] by the known range.

    Testing proceeds in the pre-specified order and stops at the first failure,
    so the family-wise error over the whole path is at most ``eta`` without a
    union bound (fixed-sequence testing). Returns the index of the last certified
    point (-1: none) and the per-point bounds.
    """
    span = float(g_max - g_min)
    z0 = (np.asarray(J0, float) - g_min) / span
    u0 = empirical_bernstein_upper(np.clip(z0, 0, 1), eta / 2)[0]
    last, bounds = -1, []
    for k, Jk in enumerate(Jk_list):
        zk = (np.asarray(Jk, float) - g_min) / span
        # LCB on E[z_k] = 1 - UCB on E[1 - z_k]
        lk = 1.0 - empirical_bernstein_upper(np.clip(1.0 - zk, 0, 1), eta / 2)[0]
        U = (u0 - lk) * span
        bounds.append(float(U))
        if U <= tol and last == k - 1:
            last = k
    return last, bounds


def onpolicy_returns(env, policy, gate_mats, vgate_mats, n_per_arm, device='cpu', seed=0):
    """Per-episode discounted returns of several gate settings, on-policy.

    Copies are split evenly across the arms (``evaluate_multi``'s layout) and every
    copy contributes its **first** ``ceil(n_per_arm / copies_per_arm)`` episodes,
    so short episodes are not over-represented (taking the first episodes to finish
    across copies would be biased). Returns a list of arrays, one per arm.
    """
    K, B, N = len(gate_mats), env.batch, env.spec.n_agents
    owner = np.array_split(np.arange(B), K)
    per = [int(np.ceil(n_per_arm / len(sl))) for sl in owner]
    own = np.zeros(B, dtype=int)
    G = np.zeros((B, N, N), dtype=np.float32)
    VV = None
    if vgate_mats is not None and any(v is not None for v in vgate_mats):
        Vd = next(v for v in vgate_mats if v is not None).shape[-1]
        VV = np.zeros((B, N, Vd), dtype=np.float32)
    for k, sl in enumerate(owner):
        own[sl] = k
        G[sl] = np.ones((N, N), np.float32) if gate_mats[k] is None else np.asarray(gate_mats[k])
        if VV is not None and vgate_mats[k] is not None:
            VV[sl] = np.asarray(vgate_mats[k])
    Gt = torch.as_tensor(G, device=device)
    Vt = None if VV is None else torch.as_tensor(VV, device=device)
    gam = env.spec.gamma
    env.rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    env.reset()
    obs = env._obs()
    acc, disc = np.zeros(B), np.ones(B)
    done_eps = np.zeros(B, dtype=int)
    need = np.array([per[own[b]] for b in range(B)])
    out = [[] for _ in range(K)]
    policy.eval()
    reset_state = getattr(policy, 'reset_state', None)       # recurrent backbones
    if reset_state is not None:
        reset_state()
    masked = getattr(env, 'last_mask', None) is not None     # legal-action masks (SMAC)
    prev_mask = getattr(policy, 'action_mask', None)
    with torch.no_grad():
        while (done_eps < need).any():
            o = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if masked:
                policy.action_mask = torch.as_tensor(np.asarray(env.last_mask, dtype=np.float32), device=device)
            a = torch.distributions.Categorical(logits=policy(o, Gt, Vt)).sample()
            obs, r, d, _ = env.step(a.cpu().numpy())
            if reset_state is not None:
                reset_state(d)
            acc += disc * r
            disc *= gam
            for b in np.where(d)[0]:
                if done_eps[b] < need[b]:
                    out[own[b]].append(float(acc[b]))
                    done_eps[b] += 1
                acc[b], disc[b] = 0.0, 1.0
    policy.action_mask = prev_mask
    policy.train()
    return [np.asarray(x[:n_per_arm]) for x in out]


# ---------------------------------------------------------------------------
# Time-uniform confidence sequences and anytime certified validation
# ---------------------------------------------------------------------------
class EBConfSeq:
    """One-sided predictable-plug-in empirical-Bernstein confidence sequence
    (Waudby-Smith & Ramdas, 2023) for the mean of i.i.d.
    X_i in [0, 1]: with probability >= 1 - alpha, ``upper()`` bounds the mean
    **simultaneously at every t**, so data-dependent stopping is allowed.

        mu_hat_t   = (1/2 + sum X) / (t + 1)
        sigma2_t   = (1/4 + sum (X_i - mu_hat_i)^2) / (t + 1)
        lambda_t   = min( sqrt(2 log(1/alpha) / (sigma2_{t-1} t log(1+t))), c )
        psi(l)     = (-log(1 - l) - l) / 4
        U_t        = sum l X / sum l + (log(1/alpha) + sum 4 (X - mu_hat_{i-1})^2 psi(l)) / sum l

    The running minimum of U_t (intersection over time) is reported.
    """

    def __init__(self, alpha, c=0.5):
        self.a, self.c = float(alpha), float(c)
        self.t = 0
        self.sx = 0.0          # sum X
        self.ss = 0.0          # sum (X_i - mu_hat_i)^2
        self.sl = 0.0          # sum lambda
        self.slx = 0.0         # sum lambda X
        self.sv = 0.0          # sum v psi(lambda)
        self.best = 1.0

    def update(self, xs):
        L = np.log(1.0 / self.a)
        for x in np.asarray(xs, float):
            mu_prev = (0.5 + self.sx) / (self.t + 1)
            s2_prev = (0.25 + self.ss) / (self.t + 1)
            t = self.t + 1
            lam = min(np.sqrt(2 * L / (s2_prev * t * np.log(1 + t))), self.c)
            v = 4.0 * (x - mu_prev) ** 2
            psi = (-np.log(1 - lam) - lam) / 4.0
            self.sl += lam
            self.slx += lam * x
            self.sv += v * psi
            self.sx += x
            self.t = t
            mu_t = (0.5 + self.sx) / (self.t + 1)
            self.ss += (x - mu_t) ** 2
            U = self.slx / self.sl + (L + self.sv) / self.sl
            self.best = min(self.best, U)
        return self.best

    def upper(self):
        return min(self.best, 1.0)


def anytime_certified_validation(draw0, drawk_list, g_min, g_max, eta, tol, batch=250,
                                 cap=10000, perm_seed=0):
    """Anytime certified validation: the certified-selection rule with time-uniform bounds and early stopping.

    ``draw0(n)`` / ``drawk_list[k](n)`` return ``n`` fresh on-policy episode
    returns of the frozen team / path point k (ordered from beta = 0.75
    downward). The frozen team's sequence is shared across points. Point k is
    certified as soon as UCB(J0) - LCB(J_k) <= tol, each side a confidence
    sequence at eta / 2, and abandoned as soon as LCB(J0) - UCB(J_k) > tol (it can
    no longer be certified) or after ``cap`` episodes; the path stops at the first
    point not certified. Returns (index of the last certified point or -1,
    per-point records, episodes drawn).
    """
    span = float(g_max - g_min)
    # Each batch is fed in a uniformly random order. The draws within a batch are
    # i.i.d. (one per copy), but a collector returns them in completion order,
    # which correlates with the return (short episodes finish first). A confidence
    # sequence is time-uniform only for an i.i.d.-ordered stream, so the batch is
    # permuted before it is consumed.
    prng = np.random.default_rng(perm_seed)
    z = lambda J: prng.permutation(np.clip((np.asarray(J, float) - g_min) / span, 0.0, 1.0))
    cs0_up, cs0_lo = EBConfSeq(eta / 2), EBConfSeq(eta / 2)    # J0 upper and lower
    n0 = 0
    used = 0
    last, recs = -1, []

    def grow0(n):
        nonlocal n0, used
        x = z(draw0(n))
        cs0_up.update(x)
        cs0_lo.update(1.0 - x)
        n0 += len(x)
        used += len(x)

    for k, draw in enumerate(drawk_list):
        up_k, lo_k = EBConfSeq(eta / 2), EBConfSeq(eta / 2)   # J_k upper and lower
        nk, status = 0, 'cap'
        while nk < cap:
            if n0 < nk + batch:
                grow0(batch)
            x = z(draw(batch))
            up_k.update(x)
            lo_k.update(1.0 - x)
            nk += len(x)
            used += len(x)
            ucb0, lcb0 = cs0_up.upper(), 1.0 - cs0_lo.upper()
            ucbk, lcbk = up_k.upper(), 1.0 - lo_k.upper()
            if (ucb0 - lcbk) * span <= tol:
                status = 'certified'
                break
            if (lcb0 - ucbk) * span > tol:
                status = 'futile'
                break
        recs.append(dict(k=k, status=status, n=nk, n0=n0,
                         bound=float((cs0_up.upper() - (1.0 - lo_k.upper())) * span)))
        if status != 'certified':
            break
        last = k
    return last, recs, used
