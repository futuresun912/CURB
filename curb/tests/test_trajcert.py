"""The trajectory-level, return-weighted certificate (curb/trajcert.py).

1. On a toy two-agent MDP solved exactly by enumeration, the bound holds and
   the estimator's mean matches the exact ``E_P0[G'(1 - w)_+]``.
2. At ``g = 1``, ``w == 1`` and ``Y == 0`` on a real backbone.
3. Monte-Carlo coverage of the UCB is at least ``1 - eta`` over 1000 repeats.
"""
import itertools

import numpy as np
import torch

from curb.tests.test_s01_model import make
from curb.trajcert import EpisodeSet, episode_logw, one_minus_w, trajectory_ucb

# --------------------------------------------------------------------------
# a toy MDP: 2 agents x 2 actions, 3 steps, state = number of "matched" steps
# so far; reward 1 at a step where both agents take action 1 (discounted).
# The policies depend on the state, and pi^k puts zero mass on one action in
# one state, so absolute continuity of P0 w.r.t. Pk fails there.
GAMMA, T = 0.9, 3


def pi0(s):          # per-agent P(a = 1) for the frozen team
    return np.array([0.7 - 0.1 * s, 0.6 + 0.05 * s])


def pik(s):          # a degraded operating point
    return np.array([0.5, 0.0 if s == 1 else 0.4])


def enumerate_traj():
    """Every trajectory with its P0, Pk probabilities and discounted return."""
    out = []
    for acts in itertools.product(range(4), repeat=T):
        s, p0, pk, G = 0, 1.0, 1.0, 0.0
        steps = []
        for t, a in enumerate(acts):
            a1, a2 = a // 2, a % 2
            q0, qk = pi0(s), pik(s)
            f = lambda q, x, i: q[i] if x == 1 else 1 - q[i]
            p0 *= f(q0, a1, 0) * f(q0, a2, 1)
            pk *= f(qk, a1, 0) * f(qk, a2, 1)
            steps.append((s, a1, a2))
            if a1 == 1 and a2 == 1:
                G += GAMMA ** t
                s = min(s + 1, 2)
        out.append((p0, pk, G, steps))
    return out


def exact():
    tr = enumerate_traj()
    J0 = sum(p0 * G for p0, _, G, _ in tr)
    Jk = sum(pk * G for _, pk, G, _ in tr)
    EY = sum(p0 * G * max(0.0, 1 - pk / p0) for p0, pk, G, _ in tr if p0 > 0)
    EYc = sum(p0 * G * (1 - min(pk / p0, 2.0)) for p0, pk, G, _ in tr if p0 > 0)
    return J0, Jk, EY, EYc, tr


def sample(tr, n, rng):
    p = np.array([x[0] for x in tr])
    idx = rng.choice(len(tr), size=n, p=p / p.sum())
    logw = np.array([np.log(tr[i][1]) - np.log(tr[i][0]) if tr[i][1] > 0 else -np.inf
                     for i in idx])
    G = np.array([tr[i][2] for i in idx])
    return logw, G


G_MIN, G_MAX = 0.0, sum(GAMMA ** t for t in range(T))


def test_toy_bound_holds_and_estimator_matches_exact():
    J0, Jk, EY, EYc, tr = exact()
    assert abs(sum(x[0] for x in tr) - 1) < 1e-12
    assert J0 - Jk <= EY + 1e-12          # the trajectory-certificate inequality
    assert J0 - Jk <= EYc + 1e-12         # its clipped variant
    assert EYc <= EY + 1e-12              # clipping can only tighten the mean
    rng = np.random.default_rng(0)
    logw, G = sample(tr, 400_000, rng)
    Y = (G - G_MIN) * one_minus_w(logw)
    assert abs(Y.mean() - EY) < 4 * Y.std() / np.sqrt(len(Y))
    _, m, _ = trajectory_ucb(logw, G, G_MIN, G_MAX, 0.05)
    assert abs(m - Y.mean()) < 1e-9


def test_identity_gate_gives_w_one_and_Y_zero():
    pol, team, S = make("tarmac", N=4, n=60)
    n_ep = 6
    L = np.full(n_ep, 10)
    E = EpisodeSet(obs=S.obs, action=S.action, episode=np.repeat(np.arange(n_ep), L),
                   G=np.linspace(0, 1, n_ep), metric=np.zeros(n_ep), length=L)
    lw = episode_logw(team, E, [team.ones()], key=5)
    assert np.array_equal(lw, np.zeros((1, n_ep)))
    _, m, v = trajectory_ucb(lw[0], E.G, 0.0, 1.0, 0.05)
    assert m == 0.0 and v == 0.0
    # chunking does not change the result
    g = team.ones()
    g[0] = 0.0
    a = episode_logw(team, E, [g], key=6)
    b = episode_logw(team, E, [g], key=7, max_steps=10)
    assert np.allclose(a, b)
    assert np.all(a <= 1e30) and np.any(a != 0)


def test_monte_carlo_coverage():
    J0, Jk, _, _, tr = exact()
    loss = J0 - Jk
    rng = np.random.default_rng(1)
    eta, reps, n = 0.05, 1000, 300
    cover = {'rw': 0, 'tv': 0, 'clip': 0}
    for _ in range(reps):
        logw, G = sample(tr, n, rng)
        cover['rw'] += trajectory_ucb(logw, G, G_MIN, G_MAX, eta)[0] >= loss
        cover['tv'] += trajectory_ucb(logw, G, G_MIN, G_MAX, eta, weighted=False)[0] >= loss
        cover['clip'] += trajectory_ucb(logw, G, G_MIN, G_MAX, eta, clip=2.0)[0] >= loss
    for k, c in cover.items():
        assert c / reps >= 1 - eta, (k, c)


def test_certified_validation_fixed_sequence_coverage():
    """Certified validation: along a path whose true losses grow, the rule's selected point has a
    true loss above tol in at most eta of repeats (fixed-sequence FWER)."""
    from curb.trajcert import certified_validation
    rng = np.random.default_rng(3)
    p0, pk = 0.7, [0.69, 0.66, 0.55, 0.3]           # Bernoulli returns in [0, 1]
    tol, eta, reps, K = 0.05, 0.05, 1000, 2000
    bad = 0
    for _ in range(reps):
        J0 = rng.random(K) < p0
        Jk = [rng.random(K) < p for p in pk]
        last, U = certified_validation(J0, Jk, 0.0, 1.0, eta, tol)
        if last >= 0 and p0 - pk[last] > tol:
            bad += 1
        assert all(np.isfinite(U))
    assert bad / reps <= eta


def test_onpolicy_returns_counts():
    """The certified-validation collector: every arm gets exactly n episodes."""
    from curb.config import make_env
    from curb.trajcert import onpolicy_returns
    pol, team, S = make("tarmac", N=4, A=3, D=9)
    env = make_env('hallway', seed=0, batch=16)
    pol2 = __import__('curb.backbones', fromlist=['build']).build(
        'tarmac', obs_dim=env.spec.obs_dim, n_agents=env.spec.n_agents,
        n_actions=env.spec.n_actions, d_e=32, d_m=16).eval()
    out = onpolicy_returns(env, pol2, [None, None], None, 40, device='cpu', seed=1)
    assert [len(x) for x in out] == [40, 40]


def test_eb_confidence_sequence_time_uniform_coverage():
    """Anytime validation: the running bound covers the mean at *every* t in >= 1 - alpha of
    1000 synthetic repeats (time-uniform, so optional stopping is valid)."""
    from curb.trajcert import EBConfSeq
    rng = np.random.default_rng(11)
    alpha, reps, n = 0.05, 1000, 2000
    miss = 0
    for r in range(reps):
        p = 0.3 + 0.4 * (r % 5) / 4                   # several means, Bernoulli and Beta
        x = (rng.random(n) < p).astype(float) if r % 2 else rng.beta(2, 5, n)
        mu = p if r % 2 else 2 / 7
        cs = EBConfSeq(alpha)
        ever = False
        for s in range(0, n, 50):                      # check along the whole path
            if cs.update(x[s:s + 50]) < mu:
                ever = True
                break
        miss += ever
    assert miss / reps <= alpha, miss


def test_anytime_certified_validation_is_safe():
    """Anytime validation: along a path of growing losses, the selected point violates tol in
    at most eta of 1000 repeats, although stopping is data-dependent."""
    from curb.trajcert import anytime_certified_validation
    rng = np.random.default_rng(5)
    p0, pk, tol, eta = 0.7, [0.69, 0.66, 0.6, 0.3], 0.05, 0.05
    bad = 0
    for _ in range(1000):
        d0 = lambda n: (rng.random(n) < p0).astype(float)
        dk = [(lambda p: (lambda n: (rng.random(n) < p).astype(float)))(p) for p in pk]
        last, recs, used = anytime_certified_validation(d0, dk, 0.0, 1.0, eta, tol,
                                                        batch=250, cap=4000)
        if last >= 0 and p0 - pk[last] > tol:
            bad += 1
    assert bad / 1000 <= eta


def test_anytime_certified_validation_survives_completion_order():
    """#107: a collector that returns each batch sorted (as completion order can
    be) must not break the rule's safety, because the batch is permuted."""
    from curb.trajcert import anytime_certified_validation
    rng = np.random.default_rng(9)
    p0, pk, tol, eta = 0.62, [0.62, 0.61, 0.55, 0.3], 0.03, 0.05
    bad = 0
    for _ in range(300):
        d0 = lambda n: np.sort((rng.random(n) < p0).astype(float) * rng.choice([0.53, 0.9], n))
        dk = [(lambda p: (lambda n: np.sort((rng.random(n) < p).astype(float)
                                            * rng.choice([0.53, 0.9], n))[::-1]))(p) for p in pk]
        last, recs, used = anytime_certified_validation(d0, dk, 0.0, 1.0, eta, tol,
                                                        batch=250, cap=4000, perm_seed=_)
        true0 = p0 * 0.715
        if last >= 0 and true0 - pk[last] * 0.715 > tol:
            bad += 1
    assert bad / 300 <= eta
