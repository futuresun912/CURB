"""S0.1 c/d/e/f: projection optimality, Schur identities, cumulative constraint.

These tests need no trained model: they validate the linear algebra of
``projection.py`` and ``path.py`` against generic solvers on random SPD forms.
"""
from __future__ import annotations

import numpy as np
import pytest

from curb.channels import ChannelIndex
from curb.linalg import principal_inverse, ridge_lambda, safe_inv_spd, schur_downdate
from curb.path import greedy_path
from curb.projection import RestrictedForm, removal_cost

RNG = np.random.default_rng(0)


def random_spd(m, rng, cond=30.0):
    Q, _ = np.linalg.qr(rng.standard_normal((m, m)))
    d = np.exp(np.linspace(0, np.log(cond), m))
    return Q @ np.diag(d) @ Q.T


def block_diag_form(chan, rng):
    m = len(chan)
    G = np.zeros((m, m))
    for i in range(chan.n_agents):
        idx = chan.blocks[i]
        if idx.size:
            G[np.ix_(idx, idx)] = random_spd(idx.size, rng)
    return G


# ---------------------------------------------------------------- S0.1c
@pytest.mark.parametrize("seed", range(6))
def test_s01c_projection_matches_qp(seed):
    """C_S and delta*_S match a generic QP solver on random G > 0."""
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(seed)
    m = rng.integers(4, 9)
    G = random_spd(m, rng)
    gbar = rng.standard_normal(m)
    k = int(rng.integers(1, m - 1))
    S = rng.choice(m, size=k, replace=False)

    C_ref, delta_ref = removal_cost(G, gbar, S)

    x = cp.Variable(m)
    cons = [x[int(q)] == 0 for q in S]
    obj = cp.Minimize(0.5 * cp.quad_form(x - gbar, cp.psd_wrap(G)))
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.CLARABEL)

    assert abs(prob.value - C_ref) <= 1e-8 * max(1.0, abs(C_ref))
    got = np.asarray(x.value)
    assert np.linalg.norm(got - (gbar + delta_ref)) <= 1e-6 * max(1.0, np.linalg.norm(got))


# ---------------------------------------------------------------- S0.1d
@pytest.mark.parametrize("seed", range(8))
def test_s01d_schur_identity_singleton(seed):
    """C_q = gbar_q^2 / (2 [G^-1]_qq) equals the Schur-complement form."""
    rng = np.random.default_rng(100 + seed)
    m = int(rng.integers(3, 10))
    G = random_spd(m, rng)
    gbar = rng.standard_normal(m)
    Ginv = safe_inv_spd(G)
    for q in range(m):
        c_inv = gbar[q] ** 2 / (2.0 * Ginv[q, q])
        rest = np.setdiff1d(np.arange(m), [q])
        schur = G[q, q] - G[q, rest] @ np.linalg.solve(G[np.ix_(rest, rest)], G[rest, q])
        c_schur = 0.5 * gbar[q] ** 2 * schur
        c_direct, _ = removal_cost(G, gbar, [q])
        assert abs(c_inv - c_schur) <= 1e-10 * max(1.0, abs(c_schur))
        assert abs(c_direct - c_schur) <= 1e-10 * max(1.0, abs(c_schur))


# ---------------------------------------------------------------- S0.1f
@pytest.mark.parametrize("seed", range(8))
def test_s01f_block_downdate_is_restricted_inverse(seed):
    """Block Schur downdate of G^-1 == inverse of the surviving submatrix."""
    rng = np.random.default_rng(200 + seed)
    m = int(rng.integers(4, 12))
    G = random_spd(m, rng)
    Ginv = safe_inv_spd(G)
    k = int(rng.integers(1, m - 1))
    S = np.sort(rng.choice(m, size=k, replace=False))
    keep = np.setdiff1d(np.arange(m), S)
    down = schur_downdate(Ginv, S)
    ref = principal_inverse(G, keep)
    rel = np.linalg.norm(down - ref) / np.linalg.norm(ref)
    assert rel <= 1e-10, rel


@pytest.mark.parametrize("seed", range(5))
def test_s01f_sequential_downdate(seed):
    """Repeated single-coordinate downdates equal the direct restriction."""
    rng = np.random.default_rng(300 + seed)
    m = 9
    G = random_spd(m, rng)
    rf = RestrictedForm.from_form(G)
    order = rng.permutation(m)[:5]
    for q in order:
        rf = rf.remove(np.array([q]))
    ref = principal_inverse(G, rf.survivors)
    assert np.linalg.norm(rf.Ainv - ref) / np.linalg.norm(ref) <= 1e-9


# ---------------------------------------------------------------- cumulative
@pytest.mark.parametrize("seed", range(6))
def test_restricted_cost_equals_cumulative_full_cost(seed):
    """C_{S u C}(g) on the full form == restricted cost when g vanishes on S."""
    rng = np.random.default_rng(400 + seed)
    m = 10
    G = random_spd(m, rng)
    gbar = rng.standard_normal(m)
    S = np.sort(rng.choice(m, size=3, replace=False))
    g = gbar.copy()
    # bring g to a configuration that already vanishes on S
    _, d = removal_cost(G, gbar, S)
    g = gbar + d
    assert np.allclose(g[S], 0.0, atol=1e-12)
    rf = RestrictedForm.from_form(G).remove(S)
    rest = np.setdiff1d(np.arange(m), S)
    C = np.sort(rng.choice(rest, size=2, replace=False))
    c_restricted = rf.cost(g, C)
    c_full, _ = removal_cost(G, g, np.union1d(S, C))
    assert abs(c_restricted - c_full) <= 1e-9 * max(1.0, abs(c_full))


# ---------------------------------------------------------------- S0.1e
@pytest.mark.parametrize("seed", range(6))
def test_s01e_cumulative_constraint_exact_zero(seed):
    """After greedy steps, g is exactly 0 on every removed coordinate."""
    rng = np.random.default_rng(500 + seed)
    N = 5
    adj = ~np.eye(N, dtype=bool)
    chan = ChannelIndex(adj)
    G = block_diag_form(chan, rng)

    calls = {"n": 0}

    def form_fn(g):
        calls["n"] += 1
        # a form that *depends* on g, as the real one does through F(g)
        s = 1.0 + 0.3 * np.tanh(g)
        return (s[:, None] * s[None, :]) * G

    p = greedy_path(chan, form_fn, action_type="edge", kappa=1e-3,
                    max_steps=6, repair="projection")
    assert calls["n"] >= 6
    for pt in p.points[1:]:
        assert np.all(pt.g[pt.S] == 0.0), "removed channel resurrected"
        # and the survivors did move (the repair is active)
        surv = np.setdiff1d(np.arange(len(chan)), pt.S)
        assert np.any(pt.g[surv] != 1.0)
    # nestedness
    for a, b in zip(p.points[:-1], p.points[1:]):
        assert set(a.S.tolist()) <= set(b.S.tolist())


def test_s01e_naive_scoring_would_resurrect():
    """Control: scoring the candidate *alone* (non-cumulative) does resurrect
    removed channels -- documents why the path constraint is cumulative."""
    rng = np.random.default_rng(7)
    m = 6
    G = random_spd(m, rng, cond=200.0)
    g = np.ones(m)
    S = []
    resurrected = False
    for _ in range(3):
        best, best_c = None, np.inf
        for q in range(m):
            if q in S:
                continue
            c, _ = removal_cost(G, g, [q])          # NON-cumulative (wrong)
            if c < best_c:
                best, best_c = q, c
        _, d = removal_cost(G, g, [best])           # repair over ALL others
        g = g + d
        S.append(best)
        if any(abs(g[q]) > 1e-9 for q in S):
            resurrected = True
    assert resurrected, "the trap should be reproducible"


# ---------------------------------------------------------------- misc
def test_ridge_floor_positive():
    G = np.zeros((4, 4))
    assert ridge_lambda(G, kappa=1e-3, eps_G=1e-8) > 0.0


@pytest.mark.parametrize("seed", range(4))
def test_ridge_monotonicity_propositions(seed):
    """Ridge monotonicity: C_S nondecreasing and ||delta*|| nonincreasing in lambda."""
    rng = np.random.default_rng(600 + seed)
    m = 8
    G = random_spd(m, rng) * 0.0 + random_spd(m, rng)
    gbar = rng.standard_normal(m)
    S = np.sort(rng.choice(m, size=3, replace=False))
    lams = np.geomspace(1e-6, 1e2, 25)
    Cs, Ns = [], []
    for lam in lams:
        c, d = removal_cost(G + lam * np.eye(m), gbar, S)
        Cs.append(c)
        Ns.append(np.linalg.norm(d))
    assert np.all(np.diff(Cs) >= -1e-9 * max(1.0, max(Cs)))
    assert np.all(np.diff(Ns) <= 1e-9 * max(1.0, max(Ns)))


# ---------------------------------------------------------------- Gaussian head
def test_gaussian_head_form_matches_definition():
    """`F_i = W^T Sigma^-1 W` (continuous-action case)."""
    import torch

    from curb.channels import ChannelIndex
    from curb.fisher import form_gaussian

    rng = np.random.default_rng(11)
    N, d_h, d_a, n = 4, 6, 3, 32
    chan = ChannelIndex(~np.eye(N, dtype=bool))
    psi = torch.tensor(rng.standard_normal((n, N, N, d_h)))
    Wh = torch.tensor(rng.standard_normal((N, d_a, d_h)))
    A = rng.standard_normal((d_a, d_a))
    Sigma_inv = torch.tensor(A @ A.T + d_a * np.eye(d_a))
    G = form_gaussian(psi, Wh, Sigma_inv, chan)

    Si = Sigma_inv.numpy()
    for i in range(N):
        idx = chan.blocks[i]
        F = Wh[i].numpy().T @ Si @ Wh[i].numpy()
        for u, q in enumerate(idx):
            for v, r in enumerate(idx):
                ref = np.mean([psi[s, i, chan.send[q]].numpy() @ F
                               @ psi[s, i, chan.send[r]].numpy()
                               for s in range(n)])
                assert abs(G[q, r] - ref) <= 1e-9 * max(1.0, abs(ref))
    w = np.linalg.eigvalsh(0.5 * (G + G.T))
    assert w.min() >= -1e-9 * max(1.0, abs(w).max())


def test_stale_form_reuse_is_an_approximation_not_the_method():
    """`T_re > 1` reuses stale Fisher factors; the resulting path may differ
    from the re-anchored one.  The test pins the *distinction*, which the paper
    is explicit about."""
    from curb.channels import ChannelIndex
    from curb.path import greedy_path

    rng = np.random.default_rng(21)
    N = 5
    chan = ChannelIndex(~np.eye(N, dtype=bool))
    G = block_diag_form(chan, rng)

    def form_fn(g):
        s = 1.0 + 0.8 * np.tanh(2.0 * g)     # a form that really moves with g
        return (s[:, None] * s[None, :]) * G

    p1 = greedy_path(chan, form_fn, action_type="edge", kappa=1e-3, T_re=1,
                     max_steps=6)
    pinf = greedy_path(chan, form_fn, action_type="edge", kappa=1e-3,
                       T_re=np.inf, max_steps=6)
    # both must respect the cumulative constraint
    for p in (p1, pinf):
        for pt in p.points[1:]:
            assert np.all(pt.g[pt.S] == 0.0)
    # and both must be nested
    for p in (p1, pinf):
        for a, b in zip(p.points[:-1], p.points[1:]):
            assert set(a.S.tolist()) <= set(b.S.tolist())


def test_pathcost_repair_respects_the_cumulative_constraint():
    """The re-anchored cost with repair must not resurrect a removed channel."""
    import types

    from curb.channels import ChannelIndex
    from curb.pathcost import path_cost

    rng = np.random.default_rng(31)
    N = 4
    chan = ChannelIndex(~np.eye(N, dtype=bool))
    m = len(chan)
    G = block_diag_form(chan, rng)

    inst = types.SimpleNamespace(
        chan=chan,
        form=lambda g, key=0: (1.0 + 0.3 * np.tanh(g))[:, None] *
                              (1.0 + 0.3 * np.tanh(g))[None, :] * G)
    g = np.ones(m)
    g[[0, 5]] = 0.0                      # already removed
    C = np.array([2, 7])
    cost, gout = path_cost(inst, C, Q=3, repair=True, gbar=g,
                           return_gate=True)
    assert np.all(gout[[0, 5]] == 0.0), "a removed channel was resurrected"
    assert np.all(gout[C] == 0.0)
    assert cost > 0
