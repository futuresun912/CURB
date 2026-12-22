"""S0.1 a/b/g/h: the form against autodiff, its structure, the vanishing
gradient identity, and bandwidth accounting.

Uses randomly initialised backbones -- these are identities that must hold for
*any* parameters, so no training is required.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from curb.backbones import build
from curb.fisher import form_autodiff, form_closed_form, form_jvp
from curb.model import GatedTeam
from curb.sampler import SampleSet

DEV = "cpu"
BACKBONES = ["tarmac", "ic3net", "magic"]


def make(backbone="tarmac", N=4, A=3, D=9, head="linear", n=24, seed=0,
         adjacency=None):
    torch.manual_seed(seed)
    pol = build(backbone, obs_dim=D, n_agents=N, n_actions=A, d_e=32, d_m=16,
                head=head, adjacency=adjacency)
    if backbone == "magic":
        pol.hard = True
    pol = pol.double().eval()
    rng = np.random.default_rng(seed)
    S = SampleSet(rng.standard_normal((n, N, D)).astype(np.float32),
                  rng.integers(0, A, size=(n, N)),
                  np.zeros(n, dtype=bool), None, np.arange(n))
    team = GatedTeam(pol, device=DEV, dtype=torch.float64)
    team.precompute(S)
    return pol, team, S


# ------------------------------------------------------------------ S0.1a
@pytest.mark.parametrize("backbone", BACKBONES)
def test_s01a_closed_form_matches_autodiff(backbone):
    pol, team, S = make(backbone, head="linear")
    g = team.ones()
    G_closed = team.form(g, route="closed")
    c = team._get(0)
    h = team.h(g)
    G_auto = form_autodiff(c["psi"], h, c["aux"], pol.logits_from, team.chan)
    rel = np.linalg.norm(G_closed - G_auto) / max(np.linalg.norm(G_auto), 1e-30)
    assert rel < 1e-6, f"{backbone}: rel err {rel:.3e}"


@pytest.mark.parametrize("backbone", BACKBONES)
def test_s01a_jvp_matches_autodiff_nonlinear_head(backbone):
    """The general (nonlinear-head) route is exact, not Gauss-Newton."""
    pol, team, S = make(backbone, head="mlp", n=12)
    g = team.ones()
    c = team._get(0)
    h = team.h(g)
    pi = team.pi(g)
    G_jvp = form_jvp(c["psi"], h, c["aux"], pol.logits_from, pi, team.chan)
    G_auto = form_autodiff(c["psi"], h, c["aux"], pol.logits_from, team.chan)
    G_jac = team._form_jacobian(g, 0, pi)
    for name, G in (("jvp", G_jvp), ("jacobian", G_jac)):
        rel = np.linalg.norm(G - G_auto) / max(np.linalg.norm(G_auto), 1e-30)
        assert rel < 1e-6, f"{backbone}/{name}: rel err {rel:.3e}"


# ------------------------------------------------------------------ S0.1b
@pytest.mark.parametrize("backbone", BACKBONES)
def test_s01b_psd_and_block_diagonal(backbone):
    pol, team, S = make(backbone)
    G = team.form(team.ones())
    w = np.linalg.eigvalsh(0.5 * (G + G.T))
    assert w.min() >= -1e-9 * max(1.0, abs(w).max()), w.min()
    chan = team.chan
    for a in range(chan.n_agents):
        for b in range(chan.n_agents):
            if a == b:
                continue
            blk = G[np.ix_(chan.blocks[a], chan.blocks[b])]
            assert np.all(blk == 0.0), "cross-receiver block is not exactly zero"


def test_s01b_holds_on_sparse_adjacency():
    adj = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]],
                   dtype=bool)
    pol, team, S = make("tarmac", adjacency=adj)
    G = team.form(team.ones())
    assert len(team.chan) == int(adj.sum())
    w = np.linalg.eigvalsh(0.5 * (G + G.T))
    assert w.min() >= -1e-9 * max(1.0, abs(w).max())


# ------------------------------------------------------------------ S0.1g
@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("gbar_kind", ["ones", "random"])
def test_s01g_behavioural_gradient_vanishes(backbone, gbar_kind):
    """grad L_gbar(gbar) = 0 identically (the full gate is a stationary point)."""
    pol, team, S = make(backbone)
    rng = np.random.default_rng(3)
    m = len(team.chan)
    gbar = np.ones(m) if gbar_kind == "ones" else \
        1.0 + 0.5 * rng.standard_normal(m)
    c = team._get(0)
    with torch.no_grad():
        p = team.pi(gbar)

    def L(gvec):
        M = torch.zeros(team.N, team.N, dtype=torch.float64)
        M[team.chan.recv, team.chan.send] = gvec
        h = pol.aggregate(c["psi"], M)
        logits = pol.logits_from(c["aux"], h)
        logq = torch.log_softmax(logits, dim=-1)
        return (p.double() * (torch.log(p.double() + 1e-300) - logq)).sum(-1).sum(-1).mean()

    x = torch.tensor(gbar, dtype=torch.float64, requires_grad=True)
    val = L(x)
    grad, = torch.autograd.grad(val, x)
    assert abs(val.item()) < 1e-12
    assert grad.norm().item() < 1e-6, grad.norm().item()


@pytest.mark.parametrize("backbone", BACKBONES)
def test_hessian_of_L_equals_G(backbone):
    """The form really is the Hessian of the behavioural divergence."""
    pol, team, S = make(backbone, n=16)
    c = team._get(0)
    gbar = team.ones()
    with torch.no_grad():
        p = team.pi(gbar)

    def L(gvec):
        M = torch.zeros(team.N, team.N, dtype=torch.float64)
        M[team.chan.recv, team.chan.send] = gvec
        h = pol.aggregate(c["psi"], M)
        logits = pol.logits_from(c["aux"], h)
        logq = torch.log_softmax(logits, dim=-1)
        return (p.double() * (torch.log(p.double() + 1e-300) - logq)).sum(-1).sum(-1).mean()

    x = torch.tensor(gbar, dtype=torch.float64)
    H = torch.autograd.functional.hessian(L, x).numpy()
    G = team.form(gbar)
    rel = np.linalg.norm(H - G) / max(np.linalg.norm(G), 1e-30)
    assert rel < 1e-6, f"{backbone}: Hessian vs G rel err {rel:.3e}"


# ------------------------------------------------------------------ S0.1h
@pytest.mark.parametrize("backbone", BACKBONES)
def test_s01h_zero_gate_message_never_used(backbone):
    """A gated-off message is *dropped*: poisoning it with NaN leaves the
    policy output finite and unchanged."""
    pol, team, S = make(backbone)
    obs = torch.as_tensor(S.obs).double()
    psi, aux, _ = pol.psi(obs)
    m = len(team.chan)
    rng = np.random.default_rng(0)
    g = team.ones()
    off = rng.choice(m, size=m // 2, replace=False)
    g[off] = 0.0
    Gm = team.gate_matrix(g)
    clean = pol.logits_from(aux, pol.aggregate(psi, Gm))
    poisoned = psi.clone()
    dead = (Gm == 0)
    poisoned[dead.unsqueeze(0).expand(psi.shape[0], -1, -1)] = float("nan")
    out = pol.logits_from(aux, pol.aggregate(poisoned, Gm))
    assert torch.isfinite(out).all(), "a gated-off message leaked into h"
    assert torch.allclose(clean, out, atol=1e-6)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_s01h_bandwidth_counter_matches_gate(backbone):
    pol, team, S = make(backbone)
    m = len(team.chan)
    rng = np.random.default_rng(1)
    g = team.ones()
    off = rng.choice(m, size=5, replace=False)
    g[off] = 0.0
    Gm = team.gate_matrix(g)
    pol.count_bandwidth(True)
    obs = torch.as_tensor(S.obs).double()
    psi, aux, _ = pol.psi(obs)
    pol.aggregate(psi, Gm)
    c = pol.counter
    live = [(int(team.chan.recv[q]), int(team.chan.send[q]))
            for q in range(m) if g[q] != 0]
    assert set(c.per_channel.keys()) == set(live)
    assert c.messages == len(live) * len(S)
    pol.count_bandwidth(False)


def test_s01h_send_removal_kills_all_outgoing():
    pol, team, S = make("tarmac", N=5)
    j = 2
    g = team.ones()
    g[team.chan.out_edges(j)] = 0.0
    Gm = team.gate_matrix(g)
    assert float(Gm[:, j].abs().sum()) == 0.0
    pol.count_bandwidth(True)
    obs = torch.as_tensor(S.obs).double()
    psi, aux, _ = pol.psi(obs)
    pol.aggregate(psi, Gm)
    assert all(s != j for (_, s) in pol.counter.per_channel)
    pol.count_bandwidth(False)


# ------------------------------------------------------- virtual channels
@pytest.mark.parametrize("backbone", BACKBONES)
def test_virtual_channels_are_local_and_free(backbone):
    """The zero-bandwidth repair basis must (i) cost no messages and (ii)
    depend only on the *receiver's own* observation."""
    pol, team, S = make(backbone, N=4)
    obs = torch.as_tensor(S.obs).double()
    N = pol.N
    gv = torch.randn(N, 2, dtype=torch.float64)
    g = torch.ones(N, N, dtype=torch.float64) * pol.adj.double()
    pol.count_bandwidth(True)
    _ = pol(obs, g, gv)
    with_v = pol.counter.messages
    pol.counter.reset()
    _ = pol(obs, g, None)
    without_v = pol.counter.messages
    pol.count_bandwidth(False)
    assert with_v == without_v, "virtual channels must not be transmitted"

    # locality: perturbing agent j's observation must not change agent i's
    # virtual contribution
    psi, aux, _ = pol.psi(obs)
    vp = pol.virtual_psi(obs, aux)
    obs2 = obs.clone()
    obs2[:, 1, :] += 5.0
    psi2, aux2, _ = pol.psi(obs2)
    vp2 = pol.virtual_psi(obs2, aux2)
    assert torch.allclose(vp[:, 0], vp2[:, 0], atol=1e-9)
    assert not torch.allclose(vp[:, 1], vp2[:, 1])


def test_virtual_reference_gate_reproduces_original_policy():
    """With the virtual gates at 0 the extended team is *identical* to the
    frozen one, so no result can be an artefact of the extra coordinates."""
    from curb.model import GatedTeam
    pol, team, S = make("tarmac", N=4)
    tv = GatedTeam(pol, device=DEV, dtype=torch.float64, virtual=2)
    tv.precompute(S)
    base = GatedTeam(pol, device=DEV, dtype=torch.float64)
    base.precompute(S)
    p1 = tv.pi(tv.ones())
    p0 = base.pi(base.ones())
    assert torch.allclose(p1, p0, atol=1e-12)
    assert len(tv.chan) == len(base.chan) + 2 * pol.N


# ------------------------------------------------- improvements (S0.1i-l)
@pytest.mark.parametrize("backbone", BACKBONES)
def test_s01i_tempered_form_stays_psd_and_block_diagonal(backbone):
    """Tempering must not break any structural property the projection needs."""
    pol, team, S = make(backbone)
    for T in (1.0, 2.0, 8.0, 32.0):
        G = team.form(team.ones(), temperature=T)
        w = np.linalg.eigvalsh(0.5 * (G + G.T))
        assert w.min() >= -1e-9 * max(1.0, abs(w).max()), (backbone, T, w.min())
        for a in range(team.chan.n_agents):
            for b in range(team.chan.n_agents):
                if a != b:
                    blk = G[np.ix_(team.chan.blocks[a], team.chan.blocks[b])]
                    assert np.all(blk == 0.0)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_s01j_weighted_form_matches_manual_reweighting(backbone):
    """A non-negative sample weight is exactly a reweighted outer expectation."""
    pol, team, S = make(backbone, n=16)
    rng = np.random.default_rng(5)
    w = np.abs(rng.standard_normal(len(S))) + 0.1
    G_w = team.form(team.ones(), weights=w)
    # reference: duplicate-free weighted mean built from per-sample forms
    acc = np.zeros_like(G_w)
    tot = 0.0
    for s in range(len(S)):
        one = np.zeros(len(S))
        one[s] = 1.0
        acc += w[s] * team.form(team.ones(), weights=one)
        tot += w[s]
    rel = np.linalg.norm(G_w - acc / tot) / max(np.linalg.norm(G_w), 1e-30)
    assert rel < 1e-10, rel


def test_s01k_linear_tv_matches_finite_difference():
    """The first-order score is the derivative it claims to be: for a small
    gate perturbation it agrees with the exact per-agent TV."""
    from curb.lintv import LinearTV
    pol, team, S = make("tarmac", N=4, n=32)

    class _Inst:                       # the minimal surface LinearTV needs
        def __init__(self, team):
            self.team = team
            self.chan = team.chan
            self.temperature = 1.0

        def ones(self):
            return self.team.ones()

    inst = _Inst(team)
    lt = LinearTV(inst, key=0, temperature=1.0, clip=False)
    m = len(team.chan)
    g1 = team.ones()
    rng = np.random.default_rng(0)
    q = int(rng.integers(m))
    p0 = team.pi(g1).cpu().numpy()
    for eps in (1e-3, 1e-4):
        g = g1.copy()
        g[q] -= eps                    # a small removal, not a full one
        p1 = team.pi(g).cpu().numpy()
        exact = 0.5 * np.abs(p1 - p0).sum(axis=2).sum(axis=1).mean()
        # LinearTV.score assumes the gate goes all the way to zero, so rescale
        # its (homogeneous) value to the size of the eps perturbation
        pred = eps * (lt.score(g1, [[q]])[0] / abs(g1[q]))
        assert abs(pred - exact) <= 0.05 * max(exact, 1e-12) + 1e-9, (eps, pred, exact)


def test_s01l_temperature_selection_is_leakage_free_and_in_grid():
    """`select_temperature` reads only the split it is given."""
    from curb.weights import select_temperature

    class _Inst:
        def __init__(self, team, S):
            self.team = team
            self.chan = team.chan
            self.temperature = 1.0
            self._S = S
            self.calls = []

        def ones(self):
            return self.team.ones()

        def gate_of(self, Sr):
            g = self.ones()
            g[np.asarray(Sr, dtype=int)] = 0.0
            return g

        def form(self, g, key=0, route='auto', temperature=None, weights=None):
            return self.team.form(g, key, route, temperature=temperature or 1.0,
                                  weights=weights)

        def D_tv(self, g, key=0):
            self.calls.append(key)
            from curb.certify import tv_estimator
            ref = self.team.logp_actions(self._S, self.ones(), 0)
            return float(tv_estimator(
                self.team.logp_actions(self._S, g, 0), ref).mean())

    pol, team, S = make("tarmac", N=4, n=48)
    inst = _Inst(team, S)
    grid = (1.0, 2.0, 8.0)
    T, table = select_temperature(inst, key=0, grid=grid, n_sets=20, seed=0)
    assert T in grid
    assert set(table) == set(float(x) for x in grid)
    # every divergence read came from the split it was handed, key 0
    assert set(inst.calls) == {0}
