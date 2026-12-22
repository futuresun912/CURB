"""The first-order TV score aggregates per receiver.

D^lin_S = E[min{1, 1/2 sum_i sum_a |z_ia . Delta h_i|}] is the first-order
expansion of the per-receiver TV sum, which upper-bounds the joint TV under
conditionally independent execution.  These tests pin that definition:

  (a) on sets whose channels enter one receiver it equals the earlier versions pooled
      score (every `edge` / `recv` action of the greedy path is unchanged);
  (b) it equals a naive per-receiver loop;
  (c) it is the derivative of the exact per-receiver TV sum for a
      multi-receiver (`send`) removal, and unlike the pooled score it does not
      let the changes of different receivers cancel;
  (d) pooled <= per-receiver (triangle inequality), and the exact joint TV,
      enumerated over all joint actions, never exceeds the per-receiver sum.
"""
import itertools

import numpy as np
import pytest

from curb.lintv import LinearTV
from curb.tests.test_s01_model import make


class _Inst:                                   # the minimal surface LinearTV needs
    def __init__(self, team):
        self.team = team
        self.chan = team.chan
        self.temperature = 1.0

    def ones(self):
        return self.team.ones()


def _scores(team, sets, per_receiver, clip=False):
    lt = LinearTV(_Inst(team), key=0, temperature=1.0, clip=clip,
                  per_receiver=per_receiver)
    return lt.score(team.ones(), sets)


@pytest.mark.parametrize("backbone", ["tarmac", "ic3net"])
def test_single_receiver_sets_unchanged(backbone):
    pol, team, S = make(backbone, N=4, n=32)
    chan = team.chan
    sets = [[q] for q in range(len(chan))]
    sets += [chan.in_edges(i).tolist() for i in range(chan.n_agents)
             if chan.in_edges(i).size]
    a = _scores(team, sets, per_receiver=True)
    b = _scores(team, sets, per_receiver=False)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_matches_naive_per_receiver_loop():
    pol, team, S = make("tarmac", N=4, n=32)
    chan = team.chan
    lt = LinearTV(_Inst(team), key=0, temperature=1.0, clip=False,
                  per_receiver=True)
    U = lt.U.cpu().numpy()                                   # (n, A, m)
    g = team.ones()
    rng = np.random.default_rng(1)
    for _ in range(20):
        Sset = rng.choice(len(chan), size=int(rng.integers(2, 7)), replace=False)
        tv = np.zeros(U.shape[0])
        for i in range(chan.n_agents):
            q_i = [q for q in Sset if chan.recv[q] == i]
            if not q_i:
                continue
            delta_i = sum(U[:, :, q] * (-g[q]) for q in q_i)  # (n, A)
            tv += 0.5 * np.abs(delta_i).sum(axis=1)
        naive = tv.sum() / lt.n_total
        assert abs(lt.score(g, [Sset])[0] - naive) <= 1e-12 * max(1.0, naive)


def test_is_derivative_of_per_receiver_tv_for_send_removal():
    """A sender's removal moves several receivers: the per-receiver score is
    the first-order change of the per-receiver TV sum, and the pooled score is
    never larger."""
    pol, team, S = make("tarmac", N=4, n=32)
    chan = team.chan
    g1 = team.ones()
    p0 = team.pi(g1).cpu().numpy()                           # (n, N, A)
    lt = LinearTV(_Inst(team), key=0, temperature=1.0, clip=False,
                  per_receiver=True)
    lp = LinearTV(_Inst(team), key=0, temperature=1.0, clip=False,
                  per_receiver=False)
    for j in range(chan.n_agents):
        C = chan.out_edges(j)
        assert np.unique(chan.recv[C]).size > 1              # multi-receiver
        for eps in (1e-3, 1e-4):
            g = g1.copy()
            g[C] -= eps
            p1 = team.pi(g).cpu().numpy()
            exact = 0.5 * np.abs(p1 - p0).sum(axis=2).sum(axis=1).mean()
            pred = eps * lt.score(g1, [C])[0]
            pooled = eps * lp.score(g1, [C])[0]
            assert abs(pred - exact) <= 0.05 * max(exact, 1e-12) + 1e-9, \
                (j, eps, pred, exact)
            assert pooled <= pred * (1 + 1e-12) + 1e-15


def test_pooling_cancels_across_receivers_per_receiver_does_not():
    """Flip the sign of the displacement on one receiver only.  Each receiver's
    own first-order change just changes sign, so its TV -- and the
    per-receiver score -- is unchanged; the pooled score, which adds the
    receivers' changes inside one absolute value, is not."""
    pol, team, S = make("tarmac", N=4, n=32)
    chan = team.chan
    lt = LinearTV(_Inst(team), key=0, temperature=1.0, clip=False,
                  per_receiver=True)
    lp = LinearTV(_Inst(team), key=0, temperature=1.0, clip=False,
                  per_receiver=False)
    g1 = team.ones()
    moved = 0
    for j in range(chan.n_agents):
        C = chan.out_edges(j)
        i0 = int(chan.recv[C][0])
        gf = g1.copy()
        gf[C[chan.recv[C] == i0]] *= -1.0
        a, af = lt.score(g1, [C])[0], lt.score(gf, [C])[0]
        b, bf = lp.score(g1, [C])[0], lp.score(gf, [C])[0]
        assert abs(a - af) <= 1e-12 * max(a, 1e-300)
        moved += abs(b - bf) > 1e-6 * max(b, 1e-300)
    assert moved > 0


def test_pooled_never_exceeds_per_receiver_and_clip():
    pol, team, S = make("ic3net", N=5, n=24)
    chan = team.chan
    rng = np.random.default_rng(2)
    sets = [rng.choice(len(chan), size=int(rng.integers(1, len(chan))),
                       replace=False) for _ in range(30)]
    a = _scores(team, sets, per_receiver=True)
    b = _scores(team, sets, per_receiver=False)
    assert np.all(b <= a * (1 + 1e-12) + 1e-15)
    c = _scores(team, sets, per_receiver=True, clip=True)
    assert np.all(c <= 1.0 + 1e-12) and np.all(c <= a + 1e-12)


def test_joint_tv_bounded_by_per_receiver_sum():
    """Exact joint TV of the product policy (all 3^4 joint actions enumerated)
    never exceeds the sum of per-receiver TVs, at a finite removal."""
    pol, team, S = make("tarmac", N=4, A=3, n=16)
    chan = team.chan
    g1 = team.ones()
    p0 = team.pi(g1).cpu().numpy()
    rng = np.random.default_rng(3)
    for _ in range(10):
        g = g1.copy()
        g[rng.choice(len(chan), size=5, replace=False)] = 0.0
        p1 = team.pi(g).cpu().numpy()
        N, A = p0.shape[1], p0.shape[2]
        for t in range(p0.shape[0]):
            joint = 0.0
            for a in itertools.product(range(A), repeat=N):
                q0 = np.prod([p0[t, i, a[i]] for i in range(N)])
                q1 = np.prod([p1[t, i, a[i]] for i in range(N)])
                joint += 0.5 * abs(q1 - q0)
            per_recv = 0.5 * np.abs(p1[t] - p0[t]).sum()
            assert joint <= per_recv + 1e-12


def test_module_default_switch_reproduces_pooled():
    """`PER_RECEIVER_DEFAULT = False` reproduces the earlier versions score exactly; it is
    what an ablation of the aggregation toggles."""
    import curb.lintv as lintv
    pol, team, S = make("tarmac", N=4, n=16)
    chan = team.chan
    sets = [chan.out_edges(j) for j in range(chan.n_agents)]
    assert lintv.PER_RECEIVER_DEFAULT is True
    a = LinearTV(_Inst(team), key=0, clip=False).score(team.ones(), sets)
    old = lintv.PER_RECEIVER_DEFAULT
    try:
        lintv.PER_RECEIVER_DEFAULT = False
        b = LinearTV(_Inst(team), key=0, clip=False).score(team.ones(), sets)
    finally:
        lintv.PER_RECEIVER_DEFAULT = old
    c = _scores(team, sets, per_receiver=False)
    np.testing.assert_allclose(b, c, rtol=0, atol=0)
    np.testing.assert_allclose(a, _scores(team, sets, per_receiver=True),
                               rtol=0, atol=0)
