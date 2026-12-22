"""The capped (box-projected) TV refinement keeps the real gates in the box, never does worse than its
box-clipped start on the search objective, and ``box=None`` is the unconstrained method."""
from __future__ import annotations

import numpy as np

from curb.repair import direct_tv_repair_many
from curb.tests.test_comparators import _team


def test_box_keeps_real_gates_in_range_and_none_is_unchanged():
    _, team, _ = _team(N=4, n=3000, virtual=2)
    real = np.arange(len(team.base_chan))
    rng = np.random.default_rng(3)
    S_list = [rng.choice(real, size=k, replace=False) for k in (2, 5)]
    g0 = [team.ones() * 1.8, team.ones() * 2.5]
    free = direct_tv_repair_many(team, S_list, key=0, g0_list=g0, iters=30, lr=0.2)
    again = direct_tv_repair_many(team, S_list, key=0, g0_list=g0, iters=30, lr=0.2, box=None)
    for (a, ia), (b, ib) in zip(free, again):
        np.testing.assert_array_equal(a, b)
        assert ia['history'] == ib['history']
    for cap in (1.0, 1.5):
        gc = [np.where(np.isin(np.arange(len(g)), real), np.clip(g, 0.0, cap), g) for g in g0]
        out = direct_tv_repair_many(team, S_list, key=0, g0_list=gc, iters=30, lr=0.2,
                                    box=(real, 0.0, cap))
        for S, (g, info) in zip(S_list, out):
            assert np.all(g[real] >= -1e-12) and np.all(g[real] <= cap + 1e-12)
            assert np.all(g[np.asarray(S)] == 0.0)
            assert info['best'] <= info['history'][0] + 1e-12
