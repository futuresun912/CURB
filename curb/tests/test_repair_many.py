"""The batched exact repair reproduces the single-set repair row by row."""
from __future__ import annotations

import numpy as np

from curb.repair import direct_tv_repair, direct_tv_repair_many
from curb.tests.test_comparators import _team


def _check(virtual):
    _, team, _ = _team(N=4, n=3000, virtual=virtual)
    m = len(team.chan)
    real = np.arange(len(team.base_chan))
    rng = np.random.default_rng(1)
    S_list = [rng.choice(real, size=k, replace=False) for k in (1, 3, 6, len(real))]
    g0s = [None, None, team.ones() * 0.7, None]
    many = direct_tv_repair_many(team, S_list, key=0, g0_list=g0s, iters=40, lr=0.05,
                                 max_bytes=3e5)   # forces several chunks
    for S, g0, (g_b, info_b) in zip(S_list, g0s, many):
        g_1, info_1 = direct_tv_repair(team, S, key=0, g0=g0, iters=40, lr=0.05)
        assert abs(info_b['best'] - info_1['best']) < 1e-9
        np.testing.assert_allclose(g_b, g_1, atol=1e-7)
        np.testing.assert_allclose(info_b['history'], info_1['history'], atol=1e-9)
        assert np.all(g_b[np.asarray(S)] == 0.0)
    assert m == len(team.chan)


def test_many_matches_single_without_virtual():
    _check(0)


def test_many_matches_single_with_virtual():
    _check(2)
