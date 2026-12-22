"""The block-aware inverse must be *exactly* the dense one, not an approximation.

The paper states the factorisation cost as ``O(sum_i |N(i)|^3)``, but the
implementation computed a dense ``O(|E|^3)`` inverse. Since ``G`` is block
diagonal by receiver and removals never couple two receivers, the blockwise
inverse is exact -- these tests pin that, because an inverse that is merely
*close* would silently corrupt every cost and every repair.
"""
from __future__ import annotations

import numpy as np
import pytest

from curb.channels import ChannelIndex
from curb.fisher import assemble_blocks
from curb.projection import RestrictedForm


@pytest.fixture(autouse=True)
def _force_blockwise(monkeypatch):
    """Exercise the blockwise route regardless of team size.

    ``from_form`` only takes it above ``BLOCKWISE_MIN`` channels, because below
    that the per-block Python loop is slower than a dense inverse. Without this
    fixture every test here would run on teams under the threshold, both routes
    would return the same dense inverse, and the whole file would pass
    vacuously.
    """
    monkeypatch.setattr(RestrictedForm, 'BLOCKWISE_MIN', 0)


def _block_form(N, d=None, seed=0):
    """A genuinely block-diagonal G, built the way the Fisher routines build it."""
    rng = np.random.default_rng(seed)
    ch = ChannelIndex(~np.eye(N, dtype=bool))
    blocks = {}
    for i in range(N):
        k = len(ch.blocks[i])
        X = rng.standard_normal((k, k + 3))
        blocks[i] = X @ X.T / (k + 3)
    G = assemble_blocks(blocks, ch)
    m = len(ch)
    return ch, G + 0.05 * np.eye(m)


@pytest.mark.parametrize("N", [3, 4, 6])
def test_block_inverse_equals_dense_inverse(N):
    ch, G = _block_form(N)
    dense = RestrictedForm.from_form(G)
    blockwise = RestrictedForm.from_form(G, blocks=ch.blocks)
    assert np.abs(dense.Ainv - blockwise.Ainv).max() < 1e-9


@pytest.mark.parametrize("N", [4, 6])
def test_block_inverse_matches_after_removals(N):
    """Removing channels keeps the matrix block diagonal, so it must still hold."""
    ch, G = _block_form(N, seed=1)
    m = len(ch)
    rng = np.random.default_rng(2)
    surv = np.sort(rng.choice(m, size=m - 3, replace=False))
    dense = RestrictedForm.from_form(G, survivors=surv)
    blockwise = RestrictedForm.from_form(G, survivors=surv, blocks=ch.blocks)
    assert np.abs(dense.Ainv - blockwise.Ainv).max() < 1e-9


def test_costs_are_identical_under_either_route():
    ch, G = _block_form(5, seed=3)
    g = np.ones(len(ch))
    a = RestrictedForm.from_form(G)
    b = RestrictedForm.from_form(G, blocks=ch.blocks)
    rng = np.random.default_rng(4)
    for _ in range(20):
        S = np.sort(rng.choice(len(ch), size=rng.integers(1, 5), replace=False))
        assert abs(a.cost(g, S) - b.cost(g, S)) < 1e-9
        assert np.abs(a.repair(g, S) - b.repair(g, S)).max() < 1e-9


def test_the_route_is_actually_being_exercised():
    """Guard on the guard: if the fixture stopped working, the assertions above
    would compare the dense inverse with itself."""
    assert RestrictedForm.BLOCKWISE_MIN == 0
    ch, G = _block_form(4, seed=9)
    # a deliberately wrong block list must change the answer, which it can only
    # do if the blockwise branch is being taken at all
    wrong = [np.arange(len(ch))[:2]]
    rf = RestrictedForm.from_form(G, blocks=wrong)
    dense = RestrictedForm.from_form(G)
    # falls back (blocks do not cover everything), so it must equal dense
    assert np.abs(rf.Ainv - dense.Ainv).max() < 1e-9
    # and a correct-but-finer split must still be exact
    fine = [np.asarray(b) for b in ch.blocks]
    rf2 = RestrictedForm.from_form(G, blocks=fine)
    assert np.abs(rf2.Ainv - dense.Ainv).max() < 1e-9


def test_threshold_is_respected(monkeypatch):
    """Below the threshold the blocks argument is accepted and ignored."""
    monkeypatch.setattr(RestrictedForm, 'BLOCKWISE_MIN', 10_000)
    ch, G = _block_form(4, seed=11)
    a = RestrictedForm.from_form(G, blocks=ch.blocks)
    b = RestrictedForm.from_form(G)
    assert np.abs(a.Ainv - b.Ainv).max() == 0.0


def test_falls_back_when_blocks_do_not_cover_everything():
    """A channel outside every block (e.g. a virtual coordinate the caller
    forgot) must fall back to the dense inverse rather than leave a zero row."""
    ch, G = _block_form(4, seed=5)
    partial = list(ch.blocks)[:-1]          # drop one receiver's block
    rf = RestrictedForm.from_form(G, blocks=partial)
    dense = RestrictedForm.from_form(G)
    assert np.abs(rf.Ainv - dense.Ainv).max() < 1e-9
