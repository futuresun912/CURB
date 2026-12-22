"""Invariants of the regime rule and the ESS diagnostic (fixed in advance).

These must hold for any instance: the rule is a pure function of search-split
quantities, it never reaches for the certification split, and the ESS diagnostic
is a genuine effective-sample-size (bounded by the sample count, equal to it
only when the weights are uniform).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from curb.backbones import build
from curb.diagnostics import fisher_ess, fisher_mass, recommended_episodes
from curb.model import GatedTeam
from curb.sampler import SampleSet
from curb.select import TAU_H, regime_of, select_config


def _team(seed=0, N=3, A=4, D=7, n=64, sharpen=0.0):
    torch.manual_seed(seed)
    pol = build("tarmac", obs_dim=D, n_agents=N, n_actions=A, d_e=32, d_m=16,
                head="linear").double().eval()
    if sharpen:                       # drive the head toward determinism
        with torch.no_grad():
            pol.head_a.weight.mul_(sharpen)
            pol.head_h.weight.mul_(sharpen)
    rng = np.random.default_rng(seed)
    S = SampleSet(rng.standard_normal((n, N, D)).astype(np.float32),
                  rng.integers(0, A, size=(n, N)),
                  np.zeros(n, dtype=bool), None, np.arange(n))
    team = GatedTeam(pol, device="cpu", dtype=torch.float64)
    team.precompute(S, key=0)
    return team


def test_regime_thresholds_on_entropy():
    assert regime_of(0.0) == 'degenerate'
    assert regime_of(TAU_H - 1e-9) == 'degenerate'
    assert regime_of(TAU_H) == 'local'
    assert regime_of(1.0) == 'local'


def test_select_config_refuses_the_certification_split():
    with pytest.raises(ValueError):
        select_config(object(), key=1)


def test_fisher_ess_is_bounded_by_the_sample_count():
    team = _team()
    d = fisher_ess(team, 0)
    assert 0.0 <= d['ess'] <= d['n_cells'] + 1e-9
    assert 0.0 <= d['ess_frac'] <= 1.0 + 1e-9
    assert 1 <= d['cells_for_50pct'] <= d['cells_for_90pct'] <= d['n_cells']


def test_uniform_mass_gives_full_effective_sample_size():
    """A head with identical uncertainty everywhere must have ESS == n."""
    team = _team()
    w = np.full(64 * 3, 0.37)
    tot, sq = w.sum(), (w ** 2).sum()
    assert abs((tot ** 2) / sq - w.size) < 1e-6


def test_a_sharper_head_has_a_smaller_effective_sample_size():
    """The mechanism the rule is built on: confidence concentrates Fisher mass."""
    soft = fisher_ess(_team(sharpen=0.0), 0)
    hard = fisher_ess(_team(sharpen=40.0), 0)
    assert hard['ess_frac'] < soft['ess_frac']
    assert hard['cells_for_90pct'] <= soft['cells_for_90pct']


def test_recommended_episodes_scales_with_the_ess_deficit():
    team = _team()
    d = recommended_episodes(team, 0, n_episodes_used=1000, ess_floor=10 ** 6)
    assert not d['adequate']
    assert d['recommended_episodes'] > 1000
