"""The pretrained demo teams end to end, at a tiny scale: one-round, two-round and recurrent."""
import numpy as np
import pytest

from curb.failures import FailureRepair, certify_failures, failure_sets
from curb.jacteam import JacInstance
from curb.method import build_instance, run_curb, run_curb_plus
from curb.proposers import METHODS, choose_by_validation, propose
from curb.recteam import RecInstance
from curb.stage0.common import Instance
from curb.validation import certified_validation_rollouts, rollout_returns, stored_data_validation, validation_indicator

KIND = {'tarmac': Instance, 'magic2': JacInstance, 'rtarmac': RecInstance}
BUDGETS = (11 / 12, 0.5, 0.0)


@pytest.fixture(scope='module')
def teams():
    return {b: build_instance('hallway_ov', b, 0, n_episodes=600, device='cpu', batch=64) for b in KIND}


@pytest.mark.parametrize('backbone', list(KIND))
def test_propose_choose_certify(teams, backbone):
    inst = teams[backbone]
    assert type(inst) is KIND[backbone]
    prop = propose(inst, budgets=BUDGETS, repair_iters=3)
    assert set(prop['candidates']) == set(METHODS)
    for pts in prop['candidates'].values():
        assert [p['target_beta'] for p in pts] == list(BUDGETS)
        for p in pts:
            assert np.all(p['g'][p['S']] == 0) and p['beta'] <= p['target_beta'] + 1e-9
    chosen = choose_by_validation(inst, prop, copies=128, steps=40)
    assert len(chosen) == len(BUDGETS) and all(p['method'] in METHODS for p in chosen)
    rep = certified_validation_rollouts(inst, chosen, n_episodes=200)
    assert len(rep['rows']) <= len(BUDGETS) and rep['last'] < len(rep['rows'])


@pytest.mark.parametrize('backbone', list(KIND))
def test_common_random_numbers(teams, backbone):
    inst = teams[backbone]
    (a, b, c), _ = rollout_returns(inst, [inst.ones(), np.zeros(inst.m)], n_episodes=200)
    np.testing.assert_array_equal(a, b)                              # the same team replays the same episodes
    assert c.mean() < a.mean()
    (a, b), _ = rollout_returns(inst, [inst.ones()], n_episodes=200, paired=False)
    assert not np.array_equal(a, b)


def test_run_curb_on_non_affine_teams(teams):
    for b in ('magic2', 'rtarmac'):
        out = run_curb(teams[b], repair_iters=3, budgets=BUDGETS)
        assert out['V_star'] == 2 and out['config']['score'] == 'curb' and len(out['points']) == 3
        with pytest.raises(NotImplementedError):
            run_curb_plus(teams[b])
        with pytest.raises(NotImplementedError):
            FailureRepair(teams[b])


def test_gate_cap_stored_data_and_failures(teams):
    inst = build_instance('hallway_ov', 'tarmac', 0, n_episodes=600, device='cpu', batch=64)
    real = np.asarray(inst.chan.real)
    out = run_curb(inst, repair_iters=5, budgets=BUDGETS, gate_cap=1.0, use_v_rule=False)
    for p in out['points']:
        assert p['g'][real].max() <= 1.0 + 1e-12 and p['g'][real].min() >= -1e-12
    assert 0.0 <= validation_indicator(inst, out['points']) <= 1.0
    rep = stored_data_validation(inst, out['points'], n_episodes=300, batch=50)
    assert len(rep['rows']) == 3 and rep['clip'] == 4.0
    with pytest.raises(NotImplementedError):
        stored_data_validation(teams['rtarmac'], out['points'], n_episodes=100, batch=50)
    two = teams['magic2']
    p = run_curb(two, repair_iters=2, budgets=BUDGETS)['points']
    rep = stored_data_validation(two, p, n_episodes=100, batch=50)       # two rounds: through the true forward pass
    assert len(rep['rows']) == 3 and np.all(np.isfinite([r['bound'] for r in rep['rows']]))
    f = certify_failures(inst, 2)
    assert len(f['sets']) == len(failure_sets(12)) == 12 + 66
    assert f['worst'] == f['U_TV'].max() and np.all(f['U_TV'] >= f['D_TV'])
    g = FailureRepair(inst)([3])
    assert g[3] == 0 and not np.allclose(g, inst.gate_of([3]))


def test_repeated_calls_start_from_the_same_basis(monkeypatch):
    """A second ``run_curb`` must not inherit the larger basis that the V-rule chose in the first."""
    inst = build_instance('hallway_ov', 'tarmac', 0, n_episodes=600, device='cpu')
    kw = dict(repair_iters=2, budgets=BUDGETS)
    monkeypatch.setattr('curb.method.v_star', lambda inst, seed=0: 4)
    first = run_curb(inst, **kw)
    assert inst.virtual == 4
    again = run_curb(inst, **kw)
    assert all(np.allclose(p['g'], q['g']) for p, q in zip(first['points'], again['points']))
    monkeypatch.setattr('curb.method.v_star', lambda inst, seed=0: 2)
    small = run_curb(inst, **kw)
    assert small['V_star'] == inst.virtual == 2 and len(small['points'][0]['g']) == len(inst.chan)
    run = propose(inst, budgets=BUDGETS, repair_iters=2)
    assert all(len(p['g']) == len(inst.chan) for pts in run['candidates'].values() for p in pts)


def test_report_matches_points_by_gates(teams):
    """Two budgets may keep the same number of channels with different gates; each keeps its own row."""
    inst = teams['tarmac']
    g = inst.gate_of([0])
    h = g.copy()
    h[1] = 0.5
    pts = [dict(beta=11 / 12, target_beta=b, S=np.array([0]), g=v) for b, v in ((0.92, g), (0.83, h), (0.75, h))]
    rep = certified_validation_rollouts(inst, pts, n_episodes=200)
    assert len(rep['points']) == len(rep['rows']) == 2
    assert np.array_equal(rep['points'][0]['g'], g) and np.array_equal(rep['points'][1]['g'], h)
