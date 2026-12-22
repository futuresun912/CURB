"""Return certificates and the proposer / failure helpers built on them."""
import numpy as np
import pytest

from curb.config import make_env
from curb.envs.hallway import Hallway
from curb.trajcert import certified_validation, trajectory_ucb
from curb.validation import (fine_budgets, first_episode_returns, fixed_sequence, paired_certified_validation,
                             path_to_test)


def test_fine_budgets_start_with_single_channels():
    b = fine_budgets(12)
    np.testing.assert_allclose(b, [11 / 12, 10 / 12, 0.75, 0.5, 0.25, 0.1, 0.0])
    assert fine_budgets(4) == (0.75, 0.5, 0.25, 0.1, 0.0)             # one channel is already the first coarse step
    assert all(x > y for x, y in zip(fine_budgets(30), fine_budgets(30)[1:]))


def test_path_to_test_drops_empty_and_repeated_points():
    g = lambda *z: np.array([0.0 if i in z else 1.0 for i in range(4)])
    pts = [dict(S=[], g=g()), dict(S=[1], g=g(1)), dict(S=[1], g=g(1)), dict(S=[1, 2], g=g(1, 2))]
    assert [len(p['S']) for p in path_to_test(pts)] == [1, 2]


def test_fixed_sequence_stops_at_the_first_failure():
    assert fixed_sequence([0.1, 0.3, 0.05], 0.2) == 0
    assert fixed_sequence([0.3, 0.1], 0.2) == -1
    assert fixed_sequence([0.1, 0.2], 0.2) == 1


def test_paired_test_is_tighter_and_covers():
    rng = np.random.default_rng(0)
    n, loss, viol, tighter = 1000, 0.05, 0, 0
    for _ in range(200):
        base = rng.random(n) < 0.8
        R0 = base.astype(float)
        Rk = (base & (rng.random(n) >= loss / 0.8)).astype(float)       # true loss = `loss`, strongly correlated
        _, U = paired_certified_validation(R0, [Rk], 0.0, 1.0, 0.05, 0.1)
        _, V = certified_validation(R0, [Rk], 0.0, 1.0, 0.05, 0.1)
        viol += U[0] < loss
        tighter += U[0] < V[0]
    assert viol <= 0.05 * 200 and tighter == 200
    assert paired_certified_validation(R0, [R0], 0.0, 1.0, 0.05, 0.1)[0] == 0


@pytest.mark.parametrize('clip', [1.0, 2.0, 4.0, 16.0])
def test_clipped_stored_data_bound_covers_the_loss(clip):
    """One-step bandit: J0 - Jk is known exactly, w is the exact likelihood ratio."""
    rng = np.random.default_rng(1)
    p0, pk, reward = np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.2, 0.3]), np.array([1.0, 0.5, 0.0])
    true = float((p0 - pk) @ reward)
    viol = 0
    for _ in range(200):
        a = rng.choice(3, size=2000, p=p0)
        U, mean, _ = trajectory_ucb(np.log(pk[a] / p0[a]), reward[a], 0.0, 1.0, 0.05, clip=clip)
        viol += U < true
        assert U >= mean
    assert viol <= 0.05 * 200


def test_larger_clip_reduces_the_bias_of_the_bound():
    p0, pk, reward = np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.2, 0.3]), np.array([1.0, 0.5, 0.2])
    a = np.random.default_rng(2).choice(3, size=200000, p=p0)
    mean = [trajectory_ucb(np.log(pk[a] / p0[a]), reward[a], 0.0, 1.0, 0.05, clip=c)[1] for c in (1.0, 2.0, 4.0)]
    assert mean[0] > mean[1] > mean[2]
    assert abs(mean[2] - (p0 - pk) @ reward) < 5e-3                     # the ratio never exceeds 3


def test_nan_bound_is_never_certified():
    assert fixed_sequence([0.01, float('nan'), 0.01], 0.1) == 0


ONE_PER_CLASS = ('hallway_ov', 'lbf', 'mpe_pp', 'traffic', 'spread_n3', 'pp_medium', 'tj_medium', 'tj_hard')


@pytest.mark.parametrize('name', ONE_PER_CLASS)
def test_paired_noise_does_not_depend_on_other_copies(name):
    """Copy 0 repeats its actions while all other copies act differently: its first episode is unchanged."""
    def first_episode(others):
        env = make_env(name, seed=5, batch=16)
        assert env.make_replayable()
        env.rng = np.random.default_rng(77)
        env.reset()
        A, N = env.spec.n_actions, env.spec.n_agents
        own, oth = np.random.default_rng(1), np.random.default_rng(others)
        out = [env._obs()[0].copy()]
        for _ in range(env.spec.max_steps + 1):
            a = oth.integers(0, A, (16, N))
            a[0] = own.integers(0, A, N)
            obs, r, d, _ = env.step(a)
            out.append(np.array([r[0]]))
            if d[0]:
                return out
            out.append(obs[0].copy())
        raise AssertionError('the episode did not end')
    x, y = first_episode(2), first_episode(3)
    assert len(x) == len(y) and all(np.array_equal(a, b) for a, b in zip(x, y))


def test_paired_rollouts_refuse_an_environment_that_cannot_replay(monkeypatch):
    noisy = lambda name, seed=0, batch=8: Hallway(chain_lengths=(3, 3), batch=batch, seed=seed, obs_noise=0.1)
    monkeypatch.setattr('curb.validation.make_env', noisy)
    with pytest.raises(ValueError, match='paired=False'):
        first_episode_returns('noisy', None, None, None, 8, 0, 0, paired=True)


def test_fixed_draws_keep_the_arrival_process_of_the_traffic_junction():
    def arrivals(fixed):
        env = make_env('tj_medium', seed=0, batch=4000)
        env.fixed_draws = fixed
        env.rng = np.random.default_rng(3)
        env.reset()
        env._add_cars()
        return env.alive.sum(1).mean(), np.bincount(env.route_id[env.alive], minlength=env.npath) / env.alive.sum()
    (n0, r0), (n1, r1) = arrivals(False), arrivals(True)
    assert abs(n0 - n1) < 0.06 and np.abs(r0 - r1).max() < 0.035
