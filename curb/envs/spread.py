"""MPE ``simple_spread``, batched, with a sight limit.

Physics, action set and reward follow PettingZoo's MPE: point agents of radius
0.15 with damping 0.25, ``dt = 0.1``, action sensitivity 5, soft contact forces
between agents (contact force 1e2, margin 1e-3); five discrete actions
(no-op, -x, +x, -y, +y); team reward ``-sum_l min_a |a - l|`` minus one per
colliding agent pair member (PettingZoo's corrected rule: an agent does not
collide with itself); 25 steps.

**Recorded deviation (fixed in advance).** Stock ``simple_spread`` is fully
observable, which makes communication unnecessary by construction. Here an
agent observes another agent or a landmark only within ``sight`` (0.5 world
units, fixed before any training), with a visibility flag per entity;
out-of-sight entities are zeroed.

Metric: time-averaged **coverage** -- the fraction of landmarks with an agent
within one agent radius -- in [0, 1], emitted per step divided by the episode
length so the evaluator's per-episode sum is the average. The return is also
available as the reward.
"""
from __future__ import annotations

import numpy as np

from .base import BatchedEnv, EnvSpec


class SimpleSpread(BatchedEnv):
    SIZE = 0.15
    DAMP = 0.25
    DT = 0.1
    SENS = 5.0
    CONTACT_F = 1e2
    CONTACT_M = 1e-3

    def __init__(self, n_agents=3, sight=0.5, max_steps=25, batch=64,
                 gamma=0.99, seed=0):
        self.N, self.sight, self.max_steps, self.B = n_agents, sight, max_steps, batch
        self.rng = np.random.default_rng(seed)
        N = n_agents
        obs_dim = 4 + 3 * N + 3 * (N - 1)
        # |r_t| <= N * max distance (2*sqrt(2)) + N(N-1) collisions
        r_step = N * 2.0 * np.sqrt(2.0) + N * (N - 1)
        self.spec = EnvSpec(
            name=f'spread_n{N}', n_agents=N, obs_dim=obs_dim, n_actions=5,
            max_steps=max_steps, gamma=gamma, r_max=float(r_step),
            metric='success',
            ret_span=float(r_step * (1.0 - gamma ** max_steps) / (1.0 - gamma)))
        B = batch
        self.p = np.zeros((B, N, 2))
        self.vel = np.zeros((B, N, 2))
        self.lm = np.zeros((B, N, 2))
        self.t = np.zeros(B, dtype=np.int64)
        self.reset()

    @property
    def batch(self):
        return self.B

    def make_replayable(self) -> bool:
        return True                    # random only in resets

    def reset(self, mask=None):
        m = np.ones(self.B, dtype=bool) if mask is None else np.asarray(mask)
        n = int(m.sum())
        if n:
            self.p[m] = self.rng.uniform(-1, 1, (n, self.N, 2))
            self.vel[m] = 0.0
            self.lm[m] = self.rng.uniform(-1, 1, (n, self.N, 2))
            self.t[m] = 0
        return self._obs()

    def _obs(self):
        B, N, s = self.B, self.N, self.sight
        rel_l = self.lm[:, None, :, :] - self.p[:, :, None, :]        # (B,N,N,2)
        vis_l = (np.linalg.norm(rel_l, axis=-1) <= s)
        rel_l = rel_l * vis_l[..., None]
        rel_a = self.p[:, None, :, :] - self.p[:, :, None, :]         # (B,N,N,2)
        vis_a = (np.linalg.norm(rel_a, axis=-1) <= s)
        off = ~np.eye(N, dtype=bool)
        rel_a = (rel_a * vis_a[..., None])[:, off].reshape(B, N, N - 1, 2)
        vis_a = vis_a[:, off].reshape(B, N, N - 1)
        return np.concatenate([
            self.vel, self.p,
            rel_l.reshape(B, N, 2 * N), vis_l.astype(float),
            rel_a.reshape(B, N, 2 * (N - 1)), vis_a.astype(float)],
            axis=-1).astype(np.float32)

    def step(self, actions):
        a = np.asarray(actions)
        u = np.zeros((self.B, self.N, 2))
        u[..., 0] = np.select([a == 1, a == 2], [-1.0, 1.0], 0.0)
        u[..., 1] = np.select([a == 3, a == 4], [-1.0, 1.0], 0.0)
        force = u * self.SENS
        # soft contact forces between agents, as MPE's get_collision_force
        d = self.p[:, :, None, :] - self.p[:, None, :, :]
        dist = np.linalg.norm(d, axis=-1)
        dmin = 2 * self.SIZE
        k = self.CONTACT_M
        pen = np.logaddexp(0, -(dist - dmin) / k) * k
        with np.errstate(invalid='ignore', divide='ignore'):
            f = self.CONTACT_F * d / np.maximum(dist, 1e-8)[..., None] * pen[..., None]
        idx = np.arange(self.N)
        f[:, idx, idx] = 0.0
        force = force + f.sum(2)
        self.vel = self.vel * (1 - self.DAMP) + force * self.DT
        self.p = self.p + self.vel * self.DT
        # reward
        dl = np.linalg.norm(self.lm[:, None, :, :] - self.p[:, :, None, :], axis=-1)
        near = dl.min(1)                                              # (B, L)
        # collisions scored on the post-move positions, as MPE's reward is
        dist = np.linalg.norm(self.p[:, :, None, :] - self.p[:, None, :, :], axis=-1)
        coll = (dist < dmin)
        coll[:, idx, idx] = False
        reward = (-near.sum(1) - coll.sum((1, 2))).astype(np.float32)
        cover = (near < self.SIZE).mean(1)
        self.t += 1
        done = self.t >= self.max_steps
        info = {'success': (cover / self.max_steps).astype(np.float32),
                'coverage': cover.astype(np.float32)}
        if done.any():
            self.reset(done)
        return self._obs(), reward, done.copy(), info
