"""MPE Predator--Prey (``simple_tag``-style), batched, discrete actions.

Three predators chase one scripted prey in a bounded 2-D world with the usual
MPE point-mass dynamics (acceleration + damping).  Each predator observes its
own position and velocity, and the *relative* position of the prey or of a
team-mate only while that entity is inside its sight radius; outside it the
slot is zeroed and flagged.  A predator that has lost the prey therefore
depends on its team-mates' messages to keep chasing.
"""
from __future__ import annotations

import numpy as np

from .base import BatchedEnv, EnvSpec

_ACC = np.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])


class PredatorPrey(BatchedEnv):
    def __init__(self, n_pred=3, batch=64, sight=0.55, max_steps=40,
                 gamma=0.95, seed=0, size=1.0, dt=0.1, damping=0.25,
                 accel=3.0, prey_accel=3.6, catch_radius=0.12):
        self.N = n_pred
        self.B = batch
        self.sight = sight
        self.size = size
        self.dt = dt
        self.damping = damping
        self.accel = accel
        self.prey_accel = prey_accel
        self.catch_radius = catch_radius
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        obs_dim = 4 + 3 * (self.N - 1) + 3
        self.spec = EnvSpec(name="mpe_pp", n_agents=self.N, obs_dim=obs_dim,
                            n_actions=5, max_steps=max_steps, gamma=gamma,
                            r_max=1.0, metric="return",
                            # one unit on capture, then the episode ends
                            ret_span=1.0)
        self.p = np.zeros((self.B, self.N, 2))
        self.v = np.zeros((self.B, self.N, 2))
        self.pp = np.zeros((self.B, 2))
        self.pv = np.zeros((self.B, 2))
        self.t = np.zeros(self.B, dtype=np.int64)
        self.reset()

    @property
    def batch(self):
        return self.B

    def make_replayable(self) -> bool:
        return True                    # random only in resets

    def reset(self, mask=None):
        if mask is None:
            mask = np.ones(self.B, dtype=bool)
        n = int(mask.sum())
        if n:
            self.p[mask] = self.rng.uniform(-self.size, self.size, (n, self.N, 2))
            self.v[mask] = 0.0
            self.pp[mask] = self.rng.uniform(-self.size, self.size, (n, 2))
            self.pv[mask] = 0.0
            self.t[mask] = 0
        return self._obs()

    def _obs(self):
        B, N = self.B, self.N
        own = np.concatenate([self.p / self.size, self.v], axis=-1)
        rel_a = self.p[:, None, :, :] - self.p[:, :, None, :]
        dist_a = np.linalg.norm(rel_a, axis=-1)
        vis_a = dist_a <= self.sight
        parts = [own.astype(np.float32)]
        for j_off in range(1, N):
            j = (np.arange(N) + j_off) % N
            r = rel_a[:, np.arange(N), j, :] / self.size
            v = vis_a[:, np.arange(N), j][..., None]
            parts.append(np.concatenate([r * v, v], axis=-1).astype(np.float32))
        rel_p = self.pp[:, None, :] - self.p
        dist_p = np.linalg.norm(rel_p, axis=-1)
        vis_p = (dist_p <= self.sight)[..., None]
        parts.append(np.concatenate([rel_p / self.size * vis_p, vis_p],
                                    axis=-1).astype(np.float32))
        return np.concatenate(parts, axis=-1)

    def _integrate(self, p, v, acc):
        v = v * (1 - self.damping) + acc * self.dt
        sp = np.linalg.norm(v, axis=-1, keepdims=True)
        v = np.where(sp > 1.3, v / np.maximum(sp, 1e-9) * 1.3, v)
        p = p + v * self.dt
        over = np.abs(p) > self.size
        v = np.where(over, -0.5 * v, v)
        p = np.clip(p, -self.size, self.size)
        return p, v

    def step(self, actions):
        a = np.asarray(actions)
        acc = _ACC[a] * self.accel
        self.p, self.v = self._integrate(self.p, self.v, acc)
        # scripted prey: flee from the summed inverse-square pull of predators
        d = self.pp[:, None, :] - self.p
        nrm = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-6
        flee = (d / nrm ** 2).sum(axis=1)
        fn = np.linalg.norm(flee, axis=-1, keepdims=True) + 1e-9
        self.pp, self.pv = self._integrate(self.pp, self.pv,
                                           flee / fn * self.prey_accel)
        self.t += 1
        dist = np.linalg.norm(self.pp[:, None, :] - self.p, axis=-1)
        caught = (dist < self.catch_radius).any(axis=1)
        reward = caught.astype(np.float32)
        done = caught | (self.t >= self.max_steps)
        info = {"success": caught.astype(np.float32)}
        obs = self._obs()
        if done.any():
            self.reset(done)
            obs = self._obs()
        return obs, reward, done.copy(), info
