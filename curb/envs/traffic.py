"""Traffic Junction (Sukhbaatar et al., 2016), 'easy' setting, batched.

Cars enter a one-way cross junction on fixed routes and choose GAS or BRAKE.
Two cars in the same cell collide.  With only a one-cell field of view a car
cannot see the crossing traffic, so avoiding the collision at the junction is
a communication problem.  Note the two-action head: the Fisher information of
a binary categorical head has rank one at every history, which makes the
receiver blocks maximally collinear -- a deliberate stress case for the
off-diagonal structure.
"""
from __future__ import annotations

import numpy as np

from .base import BatchedEnv, EnvSpec

BRAKE, GAS = 0, 1


class TrafficJunction(BatchedEnv):
    def __init__(self, dim=6, n_agents=5, batch=64, add_rate=0.15,
                 max_steps=30, gamma=0.95, seed=0, vision=1,
                 collision_penalty=-10.0, time_penalty=-0.02):
        assert dim % 2 == 0
        self.D = dim
        self.N = n_agents
        self.B = batch
        self.add_rate = add_rate
        self.max_steps = max_steps
        self.vision = vision
        self.cp = collision_penalty
        self.tp = time_penalty
        self.rng = np.random.default_rng(seed)
        self.row, self.col = dim // 2, dim // 2
        # route 0: left -> right along self.row ; route 1: top -> bottom along self.col
        obs_dim = 2 * dim + 2 + 1 + (2 * vision + 1) ** 2
        self.spec = EnvSpec(name="traffic", n_agents=self.N, obs_dim=obs_dim,
                            n_actions=2, max_steps=max_steps, gamma=gamma,
                            r_max=abs(collision_penalty) * n_agents,
                            metric="return",
                            # worst discounted return over a finite episode
                            ret_span=abs(collision_penalty * n_agents / 2.0
                                         + time_penalty * n_agents)
                            * (1.0 - gamma ** max_steps) / (1.0 - gamma))
        self.active = np.zeros((self.B, self.N), dtype=bool)
        self.route = np.zeros((self.B, self.N), dtype=np.int64)
        self.prog = np.zeros((self.B, self.N), dtype=np.int64)
        self.t = np.zeros(self.B, dtype=np.int64)
        self.reset()

    @property
    def batch(self):
        return self.B

    def make_replayable(self) -> bool:
        return True                    # every step draws arrays of a fixed shape

    def reset(self, mask=None):
        if mask is None:
            mask = np.ones(self.B, dtype=bool)
        n = int(mask.sum())
        if n:
            self.active[mask] = False
            self.route[mask] = self.rng.integers(0, 2, size=(n, self.N))
            self.prog[mask] = 0
            self.t[mask] = 0
        return self._obs()

    def _cells(self):
        """(B,N,2) grid cell of each car (-1,-1 when inactive)."""
        x = np.where(self.route == 0, self.prog, self.col)
        y = np.where(self.route == 0, self.row, self.prog)
        x = np.where(self.active, x, -1)
        y = np.where(self.active, y, -1)
        return np.stack([x, y], axis=-1)

    def _obs(self):
        B, N, D, V = self.B, self.N, self.D, self.vision
        cells = self._cells()
        onehot_x = np.zeros((B, N, D), dtype=np.float32)
        onehot_y = np.zeros((B, N, D), dtype=np.float32)
        ok = self.active
        bi, ni = np.where(ok)
        onehot_x[bi, ni, cells[bi, ni, 0]] = 1.0
        onehot_y[bi, ni, cells[bi, ni, 1]] = 1.0
        rt = np.eye(2, dtype=np.float32)[self.route]
        occ = np.zeros((B, D + 2 * V, D + 2 * V), dtype=np.float32)
        np.add.at(occ, (bi, cells[bi, ni, 0] + V, cells[bi, ni, 1] + V), 1.0)
        w = 2 * V + 1
        patch = np.zeros((B, N, w, w), dtype=np.float32)
        for dx in range(w):
            for dy in range(w):
                px = np.clip(cells[..., 0] + dx, 0, D + 2 * V - 1)
                py = np.clip(cells[..., 1] + dy, 0, D + 2 * V - 1)
                patch[..., dx, dy] = occ[np.arange(B)[:, None], px, py] * ok
        return np.concatenate([onehot_x, onehot_y, rt,
                               ok.astype(np.float32)[..., None],
                               patch.reshape(B, N, w * w)], axis=-1)

    def step(self, actions):
        a = np.asarray(actions)
        move = self.active & (a == GAS)
        self.prog = self.prog + move
        finished = self.active & (self.prog >= self.D)
        self.active &= ~finished
        self.prog = np.where(self.active, self.prog, 0)
        # spawn
        spawn = (~self.active) & (self.rng.random((self.B, self.N)) < self.add_rate)
        self.route = np.where(spawn, self.rng.integers(0, 2, size=(self.B, self.N)),
                              self.route)
        self.prog = np.where(spawn, 0, self.prog)
        self.active |= spawn

        cells = self._cells()
        key = cells[..., 0] * (self.D + 2) + cells[..., 1]
        key = np.where(self.active, key, -1)
        coll = np.zeros((self.B, self.N), dtype=bool)
        for i in range(self.N):
            same = (key == key[:, i:i + 1]) & self.active & self.active[:, i:i + 1]
            same[:, i] = False
            coll[:, i] = same.any(axis=1)
        n_coll = coll.sum(axis=1)
        reward = (self.cp * n_coll / 2.0 + self.tp * self.active.sum(axis=1)
                  ).astype(np.float32)
        self.t += 1
        done = self.t >= self.max_steps
        info = {"success": (n_coll == 0).astype(np.float32),
                "collisions": n_coll.astype(np.float32)}
        obs = self._obs()
        if done.any():
            self.reset(done)
            obs = self._obs()
        return obs, reward, done.copy(), info
