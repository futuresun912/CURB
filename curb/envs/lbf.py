"""Level-Based Foraging (Papoudakis et al., 2021), batched.

Agents and food items carry integer levels.  A food item is collected when the
levels of the agents that are adjacent to it *and* choose LOAD on the same
timestep sum to at least the food's level, so high-level items require genuine
cooperation.  With a restricted sight radius an agent cannot see where its
partners are, which is what makes the messages informative.
"""
from __future__ import annotations

import numpy as np

from .base import BatchedEnv, EnvSpec

NOOP, NORTH, SOUTH, WEST, EAST, LOAD = range(6)
_DX = np.array([0, 0, 0, -1, 1, 0])
_DY = np.array([0, -1, 1, 0, 0, 0])


class LBF(BatchedEnv):
    def __init__(self, grid=8, n_agents=3, n_food=3, sight=2, batch=64,
                 max_steps=25, gamma=0.95, seed=0, max_level=3,
                 force_coop=True):
        self.G = grid
        self.N = n_agents
        self.F = n_food
        self.sight = sight
        self.B = batch
        self.max_steps = max_steps
        self.max_level = max_level
        self.force_coop = force_coop
        self.rng = np.random.default_rng(seed)
        obs_dim = 3 + 4 * (self.N - 1) + 4 * self.F
        self.spec = EnvSpec(name="lbf", n_agents=self.N, obs_dim=obs_dim,
                            n_actions=6, max_steps=max_steps, gamma=gamma,
                            r_max=1.0, metric="return",
                            # rewards are food-level fractions summing to 1
                            ret_span=1.0)
        self.apos = np.zeros((self.B, self.N, 2), dtype=np.int64)
        self.alev = np.ones((self.B, self.N), dtype=np.int64)
        self.fpos = np.zeros((self.B, self.F, 2), dtype=np.int64)
        self.flev = np.ones((self.B, self.F), dtype=np.int64)
        self.falive = np.ones((self.B, self.F), dtype=bool)
        self.t = np.zeros(self.B, dtype=np.int64)
        self.reset()

    @property
    def batch(self):
        return self.B

    def make_replayable(self) -> bool:
        return True                    # random only in resets

    # ------------------------------------------------------------------
    def reset(self, mask=None):
        if mask is None:
            mask = np.ones(self.B, dtype=bool)
        n = int(mask.sum())
        if n:
            cells = self.G * self.G
            idx = np.stack([self.rng.permutation(cells)[: self.N + self.F]
                            for _ in range(n)])
            xy = np.stack([idx // self.G, idx % self.G], axis=-1)
            self.apos[mask] = xy[:, : self.N]
            self.fpos[mask] = xy[:, self.N:]
            self.alev[mask] = self.rng.integers(1, self.max_level + 1, size=(n, self.N))
            if self.force_coop:
                # food levels that a single agent cannot carry alone
                tot = self.alev[mask].sum(axis=1, keepdims=True)
                amax = self.alev[mask].max(axis=1, keepdims=True)
                lo = np.minimum(amax + 1, tot)
                self.flev[mask] = self.rng.integers(
                    lo, np.maximum(tot, lo + 1))
            else:
                self.flev[mask] = self.rng.integers(1, self.max_level + 1, size=(n, self.F))
            self.falive[mask] = True
            self.t[mask] = 0
        return self._obs()

    # ------------------------------------------------------------------
    def _obs(self):
        B, N, F, S = self.B, self.N, self.F, self.sight
        own = np.concatenate([self.apos / (self.G - 1),
                              self.alev[..., None] / self.max_level], axis=-1)
        rel_a = self.apos[:, None, :, :] - self.apos[:, :, None, :]     # (B,i,j,2)
        vis_a = (np.abs(rel_a).max(axis=-1) <= S)
        lev_a = np.broadcast_to(self.alev[:, None, :], (B, N, N))
        parts = [own.astype(np.float32)]
        for j_off in range(1, N):
            j = (np.arange(N) + j_off) % N
            r = rel_a[:, np.arange(N), j, :] / (self.G - 1)
            v = vis_a[:, np.arange(N), j][..., None]
            l = (lev_a[:, np.arange(N), j][..., None] / self.max_level)
            parts.append(np.concatenate([r * v, l * v, v], axis=-1).astype(np.float32))
        rel_f = self.fpos[:, None, :, :] - self.apos[:, :, None, :]     # (B,i,f,2)
        vis_f = (np.abs(rel_f).max(axis=-1) <= S) & self.falive[:, None, :]
        lf = np.broadcast_to(self.flev[:, None, :], (B, N, F))
        f_feat = np.concatenate([rel_f / (self.G - 1) * vis_f[..., None],
                                 (lf / self.max_level * vis_f)[..., None],
                                 vis_f[..., None]], axis=-1)
        parts.append(f_feat.reshape(B, N, 4 * F).astype(np.float32))
        return np.concatenate(parts, axis=-1)

    # ------------------------------------------------------------------
    def step(self, actions):
        a = np.asarray(actions)
        dx, dy = _DX[a], _DY[a]
        nx = np.clip(self.apos[..., 0] + dx, 0, self.G - 1)
        ny = np.clip(self.apos[..., 1] + dy, 0, self.G - 1)
        # block moves onto a live food cell
        occ_food = np.zeros((self.B, self.G, self.G), dtype=bool)
        bidx = np.repeat(np.arange(self.B), self.F)
        occ_food[bidx, self.fpos[..., 0].ravel(), self.fpos[..., 1].ravel()] = \
            self.falive.ravel()
        blocked = occ_food[np.arange(self.B)[:, None], nx, ny]
        nx = np.where(blocked, self.apos[..., 0], nx)
        ny = np.where(blocked, self.apos[..., 1], ny)
        self.apos = np.stack([nx, ny], axis=-1)

        loading = (a == LOAD)
        d = np.abs(self.apos[:, :, None, :] - self.fpos[:, None, :, :]).sum(-1)
        adj = (d == 1)                                   # (B,N,F)
        contrib = (adj & loading[..., None]) * self.alev[..., None]
        tot = contrib.sum(axis=1)                        # (B,F)
        picked = (tot >= self.flev) & self.falive
        reward = (picked * self.flev).sum(axis=1).astype(np.float32)
        reward = reward / np.maximum(self.flev.sum(axis=1), 1)
        self.falive &= ~picked
        self.t += 1
        done = (~self.falive.any(axis=1)) | (self.t >= self.max_steps)
        info = {"success": (~self.falive.any(axis=1)).astype(np.float32)}
        obs = self._obs()
        if done.any():
            self.reset(done)
            obs = self._obs()
        return obs, reward, done.copy(), info
