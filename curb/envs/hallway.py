"""Hallway (Wang et al., ICLR 2020, 'Learning Nearly Decomposable Value
Functions via Communication Minimization').

Each agent lives in its own chain of states and can move left / right / stay.
An agent that enters the goal ends its group's episode; the group is rewarded
1 only if *every* member entered the goal on that same timestep.  Agents
observe their own position only, so coordinating arrival times is impossible
without communication -- which is what makes it the paper's flagship
laboratory.

The grouped variant (``groups``) gives a *known* dependency structure: agent i
needs the positions of its own group and nothing else, which is the ground
truth that the paper compares the learned ``G^(i)`` against.
"""
from __future__ import annotations

import numpy as np

from .base import BatchedEnv, EnvSpec


class Hallway(BatchedEnv):
    def __init__(self, chain_lengths=(4, 5, 6, 7), groups=None, batch=64,
                 max_steps=None, gamma=0.9, seed=0, obs_noise=0.0,
                 overlap=0):
        """``overlap = k`` lets every agent also observe the positions of its
        ``k`` cyclic predecessors.  Senders then carry *overlapping* content,
        which is the situation in which a removed channel can genuinely be
        replaced by a survivor -- the empirical precondition for the Schur
        correction to differ from the diagonal score.  ``overlap = 0`` (the
        original NDQ setting) has disjoint sensing and is the control."""
        self.L = np.asarray(chain_lengths, dtype=np.int64)
        self.N = len(self.L)
        self.groups = ([list(range(self.N))] if groups is None
                       else [list(g) for g in groups])
        self.gid = np.zeros(self.N, dtype=np.int64)
        for k, g in enumerate(self.groups):
            for a in g:
                self.gid[a] = k
        self.n_groups = len(self.groups)
        self.B = batch
        self.Lmax = int(self.L.max())
        self.max_steps = int(max_steps or (2 * self.Lmax + 2))
        self.rng = np.random.default_rng(seed)
        self.obs_noise = obs_noise
        self.overlap = int(overlap)
        obs_dim = self.Lmax * (1 + self.overlap) + self.N
        self.spec = EnvSpec(
            name="hallway", n_agents=self.N, obs_dim=obs_dim, n_actions=3,
            max_steps=self.max_steps, gamma=gamma, r_max=1.0, metric="success",
            # at most one unit of reward is ever paid in an episode
            ret_span=1.0)
        self._eye_pos = np.eye(self.Lmax, dtype=np.float32)
        self._eye_id = np.eye(self.N, dtype=np.float32)
        self.pos = np.zeros((self.B, self.N), dtype=np.int64)
        self.t = np.zeros(self.B, dtype=np.int64)
        self.gdone = np.zeros((self.B, self.n_groups), dtype=bool)
        self.reset()

    # ------------------------------------------------------------------
    @property
    def batch(self):
        return self.B

    def make_replayable(self) -> bool:
        return not self.obs_noise      # observation noise is drawn after resets of varying size

    def _obs(self):
        # NOTE: the timestep is deliberately *not* observable.  With a clock in
        # the observation a memoryless policy can synchronise arrivals without
        # any message, and the environment would stop requiring communication.
        oh = self._eye_pos[self.pos]                                # (B,N,Lmax)
        ident = np.broadcast_to(self._eye_id, (self.B, self.N, self.N))
        parts = [oh]
        for k in range(1, self.overlap + 1):
            src = (np.arange(self.N) - k) % self.N
            parts.append(self._eye_pos[self.pos[:, src]])
        parts.append(ident)
        o = np.concatenate(parts, axis=-1)
        if self.obs_noise:
            o = o + self.obs_noise * self.rng.standard_normal(o.shape).astype(np.float32)
        return o

    def reset(self, mask: np.ndarray | None = None):
        if mask is None:
            mask = np.ones(self.B, dtype=bool)
        n = int(mask.sum())
        if n:
            lo = np.broadcast_to(self.L - 1, (n, self.N))
            self.pos[mask] = (self.rng.random((n, self.N)) * lo).astype(np.int64)
            self.t[mask] = 0
            self.gdone[mask] = False
        return self._obs()

    def step(self, actions: np.ndarray):
        a = np.asarray(actions)
        delta = np.where(a == 1, -1, np.where(a == 2, 1, 0))
        alive = ~self.gdone[:, self.gid]                       # (B,N)
        newpos = np.clip(self.pos + delta * alive, 0, self.L - 1)
        self.pos = newpos
        self.t += 1

        goal = (newpos == (self.L - 1)[None, :])                # (B,N)
        reward = np.zeros(self.B, dtype=np.float32)
        success = np.zeros(self.B, dtype=np.float32)
        for k, g in enumerate(self.groups):
            g = np.asarray(g)
            act = ~self.gdone[:, k]
            arrived_any = goal[:, g].any(axis=1) & act
            arrived_all = goal[:, g].all(axis=1) & act
            reward += (arrived_all & act).astype(np.float32) / self.n_groups
            success += (arrived_all & act).astype(np.float32) / self.n_groups
            self.gdone[:, k] |= arrived_any
        timeout = self.t >= self.max_steps
        done = self.gdone.all(axis=1) | timeout
        info = {"success": success}
        obs = self._obs()
        if done.any():
            self.reset(done)
            obs = self._obs()
        return obs, reward, done.copy(), info

    # ------------------------------------------------------------------
    def ground_truth_dependency(self) -> np.ndarray:
        """(N, N) boolean: True where sender j is decision-relevant to i."""
        M = np.zeros((self.N, self.N), dtype=bool)
        for g in self.groups:
            for i in g:
                for j in g:
                    if i != j:
                        M[i, j] = True
        return M
