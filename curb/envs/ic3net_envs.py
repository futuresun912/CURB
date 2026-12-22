"""Batched ports of IC3Net's Traffic Junction (medium/hard) and Predator-Prey.

These are the standard communication benchmarks of CommNet/IC3Net/MAGIC, ported
to the batched numpy interface everything else uses. Fidelity choices:

* **Route geometry** comes from IC3Net's own ``traffic_helper.get_routes``,
  vendored unchanged (``_ic3net_traffic_helper.py``, MIT); medium has 12 routes,
  hard 56, as in the original.
* **Dynamics, reward and observation** follow ``traffic_junction_env.py`` and
  ``predator_prey_env.py`` line by line, including their quirks (a car's
  ``last_act`` is not reset when a new car takes its slot; a car's time penalty
  grows linearly with how long it has been in the system; a predator that has
  reached the prey stops moving). Action conventions are IC3Net's: TJ
  ``0 = GAS, 1 = BRAKE``; PP ``0 UP, 1 RIGHT, 2 DOWN, 3 LEFT, 4 STAY``.
* **Settings** follow MAGIC's published ``train_*.sh`` scripts, except that
  Predator-Prey uses vision 0 (the communication-critical IC3Net protocol).

Metric: IC3Net's ``success`` -- TJ: no collision during the episode; PP: every
predator on the prey. It is emitted once, on the terminal step, so the
per-episode sum the evaluator takes is exactly the success indicator.
"""
from __future__ import annotations

import numpy as np

from ._ic3net_traffic_helper import get_road_blocks, get_routes
from .base import BatchedEnv, EnvSpec

GAS, BRAKE = 0, 1


class TrafficJunctionIC3(BatchedEnv):
    TIMESTEP_PENALTY = -0.01
    CRASH_PENALTY = -10.0

    def __init__(self, difficulty='medium', dim=14, n_agents=10, add_rate=0.2,
                 max_steps=40, vision=1, batch=64, gamma=0.99, seed=0):
        assert difficulty in ('medium', 'hard')
        self.diff, self.D, self.N, self.B = difficulty, dim, n_agents, batch
        self.add_rate, self.max_steps, self.v = add_rate, max_steps, vision
        self.rng = np.random.default_rng(seed)
        h = w = dim
        dim_sum = h + w
        self.BASE = {'medium': 2 * dim_sum, 'hard': 4 * dim_sum}[difficulty]
        self.OUTSIDE = self.BASE          # IC3Net: OUTSIDE_CLASS 0 + BASE
        self.CAR = self.BASE + 2          # IC3Net: CAR_CLASS 2 + BASE
        self.vocab = 1 + self.BASE + 1 + 1
        # grid of road-cell ids, exactly as IC3Net's _set_grid (bool vocab)
        roads = get_road_blocks(w, h, difficulty)
        route_grid = np.full((h, w), self.OUTSIDE, dtype=int)
        for r in roads:
            route_grid[r] = 1
        grid = route_grid.copy()
        start = 0
        for r in roads:
            sz = int(np.prod(grid[r].shape))
            grid[r] = np.arange(start, start + sz).reshape(grid[r].shape)
            start += sz
        pad = np.pad(grid, vision, 'constant', constant_values=self.OUTSIDE)
        self.pad_onehot = np.eye(self.vocab, dtype=np.float32)[pad]  # (Hp,Wp,V)
        routes = get_routes((h, w), route_grid.copy(), difficulty)
        self.n_arrival = len(routes)
        self.per_arrival = len(routes[0])
        paths = [np.asarray(p) for r in routes for p in r]
        self.npath = len(paths)
        L = max(len(p) for p in paths)
        self.path_len = np.array([len(p) for p in paths])
        self.path_cells = np.zeros((self.npath, L, 2), dtype=np.int64)
        for k, p in enumerate(paths):
            self.path_cells[k, :len(p)] = p
            self.path_cells[k, len(p):] = p[-1]
        w_ = 2 * vision + 1
        obs_dim = 2 + w_ * w_ * self.vocab
        r_step = n_agents * (abs(self.CRASH_PENALTY)
                             + abs(self.TIMESTEP_PENALTY) * max_steps)
        self.spec = EnvSpec(
            name=f'tj_{difficulty}', n_agents=n_agents, obs_dim=obs_dim,
            n_actions=2, max_steps=max_steps, gamma=gamma, r_max=r_step,
            metric='success',
            ret_span=r_step * (1.0 - gamma ** max_steps) / (1.0 - gamma))
        B, N = batch, n_agents
        self.alive = np.zeros((B, N), dtype=bool)
        self.path = np.zeros((B, N), dtype=np.int64)
        self.prog = np.zeros((B, N), dtype=np.int64)
        self.wait = np.zeros((B, N), dtype=np.float32)
        self.last = np.zeros((B, N), dtype=np.int64)
        self.route_id = np.zeros((B, N), dtype=np.int64)
        self.failed = np.zeros(B, dtype=bool)
        self.fixed_draws = False
        self.t = np.zeros(B, dtype=np.int64)
        self.reset()

    @property
    def batch(self):
        return self.B

    def make_replayable(self) -> bool:
        self.fixed_draws = True        # see _add_cars; all episodes last max_steps, so no early resets
        return True

    def reset(self, mask=None):
        m = np.ones(self.B, dtype=bool) if mask is None else np.asarray(mask)
        self.alive[m] = False
        self.path[m] = 0
        self.prog[m] = 0
        self.wait[m] = 0.0
        self.last[m] = 0
        self.route_id[m] = 0
        self.failed[m] = False
        self.t[m] = 0
        return self._obs()

    def _loc(self):
        return self.path_cells[self.path, self.prog]          # (B,N,2)

    def _obs(self):
        B, N, v = self.B, self.N, self.v
        w_ = 2 * v + 1
        loc = self._loc()
        cars = np.zeros(self.pad_onehot.shape[:2] + (B,), dtype=np.float32)
        bi, ni = np.where(self.alive)
        np.add.at(cars, (loc[bi, ni, 0] + v, loc[bi, ni, 1] + v, bi), 1.0)
        dy, dx = np.meshgrid(np.arange(w_), np.arange(w_), indexing='ij')
        ys = loc[..., 0][..., None, None] + dy                  # (B,N,w,w)
        xs = loc[..., 1][..., None, None] + dx
        patch = self.pad_onehot[ys, xs].copy()                  # (B,N,w,w,V)
        patch[..., self.CAR] += cars[ys, xs, np.arange(B)[:, None, None, None]]
        act = self.last.astype(np.float32)[..., None]
        rid = (self.route_id / max(self.npath - 1, 1)).astype(np.float32)[..., None]
        o = np.concatenate([act, rid, patch.reshape(B, N, -1)], axis=-1)
        return o * self.alive[..., None]

    def _add_cars(self):
        """Arrivals. By default the number of random draws depends on the state; with ``fixed_draws`` (same
        distribution, another stream) it does not, so that paired rollouts stay aligned."""
        for r in range(self.n_arrival):
            room = self.alive.sum(1) < self.N
            add = room & (self.rng.random(self.B) <= self.add_rate)
            if not (add.any() or self.fixed_draws):
                continue
            # a random dead slot per adding batch
            score = np.where(self.alive, -1.0, self.rng.random((self.B, self.N)))
            idx = score.argmax(1)
            b = np.where(add)[0]
            k = idx[b]
            if self.fixed_draws:
                p_i = (self.rng.random(self.B) * self.per_arrival).astype(np.int64)[b]
            else:
                p_i = self.rng.integers(0, self.per_arrival, size=b.size)
            self.alive[b, k] = True
            self.route_id[b, k] = p_i + r * self.per_arrival
            self.path[b, k] = r * self.per_arrival + p_i
            self.prog[b, k] = 0

    def step(self, actions):
        a = np.asarray(actions)
        al = self.alive
        self.wait += al
        brake = al & (a == BRAKE)
        gas = al & (a == GAS)
        self.last[brake] = 1
        self.prog = self.prog + gas
        done_car = gas & (self.prog >= self.path_len[self.path])
        self.alive &= ~done_car
        self.wait[done_car] = 0.0
        self.prog[done_car] = 0
        self.last[gas & ~done_car] = 0
        self._add_cars()
        loc = self._loc()
        key = np.where(self.alive, loc[..., 0] * (self.D + 1) + loc[..., 1], -1)
        same = (key[:, :, None] == key[:, None, :]) & self.alive[:, :, None] \
            & self.alive[:, None, :]
        same[:, np.arange(self.N), np.arange(self.N)] = False
        crash = same.any(2)
        rew = (self.TIMESTEP_PENALTY * self.wait
               + self.CRASH_PENALTY * crash) * self.alive
        self.failed |= crash.any(1)
        self.t += 1
        done = self.t >= self.max_steps
        info = {'success': ((~self.failed) & done).astype(np.float32),
                'collisions': crash.sum(1).astype(np.float32)}
        reward = rew.sum(1).astype(np.float32)
        if done.any():
            self.reset(done)
        return self._obs(), reward, done.copy(), info


class PredatorPreyIC3(BatchedEnv):
    TIMESTEP_PENALTY = -0.05

    def __init__(self, n_agents=5, dim=10, max_steps=40, vision=0, batch=64,
                 gamma=0.99, seed=0):
        self.N, self.D, self.max_steps, self.v, self.B = (
            n_agents, dim, max_steps, vision, batch)
        self.rng = np.random.default_rng(seed)
        self.BASE = dim * dim
        self.OUTSIDE, self.PREY, self.PRED = (self.BASE + 1, self.BASE + 2,
                                              self.BASE + 3)
        self.vocab = self.BASE + 4
        grid = np.arange(self.BASE).reshape(dim, dim)
        pad = np.pad(grid, vision, 'constant', constant_values=self.OUTSIDE)
        self.pad_onehot = np.eye(self.vocab, dtype=np.float32)[pad]
        w_ = 2 * vision + 1
        r_step = n_agents * abs(self.TIMESTEP_PENALTY)
        self.spec = EnvSpec(
            name=f'pp_n{n_agents}', n_agents=n_agents,
            obs_dim=w_ * w_ * self.vocab, n_actions=5, max_steps=max_steps,
            gamma=gamma, r_max=r_step, metric='success',
            ret_span=r_step * (1.0 - gamma ** max_steps) / (1.0 - gamma))
        B, N = batch, n_agents
        self.pred = np.zeros((B, N, 2), dtype=np.int64)
        self.prey = np.zeros((B, 2), dtype=np.int64)
        self.reached = np.zeros((B, N), dtype=bool)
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
            idx = np.argsort(self.rng.random((n, self.BASE)), axis=1)[:, :self.N + 1]
            yx = np.stack(np.unravel_index(idx, (self.D, self.D)), -1)
            self.pred[m] = yx[:, :self.N]
            self.prey[m] = yx[:, self.N]
            self.reached[m] = False
            self.t[m] = 0
        return self._obs()

    def _obs(self):
        B, N, v = self.B, self.N, self.v
        w_ = 2 * v + 1
        Hp = self.D + 2 * v
        cnt = np.zeros((B, Hp, Hp, 2), dtype=np.float32)
        bi = np.repeat(np.arange(B), N)
        py, px = self.pred.reshape(-1, 2).T
        np.add.at(cnt, (bi, py + v, px + v, 0), 1.0)
        np.add.at(cnt, (np.arange(B), self.prey[:, 0] + v, self.prey[:, 1] + v, 1), 1.0)
        dy, dx = np.meshgrid(np.arange(w_), np.arange(w_), indexing='ij')
        ys = self.pred[..., 0][..., None, None] + dy
        xs = self.pred[..., 1][..., None, None] + dx
        patch = self.pad_onehot[ys, xs].copy()                  # (B,N,w,w,V)
        bb = np.arange(B)[:, None, None, None]
        patch[..., self.PRED] += cnt[bb, ys, xs, 0]
        patch[..., self.PREY] += cnt[bb, ys, xs, 1]
        return patch.reshape(B, N, -1)

    def step(self, actions):
        a = np.asarray(actions)
        mv = ~self.reached
        dy = np.select([a == 0, a == 2], [-1, 1], 0) * mv
        dx = np.select([a == 1, a == 3], [1, -1], 0) * mv
        self.pred[..., 0] = np.clip(self.pred[..., 0] + dy, 0, self.D - 1)
        self.pred[..., 1] = np.clip(self.pred[..., 1] + dx, 0, self.D - 1)
        on = (self.pred == self.prey[:, None, :]).all(-1)
        rew = np.where(on, 0.0, self.TIMESTEP_PENALTY)
        self.reached |= on
        all_in = self.reached.all(1)
        self.t += 1
        done = all_in | (self.t >= self.max_steps)
        info = {'success': (done & on.all(1)).astype(np.float32)}
        reward = rew.sum(1).astype(np.float32)
        if done.any():
            self.reset(done)
        return self._obs(), reward, done.copy(), info
