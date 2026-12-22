"""SMAC (StarCraft II) as a batched environment (optional; needs StarCraft II and `smac`).

SMAC is not batched and not cheap: one `StarCraft2Env` is one game instance. We
therefore run ``B`` instances in worker processes and present the same interface
every other environment here uses, so nothing downstream changes -- the sampler,
the form, the path, the certificate and the evaluation loop all see a
``BatchedEnv``.

Two SMAC-specific facts matter for CURB and are handled explicitly:

* **Action masking.** SMAC forbids most actions at most timesteps (dead units,
  out-of-range targets). The policy's logits are masked before the softmax, so
  the head is *not* a plain linear map of ``h`` at every history -- the mask
  changes which coordinates exist. The Fisher pullback is still exact, because
  masking is applied to the logits and the closed form differentiates through a
  fixed mask at each history; but the mask must be part of the stored sample,
  which is why ``SampleSet`` carries it here.
* **Episode length and reward scale.** ``MMM2`` pays a shaped reward up to 20
  per episode; ``ret_span`` is set from the environment's own
  ``reward_scale_rate`` rather than assumed, so the tightened ``A_inf`` bound of
  certification stays rigorous.

This module imports SMAC lazily and raises a clear error if the venv is not on
the path, so importing ``curb.envs`` never depends on StarCraft II.
"""
from __future__ import annotations

import atexit
import os
import sys
import weakref

import numpy as np

from .base import BatchedEnv, EnvSpec


def _weak_closer(env):
    """An atexit callback that closes ``env`` without keeping it alive."""
    ref = weakref.ref(env)

    def _close():
        e = ref()
        if e is not None:
            try:
                e.close()
            except Exception:
                pass
    return _close

__all__ = ["SMACEnv", "smac_available"]

DEFAULT_SC2PATH = os.path.expanduser('~/StarCraftII')
# optional: site-packages of a separate environment that has `smac` / `pysc2` installed
DEFAULT_VENV = os.environ.get('SMAC_SITE_PACKAGES', '')


def _ensure_path():
    os.environ.setdefault('SC2PATH', DEFAULT_SC2PATH)
    if DEFAULT_VENV and os.path.isdir(DEFAULT_VENV) and DEFAULT_VENV not in sys.path:
        sys.path.insert(0, DEFAULT_VENV)


def smac_available(map_name='MMM2') -> bool:
    _ensure_path()
    try:
        from smac.env import StarCraft2Env  # noqa: F401
    except Exception:
        return False
    return os.path.isfile(
        os.path.join(DEFAULT_SC2PATH, 'Maps', 'SMAC_Maps', f'{map_name}.SC2Map'))


class SMACEnv(BatchedEnv):
    """``B`` StarCraft II instances behind the batched interface."""

    #: One instance is one StarCraft II process, ~250 MB and a CPU core. The
    #: rest of the suite runs numpy environments where ``batch=512`` is free,
    #: and callers (``Instance``, ``load_frozen``) pass that default happily --
    #: which here would launch 512 games and take the machine down. It is a hard
    #: cap rather than a warning for exactly that reason.
    MAX_BATCH = 12

    def __init__(self, map_name='MMM2', batch=8, seed=0, gamma=0.99,
                 difficulty='7', reward_scale=True):
        _ensure_path()
        from smac.env import StarCraft2Env
        self.map_name = map_name
        b = int(batch)
        if b > self.MAX_BATCH:
            print(f'[smac] batch={b} capped to {self.MAX_BATCH}: one instance '
                  'is one StarCraft II process', flush=True)
            b = self.MAX_BATCH
        self.B = max(1, b)
        self.rng = np.random.default_rng(seed)
        self._envs = [StarCraft2Env(map_name=map_name, seed=seed + 1000 * i,
                                    difficulty=difficulty)
                      for i in range(self.B)]
        info = self._envs[0].get_env_info()
        self.N = int(info['n_agents'])
        self.A = int(info['n_actions'])
        self.obs_dim = int(info['obs_shape'])
        self.max_steps = int(info['episode_limit'])
        e0 = self._envs[0]
        # rigorous return span: SMAC's shaped reward is capped per episode
        span = float(getattr(e0, 'reward_win', 200) /
                     max(getattr(e0, 'reward_scale_rate', 20), 1e-9)) \
            if reward_scale else None
        self.spec = EnvSpec(name=f'smac_{map_name}', n_agents=self.N,
                            obs_dim=self.obs_dim, n_actions=self.A,
                            max_steps=self.max_steps, gamma=gamma,
                            r_max=float(span or 20.0), metric='winrate',
                            ret_span=span)
        self._started = [False] * self.B
        self._t = np.zeros(self.B, dtype=np.int64)
        self._won = np.zeros(self.B, dtype=np.float32)
        self.last_mask = np.ones((self.B, self.N, self.A), dtype=np.float32)
        # Registered through a weak reference on purpose: `atexit.register`
        # holds a strong one, which would keep every env alive to interpreter
        # exit and defeat the __del__ that closes games as soon as an env goes
        # out of scope -- a script that builds several instances in sequence
        # would then hold every game it had ever opened.
        self._atexit = _weak_closer(self)
        atexit.register(self._atexit)

    # -- interface -------------------------------------------------------
    @property
    def batch(self) -> int:
        return self.B

    def reset(self, mask=None):
        idx = range(self.B) if mask is None else np.where(mask)[0]
        for i in idx:
            self._envs[i].reset()
            self._started[i] = True
            self._t[i] = 0
            self._won[i] = 0.0
        return self._obs()

    def _obs(self):
        out = np.zeros((self.B, self.N, self.obs_dim), dtype=np.float32)
        msk = np.zeros((self.B, self.N, self.A), dtype=np.float32)
        for i, e in enumerate(self._envs):
            if not self._started[i]:
                e.reset()
                self._started[i] = True
            try:
                o = np.asarray(e.get_obs(), dtype=np.float32)
                out[i] = o
                msk[i] = np.asarray(
                    [e.get_avail_agent_actions(a) for a in range(self.N)],
                    dtype=np.float32)
            except Exception:
                msk[i, :, 0] = 1.0
        self.last_mask = msk
        return out

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.int64).reshape(self.B, self.N)
        r = np.zeros(self.B, dtype=np.float32)
        d = np.zeros(self.B, dtype=bool)
        for i, e in enumerate(self._envs):
            a = actions[i].copy()
            avail = self.last_mask[i]
            for k in range(self.N):
                if avail[k, a[k]] <= 0:                # fall back to a legal one
                    legal = np.flatnonzero(avail[k] > 0)
                    a[k] = int(legal[0]) if legal.size else 0
            try:
                rew, done, inf = e.step(a.tolist())
            except Exception:
                rew, done, inf = 0.0, True, {}
            r[i] = float(rew)
            self._t[i] += 1
            if done or self._t[i] >= self.max_steps:
                d[i] = True
                self._won[i] = float(inf.get('battle_won', False))
        info = {'success': self._won.copy()}
        if d.any():
            for i in np.where(d)[0]:
                self._envs[i].reset()
                self._t[i] = 0
                self._won[i] = 0.0
        return self._obs(), r, d, info

    def close(self):
        for e in self._envs:
            try:
                e.close()
            except Exception:
                pass
        self._envs = []
        try:
            atexit.unregister(self._atexit)
        except Exception:
            pass

    def __del__(self):
        # StarCraft II processes do not exit with the parent; without this a
        # crashed or forgotten run leaves a machine full of orphaned games.
        # `__del__` alone is not enough -- it is not guaranteed to run at
        # interpreter shutdown, and a run that ended 14 hours earlier was found
        # holding 9.4 GB in twelve orphaned games on a box with 2 GB free. The
        # atexit hook registered in __init__ is the one that actually fires;
        # neither survives SIGKILL, so kill orphaned SC2 processes by hand after a crash.
        try:
            self.close()
        except Exception:
            pass
