"""Batched multi-agent environment interface.

Every environment runs ``B`` independent copies simultaneously with numpy, so a
rollout of thousands of episodes costs milliseconds.  Termination is modelled
with an explicit absorbing state: after ``done`` the environment auto-resets,
and the sampler records which draws landed past termination (their conditional
TV contribution is exactly zero, which is what the discounted occupancy of the
absorbing-augmented history MDP prescribes).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EnvSpec:
    name: str
    n_agents: int
    obs_dim: int
    n_actions: int
    max_steps: int
    gamma: float
    r_max: float          # bound on |r_t|
    metric: str = "return"   # 'return' | 'success' | 'winrate'
    ret_span: float | None = None
    """Span of the achievable discounted return-to-go, ``sup J - inf J``.

    ``A(tau,a) = Q(tau,a) - V(tau)`` and both lie inside that span, so
    ``A_inf <= ret_span``.  This is *rigorous* and, on every episodic benchmark
    we use, far tighter than the generic ``2 R_max/(1-gamma)``: a task that pays
    at most one unit of reward per episode has ``ret_span = 1`` however small
    ``1-gamma`` is.  Left ``None`` when no such structure is available, in which
    case the generic bound is used."""


class BatchedEnv:
    spec: EnvSpec

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError

    def step(self, actions: np.ndarray):
        """actions: (B, N) int -> obs (B, N, obs_dim), reward (B,), done (B,), info"""
        raise NotImplementedError

    @property
    def batch(self) -> int:
        raise NotImplementedError

    def make_replayable(self) -> bool:
        """Prepare for paired (common-random-number) rollouts; True if they are possible.

        True promises: for a fixed random stream, the noise that copy ``i`` sees during its first episode
        does not depend on the actions of any copy. The per-episode differences of two teams run on the same
        stream are then i.i.d. across copies, as the paired return certificate requires. It holds when every
        step draws the same number of random values, except in resets after a first episode. An environment
        that cannot promise this keeps the default, False, and is certified with ``paired=False``."""
        return False
