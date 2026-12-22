"""Geometric-time sampling of the discounted history occupancy.

For every independently generated episode we draw ``T ~ Geom(1-gamma)`` and keep
the single history ``tau_T`` together with the joint action taken there.  Draws
that fall past termination land in the absorbing state of the augmented history
MDP: both policies are inactive there, so their conditional TV is exactly zero.
We keep those samples (dropping them would bias the estimate of
``E_{d^pi}[TV]``) and record their fraction as a diagnostic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SampleSet:
    obs: np.ndarray          # (n, N, obs_dim) history sampled from d^pi0
    action: np.ndarray       # (n, N) joint action taken there
    absorbing: np.ndarray    # (n,) bool -- draw fell past termination
    prefix: list | None = None   # per-sample (T+1, N, obs_dim) for recurrent heads
    episode: np.ndarray | None = None  # episode id (for by-episode splits)
    ret: np.ndarray | None = None      # discounted return-to-go at tau_T
    t_draw: np.ndarray | None = None   # the drawn timestep
    ep_len: np.ndarray | None = None   # length of the episode it came from
    mask: np.ndarray | None = None     # (n, N, A) legal-action mask, or None
    """Environments with action masking (SMAC) forbid most actions at most
    histories. The mask is part of the *history*, so it has to be stored with
    the sample: the head is a linear map of ``h`` only once the mask is fixed,
    and the Fisher pullback is taken through the masked softmax. Masked actions
    have ``pi = 0`` and contribute nothing to ``diag pi - pi pi^T``, so the
    closed form is unchanged -- but it must see the *masked* distribution."""

    def __len__(self):
        return len(self.obs)

    def subset(self, idx):
        idx = np.asarray(idx)
        pick = lambda a: None if a is None else a[idx]
        return SampleSet(self.obs[idx], self.action[idx], self.absorbing[idx],
                         None if self.prefix is None else [self.prefix[i] for i in idx],
                         pick(self.episode), pick(self.ret), pick(self.t_draw),
                         pick(self.ep_len), pick(self.mask))

    @property
    def live(self):
        return ~self.absorbing


def collect(env, policy, n_episodes: int, device="cuda", seed=0,
            store_prefix=False, gate=None, max_env_steps=None):
    """Run ``pi^0`` and return ``n_episodes`` geometric-time samples."""
    gamma = env.spec.gamma
    B, N, D = env.batch, env.spec.n_agents, env.spec.obs_dim
    rng = np.random.default_rng(seed)
    env.rng = np.random.default_rng(seed + 7919)
    env.reset()
    obs = env._obs()
    reset_state = getattr(policy, 'reset_state', None)     # recurrent backbones start from a zero state
    if reset_state is not None:
        reset_state()
    has_mask = getattr(env, 'last_mask', None) is not None
    A = env.spec.n_actions
    buf_obs = [[] for _ in range(B)]
    buf_act = [[] for _ in range(B)]
    buf_rew = [[] for _ in range(B)]
    buf_msk = [[] for _ in range(B)]
    out_obs, out_act, out_abs, out_pre = [], [], [], []
    out_ret, out_t, out_len, out_msk = [], [], [], []
    gt = None if gate is None else torch.as_tensor(gate, dtype=torch.float32,
                                                   device=device)
    steps = 0
    limit = max_env_steps or (n_episodes * env.spec.max_steps // B + 10 * env.spec.max_steps)
    policy.eval()
    with torch.no_grad():
        while len(out_obs) < n_episodes and steps < limit:
            o = torch.as_tensor(obs, dtype=torch.float32, device=device)
            msk = None
            if has_mask:
                msk = np.asarray(env.last_mask, dtype=np.float32)
                policy.action_mask = torch.as_tensor(msk, device=device)
            logits = policy(o, gt)
            a = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
            for b in range(B):
                buf_obs[b].append(obs[b])
                buf_act[b].append(a[b])
                if has_mask:
                    buf_msk[b].append(msk[b])
            obs, r, d, _ = env.step(a)
            if reset_state is not None:
                reset_state(d)
            for b in range(B):
                buf_rew[b].append(r[b])
            steps += 1
            for b in np.where(d)[0]:
                if len(out_obs) >= n_episodes:
                    break
                T = len(buf_obs[b])
                t_draw = rng.geometric(1.0 - gamma) - 1        # Geom on {0,1,...}
                rw = np.asarray(buf_rew[b], dtype=np.float64)
                if t_draw < T:
                    out_obs.append(buf_obs[b][t_draw])
                    out_act.append(buf_act[b][t_draw])
                    out_abs.append(False)
                    if has_mask:
                        out_msk.append(buf_msk[b][t_draw])
                    out_pre.append(np.stack(buf_obs[b][: t_draw + 1])
                                   if store_prefix else None)
                    tail = rw[t_draw:]
                    out_ret.append(float((tail * gamma ** np.arange(len(tail))).sum()))
                else:
                    out_obs.append(np.zeros((N, D), dtype=np.float32))
                    out_act.append(np.zeros(N, dtype=np.int64))
                    out_abs.append(True)
                    out_pre.append(None)
                    out_ret.append(0.0)
                    if has_mask:
                        out_msk.append(np.ones((N, A), dtype=np.float32))
                out_t.append(int(t_draw))
                out_len.append(int(T))
                buf_obs[b] = []
                buf_act[b] = []
                buf_rew[b] = []
                buf_msk[b] = []
    policy.train()
    n = len(out_obs)
    return SampleSet(np.stack(out_obs).astype(np.float32),
                     np.stack(out_act).astype(np.int64),
                     np.array(out_abs, dtype=bool),
                     out_pre if store_prefix else None,
                     np.arange(n), np.array(out_ret, dtype=np.float64),
                     np.array(out_t, dtype=np.int64),
                     np.array(out_len, dtype=np.int64),
                     (np.stack(out_msk).astype(np.float32)
                      if has_mask and out_msk else None))


def split_by_episode(S: SampleSet, frac=0.5, seed=0):
    """Disjoint search / certification splits, by episode."""
    rng = np.random.default_rng(seed)
    n = len(S)
    perm = rng.permutation(n)
    k = int(round(frac * n))
    return S.subset(perm[:k]), S.subset(perm[k:])
