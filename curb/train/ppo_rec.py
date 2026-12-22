"""PPO with backpropagation through time for recurrent communication backbones.

``curb.train.ppo.train`` updates on shuffled single steps that restart from a zero state, so it does not
train a recurrence. This trainer keeps everything else of that loop (parameter sharing,
centralised critic on the joint observation, GAE, clipped ratios with a shared advantage, entropy
schedule) and changes only what the recurrence needs:

* the rollout carries the recurrent state and the previous aggregate explicitly (``policy.step``), resets
  them where an episode ends, and stores the pair at the first step of the rollout;
* a minibatch is a set of environment copies; the update replays the whole stored rollout of those copies
  from the stored initial pair, resetting at the stored episode ends, and backpropagates through it.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .ppo import PPOConfig, evaluate

__all__ = ['train_rec', 'unroll']


def unroll(policy, obs, done, state, cprev, g=None):
    """Logits (T, B, N, A) of a stored rollout, replayed from ``(state, cprev)`` with resets at ``done``."""
    out = []
    for t in range(obs.shape[0]):
        lg, state, _, _, cprev = policy.step(obs[t], state, g, cprev)
        out.append(lg)
        keep = (1.0 - done[t]).view(-1, 1, 1)
        state, cprev = state * keep, cprev * keep
    return torch.stack(out), state, cprev


def train_rec(env, policy, cfg: PPOConfig, log=print, eval_env=None):
    dev = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    policy.to(dev)
    assert getattr(env, 'last_mask', None) is None, 'train_rec: action masks are not supported'
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    B, N, D = env.batch, env.spec.n_agents, env.spec.obs_dim
    T = cfg.rollout
    gamma = env.spec.gamma
    obs = env._obs()
    state = torch.zeros(B, N, policy.d_e, device=dev)
    cprev = torch.zeros(B, N, policy.d_m, device=dev)
    t0 = time.time()
    history = []
    for upd in range(1, cfg.updates + 1):
        ent_c = cfg.ent_coef if cfg.ent_final is None else \
            cfg.ent_coef + (cfg.ent_final - cfg.ent_coef) * (upd / cfg.updates)
        OB = np.zeros((T, B, N, D), dtype=np.float32)
        AC = np.zeros((T, B, N), dtype=np.int64)
        LP = np.zeros((T, B, N), dtype=np.float32)
        RW = np.zeros((T, B), dtype=np.float32)
        DN = np.zeros((T, B), dtype=np.float32)
        VL = np.zeros((T + 1, B), dtype=np.float32)
        S0, C0 = state.clone(), cprev.clone()
        with torch.no_grad():
            for t in range(T):
                o = torch.as_tensor(obs, dtype=torch.float32, device=dev)
                logits, state, _, _, cprev = policy.step(o, state, None, cprev)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                OB[t] = obs
                AC[t] = a.cpu().numpy()
                LP[t] = dist.log_prob(a).cpu().numpy()
                VL[t] = policy.value(o).cpu().numpy()
                obs, r, d, _ = env.step(AC[t])
                RW[t] = r
                DN[t] = d
                keep = torch.as_tensor(1.0 - DN[t], device=dev).view(-1, 1, 1)
                state, cprev = state * keep, cprev * keep
            VL[T] = policy.value(torch.as_tensor(obs, dtype=torch.float32, device=dev)).cpu().numpy()
        adv = np.zeros((T, B), dtype=np.float32)
        last = np.zeros(B, dtype=np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - DN[t]
            delta = RW[t] + gamma * VL[t + 1] * nonterm - VL[t]
            last = delta + gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + VL[:T]
        ob = torch.as_tensor(OB, device=dev)
        ac = torch.as_tensor(AC, device=dev)
        lp = torch.as_tensor(LP, device=dev)
        dn = torch.as_tensor(DN, device=dev)
        ad = torch.as_tensor(adv, device=dev)
        rt = torch.as_tensor(ret, device=dev)
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        mb = max(1, B // cfg.minibatches)
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=dev)
            for s in range(0, B, mb):
                idx = perm[s:s + mb]
                logits, _, _ = unroll(policy, ob[:, idx], dn[:, idx], S0[idx], C0[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(ac[:, idx]) - lp[:, idx])
                a_ = ad[:, idx].unsqueeze(-1)
                obj = torch.min(ratio * a_, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_)
                pg = -obj.mean()
                ent = dist.entropy().mean()
                v = policy.value(ob[:, idx].reshape(-1, N, D))
                vf = 0.5 * ((v - rt[:, idx].reshape(-1)) ** 2).mean()
                loss = pg + cfg.vf_coef * vf - ent_c * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                opt.step()
        if upd % cfg.log_every == 0 or upd == cfg.updates:
            ee = eval_env or env
            if eval_env is not None:
                ee.reset()
            policy.reset_state()
            ev = evaluate(ee, policy, n_steps=400, device=str(dev))
            if eval_env is None:                      # the training env was stepped: restart its episodes
                env.reset()
                obs = env._obs()
                state.zero_()
                cprev.zero_()
            history.append((upd, ev['ret'], ev['metric']))
            log(f"upd {upd:5d} | ret {ev['ret']:.3f} | metric {ev['metric']:.3f} "
                f"| ent {ent.item():.3f} | {time.time()-t0:.0f}s")
    policy.reset_state()
    return history
