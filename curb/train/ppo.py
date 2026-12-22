"""MAPPO-style trainer for the communication backbones.

Parameter sharing across agents, a centralised value function on the joint
observation, per-agent clipped ratios with a shared advantage.  Nothing here is
part of CURB -- it exists only to produce the frozen policies that CURB then
adapts.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    rollout: int = 32
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    clip: float = 0.2
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    gae_lambda: float = 0.95
    updates: int = 3000
    log_every: int = 100
    ent_final: float | None = None
    device: str = "cuda"
    value_norm: bool = False
    """Normalise the critic's target by a running estimate of the return's
    scale. Off by default so every environment trained before this existed is
    unaffected; on for SMAC, whose shaped reward runs to ~20 per episode and
    whose critic otherwise spends most of training catching up with the scale
    rather than learning the shape."""


class _RunningNorm:
    """Running mean/variance of the return, for critic-target normalisation."""

    def __init__(self):
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        bm, bv, bc = x.mean(), x.var(), x.size
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        m_a = self.var * self.count
        m_b = bv * bc
        self.var = (m_a + m_b + d * d * self.count * bc / tot) / tot
        self.count = tot

    @property
    def std(self):
        return float(np.sqrt(max(self.var, 1e-8)))

    def norm(self, x):
        return (x - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean


def evaluate(env, policy, n_steps=2000, g=None, device="cuda",
             greedy=False, seed=None, count_bandwidth=False):
    """Undiscounted per-episode return and task metric under gate ``g``."""
    policy.eval()
    if seed is not None:
        env.rng = np.random.default_rng(seed)
        env.reset()
        if hasattr(policy, 'reset_state'):
            policy.reset_state()                      # a fresh rollout starts from a zero recurrent state
    obs = env._obs()
    B = env.batch
    ep_r = np.zeros(B)
    ep_m = np.zeros(B)
    rets, mets, lens = [], [], []
    cur_len = np.zeros(B)
    if count_bandwidth:
        policy.count_bandwidth(True)
    gt = None if g is None else torch.as_tensor(g, dtype=torch.float32, device=device)
    ev_mask = getattr(env, 'last_mask', None) is not None
    prev_mask = getattr(policy, 'action_mask', None)
    policy.action_mask = None
    with torch.no_grad():
        for _ in range(n_steps):
            o = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if ev_mask:
                policy.action_mask = torch.as_tensor(
                    np.asarray(env.last_mask, dtype=np.float32), device=device)
            logits = policy(o, gt)
            if greedy:
                a = logits.argmax(-1)
            else:
                a = torch.distributions.Categorical(logits=logits).sample()
            obs, r, d, info = env.step(a.cpu().numpy())
            if hasattr(policy, 'reset_state'):
                policy.reset_state(d)
            ep_r += r
            ep_m += info.get("success", r)
            cur_len += 1
            if d.any():
                rets.extend(ep_r[d].tolist())
                mets.extend(ep_m[d].tolist())
                lens.extend(cur_len[d].tolist())
                ep_r[d] = 0.0
                ep_m[d] = 0.0
                cur_len[d] = 0
    if count_bandwidth:
        policy.count_bandwidth(False)
    policy.action_mask = prev_mask
    policy.train()
    return dict(ret=float(np.mean(rets)) if rets else 0.0,
                metric=float(np.mean(mets)) if mets else 0.0,
                ep_len=float(np.mean(lens)) if lens else 0.0,
                n_episodes=len(rets))


def train(env, policy, cfg: PPOConfig, log=print, eval_env=None,
          gate_sampler=None, aux_loss=None, eval_gate=None):
    """``gate_sampler(batch)`` returns an (N,N) or (B,N,N) gate used while
    collecting *and* while computing the update (train-time bandwidth
    mechanisms); ``aux_loss(policy, obs)`` adds a regulariser."""
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    policy.to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    B, N = env.batch, env.spec.n_agents
    gamma = env.spec.gamma
    obs = env._obs()
    t0 = time.time()
    history = []
    vnorm = _RunningNorm() if cfg.value_norm else None
    for upd in range(1, cfg.updates + 1):
        ent_c = cfg.ent_coef if cfg.ent_final is None else \
            cfg.ent_coef + (cfg.ent_final - cfg.ent_coef) * (upd / cfg.updates)
        OB = np.zeros((cfg.rollout, B, N, env.spec.obs_dim), dtype=np.float32)
        AC = np.zeros((cfg.rollout, B, N), dtype=np.int64)
        LP = np.zeros((cfg.rollout, B, N), dtype=np.float32)
        RW = np.zeros((cfg.rollout, B), dtype=np.float32)
        DN = np.zeros((cfg.rollout, B), dtype=np.float32)
        VL = np.zeros((cfg.rollout + 1, B), dtype=np.float32)
        # action-masked environments (SMAC): the mask belongs to the history, so
        # it is recorded with the transition and re-applied in the update, or
        # the ratio would be computed against a different action space
        has_mask = getattr(env, 'last_mask', None) is not None
        MK = (np.ones((cfg.rollout, B, env.spec.n_agents, env.spec.n_actions),
                      dtype=np.float32) if has_mask else None)
        with torch.no_grad():
            gt = None if gate_sampler is None else gate_sampler(B)
            GT = None if gt is None else torch.as_tensor(gt, dtype=torch.float32,
                                                         device=dev)
            for t in range(cfg.rollout):
                o = torch.as_tensor(obs, dtype=torch.float32, device=dev)
                if has_mask:
                    MK[t] = np.asarray(env.last_mask, dtype=np.float32)
                    policy.action_mask = torch.as_tensor(MK[t], device=dev)
                logits = policy(o, GT)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                OB[t] = obs
                AC[t] = a.cpu().numpy()
                LP[t] = dist.log_prob(a).cpu().numpy()
                VL[t] = policy.value(o).cpu().numpy()
                if vnorm is not None:
                    VL[t] = vnorm.denorm(VL[t])
                obs, r, d, _ = env.step(AC[t])
                RW[t] = r
                DN[t] = d
                if hasattr(policy, 'reset_state'):
                    policy.reset_state(d)          # recurrent backbones
            VL[cfg.rollout] = policy.value(
                torch.as_tensor(obs, dtype=torch.float32, device=dev)).cpu().numpy()

        adv = np.zeros((cfg.rollout, B), dtype=np.float32)
        last = np.zeros(B, dtype=np.float32)
        for t in reversed(range(cfg.rollout)):
            nonterm = 1.0 - DN[t]
            delta = RW[t] + gamma * VL[t + 1] * nonterm - VL[t]
            last = delta + gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + VL[:cfg.rollout]

        # A large rollout (tj_hard: 1.1 GB) stays in host memory and moves one
        # minibatch at a time: the GPU on this machine is shared, and copying
        # the whole buffer is what made the first tj_hard/pp_hard runs die of
        # CUDA OOM. Same arithmetic either way; every
        # environment below the threshold takes the unchanged path.
        big = OB.nbytes > 256e6
        ob = torch.as_tensor(OB.reshape(-1, N, env.spec.obs_dim),
                             device='cpu' if big else dev)
        ac = torch.as_tensor(AC.reshape(-1, N), device=dev)
        lp = torch.as_tensor(LP.reshape(-1, N), device=dev)
        mk = (torch.as_tensor(MK.reshape(-1, N, env.spec.n_actions), device=dev)
              if MK is not None else None)
        ad = torch.as_tensor(adv.reshape(-1), device=dev)
        rt = torch.as_tensor(ret.reshape(-1), device=dev)
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        if vnorm is not None:
            # the critic learns the *normalised* return; GAE above already used
            # de-normalised values, so the two stay on the same scale
            vnorm.update(ret.reshape(-1))
            rt = torch.as_tensor(vnorm.norm(ret.reshape(-1)).astype(np.float32),
                                 device=dev)

        n = ob.shape[0]
        mb = max(1, n // cfg.minibatches)
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=dev)
            for s in range(0, n, mb):
                idx = perm[s:s + mb]
                o_mb = ob[idx.cpu()].to(dev) if big else ob[idx]
                if mk is not None:
                    policy.action_mask = mk[idx]
                logits = policy(o_mb, GT)
                dist = torch.distributions.Categorical(logits=logits)
                nlp = dist.log_prob(ac[idx])
                ratio = torch.exp(nlp - lp[idx])
                a_ = ad[idx].unsqueeze(-1)
                l1 = ratio * a_
                l2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_
                obj = torch.min(l1, l2)
                ent_t = dist.entropy()
                if mk is not None:
                    # Death masking. A dead SMAC unit has exactly one legal
                    # action (no-op), so its log-prob is deterministic and its
                    # advantage is pure noise; averaging it in dilutes the
                    # gradient by however many units happen to be dead, which on
                    # MMM2 late in an episode is most of them.
                    alive = (mk[idx].sum(-1) > 1).float()
                    denom = alive.sum().clamp(min=1.0)
                    pg = -(obj * alive).sum() / denom
                    ent = (ent_t * alive).sum() / denom
                else:
                    pg = -obj.mean()
                    ent = ent_t.mean()
                v = policy.value(o_mb)
                vf = 0.5 * ((v - rt[idx]) ** 2).mean()
                loss = pg + cfg.vf_coef * vf - ent_c * ent
                if aux_loss is not None:
                    loss = loss + aux_loss(policy, o_mb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                opt.step()

        policy.action_mask = None   # never let a minibatch mask outlive the update
        if upd % cfg.log_every == 0 or upd == cfg.updates:
            ev = evaluate(eval_env or env, policy, n_steps=400, device=str(dev),
                          g=eval_gate)
            history.append((upd, ev["ret"], ev["metric"]))
            log(f"upd {upd:5d} | ret {ev['ret']:.3f} | metric {ev['metric']:.3f} "
                f"| ent {ent.item():.3f} | {time.time()-t0:.0f}s")
    return history
