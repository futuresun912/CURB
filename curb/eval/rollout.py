"""Evaluation-only environment rollouts.

Kept in its own module by design: ground-truth ``R_S`` and the behavioural
oracles need to *execute* modified configurations, and nothing in path
construction or certification is allowed to call into here.
"""
from __future__ import annotations

import numpy as np
import torch

from ..train.ppo import evaluate

__all__ = ["return_of_gate", "return_loss", "bandwidth_of_gate",
           "evaluate_multi", "evaluate_schedule"]


def return_of_gate(env, policy, g_matrix, n_steps=2000, device="cuda",
                   seed=None, reps=1):
    """Undiscounted episode return / task metric under a gate setting."""
    outs = []
    for r in range(reps):
        outs.append(evaluate(env, policy, n_steps=n_steps, g=g_matrix,
                             device=device,
                             seed=None if seed is None else seed + 1000 * r))
    ret = np.array([o["ret"] for o in outs])
    met = np.array([o["metric"] for o in outs])
    return dict(ret=float(ret.mean()), ret_std=float(ret.std(ddof=1)) if reps > 1 else 0.0,
                metric=float(met.mean()),
                metric_std=float(met.std(ddof=1)) if reps > 1 else 0.0,
                n_episodes=int(sum(o["n_episodes"] for o in outs)), reps=reps,
                ret_reps=ret.tolist(), metric_reps=met.tolist())


def discounted_return_of_gate(env, policy, g_matrix, n_episodes=2000,
                              device="cuda", seed=0):
    """Monte-Carlo estimate of ``J(pi^g)`` -- the *discounted* objective the
    certificate bounds -- with a per-episode CI."""
    gamma = env.spec.gamma
    B = env.batch
    env.rng = np.random.default_rng(seed)
    env.reset()
    obs = env._obs()
    gt = None if g_matrix is None else torch.as_tensor(
        np.asarray(g_matrix), dtype=torch.float32, device=device)
    acc = np.zeros(B)
    disc = np.ones(B)
    out = []
    policy.eval()
    with torch.no_grad():
        while len(out) < n_episodes:
            o = torch.as_tensor(obs, dtype=torch.float32, device=device)
            logits = policy(o, gt)
            a = torch.distributions.Categorical(logits=logits).sample()
            obs, r, d, _ = env.step(a.cpu().numpy())
            acc += disc * r
            disc *= gamma
            if d.any():
                out.extend(acc[d].tolist())
                acc[d] = 0.0
                disc[d] = 1.0
    policy.train()
    x = np.array(out[:n_episodes])
    return dict(J=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))),
                n=len(x))


def bandwidth_of_gate(env, policy, g_matrix, n_steps=500, device="cuda", seed=0):
    """Instrumented message count under a gate setting (S0.1h)."""
    policy.count_bandwidth(True)
    evaluate(env, policy, n_steps=n_steps, g=g_matrix, device=device, seed=seed)
    c = policy.counter
    out = dict(messages=c.messages, steps=c.steps,
               msgs_per_step=c.messages / max(c.steps, 1),
               per_channel=dict(c.per_channel))
    policy.count_bandwidth(False)
    return out


# ---------------------------------------------------------------------------
# batched evaluation of many gate settings at once
# ---------------------------------------------------------------------------
def _mask_ctx(env, policy):
    """Whether this environment masks actions, and the policy's prior setting.

    SMAC forbids most actions at most timesteps. ``train.ppo.evaluate`` installs
    ``env.last_mask`` on the policy every step; these batched rollouts did not,
    so the policy sampled unavailable actions and ``SMACEnv.step`` silently
    substituted a legal one -- the *executed* policy was then not the policy
    being evaluated. Nothing was reported from that path (the SMAC e1 runs used
    ``--no_return``), and it is fixed here before anything is.
    """
    ev = getattr(env, 'last_mask', None) is not None
    return ev, getattr(policy, 'action_mask', None)


def _install_mask(env, policy, on, device):
    if on:
        policy.action_mask = torch.as_tensor(
            np.asarray(env.last_mask, dtype=np.float32), device=device)


def evaluate_schedule(env, policy, schedules, n_steps=1500, device='cuda',
                      seed=0, gamma=None, vschedules=None):
    """Evaluate gate settings that **change during the episode**.

    ``schedules[k]`` is a list of ``(t_frac, g)`` pairs: from step
    ``t_frac * episode_length`` onward, arm ``k`` uses gate ``g``. This is the
    operating mode the introduction motivates -- a budget revealed late and
    changing at runtime -- and it is the one axis a retrained system cannot
    serve at all, since it would need one model per budget resident at once.

    Switching is a gate write. The policy is untouched, so the cost of a switch
    is the cost of writing ``|E|`` floats.
    """
    K = len(schedules)
    B = env.batch
    N = env.spec.n_agents
    gam = env.spec.gamma if gamma is None else gamma
    owner = np.array_split(np.arange(B), K)
    own = np.zeros(B, dtype=np.int64)
    for k, sl in enumerate(owner):
        own[sl] = k
    env.rng = np.random.default_rng(seed)
    env.reset()
    obs = env._obs()
    ep_r = np.zeros(B); ep_m = np.zeros(B); ep_d = np.zeros(B)
    disc = np.ones(B)
    t_in_ep = np.zeros(B, dtype=np.int64)
    L = int(getattr(env.spec, 'max_steps', 0) or 1)
    acc = [dict(ret=[], met=[], J=[]) for _ in range(K)]
    # pre-render each schedule's gate matrices once
    mats = []
    for sch in schedules:
        mats.append([(float(t), np.ones((N, N), dtype=np.float32)
                      if g is None else np.asarray(g, dtype=np.float32))
                     for t, g in sorted(sch, key=lambda x: x[0])])
    vmats = None
    if vschedules is not None:
        vmats = []
        for sch in vschedules:
            vmats.append([(float(t), None if g is None
                           else np.asarray(g, dtype=np.float32))
                          for t, g in sorted(sch, key=lambda x: x[0])])
    G = np.zeros((B, N, N), dtype=np.float32)
    Vt = None
    VV = None
    if vmats is not None and any(v is not None for sch in vmats for _, v in sch):
        Vdim = next(v.shape[-1] for sch in vmats for _, v in sch if v is not None)
        VV = np.zeros((B, N, Vdim), dtype=np.float32)
    policy.eval()
    if hasattr(policy, 'reset_state'):
        policy.reset_state()
    ev_mask, prev_mask = _mask_ctx(env, policy)
    policy.action_mask = None
    with torch.no_grad():
        for _ in range(n_steps):
            frac = t_in_ep / max(L, 1)
            for k, sl in enumerate(owner):
                f = frac[sl]
                for t0, g in mats[k]:                  # last matching entry wins
                    G[sl[f >= t0]] = g
                if VV is not None:
                    for t0, v in vmats[k]:
                        if v is not None:
                            VV[sl[f >= t0]] = v
            Gt = torch.as_tensor(G, device=device)
            if VV is not None:
                Vt = torch.as_tensor(VV, device=device)
            o = torch.as_tensor(obs, dtype=torch.float32, device=device)
            _install_mask(env, policy, ev_mask, device)
            logits = policy(o, Gt, Vt)
            a = torch.distributions.Categorical(logits=logits).sample()
            obs, r, d, info = env.step(a.cpu().numpy())
            if hasattr(policy, 'reset_state'):
                policy.reset_state(d)
            ep_r += r
            ep_m += info.get('success', r)
            ep_d += disc * r
            disc *= gam
            t_in_ep += 1
            if d.any():
                for b in np.where(d)[0]:
                    k = own[b]
                    acc[k]['ret'].append(ep_r[b])
                    acc[k]['met'].append(ep_m[b])
                    acc[k]['J'].append(ep_d[b])
                ep_r[d] = 0.0; ep_m[d] = 0.0; ep_d[d] = 0.0
                disc[d] = 1.0; t_in_ep[d] = 0
    policy.action_mask = prev_mask
    policy.train()
    out = []
    for k in range(K):
        ret = np.array(acc[k]['ret']); met = np.array(acc[k]['met'])
        J = np.array(acc[k]['J'])
        n = max(len(ret), 1)
        out.append(dict(ret=float(ret.mean()) if len(ret) else 0.0,
                        metric=float(met.mean()) if len(met) else 0.0,
                        metric_se=float(met.std(ddof=1) / np.sqrt(n)) if len(met) > 1 else 0.0,
                        J=float(J.mean()) if len(J) else 0.0,
                        J_se=float(J.std(ddof=1) / np.sqrt(n)) if len(J) > 1 else 0.0,
                        n_episodes=int(len(ret))))
    return out


def evaluate_multi(env, policy, gate_list, n_steps=1500, device='cuda',
                   seed=0, gamma=None, max_per_pass=None, vgate_list=None,
                   drop_p=0.0, episodes=False):
    """Evaluate ``K`` gate settings in a single rollout.

    The environment already runs ``B`` independent copies; we assign gate ``k``
    to a contiguous slice of them, so ``K`` operating points cost one rollout
    instead of ``K``.  Returns per-gate undiscounted return, task metric and
    discounted return, each with a standard error.
    """
    K = len(gate_list)
    B = env.batch
    cap = max_per_pass or B
    if K > cap:
        out = []
        for s0 in range(0, K, cap):
            vg = None if vgate_list is None else vgate_list[s0:s0 + cap]
            out += evaluate_multi(env, policy, gate_list[s0:s0 + cap], n_steps,
                                  device, seed + s0, gamma, cap, vg, drop_p, episodes)
        return out
    N = env.spec.n_agents
    gam = env.spec.gamma if gamma is None else gamma
    owner = np.array_split(np.arange(B), K)
    G = np.zeros((B, N, N), dtype=np.float32)
    own = np.zeros(B, dtype=np.int64)
    for k, sl in enumerate(owner):
        g = gate_list[k]
        G[sl] = np.ones((N, N), dtype=np.float32) if g is None else np.asarray(g)
        own[sl] = k
    Gt = torch.as_tensor(G, device=device)
    Vt = None
    if vgate_list is not None and any(v is not None for v in vgate_list):
        V = next(v for v in vgate_list if v is not None).shape[-1]
        VV = np.zeros((B, N, V), dtype=np.float32)
        for k, sl in enumerate(owner):
            if vgate_list[k] is not None:
                VV[sl] = np.asarray(vgate_list[k])
        Vt = torch.as_tensor(VV, device=device)
    env.rng = np.random.default_rng(seed)
    env.reset()
    obs = env._obs()
    ep_r = np.zeros(B); ep_m = np.zeros(B); ep_d = np.zeros(B)
    disc = np.ones(B)
    acc = [dict(ret=[], met=[], J=[]) for _ in range(K)]
    policy.eval()
    if hasattr(policy, 'reset_state'):
        policy.reset_state()                      # recurrent backbones start every rollout from zero
    ev_mask, prev_mask = _mask_ctx(env, policy)
    policy.action_mask = None
    # Lossy channels: every transmitted message is lost independently
    # with probability ``drop_p`` at every step (the virtual coordinates are
    # computed on board and are never lost)
    drop_gen = (torch.Generator(device=device).manual_seed(seed + 777)
                if drop_p else None)
    with torch.no_grad():
        for _ in range(n_steps):
            o = torch.as_tensor(obs, dtype=torch.float32, device=device)
            _install_mask(env, policy, ev_mask, device)
            G_step = Gt
            if drop_p:
                keep = torch.rand(Gt.shape, generator=drop_gen, device=Gt.device)
                G_step = Gt * (keep >= drop_p).to(Gt.dtype)
            logits = policy(o, G_step, Vt)
            a = torch.distributions.Categorical(logits=logits).sample()
            obs, r, d, info = env.step(a.cpu().numpy())
            if hasattr(policy, 'reset_state'):
                policy.reset_state(d)
            ep_r += r
            ep_m += info.get('success', r)
            ep_d += disc * r
            disc *= gam
            if d.any():
                for b in np.where(d)[0]:
                    k = own[b]
                    acc[k]['ret'].append(ep_r[b])
                    acc[k]['met'].append(ep_m[b])
                    acc[k]['J'].append(ep_d[b])
                ep_r[d] = 0.0; ep_m[d] = 0.0; ep_d[d] = 0.0; disc[d] = 1.0
    policy.action_mask = prev_mask
    policy.train()
    out = []
    for k in range(K):
        ret = np.array(acc[k]['ret']); met = np.array(acc[k]['met'])
        J = np.array(acc[k]['J'])
        n = max(len(ret), 1)
        out.append(dict(ret=float(ret.mean()) if len(ret) else 0.0,
                        metric=float(met.mean()) if len(met) else 0.0,
                        metric_se=float(met.std(ddof=1) / np.sqrt(n)) if len(met) > 1 else 0.0,
                        J=float(J.mean()) if len(J) else 0.0,
                        J_se=float(J.std(ddof=1) / np.sqrt(n)) if len(J) > 1 else 0.0,
                        n_episodes=int(len(ret))))
        if episodes:                     # per-episode discounted returns
            out[-1]['J_list'] = J.tolist()
    return out
