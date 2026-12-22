"""Train and freeze one communicating team policy (PPO), as used by CURB.

    python scripts/train_policy.py --env hallway_ov --backbone tarmac --seed 0
    python scripts/train_policy.py --env lbf --backbone ic3net --seed 1 --updates 300   # quicker, weaker
    python scripts/train_policy.py --env lbf --backbone magic2     # two rounds of message passing
    python scripts/train_policy.py --env lbf --backbone rtarmac    # recurrent communication (PPO through time)

Writes <CURB_ROOT>/checkpoints/<env>/<backbone>_s<seed>.pt (+ .json metadata), the file
`curb.stage0.common.load_frozen` reads. Training hyper-parameters per environment are in
`curb/config.py` (`ENVS[...]`); Hallway-ov takes ~5-10 min on a laptop CPU.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from curb.backbones import build  # noqa: E402
from curb.config import BACKBONE_KW, make_env, ppo_config  # noqa: E402
from curb.io import save_policy  # noqa: E402
from curb.stage0.common import ckpt_path  # noqa: E402
from curb.train.ppo import evaluate, train  # noqa: E402
from curb.train.ppo_rec import train_rec  # noqa: E402


def run(env_name, backbone, seed, updates=None, device='cpu', force=False):
    path = ckpt_path(env_name, backbone, seed)
    if os.path.exists(path) and not force:
        print(f'exists: {path} (use --force to retrain)')
        return path
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = make_env(env_name, seed=seed)
    ev = make_env(env_name, seed=100000 + seed)
    kw = dict(BACKBONE_KW[backbone])
    pol = build(backbone, obs_dim=env.spec.obs_dim, n_agents=env.spec.n_agents,
                n_actions=env.spec.n_actions, head='linear', **kw)
    if backbone in ('magic', 'magic2'):
        pol.hard = False                     # soft scheduler while training
    cfg = ppo_config(env_name, log_every=100, device=device)
    if updates:
        cfg.updates = updates
    rec = bool(getattr(pol, 'recurrent', False))
    t0 = time.time()
    hist = (train_rec if rec else train)(env, pol, cfg, eval_env=ev, log=print)
    if backbone in ('magic', 'magic2'):
        pol.hard = True                      # freeze the scheduler to arg-max

    def fresh():                             # a recurrent policy starts whole episodes from a zero state
        if rec:
            ev.reset()
            pol.reset_state()
    fresh()
    full = evaluate(ev, pol, n_steps=2000, device=device)
    N = env.spec.n_agents
    fresh()
    none = evaluate(ev, pol, n_steps=2000, device=device, g=np.zeros((N, N), dtype=np.float32))
    # policy entropy averaged over an on-policy rollout: the regime rule (curb.select) reads it
    fresh()
    Hs = []
    with torch.no_grad():
        o = ev._obs()
        for _ in range(200):
            lg = pol(torch.as_tensor(o, dtype=torch.float32, device=device))
            p = torch.softmax(lg, -1)
            Hs.append(float(-(p * torch.log(p + 1e-12)).sum(-1).mean()))
            o, _, d, _ = ev.step(torch.distributions.Categorical(logits=lg).sample().cpu().numpy())
            if rec:
                pol.reset_state(d)
    if rec:
        pol.reset_state()
    meta = dict(env=env_name, backbone=backbone, seed=seed, head='linear', entropy=float(np.mean(Hs)),
                obs_dim=env.spec.obs_dim, n_agents=N, n_actions=env.spec.n_actions,
                backbone_kw=kw, gamma=env.spec.gamma, r_max=env.spec.r_max,
                full=full, nocomm=none, updates=cfg.updates,
                train_seconds=time.time() - t0, history=hist)
    save_policy(path, pol, meta)
    print(f'saved {path}: full communication {full["metric"]:.3f}, no communication '
          f'{none["metric"]:.3f} ({time.time() - t0:.0f}s)')
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', default='hallway_ov')
    ap.add_argument('--backbone', default='tarmac', choices=['tarmac', 'ic3net', 'magic', 'magic2', 'rtarmac'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--updates', type=int, default=None, help='override the PPO update budget')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    run(a.env, a.backbone, a.seed, a.updates, a.device, a.force)
