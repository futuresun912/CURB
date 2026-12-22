"""Small-scale CURB demo: prune the communication of a frozen team, certify it, evaluate it.

    python scripts/demo.py                       # pretrained Hallway-ov / TarMAC policy, CPU, ~1 min
    python scripts/demo.py --env hallway6 --episodes 4000 --steps 1500

Pipeline (one frozen policy, no retraining):
  1. collect stored trajectories of the frozen team and split them into a search split and a
     disjoint certification split (`Instance`)
  2. static baselines on the search split -- SparseGPT-style reconstruction, the diagonal-Fisher
     score, random order -- each on both action types, combined per budget by C2
  3. CURB (`curb.method.run_curb`): regime rule (score, temperature), V-rule (virtual basis),
     greedy path with the closed-form Schur repair at every step, TV refinement of each operating
     point, C2 choice of the action type -- zero candidate evaluations
     CURB+ (`curb.method.run_curb_plus`): the same, with the receiver's learned prediction of its
     aggregate in the repair span when it beats the fixed basis on held-out search data
  4. one certificate for the whole family (empirical-Bernstein bound on the behavioural TV on the
     certification split, union bound over every gate, implied bound on the return loss)
  5. evaluate every gate by rollouts of the frozen team; print the share of the communication
     benefit kept at each budget, the frontier AUC, and whether each realised return loss lies
     under its certificate

The paper's experiments use the same code at 20 000 stored episodes and longer rollouts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from curb.method import GRID, baseline_points, run_curb, run_curb_plus, set_virtual_basis  # noqa: E402
from curb.certify import certify_operating_points  # noqa: E402
from curb.select import select_config  # noqa: E402
from curb.stage0.common import CERT, SEARCH, Instance, ckpt_path  # noqa: E402

BUDGETS = GRID                                   # fraction of channels kept (beta)


def auc(betas, shares):
    """Area under the share-vs-budget frontier on [0, 1] (trapezoid)."""
    b = np.asarray(betas, float)
    s = np.asarray(shares, float)
    o = np.argsort(b)
    b, s = b[o], s[o]
    return float(np.sum((b[1:] - b[:-1]) * (s[1:] + s[:-1]) / 2.0))   # trapezoid (any numpy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', default='hallway_ov')
    ap.add_argument('--backbone', default='tarmac', choices=['tarmac', 'ic3net', 'magic'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes', type=int, default=6000, help='stored episodes (split 50/50)')
    ap.add_argument('--steps', type=int, default=1500, help='rollout steps per evaluation')
    ap.add_argument('--refine_iters', type=int, default=150, help='TV-refinement Adam steps')
    ap.add_argument('--eta', type=float, default=0.05, help='certificate failure probability')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(HERE), 'demo_results.json'))
    a = ap.parse_args()

    if not os.path.exists(ckpt_path(a.env, a.backbone, a.seed)):
        sys.exit(f'No checkpoint at {ckpt_path(a.env, a.backbone, a.seed)}.\n'
                 f'Train one first:  python scripts/train_policy.py --env {a.env} '
                 f'--backbone {a.backbone} --seed {a.seed}')
    torch.manual_seed(1234)
    np.random.seed(1234)
    t0 = time.time()

    # 1. the frozen team and its two disjoint splits -----------------------------------------
    inst = Instance(a.env, a.backbone, a.seed, n_episodes=a.episodes, device=a.device, virtual=2)
    n_real = len(inst.chan.real)
    print(f'[1] {inst.name}: {n_real} directed channels; {len(inst.S_sea)} search / '
          f'{len(inst.S_cert)} certification histories ({time.time() - t0:.0f}s)')

    # 2. static baselines on the search split (C2 views, V = 2, scored at the selected T*) ---
    tb = time.time()
    cfg0 = select_config(inst, SEARCH)
    inst.temperature = float(cfg0['temperature'])
    base = {lab: baseline_points(inst, key, seed=a.seed)
            for lab, key in (('SparseGPT-style', 'sparsegpt'), ('diagonal Fisher', 'diag_fisher'),
                             ('random', 'random'))}
    X_base = {lab: [inst.X_values(p['g'], CERT) for p in pts] for lab, pts in base.items()}
    ref = inst.eval_reference(n_steps=a.steps)
    ev_base = {lab: inst.eval_gates([p['g'] for p in pts], n_steps=a.steps) for lab, pts in base.items()}
    print(f'[2] baselines: SparseGPT-style, diagonal Fisher, random ({time.time() - tb:.1f}s)')

    # 3. CURB: regime rule, V-rule, path + closed-form repair, TV refinement, C2 -----------------
    tc = time.time()
    out = run_curb(inst, seed=a.seed, repair_iters=a.refine_iters)
    cfg, V = out['config'], out['V_star']
    print(f"[3] CURB: regime={cfg['regime']} (entropy {cfg['entropy']:.3f}) -> score={cfg['score']}, "
          f"T*={cfg['temperature']:g}, V*={V}; points built in {time.time() - tc:.1f}s with zero "
          f"candidate evaluations")
    curb_g = [p['g'] for p in out['points']]
    X_curb = [inst.X_values(g, CERT) for g in curb_g]
    ev_curb = inst.eval_gates(curb_g, n_steps=a.steps)
    #    CURB+: the receiver's learned prediction in the repair span (from the V = 2 basis)
    tp = time.time()
    set_virtual_basis(inst, 2)
    outp = run_curb_plus(inst, seed=a.seed, repair_iters=a.refine_iters)
    plus_g = [p['g'] for p in outp['points']]
    X_plus = [inst.X_values(g, CERT) for g in plus_g]
    ev_plus = inst.eval_gates(plus_g, n_steps=a.steps)
    print(f"    CURB+: learned prediction R^2 {outp['r2_pred']:.3f} vs fixed basis {outp['r2_basis']:.3f} -> "
          f"{'installed' if outp['installed'] else 'not installed (CURB+ = CURB)'}; "
          f"{outp['n_params']} predictor parameters; {time.time() - tp:.1f}s")

    # 4. one certificate for the whole family (union bound over every gate of every method) ---
    methods = {'CURB': (curb_g, X_curb, ev_curb), 'CURB+': (plus_g, X_plus, ev_plus)}
    for lab in base:
        methods[lab] = ([p['g'] for p in base[lab]], X_base[lab], ev_base[lab])
    allX = [x for _, X_, _ in methods.values() for x in X_]
    spec = inst.env.spec
    cert = certify_operating_points(allX, a.eta, spec.gamma, spec.r_max,
                                    ret_span=getattr(spec, 'ret_span', None))
    fu, nc = ref['full'], ref['nocomm']
    gap = fu['metric'] - nc['metric']
    print(f"[4] full communication: metric {fu['metric']:.3f}; no communication: {nc['metric']:.3f} "
          f"(communication benefit {gap:.3f}); certified family K = {len(allX)} ({time.time() - t0:.0f}s)")

    # 5. report ---------------------------------------------------------------------------------------
    res = dict(env=a.env, backbone=a.backbone, seed=a.seed, episodes=a.episodes, config=cfg, V_star=V,
               curb_plus=dict(installed=outp['installed'], r2_pred=outp['r2_pred'], r2_basis=outp['r2_basis']),
               budgets=list(BUDGETS), full=fu, nocomm=nc, methods={})
    print('\nShare of the communication benefit kept at each budget (fraction of channels kept):')
    print(f'{"method":20s}' + ''.join(f'{b:>7.2f}' for b in BUDGETS) + f'{"AUC":>8s}')
    i = 0
    for name, (gl, X_, ev) in methods.items():
        rows = []
        for j, (b, g) in enumerate(zip(BUDGETS, gl)):
            r = ev[j]
            R = fu['J'] - r['J']                                  # realised discounted return loss
            se = float(np.hypot(fu['J_se'], r['J_se']))
            rows.append(dict(beta=b, share=(r['metric'] - nc['metric']) / gap if abs(gap) > 1e-12 else float('nan'),
                             D_TV=float(np.mean(X_[j])), U_TV=float(cert.U_TV[i]), U_J=float(cert.U_J[i]),
                             R=float(R), R_se=se, certified=bool(R - 1.96 * se <= cert.U_J[i])))
            i += 1
        A = auc(BUDGETS, [x['share'] for x in rows])
        res['methods'][name] = dict(rows=rows, auc=A)
        print(f'{name:20s}' + ''.join(f'{x["share"]:7.2f}' for x in rows) + f'{A:8.3f}')
    allc = [x['certified'] for m in res['methods'].values() for x in m['rows']]
    print(f'\nCertificate: realised return loss <= U^J (robustly) for {sum(allc)}/{len(allc)} gate settings '
          f'(eta = {a.eta}).')
    print('CURB+ per budget:  beta  D^TV(cert)  U^TV   realised loss R  U^J')
    for x in res['methods']['CURB+']['rows']:
        print(f'                  {x["beta"]:.2f}  {x["D_TV"]:.4f}     {x["U_TV"]:.4f} '
              f'{x["R"]:+.4f}          {x["U_J"]:.3f}')
    res['seconds'] = time.time() - t0
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1, default=float)
    print(f'\nwrote {a.out} ({res["seconds"]:.0f}s)')


if __name__ == '__main__':
    main()
