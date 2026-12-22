"""Two rounds of message passing and recurrent communication: propose, choose, certify.

    python scripts/demo_proposers.py --backbone magic2           # two-round MAGIC
    python scripts/demo_proposers.py --backbone rtarmac          # recurrent TarMAC

Here the gates do not act affinely on the policy, so CURB uses the Fisher form of the true Jacobian (for
recurrent teams through a replay of each stored history). No single scoring rule is best on every such
team, so several proposers compete:
  1. six candidate paths from stored data (CURB and its single-channel variants, SparseGPT-style,
     diagonal Fisher, message norm)
  2. one short validation rollout chooses a candidate per budget
  3. the chosen path is certified: behavioural TV on held-out stored data, return loss by paired
     certified validation
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from curb.certify import certify_operating_points  # noqa: E402
from curb.method import build_instance  # noqa: E402
from curb.proposers import METHODS, choose_by_validation, propose  # noqa: E402
from curb.stage0.common import CERT  # noqa: E402
from curb.validation import certified_validation_rollouts, fine_budgets  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', default='hallway_ov')
    ap.add_argument('--backbone', default='magic2', choices=['magic2', 'rtarmac', 'tarmac', 'ic3net', 'magic'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stored', type=int, default=4000, help='stored episodes (search and certification halves)')
    ap.add_argument('--copies', type=int, default=2048, help='environment copies of the validation rollout')
    ap.add_argument('--episodes', type=int, default=10000, help='episode pairs per configuration')
    ap.add_argument('--refine_iters', type=int, default=60, help='TV-refinement Adam steps (150 in the paper)')
    ap.add_argument('--tolerance', type=float, default=0.1)
    ap.add_argument('--eta', type=float, default=0.05)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    torch.manual_seed(1234)
    np.random.seed(1234)
    t0 = time.time()
    inst = build_instance(a.env, a.backbone, a.seed, n_episodes=a.stored, device=a.device)
    prop = propose(inst, budgets=fine_budgets(len(inst.chan.real)), repair_iters=a.refine_iters)
    print(f'[1] {inst.name}: {len(METHODS)} candidate paths at {len(prop["budgets"])} budgets, '
          f'T* = {prop["config"]["temperature"]:g} ({time.time() - t0:.0f}s)')
    t = time.time()
    chosen = choose_by_validation(inst, prop, copies=a.copies)
    ref = inst.eval_reference(n_steps=500)
    print(f'[2] choice per budget from one rollout of {a.copies} copies ({time.time() - t:.0f}s); task metric '
          f'{ref["full"]["metric"]:.3f} with full communication, {ref["nocomm"]["metric"]:.3f} with none')
    t = time.time()
    spec = inst.env.spec
    U = certify_operating_points([inst.X_values(p['g'], CERT) for p in chosen], a.eta, spec.gamma, spec.r_max).U_TV
    rep = certified_validation_rollouts(inst, chosen, tolerance=a.tolerance, eta=a.eta, n_episodes=a.episodes)

    def tested(p):                       # points that repeat an earlier gate vector share its row
        return next((x for q, x in zip(rep['points'], rep['rows']) if np.array_equal(p['g'], q['g'])), None)

    print(f'[3] certificates (eta = {a.eta}; return tolerance {rep["tolerance"]:.3f} = {100 * a.tolerance:.0f}% of |J0|; '
          f'{time.time() - t:.0f}s)')
    print(f'{"beta":>6s}  {"chosen method":18s}{"metric":>8s}{"U^TV":>8s}{"loss bound":>12s}  certified')
    for p, u in zip(chosen, U):
        x = tested(p)
        print(f'{p["beta"]:6.2f}  {p["method"]:18s}{p["validation_metric"]:8.3f}{u:8.3f}'
              + (f'{x["bound"]:12.3f}  {"yes" if x["certified"] else "no"}' if x else f'{"-":>12s}'))
    print(f'licensed down to beta = {rep["beta"]:.2f}; done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
