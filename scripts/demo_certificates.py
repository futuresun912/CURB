"""Return certificates for a pruned team: stored data only, or a few validation rollouts.

    python scripts/demo_certificates.py                          # Hallway-ov / TarMAC, CPU, ~15 s
    python scripts/demo_certificates.py --tolerance 0.2 --episodes 2500

One frozen policy, one path of CURB configurations that starts with one-channel steps:
  1. the pre-certification indicator (search data only): is certification likely to succeed?
  2. from stored episodes of the original team alone, with and without clipping the likelihood ratio
  3. from rollouts of the pruned teams: the unpaired test, and the paired test when the simulator can
     replay initial states and noise
  4. every failure set of up to two links, repaired on the fly and certified at once (behavioural TV)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from curb.failures import FailureRepair, certify_failures  # noqa: E402
from curb.method import build_instance, run_curb  # noqa: E402
from curb.validation import (INDICATOR_THRESHOLD, certified_validation_rollouts, fine_budgets,  # noqa: E402
                             stored_data_validation, validation_indicator)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', default='hallway_ov')
    ap.add_argument('--backbone', default='tarmac', choices=['tarmac', 'ic3net', 'magic'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--episodes', type=int, default=10000, help='episodes per configuration in every certificate')
    ap.add_argument('--stored', type=int, default=6000, help='stored episodes for search and TV certificate')
    ap.add_argument('--tolerance', type=float, default=0.1, help='allowed return loss, as a fraction of |J0|')
    ap.add_argument('--eta', type=float, default=0.05)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    torch.manual_seed(1234)
    np.random.seed(1234)
    t0 = time.time()
    inst = build_instance(a.env, a.backbone, a.seed, n_episodes=a.stored, device=a.device)
    m = len(inst.chan.real)
    out = run_curb(inst, seed=a.seed, budgets=fine_budgets(m))
    pts = out['points']
    ind = validation_indicator(inst, pts)
    print(f'{inst.name}: {m} channels, {len(pts)} budgets ({time.time() - t0:.0f}s)')
    print(f'[1] indicator: search-split TV at beta = 0.75 is {ind:.3f} -> certified validation is '
          f'{"likely" if ind <= INDICATOR_THRESHOLD else "unlikely"} to license pruning at a 10% tolerance')

    kw = dict(tolerance=a.tolerance, eta=a.eta, n_episodes=a.episodes)
    reports = {}
    for label, f in (('stored data, no clipping', lambda: stored_data_validation(inst, pts, clip=1.0, **kw)),
                     ('stored data, clip c = 4', lambda: stored_data_validation(inst, pts, clip=4.0, **kw)),
                     ('rollouts, unpaired', lambda: certified_validation_rollouts(inst, pts, paired=False, **kw)),
                     ('rollouts, paired', lambda: certified_validation_rollouts(inst, pts, paired=True, **kw))):
        t = time.time()
        reports[label] = r = f()
        r['seconds'] = time.time() - t
    first = next(iter(reports.values()))
    print(f'[2-3] upper bounds on the return loss, tolerance {first["tolerance"]:.3f} '
          f'({100 * a.tolerance:.0f}% of |J0|), eta = {a.eta}, {a.episodes} episodes; * = certified')
    print(f'{"kept fraction beta":26s}' + ''.join(f'{x["beta"]:>9.2f}' for x in first['rows']) + f'{"licensed":>10s}')
    for label, r in reports.items():
        print(f'{label:26s}' + ''.join(f'{x["bound"]:>8.3f}{"*" if x["certified"] else " "}' for x in r['rows'])
              + f'{"beta=" + format(r["beta"], ".2f") if r["last"] >= 0 else "none":>10s}   ({r["seconds"]:.0f}s)')

    rep = FailureRepair(inst)
    t = time.time()
    for _ in range(200):
        rep([0, 1])
    ms = 1e3 * (time.time() - t) / 200
    with_, without = certify_failures(inst, 2, a.eta, rep), certify_failures(inst, 2, a.eta, inst.gate_of)
    print(f'[4] all {len(with_["sets"])} failure sets of up to two links: worst certified TV '
          f'{with_["worst"]:.3f} with repair ({ms:.2f} ms per set), {without["worst"]:.3f} without')
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
