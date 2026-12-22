"""Replay released gate vectors on the frozen demo teams and compare with the released shares.

    python results/replay.py tarmac       # one-round team, CURB
    python results/replay.py magic2       # two message-passing rounds, six methods
    python results/replay.py rtarmac      # recurrent communication, six methods

Each run takes well under a minute on a CPU. The script also shows how to read the `gate` column (README.md in this
folder, "Gate vectors"), including the sign of the principal direction for teams with four on-board coordinates.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from curb.method import build_instance                  # noqa: E402
from curb.stage0.common import SEARCH                   # noqa: E402

DEMO = {'tarmac': 'suite', 'magic2': 'two_round', 'rtarmac': 'recurrent'}


def rows(name, **want):
    op = gzip.open if name.endswith('.gz') else open
    with op(os.path.join(HERE, name), 'rt', newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in want.items())]


def align_signs(inst, gates, V):
    """The fourth on-board coordinate is a principal direction of the received aggregate. It is fitted again
    whenever an instance is built, and its sign is arbitrary. One sign per receiver is shared by all gate vectors
    of a run; choose it on the search split as the one with the smallest behavioural TV (no released score is used).
    """
    if V < 4:
        return gates, None
    N, m = inst.team.N, inst.chan.n_real
    sign = np.ones(N)

    def flip(s):
        out = [g.copy() for g in gates]
        for g in out:
            g[m + V * np.arange(N) + 3] *= s
        return out

    def cost(s):
        return sum(inst.D_tv(g, SEARCH) for g in flip(s))
    best, improved = cost(sign), True
    while improved:
        improved = False
        for i in range(N):
            s = sign.copy()
            s[i] *= -1
            c = cost(s)
            if c < best - 1e-9:
                sign, best, improved = s, c, True
    return flip(sign), sign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('backbone', choices=sorted(DEMO))
    ap.add_argument('--episodes', type=int, default=20000, help='stored episodes (two splits)')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    torch.manual_seed(0)
    team = dict(environment='hallway_ov', backbone=a.backbone, seed=0)
    st = DEMO[a.backbone]
    size = rows('policies.csv', set=st, **team)[0]
    released = rows('gates.csv.gz', set=st, **team)
    # m channels, then V on-board coordinates per receiver; V is the same for all vectors of these three teams
    V = (len(released[0]['gate'].split()) - int(size['channels'])) // int(size['agents'])
    if st == 'suite':                                   # gates of the seeded re-run, see README.md
        ref = {('curb', r['target_beta']): r for r in rows('repair_variants.csv.gz', variant='refined', **team)}
    else:
        ref = {(r['method'], r['target_beta']): r for r in rows('architectures.csv.gz', architecture=st, **team)}

    inst = build_instance('hallway_ov', a.backbone, 0, n_episodes=a.episodes, device=a.device, virtual=V)
    gates = [np.array(r['gate'].split(), float) for r in released]
    gates, sign = align_signs(inst, gates, V)
    if sign is not None:
        print('sign of the principal direction, per receiver:', ' '.join(f'{int(s):+d}' for s in sign))
    base = inst.eval_reference(n_steps=400)
    full, none = base['full']['metric'], base['nocomm']['metric']
    print(f'{"method":34s}{"budget":>7s}{"replayed":>10s}{"released":>10s}   (share of the communication benefit)')
    diff = []
    for r, e in zip(released, inst.eval_gates(gates, n_steps=1500)):
        share, pub = (e['metric'] - none) / (full - none), float(ref[(r['method'], r['target_beta'])]['share'])
        diff.append(abs(share - pub))
        print(f'{r["method"]:34s}{r["target_beta"]:>7s}{share:10.3f}{pub:10.3f}')
    print(f'largest difference {max(diff):.3f}, mean {np.mean(diff):.3f}')


if __name__ == '__main__':
    main()
