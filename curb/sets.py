"""Sampling of channel sets ``S`` for the ranking-correlation study."""
from __future__ import annotations

import numpy as np

__all__ = ["sample_sets", "all_pairs_at_receiver"]


def sample_sets(chan, n_sets=600, seed=0, max_frac=0.6,
                mix=(("singleton", 0.25), ("pair", 0.30), ("send", 0.10),
                     ("recv", 0.10), ("random_k", 0.25))):
    """A mix of singletons, pairs, sender-mutings, receiver-mutings and random
    subsets, deduplicated.  Sender/receiver mutings are the structural actions
    the deployment paths actually take, so they must be represented."""
    rng = np.random.default_rng(seed)
    m = len(chan)
    kinds, probs = zip(*mix)
    probs = np.array(probs, dtype=float)
    probs /= probs.sum()
    out, seen = [], set()
    guard = 0
    kmax = max(2, int(max_frac * m))
    while len(out) < n_sets and guard < 60 * n_sets:
        guard += 1
        kind = rng.choice(kinds, p=probs)
        if kind == "singleton":
            S = np.array([rng.integers(m)])
        elif kind == "pair":
            S = rng.choice(m, size=2, replace=False)
        elif kind == "send":
            j = rng.integers(chan.n_agents)
            S = chan.out_edges(j)
        elif kind == "recv":
            i = rng.integers(chan.n_agents)
            S = chan.in_edges(i)
        else:
            k = int(rng.integers(1, kmax + 1))
            S = rng.choice(m, size=k, replace=False)
        if S.size == 0:
            continue
        S = np.sort(np.unique(S))
        key = tuple(S.tolist())
        if key in seen:
            continue
        seen.add(key)
        out.append(S)
    return out


def all_pairs_at_receiver(chan, i):
    idx = chan.in_edges(i)
    return [(int(a), int(b)) for u, a in enumerate(idx) for b in idx[u + 1:]]
