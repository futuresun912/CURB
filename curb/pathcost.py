"""Path-integral removal cost (an extension of the re-anchored path to arbitrary sets).

The manuscript scores a set by the *single-anchor* quadratic
``C_S = 1/2 (g-1)^T G_lambda(1) (g-1)``.  Switching a gate from 1 to 0 is not a
small move, and the exact behavioural divergence is the integral remainder of
Taylor's theorem,

    L(g_S) = int_0^1 (1 - t) delta^T H(1 + t delta) delta dt ,

whose Gauss--Newton part is exactly the Fisher pullback form ``G`` evaluated
*along the segment*.  The single-anchor form is the ``H(1)`` approximation.

``path_cost`` evaluates the same object with ``Q`` quadrature nodes, optionally
re-projecting the survivors at every node -- which is precisely what CURB's
re-anchored path already does one step at a time, here applied to
a set removed in one action.  It needs no environment interaction; the extra
cost is ``Q`` head forward passes over the search split.
"""
from __future__ import annotations

import numpy as np

from .config import PROTOCOL
from .linalg import ridge_lambda
from .projection import RestrictedForm, block_cost, diag_fisher_cost

__all__ = ["path_cost", "path_cost_batch"]


def path_cost(inst, S, Q=4, key=0, kappa=None, repair=True, gbar=None,
              return_gate=False, mode="block", survivors=None):
    """Integral of the local cost along the removal segment.

    ``repair=True`` re-projects the survivors at every node (the CURB family);
    ``repair=False`` interpolates the removed gates to zero and leaves the
    survivors alone (the no-repair family), in which case the integrand is the
    block form and the result is the exact second-order cost of the deployed
    configuration.
    """
    kappa = PROTOCOL["kappa"] if kappa is None else kappa
    m = len(inst.chan)
    S = np.asarray(S, dtype=int)
    g = np.ones(m) if gbar is None else np.asarray(gbar, dtype=np.float64).copy()
    if S.size == 0:
        return (0.0, g) if return_gate else 0.0
    if survivors is None:
        # a coordinate already at zero must stay at zero: repairing over it
        # would resurrect an earlier removal (the trap the cumulative constraint avoids)
        alive = np.where(g != 0.0)[0]
        survivors = np.union1d(alive, S)
    survivors = np.asarray(survivors, dtype=int)
    total = 0.0
    for q in range(Q):
        Gq = inst.form(g, key)
        lam = ridge_lambda(Gq, kappa, PROTOCOL["eps_G"])
        G_lam = Gq + lam * np.eye(m)
        # target for this node: shrink the removed gates by one more 1/Q
        frac = 1.0 / (Q - q)
        if repair:
            A = np.eye(m)
            A[np.ix_(survivors, survivors)] = G_lam[np.ix_(survivors, survivors)]
            rf = RestrictedForm.from_form(A, survivors=survivors)
            # partial removal: move the removed coordinates a fraction of the
            # way to zero, with the optimal reweighting of the survivors
            d_full = rf.repair(g, S)
            d = frac * d_full
            total += (frac ** 2) * rf.cost(g, S)
            g = g + d
        else:
            d = np.zeros(m)
            d[S] = -frac * g[S]
            if mode == "diag":
                # control: integrate only the diagonal, so any gain over this
                # variant is attributable to the off-diagonal coupling and not
                # to the re-anchoring alone
                total += 0.5 * float((d ** 2) @ np.diagonal(G_lam))
            else:
                total += 0.5 * float(d @ G_lam @ d)
            g = g + d
    g[S] = 0.0
    return (total, g) if return_gate else total


def path_cost_batch(inst, sets, Q=4, key=0, kappa=None, repair=True,
                    mode="block", survivors=None):
    return np.array([path_cost(inst, S, Q, key, kappa, repair, mode=mode,
                               survivors=survivors) for S in sets])
