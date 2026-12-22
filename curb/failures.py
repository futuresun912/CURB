"""Unplanned link failures: repair on the fly, certify every failure set at once.

A failed link is a removal the team did not choose. CURB's closed form gives the compensating gates of
the surviving channels in well under a millisecond, with no evaluation, so the receivers can apply it when
the failure is detected. Because the repair is a fixed function of the failure set, the whole family of
sets can be certified in advance on the certification split. The largest bound then also covers links that
fail and recover during an episode, as long as no more than ``max_failures`` are down at once and the
failures do not themselves change the environment's transitions or rewards (a transition-neutral signal).
"""
from __future__ import annotations

import itertools

import numpy as np

from .certify import empirical_bernstein_upper
from .config import PROTOCOL
from .linalg import ridge_lambda
from .projection import RestrictedForm
from .stage0.common import CERT, SEARCH

__all__ = ['FailureRepair', 'failure_sets', 'certify_failures']


class FailureRepair:
    """``repair(failed)`` -> gate vector with the failed channels at 0 and the survivors compensated.

    Built once per instance at its current temperature and virtual basis (call ``curb.method.run_curb`` or
    ``configure`` first)."""

    def __init__(self, inst):
        if not inst.team.affine:
            raise NotImplementedError('FailureRepair: one-round teams only')
        self.ones = inst.ones()
        G = np.asarray(inst.form(self.ones, SEARCH), dtype=np.float64)
        lam = ridge_lambda(G, PROTOCOL['kappa'], PROTOCOL['eps_G'])
        self.rf = RestrictedForm.from_form(G + lam * np.eye(len(G)), blocks=getattr(inst.chan, 'blocks', None))

    def __call__(self, failed):
        F = np.asarray(failed, dtype=int)
        g = self.ones.copy()
        if F.size:
            g = g + self.rf.repair(self.ones, F)
            g[F] = 0.0
        return g


def failure_sets(n_channels, max_failures=2):
    """Every non-empty set of at most ``max_failures`` channels."""
    return [F for r in range(1, max_failures + 1) for F in itertools.combinations(range(n_channels), r)]


def certify_failures(inst, max_failures=2, eta=0.05, repair=None):
    """Simultaneous bounds on the behavioural TV over all failure sets of at most ``max_failures`` channels.

    ``repair`` maps a failure set to a gate vector (default ``FailureRepair(inst)``; pass
    ``inst.gate_of`` for no compensation). Returns ``{'sets', 'U_TV', 'D_TV', 'worst'}``."""
    rep = FailureRepair(inst) if repair is None else repair
    real = np.asarray(getattr(inst.chan, 'real', np.arange(len(inst.chan))))
    sets = [tuple(int(real[q]) for q in F) for F in failure_sets(len(real), max_failures)]
    U, D = [], []
    for F in sets:
        u, mean, _ = empirical_bernstein_upper(inst.X_values(rep(list(F)), CERT), eta / len(sets))
        U.append(u)
        D.append(mean)
    return dict(sets=sets, U_TV=np.array(U), D_TV=np.array(D), worst=float(np.max(U)), eta=float(eta))
