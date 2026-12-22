"""Removal cost and optimal repair (the closed-form projection result of the paper).

The gate vector lives in ``R^{|E|}`` with a global index over directed channels
``(i, j)``.  ``G`` is block diagonal by receiver but we keep it as a dense
``|E| x |E|`` array: ``|E| <= N(N-1)`` is at most a few hundred, so exact dense
linear algebra is both simplest and fastest.

Two equivalent views are implemented and cross-checked in the tests:

  * ``removal_cost``          -- the literal removal-cost and repair formulas on the
                                full ``G_lambda`` with a selection matrix;
  * ``RestrictedForm``        -- the surviving-coordinate view of the paper,
                                which makes the *cumulative* constraint of
                                the cumulative constraint automatic and is what the path uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linalg import safe_inv_spd, schur_downdate, sym

__all__ = ["removal_cost", "RestrictedForm", "diag_fisher_cost",
           "block_cost"]


def removal_cost(G_lam: np.ndarray, gbar: np.ndarray, S) -> tuple[float, np.ndarray]:
    """Literal implementation of the removal cost and of the optimal repair.

    Parameters
    ----------
    G_lam : (m, m) symmetric positive definite regularised form.
    gbar  : (m,) reference gate vector.
    S     : index array of removed coordinates.

    Returns
    -------
    C_S    : float, the projection cost.
    delta  : (m,) optimal displacement; ``gbar + delta`` vanishes on ``S``.
    """
    G_lam = np.asarray(G_lam, dtype=np.float64)
    gbar = np.asarray(gbar, dtype=np.float64)
    S = np.asarray(S, dtype=int)
    m = G_lam.shape[0]
    if S.size == 0:
        return 0.0, np.zeros(m)
    Ginv = safe_inv_spd(G_lam)
    M = Ginv[np.ix_(S, S)]                       # E_S^T G^{-1} E_S
    g_S = gbar[S]
    sol = np.linalg.solve(M, g_S)                # M^{-1} g_S  (the multiplier)
    C_S = 0.5 * float(g_S @ sol)
    delta = -Ginv[:, S] @ sol
    return C_S, delta


def diag_fisher_cost(G: np.ndarray, gbar: np.ndarray, S) -> float:
    """Unregularised diagonal-Fisher score ``sum_{q in S} gbar_q^2 G_qq``.

    Deliberately *not* halved and *not* ridged, matching the manuscript's
    definition, so the comparison against ``C_S`` isolates the off-diagonal
    correction rather than mixing it with the ridge.
    """
    S = np.asarray(S, dtype=int)
    d = np.diagonal(np.asarray(G))
    return float(np.sum(np.asarray(gbar)[S] ** 2 * d[S]))


def block_cost(G_lam: np.ndarray, gbar: np.ndarray, S) -> float:
    """Joint local cost of removing ``S`` *without repairing the survivors*:
    ``1/2 g_S^T [G_lambda]_{SS} g_S``.

    This is the exact second-order cost of the configuration that CURB's
    "no repair" variant actually deploys.  It sits between the diagonal score
    (which drops the within-S off-diagonals as well) and ``C_S`` (which also
    credits the compensation available from the survivors), and separating the
    two effects is what makes the mechanism claim testable (see the paper).
    """
    S = np.asarray(S, dtype=int)
    if S.size == 0:
        return 0.0
    g_S = np.asarray(gbar)[S]
    return 0.5 * float(g_S @ np.asarray(G_lam)[np.ix_(S, S)] @ g_S)


@dataclass
class RestrictedForm:
    """Inverse of the *surviving* principal submatrix of ``G_lambda``.

    Maintaining this object is exactly the cumulative constraint of the re-anchored path:
    already-removed coordinates are simply not present, so no repair can
    resurrect them.  ``survivors`` maps local indices to global channel indices.
    """

    survivors: np.ndarray   # (s,) global indices, ascending
    Ainv: np.ndarray        # (s, s) = (G_lambda[surv, surv])^{-1}

    #: below this many surviving channels the dense inverse is faster than the
    #: per-block loop, so ``blocks`` is accepted but ignored (see ``from_form``)
    BLOCKWISE_MIN: "int" = 80

    # -- construction -------------------------------------------------------
    @classmethod
    def from_form(cls, G_lam: np.ndarray, survivors=None,
                  blocks=None) -> "RestrictedForm":
        """Inverse of the surviving principal submatrix.

        ``blocks`` (a list of global index arrays, one per receiver) turns this
        from an ``O(|E|^3)`` dense inverse into the ``O(sum_i |N(i)|^3)`` the
        paper's efficiency claim is stated in. ``G`` is block diagonal by
        receiver by construction, and removing channels never couples two
        receivers, so the restricted matrix stays block diagonal and its inverse
        is the blockwise inverse -- exactly, not approximately.

        The gap is not cosmetic at scale: 16x at 4 agents, 100x at 10, and
        **400x** at 20, where ``|E|^3`` is 5.5e7 against 1.4e5. Passing
        ``blocks`` is therefore what makes the stated complexity true of the
        code rather than only of the mathematics.

        It is not free below that, though, and the honest thing is to say so:
        the per-block Python loop costs more than it saves on small teams.
        Measured (single-threaded, exact to 1e-15 throughout):

        ===========  ========  ============  =========
        agents       ``|E|``   dense         blockwise
        ===========  ========  ============  =========
        4            12        33 us         131 us
        6            30        57 us         206 us
        10           90        474 us        407 us
        14           182       9.3 ms        614 us
        20           380       16.5 ms       1.6 ms
        ===========  ========  ============  =========

        So the route is selected by size rather than always taken:
        ``BLOCKWISE_MIN`` sits just below the measured crossover at ``|E| ~ 90``.
        """
        G_lam = np.asarray(G_lam, dtype=np.float64)
        if survivors is None:
            survivors = np.arange(G_lam.shape[0])
        survivors = np.asarray(survivors, dtype=int)
        A = G_lam[np.ix_(survivors, survivors)]
        if blocks is None or survivors.size < cls.BLOCKWISE_MIN:
            return cls(survivors=survivors, Ainv=safe_inv_spd(A))
        pos = {int(g): k for k, g in enumerate(survivors)}
        Ainv = np.zeros_like(A)
        covered = 0
        for blk in blocks:
            loc = np.array([pos[int(g)] for g in np.asarray(blk, dtype=int)
                            if int(g) in pos], dtype=int)
            if loc.size == 0:
                continue
            Ainv[np.ix_(loc, loc)] = safe_inv_spd(A[np.ix_(loc, loc)])
            covered += loc.size
        if covered != survivors.size:      # a channel outside every block
            return cls(survivors=survivors, Ainv=safe_inv_spd(A))
        return cls(survivors=survivors, Ainv=Ainv)

    # -- scoring ------------------------------------------------------------
    def _local(self, S_global) -> np.ndarray:
        S_global = np.asarray(S_global, dtype=int)
        pos = np.searchsorted(self.survivors, S_global)
        if np.any(pos >= self.survivors.size) or np.any(self.survivors[pos] != S_global):
            raise KeyError("candidate contains an already-removed channel")
        return pos

    def cost(self, gbar: np.ndarray, S_global) -> float:
        """``C_{S_t u S}(g)`` for a candidate ``S`` of surviving channels."""
        loc = self._local(S_global)
        if loc.size == 0:
            return 0.0
        M = self.Ainv[np.ix_(loc, loc)]
        g_S = np.asarray(gbar)[np.asarray(S_global, dtype=int)]
        return 0.5 * float(g_S @ np.linalg.solve(M, g_S))

    def cost_all_singletons(self, gbar: np.ndarray) -> np.ndarray:
        """Vectorised ``C_q = gbar_q^2 / (2 [A^{-1}]_qq)`` for every survivor."""
        d = np.diagonal(self.Ainv)
        g = np.asarray(gbar)[self.survivors]
        return 0.5 * g ** 2 / d

    def repair(self, gbar: np.ndarray, S_global) -> np.ndarray:
        """Optimal displacement, embedded in the full ``|E|``-vector."""
        gbar = np.asarray(gbar, dtype=np.float64)
        delta = np.zeros_like(gbar)
        loc = self._local(S_global)
        if loc.size == 0:
            return delta
        M = self.Ainv[np.ix_(loc, loc)]
        g_S = gbar[np.asarray(S_global, dtype=int)]
        sol = np.linalg.solve(M, g_S)
        delta[self.survivors] = -self.Ainv[:, loc] @ sol
        return delta

    # -- state update -------------------------------------------------------
    def remove(self, S_global) -> "RestrictedForm":
        """Downdate: returns the restricted form of the smaller survivor set."""
        loc = self._local(S_global)
        new_surv = np.setdiff1d(self.survivors, np.asarray(S_global, dtype=int))
        return RestrictedForm(survivors=new_surv,
                              Ainv=schur_downdate(self.Ainv, loc))
