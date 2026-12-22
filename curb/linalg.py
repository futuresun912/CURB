"""Numerical primitives shared by the projection and path modules.

Everything here operates on a *single receiver block* (a dense symmetric PSD
matrix of size ``|N(i)| x |N(i)|``) or on a block-diagonal collection thereof.
The whole point of CURB is that these matrices are tiny, so we solve exactly
rather than approximately: dense Cholesky / explicit inverses are appropriate.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "sym",
    "ridge_lambda",
    "safe_inv_spd",
    "schur_downdate",
    "principal_inverse",
]


def sym(A: np.ndarray) -> np.ndarray:
    """Symmetrise; the estimators are symmetric in exact arithmetic."""
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def ridge_lambda(G: np.ndarray, kappa: float, eps_G: float = 1e-8,
                 mask: np.ndarray | None = None) -> float:
    """lambda = kappa * max(tr(G)/|E|, eps_G), with a strictly positive floor.

    ``G`` may be a single matrix or a stack of receiver blocks.  ``mask`` (same
    leading shape as the diagonal of ``G``) marks the coordinates that actually
    exist / still survive, so ``|E|`` counts real channels only.
    """
    d = np.diagonal(G, axis1=-2, axis2=-1)
    if mask is None:
        tr = float(d.sum())
        n = int(d.size)
    else:
        tr = float((d * mask).sum())
        n = int(mask.sum())
    if n == 0:
        return kappa * eps_G
    return float(kappa * max(tr / n, eps_G))


def safe_inv_spd(A: np.ndarray, jitter: float = 0.0) -> np.ndarray:
    """Inverse of a symmetric positive semi-definite matrix.

    The name was aspirational: this used to raise `LinAlgError` the moment the
    Cholesky failed, and it does fail. `hallway/ic3net/s3` -- one of 132
    frontier runs -- died this way. The matrix at the point
    of failure was 9x9 with trace 1.4e-04 and **a negative diagonal entry** of
    -1.3e-06, i.e. one eigenvalue at -1.3e-06 against a largest of 1.0e-04.

    A negative diagonal is mathematically impossible for a Fisher pullback:
    `G_jj = E[psi_j^T F psi_j] >= 0` because `F` is PSD. So the deficit is
    cancellation in the re-anchored restricted form, not a property of the
    form, and the correct repair is to project back onto the cone the true
    matrix lives in rather than to jitter until the symptom goes away.

    Order of attempts, first success wins:

    1. plain Cholesky -- so every matrix that already factored returns
       **exactly** the previous answer, bit for bit;
    2. a short jitter ladder, for matrices that are merely ill-conditioned;
    3. an eigendecomposition with the spectrum floored at `1e-12 * lambda_max`,
       which is the nearest PSD matrix with a usable inverse.

    Only matrices that used to raise ever reach steps 2 and 3.
    """
    A = sym(np.asarray(A, dtype=np.float64))
    if jitter:
        A = A + jitter * np.eye(A.shape[-1])
    n_ = A.shape[-1]
    eye = np.broadcast_to(np.eye(n_), A.shape).copy()

    def _from_chol(L):
        Y = np.linalg.solve(L, eye)
        return sym(np.linalg.solve(np.swapaxes(L, -1, -2), Y))

    try:
        return _from_chol(np.linalg.cholesky(A))
    except np.linalg.LinAlgError:
        pass
    scale = float(np.abs(np.diagonal(A, axis1=-2, axis2=-1)).max()) or 1.0
    for k in range(6):
        try:
            return _from_chol(np.linalg.cholesky(
                A + (scale * 10.0 ** (k - 10)) * np.eye(n_)))
        except np.linalg.LinAlgError:
            continue
    # spectral projection onto the PSD cone
    w, V = np.linalg.eigh(A)
    top = float(w.max())
    if not np.isfinite(top) or top <= 0:
        raise np.linalg.LinAlgError(
            'form has no positive spectrum; it is not a pullback of anything.')
    w = np.maximum(w, 1e-12 * top)
    return sym((V / w) @ V.swapaxes(-1, -2) if V.ndim > 2 else
               (V / w) @ V.T)


def schur_downdate(Ainv: np.ndarray, S: np.ndarray | list[int]) -> np.ndarray:
    """Block Schur downdate of an inverse.

    Given ``Ainv = A^{-1}`` and an index set ``S``, returns

        [Ainv]_{SS_bar,SS_bar} - [Ainv]_{Sbar,S} ([Ainv]_{S,S})^{-1} [Ainv]_{S,Sbar}

    which equals ``(A[Sbar, Sbar])^{-1}`` exactly (the surviving-coordinate identity).
    The rows/columns are returned in the ascending order of ``Sbar``.
    """
    Ainv = np.asarray(Ainv, dtype=np.float64)
    n = Ainv.shape[-1]
    S = np.asarray(S, dtype=int)
    keep = np.setdiff1d(np.arange(n), S)
    if S.size == 0:
        return Ainv[np.ix_(keep, keep)].copy()
    ASS = Ainv[np.ix_(S, S)]
    ABS = Ainv[np.ix_(keep, S)]
    ASB = Ainv[np.ix_(S, keep)]
    ABB = Ainv[np.ix_(keep, keep)]
    return sym(ABB - ABS @ np.linalg.solve(ASS, ASB))


def principal_inverse(A: np.ndarray, keep: np.ndarray | list[int]) -> np.ndarray:
    """``(A[keep, keep])^{-1}`` computed directly (reference implementation)."""
    keep = np.asarray(keep, dtype=int)
    return safe_inv_spd(A[np.ix_(keep, keep)])
