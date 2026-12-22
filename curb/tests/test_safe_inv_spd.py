"""`safe_inv_spd` must be safe, and must not change what already worked.

It used to raise `LinAlgError` the moment the Cholesky failed, and it does
fail: `hallway/ic3net/s3` died that way, one of 132 frontier runs. The matrix
at the point of failure was 9x9 with trace 1.4e-04 and a **negative diagonal
entry** of -1.3e-06 -- mathematically impossible for a Fisher pullback, since
`G_jj = E[psi_j^T F psi_j] >= 0`, so it is cancellation in the re-anchored
restricted form.

The contract these pin: anything that factored before returns bit-identical
output, and anything that did not now returns the nearest usable PSD inverse.
"""
from __future__ import annotations

import numpy as np
import pytest

from curb.linalg import safe_inv_spd


def _reference(A):
    L = np.linalg.cholesky(A)
    Y = np.linalg.solve(L, np.eye(A.shape[-1]))
    X = np.linalg.solve(L.T, Y)
    return 0.5 * (X + X.T)


@pytest.mark.parametrize('n,seed', [(5, 0), (20, 1), (40, 2)])
def test_bit_identical_where_cholesky_already_worked(n, seed):
    """The only guarantee that matters for every existing result."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n + 10))
    A = X @ X.T / (n + 10) + 0.1 * np.eye(n)
    assert np.abs(safe_inv_spd(A) - _reference(A)).max() == 0.0


def test_the_exact_failure_shape_now_returns():
    """Trace and spectrum taken from the run that died."""
    A = np.diag([8.87e-5] * 8 + [-1.345e-6])
    out = safe_inv_spd(A)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, out.T)
    assert np.allclose((A @ out)[:8, :8], np.eye(8), atol=1e-6)


def test_a_plain_cholesky_would_still_fail_on_it():
    """So the test above is not passing for want of anything to detect."""
    A = np.diag([8.87e-5] * 8 + [-1.345e-6])
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky(A)


def test_singular_psd_is_inverted_on_its_range():
    A = np.diag([1.0, 1.0, 0.0])
    out = safe_inv_spd(A)
    assert np.all(np.isfinite(out))
    assert np.allclose((A @ out)[:2, :2], np.eye(2), atol=1e-8)


def test_output_stays_symmetric():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((12, 4))
    A = X @ X.T                       # rank 4, singular by construction
    out = safe_inv_spd(A)
    assert np.allclose(out, out.T, atol=0)


def test_a_form_with_no_positive_spectrum_still_raises():
    """Graceful degradation is for cancellation, not for nonsense."""
    with pytest.raises(np.linalg.LinAlgError):
        safe_inv_spd(np.diag([-1.0, -2.0, -3.0]))


def test_explicit_jitter_argument_is_still_honoured():
    A = np.diag([1.0, 1.0, 0.0])
    out = safe_inv_spd(A, jitter=1.0)
    assert np.allclose(out, np.diag([0.5, 0.5, 1.0]), atol=1e-12)
