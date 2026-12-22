"""Return certification.

Everything here is deliberately independent of ``G``: it consumes only action
log-likelihoods of the frozen and the modified team on held-out data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "tv_estimator",
    "empirical_bernstein_upper",
    "certify_operating_points",
    "exact_conditional_tv",
    "advantage_bound",
    "CertificationResult",
]


# ---------------------------------------------------------------------------
# the estimator (unbiased for the behavioural TV)
# ---------------------------------------------------------------------------
def tv_estimator(logp_mod: np.ndarray, logp_ref: np.ndarray) -> np.ndarray:
    """``X_e = (1 - prod_i pi^g_i / pi^0_i)_+`` in ``[0, 1]``.

    Parameters
    ----------
    logp_mod, logp_ref : (n, N) per-agent log-likelihoods of the *executed*
        joint action ``a_e`` under the modified and the frozen policy.
    """
    logp_mod = np.asarray(logp_mod, dtype=np.float64)
    logp_ref = np.asarray(logp_ref, dtype=np.float64)
    log_ratio = (logp_mod - logp_ref).sum(axis=1)
    # exp is safe after clipping: the estimator saturates at 0 for ratios >= 1
    ratio = np.exp(np.clip(log_ratio, -700.0, 50.0))
    return np.clip(1.0 - ratio, 0.0, 1.0)


def exact_conditional_tv(p: np.ndarray, q: np.ndarray) -> float:
    """``TV = 1/2 sum_a |p(a) - q(a)|`` for explicit joint distributions."""
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


# ---------------------------------------------------------------------------
# empirical Bernstein (Maurer & Pontil 2009, range B = 1)
# ---------------------------------------------------------------------------
def empirical_bernstein_upper(X: np.ndarray, eta: float) -> tuple[float, float, float]:
    """Upper confidence bound on ``E[X]`` for ``X in [0, 1]``.

    Returns ``(U, mean, unbiased_variance)``.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.size
    if n < 2:
        raise ValueError("empirical Bernstein needs n >= 2")
    mean = float(X.mean())
    var = float(X.var(ddof=1))
    L = np.log(2.0 / eta)
    U = mean + np.sqrt(2.0 * var * L / n) + 7.0 * L / (3.0 * (n - 1))
    return float(min(U, 1.0)), mean, var


def advantage_bound(r_max: float, gamma: float,
                    ret_span: float | None = None) -> float:
    """Bound on ``A_inf``.

    The generic advantage bound is ``2 R_max/(1-gamma)``.  When the environment
    specifies the *span of the achievable discounted return* -- which it usually
    can, and which every episodic benchmark here can -- the tighter and equally
    rigorous ``A_inf <= sup J - inf J`` applies, because ``Q`` and ``V`` both lie
    in that interval.  The two are combined by taking the smaller.
    """
    generic = 2.0 * r_max / (1.0 - gamma)
    if ret_span is None:
        return generic
    return float(min(generic, ret_span))


# ---------------------------------------------------------------------------
# path certification
# ---------------------------------------------------------------------------
@dataclass
class CertificationResult:
    k: list = field(default_factory=list)
    beta: list = field(default_factory=list)
    D_hat: list = field(default_factory=list)
    V_hat: list = field(default_factory=list)
    U_TV: list = field(default_factory=list)
    U_J: list = field(default_factory=list)
    eta: float = 0.05
    n: int = 0
    const: float = float("nan")

    def as_dict(self) -> dict:
        return {"k": self.k, "beta": self.beta, "D_hat": self.D_hat,
                "V_hat": self.V_hat, "U_TV": self.U_TV, "U_J": self.U_J,
                "eta": self.eta, "n": self.n, "const": self.const}


def certify_operating_points(X_per_point: list[np.ndarray], eta: float,
                             gamma: float, r_max: float,
                             betas=None, a_inf: float | None = None,
                             ret_span: float | None = None
                             ) -> CertificationResult:
    """Union-bounded certification of a *frozen* family of gate settings.

    ``X_per_point[k]`` holds the ``n`` estimator values for operating point k,
    all computed on the same certification split (validity is by union bound,
    not independence across k).
    """
    K = len(X_per_point)
    if K == 0:
        raise ValueError("empty path")
    eta_K = eta / K
    A = advantage_bound(r_max, gamma, ret_span) if a_inf is None else a_inf
    const = 2.0 * A / (1.0 - gamma) ** 2
    res = CertificationResult(eta=eta, n=int(len(X_per_point[0])), const=const)
    for k, X in enumerate(X_per_point):
        U, mean, var = empirical_bernstein_upper(X, eta_K)
        res.k.append(k)
        res.beta.append(None if betas is None else float(betas[k]))
        res.D_hat.append(mean)
        res.V_hat.append(var)
        res.U_TV.append(U)
        res.U_J.append(const * U)
    return res


def select_operating_point(res: CertificationResult, sizes, epsilon: float):
    """The selection rule: the largest removal whose certificate clears ``epsilon``."""
    best_k, best_size = None, -1
    for k, U in zip(res.k, res.U_J):
        if U <= epsilon and sizes[k] > best_size:
            best_k, best_size = k, sizes[k]
    return best_k
