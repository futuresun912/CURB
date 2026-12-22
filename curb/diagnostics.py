"""Diagnostics a deployer can run **before** trusting the local model.

The pullback form is a Monte-Carlo average of a per-history quantity whose
weight is the receiver's own Fisher mass ``tr(diag pi_i - pi_i pi_i^T) =
1 - ||pi_i||^2``. On a confident policy that weight is near zero at almost every
history, so the average is carried by a vanishing fraction of the buffer and
``G`` is a high-variance estimate of a perfectly real quantity. Measured on our
checkpoints the effect is extreme: at ``H = 0.0025`` the Kish effective sample
size is 1.4 % of the buffer, against 81 % at ``H = 0.80``.

That distinction matters because the two failure modes call for opposite
responses. *No signal* means the method does not apply. *Undersampled signal*
means collect more histories of the same policy -- which costs only rollouts of
``pi^0``, never an evaluation of a candidate configuration, so it is cheap in the
currency the paper cares about.

Everything here is computed on the **search** split. None of it touches
``D_cert``.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["fisher_mass", "fisher_ess", "recommended_episodes", "regime_report"]

# Below this effective sample size the form is not worth trusting; calibrated
# against the instances where the ranking degrades.
ESS_FLOOR = 2000


def fisher_mass(team, key=0, g=None) -> np.ndarray:
    """``(n, N)`` per-history, per-receiver Fisher mass ``1 - ||pi_i||^2``."""
    with torch.no_grad():
        pi = team.pi(team.ones() if g is None else g, key)
        return (1.0 - (pi.double() ** 2).sum(-1)).cpu().numpy()


def fisher_ess(team, key=0, g=None) -> dict:
    """Kish effective sample size of the outer expectation defining ``G``.

    ``ess = (sum w)^2 / sum w^2`` with ``w`` the per-cell Fisher mass. It is the
    number of equally-informative histories the buffer is worth.
    """
    w = fisher_mass(team, key, g).reshape(-1)
    tot, sq = float(w.sum()), float((w ** 2).sum())
    ess = (tot ** 2) / sq if sq > 0 else 0.0
    order = np.sort(w)[::-1]
    cum = np.cumsum(order) / max(tot, 1e-30)
    return dict(n_cells=int(w.size), ess=float(ess),
                ess_frac=float(ess / w.size) if w.size else 0.0,
                total_mass=tot,
                cells_for_50pct=int(np.searchsorted(cum, 0.50)) + 1,
                cells_for_90pct=int(np.searchsorted(cum, 0.90)) + 1)


def recommended_episodes(team, key=0, n_episodes_used=None,
                         ess_floor=ESS_FLOOR) -> dict:
    """How many episodes this policy needs for an ESS-matched form.

    The effective sample size grows linearly in the buffer size at fixed policy,
    so the requirement scales as ``ess_floor / ess_per_episode``. This is the
    rule we use in place of a flat episode count: **match the effective sample
    size across instances, not the nominal one.**
    """
    d = fisher_ess(team, key)
    n_ep = n_episodes_used
    per_ep = (d['ess'] / n_ep) if (n_ep and n_ep > 0) else float('nan')
    need = (ess_floor / per_ep) if per_ep and per_ep > 0 else float('inf')
    d.update(ess_floor=ess_floor, ess_per_episode=per_ep,
             recommended_episodes=(float(need) if np.isfinite(need)
                                   else float('inf')),
             adequate=bool(d['ess'] >= ess_floor))
    return d


def regime_report(inst, key=0) -> dict:
    """One call a deployer makes before running CURB: is the local model
    applicable to *this* frozen policy, and if not, why not."""
    from .analysis import spearman  # noqa: F401  (kept for callers)
    s = inst.summary()
    d = recommended_episodes(inst.team, key,
                             n_episodes_used=s.get('n_sea', None))
    H = float(s.get('entropy', float('nan')))
    if d['adequate']:
        verdict, advice = 'ok', 'the local model is adequately sampled'
    elif np.isfinite(d['recommended_episodes']):
        verdict = 'undersampled'
        advice = (f"collect ~{d['recommended_episodes']:.0f} search-split "
                  'histories (rollouts of pi^0 only, no candidate evaluations) '
                  'to reach the ESS floor')
    else:
        verdict = 'degenerate'
        advice = ('the head is deterministic at every sampled history; no '
                  'amount of sampling recovers curvature. Use an '
                  'evaluation-based score (singleton ablation) and pay its '
                  'policy-evaluation cost.')
    d.update(entropy=H, verdict=verdict, advice=advice)
    return d
