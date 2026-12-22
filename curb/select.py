"""The regime-adaptive configuration rule (fixed in advance).

CURB's removal cost is a *curvature*: it measures how fast the receiver's action
distribution moves under an infinitesimal change of the gate. That is the right
object exactly when the head has curvature to measure. On a near-deterministic
policy it does not: ``F_i = W^T(diag pi - pi pi^T) W -> 0`` at almost every
history, and what realised behaviour actually does under a *finite* removal is
flip an arg-max, which is a first-order event in the logits and does not vanish
with confidence.

Measured (``curb/diagnostics.py``): at
``H = 0.0025`` the Kish effective sample size of the Fisher mass is 1.4 % of the
buffer against 81 % at ``H = 0.80``; raising the buffer 16x raises the ESS
proportionally and changes neither ``tr(G)`` nor the ranking. So the regime is
not undersampled -- the local model is genuinely uninformative there, and the
remedy is a different score, not a bigger budget.

The rule below is decided entirely on the **search** split: the action entropy
of the frozen policy on stored histories, and ``select_temperature``. It costs
no policy evaluation, touches no held-out data, and leaves the path, the repair
and the certificate exactly as they are.
"""
from __future__ import annotations

import numpy as np

__all__ = ["TAU_H", "regime_of", "select_config", "describe"]

# Registered in the pre-specified rule. The measured gain over the fixed choice has a
# 95 % interval excluding zero for every threshold in [0.01, 0.30], so the
# value is not a knife edge; 0.05 sits in the middle of the flat region.
TAU_H = 0.05


def regime_of(entropy: float, tau_H: float = TAU_H) -> str:
    """``'degenerate'`` if the head is effectively deterministic, else ``'local'``."""
    return 'degenerate' if float(entropy) < tau_H else 'local'


def select_config(inst, key=0, tau_H: float = TAU_H, grid=None,
                  verbose: bool = False) -> dict:
    """Choose the score and the temperature for one frozen policy.

    Returns ``{'score', 'temperature', 'regime', 'entropy', 'T_grid', 'why'}``.
    ``score`` is a value ``curb.paths_api.curb_path`` accepts directly.
    """
    from .stage0.common import SEARCH
    from .weights import select_temperature
    if key != SEARCH:
        raise ValueError('select_config must run on the search split')
    H = float(inst.summary().get('entropy', float('nan')))
    kw = {} if grid is None else dict(grid=tuple(grid))
    T, table = select_temperature(inst, SEARCH, n_sets=100,
                                  seed=getattr(inst, 'seed', 0), **kw)
    reg = regime_of(H, tau_H)
    score = 'lintv' if reg == 'degenerate' else 'curb'
    why = ('the head is deterministic at almost every history, so the Fisher '
           'has no curvature to measure; the first-order linearised-TV score '
           'tracks the arg-max flips that realised behaviour actually consists '
           'of' if reg == 'degenerate' else
           'the head retains enough stochasticity for the local model to be '
           'informative, so the Schur removal cost applies')
    out = dict(score=score, temperature=float(T), regime=reg, entropy=H,
               tau_H=float(tau_H), why=why,
               T_grid={str(k): float(v) for k, v in dict(table).items()})
    if verbose:
        print(describe(out))
    return out


def describe(cfg: dict) -> str:
    return (f"regime={cfg['regime']} (H={cfg['entropy']:.4f} vs tau={cfg['tau_H']}) "
            f"-> score={cfg['score']}, T={cfg['temperature']:g}\n  {cfg['why']}")
