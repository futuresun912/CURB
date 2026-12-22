"""Greedy, re-anchored path construction (the CURB path algorithm)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .linalg import ridge_lambda
from .projection import RestrictedForm, block_cost, diag_fisher_cost

__all__ = ["OperatingPoint", "Path", "candidate_sets", "greedy_path", "score_path"]


# ---------------------------------------------------------------------------
@dataclass
class OperatingPoint:
    k: int
    S: np.ndarray            # removed channels (global indices)
    g: np.ndarray            # gate vector
    beta: float              # logical occupancy 1 - |S|/|E|
    step_cost: float         # C_{S_t u C}(g^(t))  at the step that created it
    cum_cost: float          # sum of step costs so far (path length)
    anchored_cost: float     # C_{S_k}(1) recomputed at the *initial* form
    lam: float = float("nan")


@dataclass
class Path:
    points: list[OperatingPoint] = field(default_factory=list)
    action_type: str = "edge"
    meta: dict = field(default_factory=dict)

    def gates(self) -> list[np.ndarray]:
        return [p.g for p in self.points]

    def betas(self) -> list[float]:
        return [p.beta for p in self.points]

    def at_beta(self, beta: float) -> OperatingPoint:
        """The point with the largest removal whose occupancy is >= beta."""
        ok = [p for p in self.points if p.beta >= beta - 1e-12]
        return min(ok, key=lambda p: p.beta) if ok else self.points[-1]


# ---------------------------------------------------------------------------
def candidate_sets(chan, survivors: np.ndarray, action_type: str
                   ) -> list[np.ndarray]:
    """The remaining actions ``C_t`` of the path's type.

    Virtual (non-transmitted) coordinates are never candidates: they cost no
    bandwidth, so removing them would buy nothing."""
    real = getattr(chan, 'real', None)
    if real is not None:
        survivors = np.intersect1d(survivors, real)
    surv = set(int(x) for x in survivors)
    if action_type == "edge":
        return [np.array([q]) for q in sorted(surv)]
    if action_type == "send":
        out = []
        for j in range(chan.n_agents):
            C = np.array(sorted(surv.intersection(set(chan.out_edges(j).tolist()))),
                         dtype=int)
            if C.size:
                out.append(C)
        return out
    if action_type == "recv":
        out = []
        for i in range(chan.n_agents):
            C = np.array(sorted(surv.intersection(set(chan.in_edges(i).tolist()))),
                         dtype=int)
            if C.size:
                out.append(C)
        return out
    if action_type == "mixed":
        # the union of the three structural families.  The greedy already
        # normalises by |C|, so a sender-muting competes with a single edge on
        # cost per channel freed; nothing else changes, and the resulting path
        # is still nested.  Duplicates (a sender with one surviving out-edge is
        # also an edge action) are removed.
        seen, out = set(), []
        for at in ("edge", "send", "recv"):
            for C in candidate_sets(chan, survivors, at):
                k = tuple(int(x) for x in C)
                if k not in seen:
                    seen.add(k)
                    out.append(C)
        return out
    raise ValueError(f"unknown action type {action_type}")


# ---------------------------------------------------------------------------
def _apply_repair(g: np.ndarray, rf: RestrictedForm, C: np.ndarray, mode: str,
                  alpha_bar: np.ndarray | None, chan) -> np.ndarray:
    g = g.copy()
    if mode == "projection":
        g = g + rf.repair(g, C)
        g[C] = 0.0
    elif mode == "none":
        g[C] = 0.0
    elif mode == "mean_renorm":
        # g_ik <- g_ik / (1 - sum_{j in S_i} alpha_bar_ij) for surviving k of the
        # affected receivers; exactly the feasible displacement of the mean-renormalisation repair.
        if alpha_bar is None:
            raise ValueError("mean_renorm needs alpha_bar")
        g[C] = 0.0
        for i in set(chan.recv[C].tolist()):
            blk = chan.blocks[i]
            removed = blk[g[blk] == 0.0]
            lost = float(alpha_bar[removed].sum())
            denom = max(1.0 - lost, 1e-3)
            live = blk[g[blk] != 0.0]
            g[live] = g[live] / denom
    else:
        raise ValueError(f"unknown repair mode {mode}")
    return g


def _candidate_score(rf: RestrictedForm, g: np.ndarray, C: np.ndarray,
                     mode: str, G_raw: np.ndarray,
                     external: np.ndarray | None,
                     G_lam: np.ndarray | None = None,
                     path_fn=None) -> float:
    if mode in ("path", "path_diag", "path_curb", "lintv"):
        if path_fn is None:
            raise ValueError("path scoring needs a path_fn")
        return path_fn(g, C, mode)
    if mode == "curb":
        return rf.cost(g, C)
    if mode == "block":
        # joint, but *without* crediting compensation from the survivors: the
        # exact local cost of the configuration a no-repair variant deploys
        return block_cost(G_lam if G_lam is not None else G_raw, g, C)
    if mode == "independent":
        return float(sum(rf.cost(g, np.array([q])) for q in C))
    if mode == "diag":
        return diag_fisher_cost(G_raw, g, C)
    if mode == "external":
        return float(np.asarray(external)[C].sum())
    raise ValueError(f"unknown score mode {mode}")


def greedy_path(chan, form_fn: Callable[[np.ndarray], np.ndarray],
                action_type: str = "edge",
                kappa: float = 1e-3,
                eps_G: float = 1e-10,
                score: str = "curb",
                repair: str = "projection",
                T_re: int = 1,
                max_steps: int | None = None,
                beta_floor: float = 0.0,
                external_score: np.ndarray | None = None,
                alpha_bar: np.ndarray | None = None,
                path_fn=None,
                repair_form_fn: Callable[[np.ndarray], np.ndarray] | None = None,
                lambda_mode: str = "per_step",
                normalise_by_size: bool = True,
                g0: np.ndarray | None = None,
                verbose: bool = False) -> Path:
    """The CURB path algorithm.

    ``form_fn(g) -> G`` returns the (unregularised) Fisher pullback form at the
    current gate setting.  With ``T_re = 1`` it is called at every step
    (CURB); ``T_re = np.inf`` reuses the form built at ``g^(0)``.

    ``repair_form_fn`` optionally supplies a **second** form used only for the
    repair.  The two jobs are different: the score has to *rank* candidates, and
    on a confident policy it needs tempering to stop being rank-deficient; the
    repair has to *reconstruct* the lost aggregate, and it is deployed on the
    real policy, so it wants the untempered metric. Using one tempered form for
    both computes the repair coefficients in a geometry the deployed policy does
    not have -- measured to cost the whole zero-bandwidth result on Traffic
    Junction (+66 % -> +13 % of the communication benefit at beta = 0). Defaults
    to ``form_fn``, which reproduces the single-form behaviour exactly.
    """
    m = len(chan)
    n_real = len(getattr(chan, 'real', np.arange(m)))
    g = np.ones(m, dtype=np.float64)
    if hasattr(chan, 'virtual'):
        g[chan.virtual] = 0.0
    if g0 is not None:
        g = np.asarray(g0, dtype=np.float64).copy()
    S = np.zeros(m, dtype=bool)
    path = Path(action_type=action_type,
                meta=dict(score=score, repair=repair, T_re=T_re, kappa=kappa,
                          lambda_mode=lambda_mode))

    g_init = g.copy()
    G0 = form_fn(g)
    lam0 = ridge_lambda(G0, kappa, eps_G)
    G_cur, lam_cur = G0, lam0
    G_lam_cur = G_cur + lam_cur * np.eye(m)
    _blocks = getattr(chan, 'blocks', None)
    rf = RestrictedForm.from_form(G_lam_cur, blocks=_blocks)
    rf0 = RestrictedForm.from_form(G0 + lam0 * np.eye(m), blocks=_blocks)
    # the repair's own metric (defaults to the scoring one)
    def _rf_repair(gv):
        if repair_form_fn is None:
            return rf
        Gr = repair_form_fn(gv)
        return RestrictedForm.from_form(
            Gr + ridge_lambda(Gr, kappa, eps_G) * np.eye(m), blocks=_blocks)
    rf_rep = _rf_repair(g)

    path.points.append(OperatingPoint(k=0, S=np.array([], dtype=int), g=g.copy(),
                                      beta=1.0, step_cost=0.0, cum_cost=0.0,
                                      anchored_cost=0.0, lam=lam_cur))
    cum = 0.0
    step = 0
    while True:
        survivors = np.where(~S)[0]
        if survivors.size == 0:
            break
        cands = candidate_sets(chan, survivors, action_type)
        if not cands:
            break
        # would the next action take us below the floor?
        scores = []
        for C in cands:
            val = _candidate_score(rf, g, C, score, G_cur, external_score,
                                   G_lam_cur, path_fn)
            scores.append(val / (len(C) if normalise_by_size else 1))
        best = int(np.argmin(scores))
        C = cands[best]
        if (S.sum() + C.size) / n_real > 1.0 - beta_floor + 1e-12:
            break

        step_cost = _candidate_score(rf, g, C, score, G_cur, external_score,
                                     G_lam_cur, path_fn)
        g = _apply_repair(g, rf_rep, C, repair, alpha_bar, chan)
        S[C] = True
        cum += step_cost
        step += 1
        # cost of the whole removed set measured at the *initial* anchor
        try:
            anchored = rf0.cost(g_init, np.where(S)[0])
        except Exception:
            anchored = float("nan")
        beta = 1.0 - S.sum() / n_real
        path.points.append(OperatingPoint(k=step, S=np.where(S)[0].copy(),
                                          g=g.copy(), beta=float(beta),
                                          step_cost=float(step_cost),
                                          cum_cost=float(cum),
                                          anchored_cost=float(anchored),
                                          lam=lam_cur))
        if verbose:
            print(f"  step {step:3d} beta={beta:.3f} C={C.tolist()} "
                  f"cost={step_cost:.5g}")
        if max_steps is not None and step >= max_steps:
            break
        if beta <= beta_floor + 1e-12:
            break

        survivors = np.where(~S)[0]
        if survivors.size == 0:
            break
        refresh = (T_re == 1) or (np.isfinite(T_re) and step % int(T_re) == 0)
        if refresh:
            G_cur = form_fn(g)
            if lambda_mode == "per_step":
                # The per-step ridge is kappa * (mean diagonal of the SURVIVOR
                # block). On a near-deterministic policy the path removes the
                # few channels carrying all the curvature within a couple of
                # steps, the survivor trace collapses toward zero, and the
                # ridge collapses with it to `kappa * eps_G` = 1e-15 -- below
                # float64 round-off, so the block is numerically indefinite and
                # the Cholesky dies. That is what killed `hallway/ic3net/s3`,
                # one of 132 frontier runs.
                #
                # Floor it at 1e-8 of the ridge the FULL form earned. That is
                # eight orders below any value a healthy path uses, so it binds
                # only where the trace has collapsed, and it keeps the ridge
                # meaningful in the units the form actually has.
                lam_cur = max(
                    ridge_lambda(G_cur[np.ix_(survivors, survivors)],
                                 kappa, eps_G),
                    1e-8 * lam0)
            else:
                lam_cur = lam0
            G_lam_cur = G_cur + lam_cur * np.eye(m)
            A = G_lam_cur[np.ix_(survivors, survivors)]
            rf = RestrictedForm.from_form(
                _embed(A, survivors, m), survivors=survivors, blocks=_blocks)
            if repair_form_fn is not None:
                Gr = repair_form_fn(g)
                Gr = Gr + ridge_lambda(Gr, kappa, eps_G) * np.eye(m)
                rf_rep = RestrictedForm.from_form(
                    _embed(Gr[np.ix_(survivors, survivors)], survivors, m),
                    survivors=survivors)
            else:
                rf_rep = rf
        else:
            rf = rf.remove(C)
            rf_rep = rf_rep.remove(C) if repair_form_fn is not None else rf
    return path


def _embed(A: np.ndarray, survivors: np.ndarray, m: int) -> np.ndarray:
    """Place a survivor-sized matrix back into an ``m x m`` frame (identity on
    the removed block so that the Cholesky in ``from_form`` stays well posed)."""
    out = np.eye(m)
    out[np.ix_(survivors, survivors)] = A
    return out


# ---------------------------------------------------------------------------
def score_path(chan, G: np.ndarray, kappa: float, eps_G: float,
               sets: Sequence[np.ndarray], gbar: np.ndarray | None = None
               ) -> np.ndarray:
    """``C_S`` for a batch of sets at a single (fixed) form (ranking-correlation study)."""
    m = len(chan)
    if gbar is None:
        gbar = np.ones(m)
    lam = ridge_lambda(G, kappa, eps_G)
    rf = RestrictedForm.from_form(G + lam * np.eye(m))
    return np.array([rf.cost(gbar, S) for S in sets])
