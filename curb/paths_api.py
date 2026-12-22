"""High-level path construction on top of a frozen instance.

Every path type produces the same object (``curb.path.Path``), so downstream
code -- certification, frontier plots, regret -- does not care how the path was
built.  This is the path-independence of the certificate made concrete.
"""
from __future__ import annotations

import numpy as np

from .config import PROTOCOL
from .linalg import ridge_lambda
from .path import Path, OperatingPoint, candidate_sets, greedy_path
from .projection import RestrictedForm
from .stage0.common import CERT, SEARCH

__all__ = ["curb_path", "score_path_from_channel", "oracle_path",
           "repair_variant", "path_gate_matrices"]


def _form_fn(inst, key=SEARCH, route="auto"):
    return lambda g: inst.form(g, key, route)


def curb_path(inst, action_type="edge", repair="projection", score="curb",
              T_re=1, kappa=None, beta_floor=0.0, max_steps=None,
              lambda_mode="per_step", key=SEARCH, verbose=False, Q=4,
              repair_temperature=None):
    """``score='path'`` uses the re-anchored path-integral cost of
    ``curb.pathcost`` (the manuscript's own re-anchoring applied *within* a
    removal), which is markedly better calibrated than the single-anchor form.
    ``score='path_diag'`` is its diagonal control.

    ``repair_temperature`` builds a **separate** form for the repair. Scoring
    and repair want different metrics: the score must rank candidates and needs
    tempering on a confident policy; the repair must reconstruct the aggregate
    for the *deployed* (untempered) policy. Pass ``1.0`` to repair in the true
    Fisher metric while scoring at ``inst.temperature``."""
    kappa = PROTOCOL["kappa"] if kappa is None else kappa
    path_fn = None
    if score == "lintv":
        from .lintv import LinearTV
        cache = {}

        def path_fn(g, C, mode):
            k = np.asarray(g).tobytes()
            if cache.get("k") != k:
                cache["k"] = k
                cache["lt"] = LinearTV(inst, key=key,
                                       temperature=inst.temperature, gbar=g)
            return cache["lt"].score_one(g, C)
    elif score.startswith("path"):
        from .pathcost import path_cost

        def path_fn(g, C, mode):
            m = "diag" if mode == "path_diag" else "block"
            rep = (repair == "projection") and mode == "path_curb"
            return path_cost(inst, C, Q=Q, key=key, kappa=kappa,
                             repair=rep, gbar=g, mode=m)
    rep_fn = None
    if repair_temperature is not None:
        rep_fn = (lambda g: inst.form(g, key, temperature=float(
            repair_temperature)))
    return greedy_path(inst.chan, _form_fn(inst, key), action_type=action_type,
                       kappa=kappa, eps_G=PROTOCOL["eps_G"], score=score,
                       repair=repair, T_re=T_re, beta_floor=beta_floor,
                       max_steps=max_steps, alpha_bar=inst.team.alpha_bar(key),
                       lambda_mode=lambda_mode, verbose=verbose,
                       path_fn=path_fn, repair_form_fn=rep_fn,
                       g0=inst.ones())


def score_path_from_channel(inst, channel_score, action_type="edge",
                            repair="none", key=SEARCH, beta_floor=0.0,
                            max_steps=None):
    """Baseline path: remove in ascending order of a per-channel score."""
    kappa = PROTOCOL["kappa"]
    return greedy_path(inst.chan, _form_fn(inst, key), action_type=action_type,
                       kappa=kappa, eps_G=PROTOCOL["eps_G"], score="external",
                       external_score=np.asarray(channel_score), repair=repair,
                       T_re=np.inf, beta_floor=beta_floor, max_steps=max_steps,
                       alpha_bar=inst.team.alpha_bar(key), g0=inst.ones())


def oracle_path(inst, action_type="edge", repair="none", key=SEARCH,
                beta_floor=0.0, max_steps=None, target="tv"):
    """Candidate-class *behavioural* oracle: at each greedy step evaluate the
    realised divergence of every candidate on the search split and take the
    best.  This is the direct-evaluation counterpart of CURB's scoring rule and
    the right efficiency reference."""
    m = len(inst.chan)
    n_real = len(getattr(inst.chan, 'real', np.arange(m)))
    g = inst.ones()
    S = np.zeros(m, dtype=bool)
    path = Path(action_type=action_type,
                meta=dict(score=f"oracle_{target}", repair=repair,
                          evaluations=0))
    path.points.append(OperatingPoint(0, np.array([], dtype=int), g.copy(),
                                      1.0, 0.0, 0.0, 0.0))
    n_eval = 0
    step = 0
    while True:
        survivors = np.where(~S)[0]
        if survivors.size == 0:
            break
        cands = candidate_sets(inst.chan, survivors, action_type)
        if not cands:
            break
        vals = []
        for C in cands:
            gt = g.copy()
            gt[C] = 0.0
            v = (inst.D_tv(gt, key) if target == "tv" else inst.D_kl(gt, key))
            n_eval += 1
            vals.append(v / len(C))
        best = int(np.argmin(vals))
        C = cands[best]
        if (S.sum() + C.size) / n_real > 1.0 - beta_floor + 1e-12:
            break
        gt = g.copy()
        gt[C] = 0.0
        cost = inst.D_tv(gt, key) if target == "tv" else inst.D_kl(gt, key)
        g = gt
        S[C] = True
        step += 1
        path.points.append(OperatingPoint(step, np.where(S)[0].copy(), g.copy(),
                                          float(1.0 - S.sum() / n_real), float(cost),
                                          float(cost), float("nan")))
        if max_steps is not None and step >= max_steps:
            break
    path.meta["evaluations"] = n_eval
    return path


def repair_variant(inst, S_removed, mode, key=SEARCH, kappa=None):
    """Gate vector implementing one repair mode for a *fixed* removal set."""
    m = len(inst.chan)
    g = inst.ones()
    S_removed = np.asarray(S_removed, dtype=int)
    if mode == "none" or mode == "state_renorm":
        g[S_removed] = 0.0
        return g
    if mode == "mean_renorm":
        ab = inst.team.alpha_bar(key)
        g[S_removed] = 0.0
        for i in set(inst.chan.recv[S_removed].tolist()):
            blk = inst.chan.blocks[i]
            dead = blk[g[blk] == 0.0]
            lost = float(ab[dead].sum()) / max(float(ab[blk].sum()), 1e-12)
            live = blk[g[blk] != 0.0]
            g[live] = 1.0 / max(1.0 - lost, 1e-3)
        return g
    if mode == "projection":
        kappa = PROTOCOL["kappa"] if kappa is None else kappa
        g1 = inst.ones()
        G = inst.form(g1, key)
        lam = ridge_lambda(G, kappa, PROTOCOL["eps_G"])
        rf = RestrictedForm.from_form(G + lam * np.eye(m))
        g = g1 + rf.repair(g1, S_removed)
        g[S_removed] = 0.0
        return g
    raise ValueError(mode)


def path_gate_matrices(inst, path):
    return [inst.gate_matrix(p.g) for p in path.points]
