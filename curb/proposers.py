"""Several proposers, one short validation rollout, one certificate.

The certificates hold for any configuration frozen before the certification data are drawn, whoever
proposed it. When the pruned team may run on a few validation episodes, the candidates of several
scoring rules can therefore compete: ``propose`` builds their paths on the search split, and
``choose_by_validation`` keeps, per budget, the candidate with the best task metric in one short rollout.
This matters most on recurrent and multi-round communication, where no single rule is best everywhere.

The validation rollout must stay disjoint from the certification data (its seeds are its own).
"""
from __future__ import annotations

import numpy as np

from .comparators import decouple_virtual, euclid_gram
from .config import PROTOCOL, make_env
from .eval.rollout import evaluate_multi
from .path import greedy_path
from .paths_api import curb_path, score_path_from_channel
from .stage0.common import SEARCH

__all__ = ['METHODS', 'reconstruction_gram', 'propose', 'choose_by_validation']

#: Candidate methods; the order breaks ties in ``choose_by_validation``.
METHODS = ('CURB', 'CURB_edge', 'CURB_edge_closed', 'SparseGPT_style', 'diag_Fisher', 'msg_norm')


def reconstruction_gram(inst):
    """The SparseGPT-style Hessian: the Gram of the channels' contributions to the received aggregate,
    with the virtual coordinates (CURB's addition) decoupled."""
    team = inst.team
    G = euclid_gram(team, SEARCH) if team.affine else team.euclid_gram(SEARCH)
    return decouple_virtual(G, inst.chan)


def propose(inst, budgets=None, repair_iters=150):
    """Candidate paths of the six methods on the search split (no rollout).

    ``CURB``: both action types, TV refinement, best type per budget; ``CURB_edge``: single channels only;
    ``CURB_edge_closed``: the same without TV refinement; the other three are single-channel baselines
    (SparseGPT-style reconstruction, diagonal Fisher, message norm). All gates are in the V = 2 basis, which
    ``inst`` carries on return.
    Returns ``{'config', 'budgets', 'candidates': {method: [one point per budget]}}``."""
    from .method import GRID, c2_points, configure, point_at_or_below, refine_gates, reset_basis
    budgets = tuple(b for b in GRID if b < 1.0) if budgets is None else tuple(budgets)
    reset_basis(inst)
    cfg = configure(inst)
    G_rec = reconstruction_gram(inst)
    paths = {('CURB', at): curb_path(inst, at, score=cfg['score'], repair='projection') for at in ('edge', 'send')}
    paths['diag_Fisher'] = curb_path(inst, 'edge', score='diag', repair='none')
    paths['SparseGPT_style'] = greedy_path(
        inst.chan, lambda g: G_rec, action_type='edge', kappa=PROTOCOL['kappa'], eps_G=PROTOCOL['eps_G'],
        score='curb', repair='projection', T_re=np.inf, alpha_bar=inst.team.alpha_bar(SEARCH), g0=inst.ones())
    paths['msg_norm'] = score_path_from_channel(inst, inst.team.message_norm(SEARCH), 'edge')

    def closed(path):
        return [dict(target_beta=float(b), beta=float(pt.beta), S=np.asarray(pt.S, int), g=np.array(pt.g, float),
                     action_type='edge') for b, pt in ((b, point_at_or_below(path, b)) for b in budgets)]

    by_type = {}
    for at in ('edge', 'send'):
        pts = closed(paths[('CURB', at)])
        todo = [p for p in pts if len(p['S'])]
        fits = iter(refine_gates(inst, [p['S'] for p in todo], [p['g'] for p in todo], iters=repair_iters))
        by_type[at] = [dict(p, g=next(fits) if len(p['S']) else p['g']) for p in pts]
    cand = {'CURB': c2_points(inst, by_type, budgets), 'CURB_edge': by_type['edge'],
            'CURB_edge_closed': closed(paths[('CURB', 'edge')])}
    for name in ('SparseGPT_style', 'diag_Fisher', 'msg_norm'):
        cand[name] = closed(paths[name])
    for name, pts in cand.items():
        for p in pts:
            p['method'] = name
    return dict(config=cfg, budgets=budgets, candidates=cand)


def choose_by_validation(inst, proposals, copies=2048, steps=500, env_seed=None, roll_seed=9191):
    """Per budget, the candidate with the best task metric in one rollout of all distinct gate vectors.

    ``copies`` environment copies in total are shared by the candidates. Returns one point per budget
    (with its ``method`` and ``validation_metric``), ready for the certificates."""
    cand = proposals['candidates']
    names = [m for m in METHODS if m in cand] + [m for m in cand if m not in METHODS]
    gates, gid = [], {}
    for m in names:
        for j, p in enumerate(cand[m]):
            k = next((i for i, g in enumerate(gates) if np.array_equal(g, p['g'])), None)
            if k is None:
                gates.append(p['g'])
                k = len(gates) - 1
            gid[(m, j)] = k
    env = make_env(inst.env_name, seed=300000 + inst.seed if env_seed is None else int(env_seed), batch=int(copies))
    res = evaluate_multi(env, inst.policy, [inst.gate_matrix(g) for g in gates], n_steps=steps, device=inst.device,
                         seed=roll_seed, vgate_list=[inst.virtual_matrix(g) for g in gates])
    out = []
    for j in range(len(proposals['budgets'])):
        best = max(names, key=lambda m: (res[gid[(m, j)]]['metric'], -names.index(m)))
        out.append(dict(cand[best][j], method=best, validation_metric=float(res[gid[(best, j)]]['metric'])))
    return out
