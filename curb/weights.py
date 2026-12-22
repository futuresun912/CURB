"""Re-weighting the outer expectation of the pullback form.

The Fisher form weights each history by the receiver's *local uncertainty*:
``F_i = W^T(diag pi - pi pi^T)W`` vanishes as the head becomes confident. The
quantity the deployment tables care about is the *return* loss, and the realised
behavioural change is driven by the histories at which a perturbation crosses the
decision boundary. On a confident policy those two sets are nearly disjoint,
which is the single measured root cause of every negative result we obtained
(see the regime analysis in the paper).

Two weightings are provided. Both keep the form PSD and block diagonal, so
the closed-form repair, the downdate and the certificate are untouched; both are computed
from the *search* split only.

``advantage_weights``   w_e = (A_e / sd(A))^2, the squared centred advantage.
                        ``E_e[w_e psi^T F psi]`` measures where a perturbation
                        would change the *return*, not merely the behaviour.
``uniform_weights``     the identity (the manuscript's form).

The temperature knob lives on the form itself (``GatedTeam.form(temperature=)``)
and is the complementary fix: it restores curvature at confident histories
instead of re-weighting between them.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["advantage_weights", "uniform_weights", "combine", "advantage_tv"]


def uniform_weights(inst, key=0):
    return None


def advantage_weights(inst, key=0, clip=10.0, power=2.0, floor=0.0):
    """``w_e = clip((A_e/sd A)^power)`` on the *live* samples of a split.

    ``A_e = R_e - V(tau_e)`` uses the stored discounted return-to-go and the
    frozen critic, both already on hand: no environment interaction and no new
    model. The weights are normalised to mean one so the form keeps its scale
    (and therefore the ridge rule ``lambda = kappa tr(G)/|E|`` keeps its meaning).
    """
    c = inst.team._get(key)
    S = c["S"]
    idx = c["idx"]
    if S.ret is None:
        raise ValueError("sampler did not store returns")
    obs = torch.as_tensor(S.obs[idx], dtype=torch.float32, device=inst.device)
    with torch.no_grad():
        v = inst.policy.value(obs).cpu().numpy().astype(np.float64)
    adv = np.asarray(S.ret, dtype=np.float64)[idx] - v
    sd = adv.std()
    if sd <= 0:
        return None
    w = np.abs(adv / sd) ** power
    w = np.clip(w, floor, clip)
    m = w.mean()
    return w / m if m > 0 else None


def combine(*ws):
    out = None
    for w in ws:
        if w is None:
            continue
        out = np.asarray(w, dtype=np.float64) if out is None else out * np.asarray(w)
    if out is None:
        return None
    return out / out.mean()


# ---------------------------------------------------------------------------
# choosing the temperature without touching held-out data
# ---------------------------------------------------------------------------
def select_temperature(inst, key=0, grid=(1.0, 2.0, 4.0, 8.0, 16.0),
                       n_sets=120, seed=0, target='tv', score='block',
                       one_se=True, n_boot=200, return_table=False):
    """Pick ``T`` on the **search split**, by the criterion the score is for.

    A temperature chosen by looking at the certification split, or at realised
    return, would be selection on the evaluation. This picks ``T`` by how well
    the score ranks the divergence that the *same* split already measures --- a
    quantity available at deployment time, needing no environment interaction and
    no held-out data. Returns ``(T_best, table)``.

    ``one_se`` applies the one-standard-error rule: among the temperatures whose
    criterion is within one bootstrap standard error of the best, take the
    **smallest**. This is not cosmetic. The criterion is often bimodal and
    nearly flat between its two modes -- measured on Traffic/TarMAC the gap
    between ``T = 1`` (0.815) and ``T = 16`` (0.787) is 0.028 while the
    resampling spread is larger, so the plain arg-max flips between them across
    draws of the same split. The consequence is not small: the tempered form
    computes the repair in a geometry the deployed policy does not have, and on
    that instance the flip costs the zero-bandwidth result 53 points of the
    communication benefit. Tempering is a *remedy* for rank-deficiency, not an
    improvement in itself, so when two temperatures are statistically
    indistinguishable the conservative choice is the one that distorts the true
    geometry least.

    ``key`` is asserted to be the search split. Choosing a hyper-parameter by
    looking at ``D_cert`` would void the path certificate -- the certified family has to be
    fixed independently of the certification sample -- so this is a hard error
    rather than a convention (fixed in advance).
    """
    import numpy as np
    from .stage0.common import SEARCH as _SEARCH
    if key != _SEARCH:
        raise ValueError(
            f'select_temperature must run on the search split (key={_SEARCH}); '
            f'got key={key}. Selecting T on the certification split voids the '
            'certificate.')
    from .analysis import partial_spearman
    from .config import PROTOCOL
    from .linalg import ridge_lambda
    from .projection import RestrictedForm, block_cost, diag_fisher_cost
    from .sets import sample_sets

    m = len(inst.chan)
    g1 = inst.ones()
    sets = sample_sets(inst.chan, n_sets=n_sets, seed=seed)
    sizes = np.array([len(S) for S in sets], float)
    # the target is measured on the SEARCH split, which the path is allowed to use
    D = np.array([(inst.D_tv(inst.gate_of(S), key) if target == 'tv'
                   else inst.D_kl(inst.gate_of(S), key)) for S in sets])
    table, raw = {}, {}
    for T in grid:
        G = inst.form(g1, key, temperature=T, weights=None)
        lam = ridge_lambda(G, PROTOCOL['kappa'], PROTOCOL['eps_G'])
        Gl = G + lam * np.eye(m)
        if score == 'diag':
            sv = np.array([diag_fisher_cost(G, g1, S) for S in sets])
        elif score == 'schur':
            rf = RestrictedForm.from_form(Gl)
            sv = np.array([rf.cost(g1, S) for S in sets])
        else:
            sv = np.array([block_cost(Gl, g1, S) for S in sets])
        table[float(T)] = float(partial_spearman(sv, D, sizes))
        raw[float(T)] = sv
    # bootstrap the criterion over candidate sets to get its standard error
    rng = np.random.default_rng(9000 + seed)
    n = len(sets)
    se = {T: 0.0 for T in table}
    if one_se and n > 8 and n_boot > 1:
        boot = {T: [] for T in table}
        for _ in range(int(n_boot)):
            idx = rng.integers(0, n, n)
            if np.ptp(sizes[idx]) == 0:
                continue
            for T, sv in raw.items():
                boot[T].append(partial_spearman(sv[idx], D[idx], sizes[idx]))
        se = {T: (float(np.nanstd(v, ddof=1)) if len(v) > 2 else 0.0)
              for T, v in boot.items()}
    best_T = max(table, key=lambda k: table[k])
    if one_se:
        thresh = table[best_T] - se.get(best_T, 0.0)
        within = [T for T in sorted(table) if table[T] >= thresh]
        best_T = min(within) if within else best_T
    if return_table:
        return best_T, table, se
    return best_T, table


def select_kappa(inst, key=0, grid=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
                 temperature=None, n_sets=120, seed=0, criterion='repair'):
    """Pick the ridge scale ``kappa`` on the **search split**.

    The manuscript fixes ``kappa`` across environments and ablates it over four
    orders of magnitude (see the paper). It does not have to be a constant: the
    quantity it trades off -- how far the repair may move the survivors
    (the ridge-monotonicity result) -- is measurable on the search split without any
    held-out data or environment interaction.

    ``criterion='repair'`` picks the ``kappa`` whose *repaired* configuration has
    the smallest realised divergence on that split, which is exactly what the
    ridge is for.  ``criterion='rank'`` picks the one whose score ranks the
    unrepaired divergence best.  Returns ``(kappa_best, table)``.
    """
    import numpy as np
    from .analysis import partial_spearman
    from .config import PROTOCOL
    from .linalg import ridge_lambda
    from .projection import RestrictedForm, block_cost
    from .sets import sample_sets

    m = len(inst.chan)
    g1 = inst.ones()
    T = inst.temperature if temperature is None else temperature
    sets = sample_sets(inst.chan, n_sets=n_sets, seed=seed)
    sizes = np.array([len(S) for S in sets], float)
    G = inst.form(g1, key, temperature=T, weights=None)
    table = {}
    D_ref = None
    for kap in grid:
        lam = ridge_lambda(G, kap, PROTOCOL['eps_G'])
        Gl = G + lam * np.eye(m)
        rf = RestrictedForm.from_form(Gl)
        if criterion == 'rank':
            sv = np.array([block_cost(Gl, g1, S) for S in sets])
            if D_ref is None:
                D_ref = np.array([inst.D_tv(inst.gate_of(S), key) for S in sets])
            table[float(kap)] = float(partial_spearman(sv, D_ref, sizes))
        else:
            tot = 0.0
            for S in sets:
                g = g1 + rf.repair(g1, S)
                g[np.asarray(S, dtype=int)] = 0.0
                tot += inst.D_tv(g, key)
            table[float(kap)] = -float(tot / len(sets))   # smaller is better
    best = max(table, key=lambda k: table[k])
    return best, table


# ---------------------------------------------------------------------------
# advantage-weighted realised distance (the performance-difference surrogate)
# ---------------------------------------------------------------------------
def advantage_tv(inst, g, key=0, w=None, power=1.0, clip=10.0):
    """``D^A(g) = E_e[ w_e X_e ]`` with ``w_e ∝ |A_e|``.

    The performance-difference lemma writes the return gap as an expectation of
    the policy change *weighted by the advantage*, so plain ``D^TV`` -- which
    weights every history equally -- spends most of its mass on states where
    every action is equally good.  ``D^A`` is the same unbiased bounded
    estimator ``X_e`` re-weighted by the frozen critic's advantage magnitude; it
    needs no environment interaction and no new model.

    Pass a precomputed ``w`` (from :func:`advantage_weights`) to avoid a critic
    pass per gate.
    """
    import numpy as _np
    if w is None:
        w = advantage_weights(inst, key, power=power, clip=clip)
    X = inst.X_values(g, key)
    if w is None:
        return float(X.mean())
    c = inst.team._get(key)
    wf = _np.zeros(len(X))
    wf[c["idx"]] = _np.asarray(w, dtype=_np.float64)
    return float((wf * X).mean())
