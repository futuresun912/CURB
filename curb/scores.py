"""Same-backbone channel scores (the mechanism comparison of the paper).

Every score here is computable from a frozen backbone through the gating layer.
Behavioural scores (``singleton_ablation``, ``shapley``, ``candidate_oracle``)
are evaluated on the *search* split only, so the certification split stays
untouched.
"""
from __future__ import annotations

import numpy as np
import torch

from .certify import tv_estimator

__all__ = [
    "random_score", "attention_score", "msgnorm_score", "rlgrad_score",
    "diag_fisher_score", "behavioural_tv", "singleton_ablation_score",
    "sampled_shapley_score", "set_score_from_channel",
]


def random_score(chan, rng) -> np.ndarray:
    return rng.random(len(chan))


def attention_score(team, key=0) -> np.ndarray:
    """``E_tau[|alpha_ij(tau)|]`` -- the primary same-backbone comparator."""
    return np.abs(team.alpha_bar(key))


def msgnorm_score(team, key=0) -> np.ndarray:
    """``E_tau[|alpha_ij| ||m_{j->i}||]`` (state-dependent product)."""
    return team.message_norm(key)


def diag_fisher_score(team, g, key=0, G=None) -> np.ndarray:
    """Unregularised diagonal-Fisher score ``gbar_q^2 G_qq``."""
    if G is None:
        G = team.form(g, key)
    return np.asarray(g) ** 2 * np.diagonal(G)


def rlgrad_score(team, S, key=0, ret=None, baseline=True) -> np.ndarray:
    """``|g_q * dJ/dg_q|`` with a REINFORCE estimate of the return gradient.

    Kept because the *behavioural* gradient vanishes identically at the
    reference point (it is a stationary point), while the return gradient does not.
    """
    c = team._get(key)
    idx = c["idx"]
    if ret is None:
        raise ValueError("rlgrad needs per-sample returns")
    R = torch.as_tensor(np.asarray(ret)[idx], dtype=torch.float64,
                        device=team.device)
    if baseline:
        R = R - R.mean()
    gm = torch.ones(team.N, team.N, device=team.device, dtype=torch.float32,
                    requires_grad=True)
    h = team.policy.aggregate(c["psi"], gm)
    logits = team.logits_from_h(h, key)
    logp = torch.log_softmax(logits, dim=-1)
    a = torch.as_tensor(c["S"].action[idx], dtype=torch.long, device=team.device)
    lp = logp.gather(-1, a.unsqueeze(-1)).squeeze(-1).sum(dim=1)   # joint
    surrogate = (lp.double() * R).mean()
    grad, = torch.autograd.grad(surrogate, gm)
    Gm = grad.detach().cpu().numpy()
    return np.abs(Gm[team.chan.recv, team.chan.send])


# ---------------------------------------------------------------------------
def behavioural_tv(team, S, g_vec, key=0, ref_logp=None) -> float:
    """Realised ``D^TV`` of gate setting ``g`` on the given (cached) split."""
    if ref_logp is None:
        ref_logp = team.logp_actions(S, team.ones(), key)
    mod = team.logp_actions(S, g_vec, key)
    X = tv_estimator(mod, ref_logp)
    n_all = len(S)
    # absorbing draws contribute exactly zero
    return float(X.sum() / n_all)


def behavioural_kl(team, g_vec, key=0, ref_pi=None) -> float:
    """``E_tau[sum_i KL(pi^0_i || pi^g_i)]`` on the cached split."""
    if ref_pi is None:
        ref_pi = team.pi(team.ones(), key)
    q = team.pi(g_vec, key)
    kl = (ref_pi * (torch.log(ref_pi + 1e-30) - torch.log(q + 1e-30))).sum(-1)
    n_all = kl.shape[0]
    return float(kl.sum().item() / n_all)


def _gate_with(team, S_removed) -> np.ndarray:
    g = team.ones()
    g[np.asarray(S_removed, dtype=int)] = 0.0
    return g


def singleton_ablation_score(team, S, key=0) -> np.ndarray:
    """I2C-inspired: realised behavioural change from muting one channel."""
    ref = team.logp_actions(S, team.ones(), key)
    out = np.zeros(len(team.chan))
    for q in range(len(team.chan)):
        out[q] = behavioural_tv(team, S, _gate_with(team, [q]), key, ref)
    return out


def sampled_shapley_score(team, S, key=0, n_perm=40, seed=0,
                          per_receiver=True) -> np.ndarray:
    """SMS-style Shapley value of each channel with ``D^TV`` as the coalition
    value, sampled by random permutations (per receiver block by default)."""
    rng = np.random.default_rng(seed)
    ref = team.logp_actions(S, team.ones(), key)
    m = len(team.chan)
    phi = np.zeros(m)
    groups = ([team.chan.blocks[i] for i in range(team.chan.n_agents)]
              if per_receiver else [np.arange(m)])
    for blk in groups:
        blk = np.asarray(blk)
        if blk.size == 0:
            continue
        for _ in range(n_perm):
            order = rng.permutation(blk)
            removed = []
            prev = 0.0
            for q in order:
                removed.append(q)
                cur = behavioural_tv(team, S, _gate_with(team, removed), key, ref)
                phi[q] += (cur - prev)
                prev = cur
        phi[blk] /= n_perm
    return phi


def set_score_from_channel(score: np.ndarray, sets) -> np.ndarray:
    """Additive extension of a per-channel score to sets."""
    return np.array([float(np.asarray(score)[np.asarray(Sx, dtype=int)].sum())
                     for Sx in sets])
