"""Construction of the Fisher pullback form ``G``.

Three interchangeable routes are provided and cross-checked in ``tests``:

``form_closed_form``  categorical head with *linear* logit layer ``W h + b``:
                      ``G_jk = E[ phi_j^T (diag pi - pi pi^T) phi_k ]`` with
                      ``phi_j = W psi_j``.  No sampling, no autodiff.
``form_jvp``          general differentiable head: ``phi_j = (d logits / d h) psi_j``
                      obtained by one forward-mode JVP per channel.  Reduces to
                      the closed form when the head is linear in ``h``.
``form_autodiff``     reference implementation used only by the unit tests:
                      builds ``F_i = E_{a~pi}[grad log pi grad log pi^T]``
                      explicitly with autodiff and contracts ``psi^T F psi``.

``form_gaussian``     Gaussian head with fixed covariance, ``F = W^T Sigma^-1 W``.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "form_from_phi",
    "form_closed_form",
    "form_jvp",
    "form_autodiff",
    "form_gaussian",
    "assemble_blocks",
]


# ---------------------------------------------------------------------------
# core contraction
# ---------------------------------------------------------------------------
def form_from_phi(phi: torch.Tensor, pi: torch.Tensor,
                  weights: torch.Tensor | None = None) -> torch.Tensor:
    """``G_jk = E[ phi_j^T (diag pi - pi pi^T) phi_k ]`` for one receiver.

    phi : (n, m, A)   directional derivative of the logits along psi_j
    pi  : (n, A)      the receiver's action distribution at each sample
    weights: (n,) optional non-negative sample weights (normalised internally)
    returns (m, m)
    """
    phi = phi.double()
    pi = pi.double()
    u = torch.einsum("nja,na->nj", phi, pi)                     # E_a[phi_j]
    Q = torch.einsum("nja,na,nka->njk", phi, pi, phi)           # E_a[phi_j phi_k]
    per_sample = Q - u.unsqueeze(2) * u.unsqueeze(1)
    if weights is None:
        G = per_sample.mean(dim=0)
    else:
        w = weights.double()
        w = w / w.sum()
        G = torch.einsum("n,njk->jk", w, per_sample)
    return (0.5 * (G + G.T)).detach()


def assemble_blocks(blocks: dict[int, np.ndarray], chan) -> np.ndarray:
    """Scatter per-receiver blocks into the dense ``|E| x |E|`` form."""
    m = len(chan)
    G = np.zeros((m, m), dtype=np.float64)
    for i, B in blocks.items():
        idx = chan.blocks[i]
        if idx.size == 0:
            continue
        G[np.ix_(idx, idx)] = B
    return G


# ---------------------------------------------------------------------------
# closed form (categorical head, linear logit layer)
# ---------------------------------------------------------------------------
def form_closed_form(psi: torch.Tensor, pi: torch.Tensor, Wh: torch.Tensor,
                     chan, weights: torch.Tensor | None = None) -> np.ndarray:
    """psi: (n, N, N, d_h) with psi[:, i, j] = psi_ij ; pi: (n, N, A);
    Wh: (N, A, d_h) the head's weight block acting on ``h``."""
    blocks = {}
    for i in range(chan.n_agents):
        idx = chan.blocks[i]
        if idx.size == 0:
            continue
        senders = chan.col[idx]
        psi_i = psi[:, i, senders, :]                      # (n, m, d_h)
        phi = torch.einsum("nmd,ad->nma", psi_i.double(), Wh[i].double())
        blocks[i] = form_from_phi(phi, pi[:, i, :], weights).cpu().numpy()
    return assemble_blocks(blocks, chan)


# ---------------------------------------------------------------------------
# general head: forward-mode JVP
# ---------------------------------------------------------------------------
def form_jvp(psi: torch.Tensor, h: torch.Tensor, aux: torch.Tensor, head_fn,
             pi: torch.Tensor, chan, weights: torch.Tensor | None = None
             ) -> np.ndarray:
    """``head_fn(aux_i, h_i) -> (n, A)``; one JVP per channel.

    Costs ``|N(i)|`` forward-mode passes per receiver, versus ``|A_i|``
    backward passes for the Jacobian route.
    """
    blocks = {}
    for i in range(chan.n_agents):
        idx = chan.blocks[i]
        if idx.size == 0:
            continue
        senders = chan.col[idx]
        h_i = h[:, i, :]
        aux_i = aux[:, i, :]
        cols = []
        for j in senders:
            tangent = psi[:, i, j, :]
            _, jvp = torch.autograd.functional.jvp(
                lambda x, _a=aux_i: head_fn(_a, x), h_i, tangent,
                create_graph=False, strict=False)
            cols.append(jvp)
        phi = torch.stack(cols, dim=1)                       # (n, m, A)
        blocks[i] = form_from_phi(phi, pi[:, i, :], weights).cpu().numpy()
    return assemble_blocks(blocks, chan)


# ---------------------------------------------------------------------------
# reference: explicit Fisher by autodiff
# ---------------------------------------------------------------------------
def form_autodiff(psi: torch.Tensor, h: torch.Tensor, aux: torch.Tensor,
                  head_fn, chan, weights: torch.Tensor | None = None,
                  mask: torch.Tensor | None = None, policy=None
                  ) -> np.ndarray:
    """Reference route: ``F_i = E_{a~pi}[grad_h log pi grad_h log pi^T]``.

    Slow (a full Jacobian per sample per receiver) and used only to validate
    the closed form in the unit tests.

    ``mask`` (n, N, A) and ``policy`` are needed for action-masked environments:
    this route evaluates the head one (sample, receiver) at a time, so the
    per-batch mask has to be narrowed to that history before each call.
    """
    blocks = {}
    n = h.shape[0]
    for i in range(chan.n_agents):
        idx = chan.blocks[i]
        if idx.size == 0:
            continue
        senders = chan.col[idx]
        m = len(senders)
        acc = torch.zeros(m, m, dtype=torch.float64)
        wsum = 0.0
        for s in range(n):
            hs = h[s, i, :].clone().requires_grad_(True)
            a_s = aux[s:s + 1, i, :]
            if mask is not None and policy is not None:
                policy.action_mask = mask[s, i].reshape(1, -1)

            def _f(x, _a=a_s):
                return torch.log_softmax(head_fn(_a, x.unsqueeze(0)), dim=-1)[0]

            J = torch.autograd.functional.jacobian(_f, hs)       # (A, d_h)
            with torch.no_grad():
                p = _f(hs).exp()
            F = torch.einsum("a,ad,ae->de", p.double(), J.double(), J.double())
            Psi = psi[s, i, senders, :].double()                 # (m, d_h)
            blk = Psi @ F @ Psi.T
            w = 1.0 if weights is None else float(weights[s])
            acc += w * blk.detach()
            wsum += w
        blocks[i] = (acc / wsum).cpu().numpy()
    return assemble_blocks(blocks, chan)


# ---------------------------------------------------------------------------
# Gaussian head with fixed covariance
# ---------------------------------------------------------------------------
def form_gaussian(psi: torch.Tensor, Wh: torch.Tensor, Sigma_inv: torch.Tensor,
                  chan, weights: torch.Tensor | None = None) -> np.ndarray:
    """``F_i = W^T Sigma^{-1} W`` -- state independent, so ``G`` is a plain
    second moment of the gated messages under that metric."""
    blocks = {}
    for i in range(chan.n_agents):
        idx = chan.blocks[i]
        if idx.size == 0:
            continue
        senders = chan.col[idx]
        psi_i = psi[:, i, senders, :].double()
        mu = torch.einsum("nmd,ad->nma", psi_i, Wh[i].double())
        per = torch.einsum("nma,ab,nkb->nmk", mu, Sigma_inv.double(), mu)
        if weights is None:
            B = per.mean(0)
        else:
            w = (weights.double() / weights.double().sum())
            B = torch.einsum("n,nmk->mk", w, per)
        blocks[i] = (0.5 * (B + B.T)).cpu().numpy()
    return assemble_blocks(blocks, chan)
