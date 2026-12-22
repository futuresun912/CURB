"""Frozen communication-policy interface used by every CURB component.

A backbone must expose the *gate interface* of the paper:

    h_i(g; tau) = sum_{j in N(i)} g_ij psi_ij(tau),   psi_ij = alpha_ij(tau) m_{j->i}(tau)

with ``alpha`` and ``m`` produced by the frozen model and never optimised.  The
only thing CURB touches is ``g``.

Two invariants are enforced here rather than left to each backbone:

* a channel with ``g_ij == 0`` is *dropped*, not multiplied by zero, so a
  poisoned (NaN) message cannot leak into the aggregate -- this is what
  test S0.1h checks;
* the bandwidth counter is incremented exactly for the channels that are
  aggregated, so the reported occupancy is measured, not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn


class BandwidthCounter:
    """Instrumented count of the messages actually aggregated.

    Accumulation stays on the device (a single (N,N) tensor) so that counting
    is free; the dictionary view is materialised only when read.
    """

    def __init__(self):
        self._acc = None
        self.messages = 0
        self.steps = 0

    def add(self, live: torch.Tensor):
        """live: (B, N, N) bool -- channels actually aggregated this step."""
        c = live.sum(dim=0)
        self._acc = c if self._acc is None else self._acc + c
        self.messages += int(c.sum())
        self.steps += int(live.shape[0])

    @property
    def per_channel(self) -> dict:
        if self._acc is None:
            return {}
        a = self._acc.cpu().numpy()
        return {(int(i), int(j)): int(a[i, j])
                for i, j in zip(*a.nonzero())}

    def reset(self):
        self._acc = None
        self.messages = 0
        self.steps = 0


def mlp(sizes, act=nn.ReLU, out_act=None):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    if out_act is None:
        layers = layers[:-1]
    return nn.Sequential(*layers)


class CommPolicy(nn.Module):
    """Base class.  Subclasses implement ``_encode`` and ``_alpha_messages``."""

    def __init__(self, obs_dim, n_agents, n_actions, d_e=64, d_m=32,
                 head="linear", d_head=64, adjacency=None):
        super().__init__()
        self.obs_dim = obs_dim
        self.N = n_agents
        self.A = n_actions
        self.d_e = d_e
        self.d_m = d_m
        self.d_h = d_m
        self.head_kind = head
        if adjacency is None:
            adjacency = ~np.eye(n_agents, dtype=bool)
        self.register_buffer("adj",
                             torch.tensor(np.asarray(adjacency, dtype=bool)))
        self.encoder = mlp([obs_dim + n_agents, d_e, d_e], out_act=nn.ReLU)
        if head == "linear":
            self.head_a = nn.Linear(d_e, n_actions)
            self.head_h = nn.Linear(d_m, n_actions, bias=False)
        else:
            self.head_mlp = mlp([d_e + d_m, d_head, n_actions])
        self.critic = mlp([(obs_dim + n_agents) * n_agents, 128, 128, 1])
        self.counter = BandwidthCounter()
        self._count = False
        self.state_renorm = False   # architecture-specific repair baseline
        self._eye = torch.eye(n_agents)
        # zero-bandwidth "virtual channels" available to the repair: the
        # receiver's own self-message and a constant (the mean aggregate).
        # Neither is transmitted, so they change no budget; they enlarge the
        # span the projection may use.  See curb/virtual.py.
        self.virtual_gates = None            # (N, V) or None
        self.action_mask = None              # (B, N, A) legal-action mask
        self.virtual_basis = 2               # how many coordinates virtual_psi emits
        self.register_buffer('mean_h', torch.zeros(n_agents, d_m))
        # constant, frozen projection used only when the embedding width does
        # not match d_m; seeded so it is identical across processes
        _g = torch.Generator().manual_seed(0)
        self.register_buffer('_v_proj', torch.randn(d_e, d_m, generator=_g)
                             / (d_e ** 0.5))
        # top principal directions of h_i over the search split (v >= 3)
        self.register_buffer('h_pcs', torch.zeros(8, n_agents, d_m))

    # -- to be provided by subclasses ------------------------------------
    def _alpha_messages(self, e):
        """e: (B, N, d_e) -> alpha (B, N, N), messages (B, N, N, d_m).

        ``messages[b, i, j]`` is the message that j sends to i (backbones with
        broadcast values repeat the same vector across i)."""
        raise NotImplementedError

    # -- shared machinery -------------------------------------------------
    def embed(self, obs: torch.Tensor) -> torch.Tensor:
        ident = self._eye.to(obs.device).expand(obs.shape[0], -1, -1)
        return self.encoder(torch.cat([obs, ident], dim=-1))

    def psi(self, obs: torch.Tensor):
        """Returns (psi (B,N,N,d_m), aux (B,N,d_e), alpha (B,N,N))."""
        e = self.embed(obs)
        alpha, msg = self._alpha_messages(e)
        adj = self.adj.to(obs.device)
        alpha = alpha * adj
        psi = alpha.unsqueeze(-1) * msg
        return psi, e, alpha

    def aggregate(self, psi: torch.Tensor, g: torch.Tensor,
                  alpha: torch.Tensor | None = None) -> torch.Tensor:
        """h_i = sum_{j: g_ij != 0} g_ij psi_ij, dropping dead channels.

        With ``state_renorm`` the surviving edge weights are rescaled so that
        their state-dependent total matches the undamaged one -- the
        architecture-specific repair baseline.  It is *not* a
        static gate setting and therefore lies outside the family the static-repair result
        compares against.
        """
        live = (g != 0) & self.adj.to(psi.device)
        if live.dim() == 2:
            live = live.unsqueeze(0).expand(psi.shape[0], -1, -1)
            gg = g.unsqueeze(0).expand(psi.shape[0], -1, -1)
        else:
            gg = g
        if self._count:
            self.counter.add(live)
        contrib = torch.where(live.unsqueeze(-1),
                              gg.unsqueeze(-1) * psi,
                              torch.zeros((), dtype=psi.dtype, device=psi.device))
        h = contrib.sum(dim=2)
        if self.state_renorm and alpha is not None:
            adj = self.adj.to(psi.device).unsqueeze(0)
            tot = (alpha * adj).sum(dim=2)
            kept = (alpha * live).sum(dim=2)
            scale = torch.where(kept.abs() > 1e-8, tot / (kept + 1e-12),
                                torch.ones_like(kept))
            h = h * scale.unsqueeze(-1)
        return h

    def virtual_psi(self, obs: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        """(B, N, V, d_h) basis functions the receiver can evaluate locally.

        Every coordinate here must be computable by receiver ``i`` from its own
        history alone -- otherwise it is a channel and must be paid for in the
        bandwidth budget. The audit in ``curb/tests`` enforces this by poisoning
        every *other* agent's observation with NaN and checking the receiver's
        output is bit-identical (fixed in advance).

        v = 0 : ``W_v e_i(tau)``, the message the receiver would have sent
                itself -- computed on board, transmitted to nobody;
        v = 1 : ``E_tau[h_i]``, the constant mean aggregate (one stored vector);
        v = 2 : the receiver's own observation embedding ``e_i(tau)`` -- a
                different function of the same local history;
        v >= 3: the leading principal directions of ``h_i`` over the search
                split, stored as constant vectors like v = 1. These span the
                subspace the aggregate actually occupies, so the projection can
                place the lost message anywhere in it at no bandwidth.

        (A one-step memory of the previous aggregate would also be local and is
        the natural next coordinate, but it needs prefix-storing sampling to
        evaluate on stored histories; it is not measured here.)

        ``V`` is set by ``virtual_basis``; the default 2 reproduces the
        manuscript's basis exactly.
        """
        B = obs.shape[0]
        cols = []
        if hasattr(self, 'W_v'):
            selfmsg = self.W_v(aux)
        else:
            selfmsg = aux[..., :self.d_m]
        cols.append(selfmsg)                                       # v = 0
        cols.append(self.mean_h.unsqueeze(0).expand(B, -1, -1))    # v = 1
        V = int(getattr(self, 'virtual_basis', 2))
        if V > 2:                                                  # v = 2
            e = aux
            hp = getattr(self, 'h_pred', None)
            if hp is not None:
                # A learned on-board predictor of E[h_i | tau_i], applied
                # to the receiver's own embedding (and its id) only
                cols.append(hp(e).to(e.dtype))
            elif e.shape[-1] == self.d_m:
                cols.append(e)
            else:
                cols.append(torch.einsum('bnd,de->bne', e,
                                         self._v_proj.to(e.dtype)))
        for k in range(3, V):                                      # v >= 3
            cols.append(self.h_pcs[k - 3].unsqueeze(0).expand(B, -1, -1)
                        .to(cols[0].dtype))
        return torch.stack(cols[:V], dim=2)

    def logits_from(self, aux: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        z = (self.head_a(aux) + self.head_h(h) if self.head_kind == "linear"
             else self.head_mlp(torch.cat([aux, h], dim=-1)))
        return self.apply_mask(z)

    def apply_mask(self, logits: torch.Tensor) -> torch.Tensor:
        """Forbid illegal actions (SMAC). The mask is a property of the history,
        so it is set per batch by the caller and stored with the sample. Masked
        entries get ``pi = 0`` and contribute nothing to
        ``diag pi - pi pi^T``, so the Fisher pullback stays exact -- but it has
        to be taken through the *masked* distribution, which is why the mask has
        to be applied here rather than only at action-selection time."""
        m = getattr(self, 'action_mask', None)
        if m is None:
            return logits
        m = m.to(logits.device)
        if m.shape != logits.shape:
            try:
                m = torch.broadcast_to(m, logits.shape)
            except RuntimeError as exc:
                # Never fall through silently: an ignored mask yields the form
                # of a policy nobody deploys, and it would look perfectly
                # healthy. Fail loudly instead.
                raise ValueError(
                    f'action_mask {tuple(m.shape)} is not broadcastable to '
                    f'logits {tuple(logits.shape)}; set the mask belonging to '
                    'this batch, or clear it') from exc
        return logits.masked_fill(m <= 0, -1e9)

    def head_Wh(self) -> torch.Tensor | None:
        """(N, A, d_h) weight block acting on ``h``; None for nonlinear heads."""
        if self.head_kind != "linear":
            return None
        W = self.head_h.weight                       # (A, d_h)
        return W.unsqueeze(0).expand(self.N, -1, -1)

    def forward(self, obs: torch.Tensor, g: torch.Tensor | None = None,
                gv: torch.Tensor | None = None):
        psi, aux, alpha = self.psi(obs)
        if g is None:
            g = torch.ones(self.N, self.N, device=obs.device, dtype=psi.dtype)
        h = self.aggregate(psi, g, alpha)
        gv = self.virtual_gates if gv is None else gv
        if gv is not None:
            if gv.dim() == 2:
                gv = gv.unsqueeze(0)
            vp = self.virtual_psi(obs, aux)
            h = h + (gv.to(vp.dtype).unsqueeze(-1) * vp).sum(dim=2)
        return self.logits_from(aux, h)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        ident = self._eye.to(obs.device).expand(obs.shape[0], -1, -1)
        x = torch.cat([obs, ident], dim=-1).flatten(1)
        return self.critic(x).squeeze(-1)

    # -- instrumentation --------------------------------------------------
    def count_bandwidth(self, on=True):
        self._count = on
        if on:
            self.counter.reset()
