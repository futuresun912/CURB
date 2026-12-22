"""MAGIC with two rounds of message passing.

Round 1 runs a scheduler and a graph-attention layer on the observation embedding ``e0``; its
aggregate is mixed back into the embedding, ``e1 = relu(W [e0, h1])``; round 2 runs its own scheduler
and attention on ``e1``, and its aggregate ``h2`` feeds the head together with ``e1``.

One gate per channel, shared by both rounds: ``g_ij`` multiplies the message from j to i in round 1
and in round 2. The gate map ``g -> logits`` is therefore not affine (gating a round-1 message changes
every round-2 message of its receiver), which is the case the one-round machinery does not cover.

The inherited modules (``sched``, ``W_att``, ``att_a``, ``W_v``) serve the last round, so that the
base class's ``_alpha_messages`` and ``virtual_psi`` refer to the round whose aggregate reaches the
head; the first round has its own (``sched1``, ...). The virtual coordinates (computed on board by the
receiver from ``e1``) are added to ``h2`` only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .magic import MAGIC


class MAGIC2(MAGIC):
    rounds = 2

    def __init__(self, *args, d_k=16, sched_temp=1.0, **kw):
        super().__init__(*args, d_k=d_k, sched_temp=sched_temp, **kw)
        self.sched1 = nn.Sequential(nn.Linear(2 * self.d_e, 32), nn.ReLU(), nn.Linear(32, 2))
        with torch.no_grad():
            self.sched1[-1].bias.copy_(torch.tensor([-1.5, 1.5]))
        self.W_att1 = nn.Linear(self.d_e, d_k)
        self.att_a1 = nn.Linear(2 * d_k, 1)
        self.W_v1 = nn.Linear(self.d_e, self.d_m)
        self.mix = nn.Linear(self.d_e + self.d_m, self.d_e)

    # -- round 1 (same computation as MAGIC._schedule / _alpha_messages, own weights) -----------------
    def _alpha_messages1(self, e):
        B, N, _ = e.shape
        pair = torch.cat([e.unsqueeze(2).expand(-1, -1, N, -1),
                          e.unsqueeze(1).expand(-1, N, -1, -1)], dim=-1)
        logits = self.sched1(pair)
        hard = (logits[..., 1] > logits[..., 0]).float()
        if self.hard:
            keep = hard
        else:
            soft = torch.softmax(logits / self.sched_temp, dim=-1)[..., 1]
            keep = hard + soft - soft.detach()
        z = self.W_att1(e)
        pz = torch.cat([z.unsqueeze(2).expand(-1, -1, N, -1),
                        z.unsqueeze(1).expand(-1, N, -1, -1)], dim=-1)
        att = F.leaky_relu(self.att_a1(pz).squeeze(-1), 0.2)
        mask = (~self.adj.to(e.device)).unsqueeze(0) | (keep < 0.5)
        alpha = torch.softmax(att.masked_fill(mask, -1e9), dim=-1)
        alpha = torch.where(mask, torch.zeros_like(alpha), alpha)
        msg = self.W_v1(e).unsqueeze(1).expand(-1, self.N, -1, -1)
        return alpha, msg

    def _agg(self, psi, g):
        """``h_i = sum_j g_ij psi_ij`` (plain product: a gate of 0 removes the term and the map stays
        differentiable in every gate)."""
        if self._count:
            live = (g != 0) & self.adj.to(psi.device)
            self.counter.add(live if live.dim() == 3 else live.unsqueeze(0).expand(psi.shape[0], -1, -1))
        gg = g.unsqueeze(0) if g.dim() == 2 else g
        return (gg.unsqueeze(-1) * psi).sum(dim=2)

    def rounds_forward(self, obs, g=None, gv=None):
        """Returns ``(logits, [psi1, psi2], [alpha1, alpha2], e1, h2)`` under gates ``g`` (N,N) or
        (B,N,N) and virtual gates ``gv`` (N,V) or (B,N,V)."""
        e0 = self.embed(obs)
        adj = self.adj.to(obs.device)
        if g is None:
            g = torch.ones(self.N, self.N, device=obs.device, dtype=e0.dtype)
        g = g.to(e0.dtype) * adj
        a1, m1 = self._alpha_messages1(e0)
        a1 = a1 * adj
        psi1 = a1.unsqueeze(-1) * m1
        h1 = self._agg(psi1, g)
        e1 = torch.relu(self.mix(torch.cat([e0, h1], dim=-1)))
        a2, m2 = self._alpha_messages(e1)
        a2 = a2 * adj
        psi2 = a2.unsqueeze(-1) * m2
        h2 = self._agg(psi2, g)
        gv = self.virtual_gates if gv is None else gv
        if gv is not None:
            if gv.dim() == 2:
                gv = gv.unsqueeze(0)
            vp = self.virtual_psi(obs, e1)
            h2 = h2 + (gv.to(vp.dtype).unsqueeze(-1) * vp).sum(dim=2)
        return self.logits_from(e1, h2), [psi1, psi2], [a1, a2], e1, h2

    def forward(self, obs, g=None, gv=None):
        return self.rounds_forward(obs, g, gv)[0]

    def psi(self, obs):
        """Last-round ``(psi2, e1, alpha2)`` of the *unmodified* team (round-1 gates at 1). Used for
        the constant mean aggregate, the attention prior and diagnostics only: it is not the gate map."""
        vg, self.virtual_gates = self.virtual_gates, None
        try:
            _, psis, alphas, e1, _ = self.rounds_forward(obs)
        finally:
            self.virtual_gates = vg
        return psis[1], e1, alphas[1]
