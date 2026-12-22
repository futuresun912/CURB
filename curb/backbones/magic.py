"""MAGIC (Niu et al., AAMAS 2021): scheduler + graph attention.

The scheduler produces a hard adjacency (Gumbel--softmax during training,
arg-max once frozen) and a graph-attention layer weights the surviving edges.
``rounds > 1`` reproduces MAGIC's multi-round message processor; note that the
gate map is then *not* affine in ``g`` unless a separate gate is placed on each
(link, round) pair (see the paper's appendix on multi-round backbones).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import CommPolicy


class MAGIC(CommPolicy):
    def __init__(self, *args, d_k=16, sched_temp=1.0, **kw):
        super().__init__(*args, **kw)
        self.d_k = d_k
        self.sched = nn.Sequential(nn.Linear(2 * self.d_e, 32), nn.ReLU(),
                                   nn.Linear(32, 2))
        # start with a dense graph: an empty schedule gives the policy no
        # gradient signal to recover from
        with torch.no_grad():
            self.sched[-1].bias.copy_(torch.tensor([-1.5, 1.5]))
        self.W_att = nn.Linear(self.d_e, d_k)
        self.att_a = nn.Linear(2 * d_k, 1)
        self.W_v = nn.Linear(self.d_e, self.d_m)
        self.sched_temp = sched_temp
        self.hard = False              # set True once frozen

    def _schedule(self, e):
        """Straight-through arg-max schedule.

        The forward value is the *same* deterministic arg-max that the frozen
        policy uses at deployment, so there is no train/evaluate mismatch; the
        gradient flows through the softmax relaxation.  (A Gumbel sample at
        training time and an arg-max at evaluation time is a different graph,
        and it cost half of our MAGIC seeds before we changed it.)
        """
        B, N, _ = e.shape
        pair = torch.cat([e.unsqueeze(2).expand(-1, -1, N, -1),
                          e.unsqueeze(1).expand(-1, N, -1, -1)], dim=-1)
        logits = self.sched(pair)                              # (B,N,N,2)
        hard = (logits[..., 1] > logits[..., 0]).float()
        if self.hard:
            return hard
        soft = torch.softmax(logits / self.sched_temp, dim=-1)[..., 1]
        return hard + soft - soft.detach()

    def _alpha_messages(self, e):
        keep = self._schedule(e)                               # (B,N,N)
        z = self.W_att(e)
        B, N, dk = z.shape
        pair = torch.cat([z.unsqueeze(2).expand(-1, -1, N, -1),
                          z.unsqueeze(1).expand(-1, N, -1, -1)], dim=-1)
        att = F.leaky_relu(self.att_a(pair).squeeze(-1), 0.2)   # (B,N,N)
        mask = (~self.adj.to(e.device)).unsqueeze(0) | (keep < 0.5)
        att = att.masked_fill(mask, -1e9)
        alpha = torch.softmax(att, dim=-1)
        alpha = torch.where(mask, torch.zeros_like(alpha), alpha)
        v = self.W_v(e)
        msg = v.unsqueeze(1).expand(-1, self.N, -1, -1)
        return alpha, msg
