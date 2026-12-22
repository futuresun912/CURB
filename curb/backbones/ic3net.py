"""IC3Net (Singh et al., ICLR 2019): learned binary gating of broadcasts.

Each agent emits a gating probability ``p_j``; the receiver averages the
messages of the agents that transmit.  We use the gate's *mean* rather than a
Bernoulli sample so that ``alpha_ij(tau)`` is a deterministic function of the
history, as the gate-interface assumption requires (a resampled gate would make the message a
random function of ``tau`` and put the policy outside the paper's formulation).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import CommPolicy


class IC3Net(CommPolicy):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.gate = nn.Linear(self.d_e, 1)
        self.W_v = nn.Linear(self.d_e, self.d_m)

    def _alpha_messages(self, e):
        p = torch.sigmoid(self.gate(e)).squeeze(-1)        # (B,N) sender gate
        deg = self.adj.to(e.device).sum(dim=-1).clamp(min=1).float()
        alpha = p.unsqueeze(1).expand(-1, self.N, -1) / deg.view(1, -1, 1)
        v = self.W_v(e)
        msg = v.unsqueeze(1).expand(-1, self.N, -1, -1)
        return alpha, msg
