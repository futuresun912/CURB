"""TarMAC (Das et al., ICML 2019): targeted communication by soft attention.

Each agent broadcasts a signature ``k_j`` and a value ``m_j``; each receiver
forms a query ``q_i`` and attends over the signatures.  ``alpha_ij`` is the
resulting softmax weight, which is exactly the state-dependent edge weight the
gate multiplies.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..quant import quantize
from .base import CommPolicy


class TarMAC(CommPolicy):
    def __init__(self, *args, d_k=16, **kw):
        super().__init__(*args, **kw)
        self.d_k = d_k
        self.W_q = nn.Linear(self.d_e, d_k)
        self.W_k = nn.Linear(self.d_e, d_k)
        self.W_v = nn.Linear(self.d_e, self.d_m)

    def _alpha_messages(self, e):
        q = self.W_q(e)                                   # (B,N,d_k)
        k = self.W_k(e)
        v = self.W_v(e)                                   # (B,N,d_m)
        bits = getattr(self, 'msg_bits', None)
        if bits is not None:                              # Quantised messages: what is sent is
            k, v = quantize(k, bits), quantize(v, bits)   # the signature and value
        logits = torch.einsum("bid,bjd->bij", q, k) / math.sqrt(self.d_k)
        mask = ~self.adj.to(e.device)
        logits = logits.masked_fill(mask.unsqueeze(0), -1e9)
        alpha = torch.softmax(logits, dim=-1)
        msg = v.unsqueeze(1).expand(-1, self.N, -1, -1)   # broadcast value
        return alpha, msg
