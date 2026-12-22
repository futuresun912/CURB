"""CURB+: the receiver's own prediction of what it receives, as a repair coordinate.

The best reconstruction of receiver i's aggregate from its own history is the conditional
expectation E[h_i | tau_i]. CURB's fixed virtual coordinates (self-message, mean aggregate,
principal directions) span only part of it. HPred is a small network f(e_i, id_i) -> h_i,
fitted on the **search** split (targets: the full-communication aggregate) and installed as
virtual coordinate v = 2, with reference gate value zero, so CURB's projection and TV refinement
can put weight on it. It reads only the receiver's own embedding, so it transmits nothing
(curb/tests/test_learned_basis.py); the frozen policy's weights are untouched -- the
predictor is a separate on-board module.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class HPred(nn.Module):
    def __init__(self, d_e, d_m, n_agents, hidden=128):
        super().__init__()
        self.N = n_agents
        self.net = nn.Sequential(nn.Linear(d_e + n_agents, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d_m))

    def forward(self, e):
        eye = torch.eye(self.N, device=e.device, dtype=e.dtype)
        x = torch.cat([e, eye.expand(*e.shape[:-2], -1, -1)], dim=-1)
        return self.net(x)


def fit_h_pred(team, key=0, steps=3000, lr=1e-3, batch=4096, seed=0):
    """Fit ``HPred`` on the split's cached embeddings to its full-communication
    aggregate; returns (module, held-out R^2 on 20 % of the split)."""
    torch.manual_seed(seed)
    c = team._get(key)
    pol = team.policy
    with torch.no_grad():
        h = team.h(team.ones(), key).float()                 # (n, N, d_m)
        e = c['aux'].float()                                 # (n, N, d_e)
    n = h.shape[0]
    perm = torch.randperm(n, device=h.device)
    n_tr = int(0.8 * n)
    tr, va = perm[:n_tr], perm[n_tr:]
    net = HPred(e.shape[-1], h.shape[-1], h.shape[1]).to(h.device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        sel = tr[torch.randint(0, n_tr, (min(batch, n_tr),), device=h.device)]
        loss = ((net(e[sel]) - h[sel]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    with torch.no_grad():
        P = net(e[va])
        Y = h[va]
        r2 = float(1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0, keepdim=True)) ** 2).sum())
    return net.to(next(pol.parameters()).device), r2
