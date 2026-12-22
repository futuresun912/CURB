"""First-order (linearised) total-variation score.

The pullback form is a *second-order* model of a KL divergence. The quantity the
paper validates against and the certificate consumes is a *total variation*,
which is first order in the perturbation:

    TV(pi^0, pi^g)[tau]  =  1/2 sum_a |p_a(h) - p_a(h + Delta h)|
                         ~=  1/2 sum_a | z_a(tau) . Delta h |,
    z_a  =  d p_a / d h  =  p_a ( J_a - sum_b p_b J_b ),   J = d logits / d h.

Squaring that and taking the expectation is what produces the Fisher form, and
the square is exactly what makes the form vanish on a confident head: `z_a` is
O(p_a) but the *quadratic* is O(p_a^2). Keeping the first order instead gives a
score that is
  * matched to the target (it estimates `D^TV_S` directly, in the same units),
  * joint --- cancellation between channels inside `S` is represented exactly,
  * closed form for a linear head (no autodiff, no sampling, no rollouts),
  * and cheap: one cached tensor `u[n, a, q] = z_a(tau) . psi_q(tau)` scores any
    candidate set by a contraction.

It is a *norm*, not a quadratic form, so it does not by itself give the
closed-form projection repair; we use it for **selection** and keep the
projection for the repair. The certificate is untouched either way.

Per-receiver aggregation (the default)
-------------------------------------------------
A removal set ``S`` generally touches several receivers.  Under conditionally
independent execution the joint TV is bounded by the *sum of the per-receiver
TVs*, and to first order receiver ``i`` moves by ``z_{ia} . Delta h_i``.  The
score is therefore

    D^lin_S = E_tau[ min{ 1, 1/2 sum_i sum_{a in A_i} | z_{ia} . Delta h_i | } ],

the first-order expansion of that upper bound, clamped at 1 because TV <= 1.
Channels into the *same* receiver still cancel exactly inside |.|; channels
into *different* receivers never do.  An earlier version summed the first-order
changes of all receivers inside one absolute value per action index
(``per_receiver=False``): that pools the actions of different agents, which are
different random variables, and can cancel changes that do not cancel.  The two
agree on every set whose channels enter a single receiver -- every ``edge`` and
``recv`` action of the greedy path -- and differ on ``send`` / ``mixed``
actions and on multi-receiver random sets.  ``per_receiver=False`` is kept only
to reproduce the earlier versions numbers.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["LinearTV", "PER_RECEIVER_DEFAULT"]

# Per-receiver aggregation is the method.  Set to False only to reproduce
# the earlier versions (pooled) numbers.
PER_RECEIVER_DEFAULT = True


class LinearTV:
    def __init__(self, inst, key=0, temperature: float = 1.0, clip: bool = True,
                 gbar=None, per_receiver=None):
        self.inst = inst
        self.key = key
        self.clip = clip
        self.per_receiver = (PER_RECEIVER_DEFAULT if per_receiver is None
                             else bool(per_receiver))
        team = inst.team
        c = team._get(key)
        chan = team.chan
        g0 = inst.ones() if gbar is None else np.asarray(gbar)
        pi = team.pi(g0, key, temperature)                   # (n, N, A)
        Wh = team.policy.head_Wh()
        if Wh is None:
            raise ValueError("linearised TV currently needs a linear head")
        cols = []
        m = len(chan)
        n = pi.shape[0]
        U = torch.zeros(n, pi.shape[2], m, dtype=torch.float64,
                        device=pi.device)
        for i in range(chan.n_agents):
            idx = chan.blocks[i]
            if idx.size == 0:
                continue
            psi_i = c["psi_all"][:, i, chan.col[idx], :].double()   # (n, m_i, d)
            J = (Wh[i] / temperature).double()                      # (A, d)
            phi = torch.einsum("nmd,ad->nma", psi_i, J)             # (n, m_i, A)
            p = pi[:, i, :].double()                                # (n, A)
            mean = torch.einsum("na,nma->nm", p, phi)               # (n, m_i)
            # z_a . psi_q  =  p_a (phi_{q,a} - E_p[phi_q])
            z = p.unsqueeze(1) * (phi - mean.unsqueeze(2))          # (n, m_i, A)
            U[:, :, torch.as_tensor(idx, device=pi.device)] = \
                z.permute(0, 2, 1)
        self.U = U.detach()                                         # (n, A, m)
        # receiver of every column of U (virtual columns included)
        self.recv = torch.as_tensor(np.asarray(chan.recv, dtype=np.int64),
                                    device=pi.device)
        self.n_agents = int(chan.n_agents)
        self.n_total = len(c["S"])

    def score(self, gbar, sets):
        """First-order estimate of ``D^TV_S`` for each set (same units)."""
        g = torch.as_tensor(np.asarray(gbar, dtype=np.float64),
                            device=self.U.device)
        out = []
        n, A = self.U.shape[0], self.U.shape[1]
        for S in sets:
            idx = torch.as_tensor(np.asarray(S, dtype=np.int64).reshape(-1),
                                  device=self.U.device)
            d = -(g[idx])                                    # gate goes to zero
            contrib = self.U[:, :, idx] * d                  # (n, A, |S|)
            if self.per_receiver:
                # first-order change of each receiver's action distribution:
                # sum channels *within* a receiver, never across receivers
                delta = torch.zeros(n, A, self.n_agents, dtype=contrib.dtype,
                                    device=contrib.device)
                delta.index_add_(2, self.recv[idx], contrib)
                tv = 0.5 * delta.abs().sum(dim=(1, 2))
            else:                                            # earlier versions behaviour
                tv = 0.5 * contrib.sum(dim=2).abs().sum(dim=1)
            if self.clip:
                tv = tv.clamp(max=1.0)
            out.append(float(tv.sum() / self.n_total))
        return np.array(out)

    def score_one(self, gbar, S):
        return float(self.score(gbar, [S])[0])
