"""Zero-bandwidth virtual channels for the repair.

The manuscript's repair family is a static scalar per *transmitted* channel.
That family is small: a removed message can only be replaced by rescaling other
messages, which requires those messages to be nearly collinear with the lost
one *pointwise in the history*.  Measured compensability on trained policies is
7--55 % (see the paper), and the realised divergence of the
repaired configuration is often no better than plain muting.

Nothing in the closed-form repair requires the columns of the projection to be
transmitted channels.  Anything the receiver can evaluate **on board** is free
in bandwidth and legitimate in the projection:

    v = 0   the receiver's own self-message ``W_v e_i(tau)``;
    v = 1   the constant mean aggregate ``E_tau[h_i]``.

Adding them as extra coordinates keeps the projection closed form -- the Gram
matrix simply gains ``V`` rows and columns per receiver -- keeps ``beta``
unchanged, and enlarges the span the survivors are projected onto.  The removal
candidates are still the real channels only: virtual coordinates are never
removed and start at gate 0.
"""
from __future__ import annotations

import numpy as np
import torch

from .channels import ChannelIndex

__all__ = ["VirtualIndex", "estimate_mean_h", "estimate_h_pcs",
           "set_basis", "BASIS_NAMES"]


BASIS_NAMES = ["self-message W_v e_i", "constant mean aggregate E[h_i]",
               "own embedding e_i", "1st PC of h_i", "2nd PC of h_i",
               "3rd PC of h_i", "4th PC of h_i", "5th PC of h_i"]


def set_basis(team, V):
    """Set how many zero-bandwidth coordinates ``virtual_psi`` emits, and fit
    whatever statistics that basis needs on the **search** split only."""
    V = int(V)
    team.policy.virtual_basis = V
    estimate_mean_h(team, 0)
    if V > 3:
        estimate_h_pcs(team, 0, n_pc=V - 3)
    return V


def estimate_h_pcs(team, key=0, n_pc=4):
    """Leading principal directions of ``h_i`` over a split, stored as constant
    vectors. They are constants, so they transmit nothing; they are fitted on
    the search split only, like every other quantity the path may use."""
    with torch.no_grad():
        h = team.h(team.ones(), key)                      # (n, N, d_m)
        out = torch.zeros_like(team.policy.h_pcs)
        for i in range(h.shape[1]):
            X = h[:, i, :].double()
            X = X - X.mean(0, keepdim=True)
            # economy SVD: right singular vectors are the PCs
            try:
                _, sv, Vt = torch.linalg.svd(X, full_matrices=False)
            except Exception:
                continue
            k = min(n_pc, Vt.shape[0], out.shape[0])
            for j in range(k):
                out[j, i, :] = Vt[j].to(out.dtype) * float(sv[j] / (len(X) ** 0.5))
        team.policy.h_pcs.copy_(out)
    return out.cpu().numpy()


def estimate_mean_h(team, key=0):
    """Store ``E_tau[h_i]`` under the *unmodified* team, for v = 1."""
    with torch.no_grad():
        h = team.h(team.ones(), key)
        m = h.mean(dim=0)
    team.policy.mean_h.copy_(m.to(team.policy.mean_h.dtype))
    return m.cpu().numpy()


class VirtualIndex:
    """Channel index extended with ``V`` non-transmitted coordinates per
    receiver.  Real channels keep their original global indices, so any code
    that only ever refers to real channels is unaffected."""

    def __init__(self, chan: ChannelIndex, V: int = 2):
        self.base = chan
        self.V = V
        self.n_agents = chan.n_agents
        self.n_real = len(chan)
        self.n_channels = self.n_real + V * chan.n_agents
        self.adjacency = chan.adjacency
        recv = list(chan.recv)
        send = list(chan.send)
        self.virt_of = {}
        for i in range(chan.n_agents):
            for v in range(V):
                self.virt_of[(i, v)] = len(recv)
                recv.append(i)
                send.append(-1 - v)
        self.recv = np.array(recv, dtype=int)
        self.send = np.array(send, dtype=int)
        self.col = np.concatenate([chan.col,
                                   np.array([chan.n_agents + v
                                             for _ in range(chan.n_agents)
                                             for v in range(V)], dtype=int)])
        self.n_slots = chan.n_agents + V
        self.blocks = [np.where(self.recv == i)[0] for i in range(chan.n_agents)]
        self.real = np.arange(self.n_real)
        self.virtual = np.arange(self.n_real, self.n_channels)

    def __len__(self):
        return self.n_channels

    def in_edges(self, i):
        return np.intersect1d(self.base.in_edges(i), self.real)

    def out_edges(self, j):
        return self.base.out_edges(j)

    def virtual_matrix(self, g_full: np.ndarray) -> np.ndarray:
        """(N, V) gate matrix for the virtual coordinates."""
        M = np.zeros((self.n_agents, self.V), dtype=np.float32)
        for (i, v), q in self.virt_of.items():
            M[i, v] = g_full[q]
        return M
