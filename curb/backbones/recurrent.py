"""Recurrent TarMAC -- the hard case for certification.

The aggregate ``c_i^t`` feeds the next GRU update, so the recurrent state under
``pi^g`` differs from the one cached under ``pi^0`` and the observation prefix
of every certification sample must be *replayed* at every operating point.
``psi`` also becomes gate dependent, so the Fisher form has to be rebuilt from
a replay as well.  This module implements that honestly and measures the cost.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .base import CommPolicy


class RecurrentTarMAC(CommPolicy):
    def __init__(self, *args, d_k=16, **kw):
        super().__init__(*args, **kw)
        self.d_k = d_k
        self.gru = nn.GRUCell(self.d_e + self.d_m, self.d_e)
        self.W_q = nn.Linear(self.d_e, d_k)
        self.W_k = nn.Linear(self.d_e, d_k)
        self.W_v = nn.Linear(self.d_e, self.d_m)
        self.recurrent = True

    def initial_state(self, batch, device):
        return torch.zeros(batch, self.N, self.d_e, device=device)

    def _alpha_messages(self, e):
        q, k, v = self.W_q(e), self.W_k(e), self.W_v(e)
        logits = torch.einsum('bid,bjd->bij', q, k) / math.sqrt(self.d_k)
        mask = ~self.adj.to(e.device)
        alpha = torch.softmax(logits.masked_fill(mask.unsqueeze(0), -1e9), dim=-1)
        msg = v.unsqueeze(1).expand(-1, self.N, -1, -1)
        return alpha, msg

    def step(self, obs, state, g=None, c_prev=None, gv=None):
        """One timestep.

        ``gv``: gates of the receiver's virtual coordinates, (N, V) or (B, N, V), added to the
        aggregate; coordinate 0 is the receiver's own message ``W_v s_i`` read off its own updated
        state, coordinate 1 the stored mean aggregate. Both are computed on board. ``None`` (the
        default, and ``virtual_gates`` unset) leaves the step unchanged.

        Ordering matters. The recurrent state is updated from the current
        observation *and the previous* aggregate, and the messages are then read
        off the **updated** state, so information reaches the receiver on the
        same timestep -- the standard CommNet/TarMAC ordering. Reading the
        messages off the *stale* state instead starves a short-horizon task of
        any same-step communication, and on Hallway that alone takes the policy
        from 1.00 to 0.01. The recurrence (and therefore the replay cost of
        see the paper) is unaffected: ``c`` still feeds the next state update.

        Returns ``(logits, new_state, psi, alpha, c)``.
        """
        B = obs.shape[0]
        ident = self._eye.to(obs.device).expand(B, -1, -1)
        x = self.encoder(torch.cat([obs, ident], dim=-1))
        if c_prev is None:
            c_prev = torch.zeros(B, self.N, self.d_m, device=obs.device,
                                 dtype=x.dtype)
        new_state = self.gru(
            torch.cat([x, c_prev], dim=-1).reshape(B * self.N, -1),
            state.reshape(B * self.N, -1)).reshape(B, self.N, -1)
        adj = self.adj.to(obs.device)
        alpha, msg = self._alpha_messages(new_state)
        alpha = alpha * adj
        psi = alpha.unsqueeze(-1) * msg
        if g is None:
            g = torch.ones(self.N, self.N, device=obs.device, dtype=psi.dtype)
        c = self.aggregate(psi, g, alpha)
        gv = self.virtual_gates if gv is None else gv
        if gv is not None:
            if gv.dim() == 2:
                gv = gv.unsqueeze(0)
            vp = self.virtual_psi(obs, new_state)
            c = c + (gv.to(vp.dtype).unsqueeze(-1) * vp).sum(dim=2)
        logits = self.logits_from(new_state, c)
        return logits, new_state, psi, alpha, c

    def forward(self, obs, g=None, gv=None, state=None):
        """Stateless call used by the trainer's rollout: carries an internal
        state that the caller resets at episode boundaries."""
        if state is None:
            state = getattr(self, '_state', None)
            if state is None or state.shape[0] != obs.shape[0]:
                state = self.initial_state(obs.shape[0], obs.device)
                self._c = None
        c_prev = getattr(self, '_c', None)
        if c_prev is not None and c_prev.shape[0] != obs.shape[0]:
            c_prev = None
        logits, new_state, _, _, c = self.step(obs, state, g, c_prev, gv)
        self._state = new_state.detach()
        self._c = c.detach()
        return logits

    def reset_state(self, mask=None):
        if getattr(self, '_state', None) is None:
            return
        if mask is None:
            self._state = None
            self._c = None
        else:
            m = torch.as_tensor(mask, device=self._state.device)
            self._state[m] = 0.0
            if getattr(self, '_c', None) is not None:
                self._c[m] = 0.0

    def replay(self, prefix, g=None):
        """Replay a stored observation prefix under ``g``.

        prefix: (T, B, N, obs_dim).  Returns the logits, psi and alpha at the
        final step -- everything the estimator and the form need."""
        T, B = prefix.shape[0], prefix.shape[1]
        state = self.initial_state(B, prefix.device)
        c = None
        for t in range(T):
            logits, state, psi, alpha, c = self.step(prefix[t], state, g, c)
        return logits, psi, alpha, state
