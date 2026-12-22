"""Adapter between a frozen backbone and the CURB machinery.

Caching note (and a genuine efficiency point).  For single-round message
passing ``psi_ij = alpha_ij(tau) m_{j->i}(tau)`` does *not* depend on the gate
vector: alpha comes from queries/keys built from observations and m from the
sender's own encoder.  Only ``F_i`` depends on ``g``, through ``pi_i(h_i(g))``.
So re-anchoring the form at every step (``T_re = 1``, as CURB does) costs one
head forward pass over the search split -- not a full re-encode.  This is why
the stale-form approximation is an ablation rather than a necessity here.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from .channels import ChannelIndex
from .fisher import form_closed_form, form_gaussian, form_jvp
from .sampler import SampleSet

__all__ = ["GatedTeam"]


class GatedTeam:
    affine = True            # gates act affinely on the head input (one aggregation round)

    def __init__(self, policy, device="cuda", adjacency=None, chunk=8192,
                 dtype=torch.float32, virtual=0):
        self.policy = policy.eval()
        self.device = device
        self.dtype = dtype
        adj = policy.adj.cpu().numpy() if adjacency is None else np.asarray(adjacency)
        self.base_chan = ChannelIndex(adj)
        self.virtual = int(virtual)
        if self.virtual:
            from .virtual import VirtualIndex
            self.chan = VirtualIndex(self.base_chan, self.virtual)
        else:
            self.chan = self.base_chan
        self.N = policy.N
        self.A = policy.A
        self.chunk = chunk
        self._cache: dict[int, dict] = {}

    # ------------------------------------------------------------------
    def gate_matrix(self, g_vec: np.ndarray) -> torch.Tensor:
        """Flat gate vector -> (N, N) matrix of the *real* channels."""
        g = np.asarray(g_vec, dtype=np.float32)
        n = len(self.base_chan)
        M = np.zeros((self.N, self.N), dtype=np.float32)
        M[self.base_chan.recv, self.base_chan.send] = g[:n]
        return torch.as_tensor(M, device=self.device).to(self.dtype)

    def virtual_matrix(self, g_vec: np.ndarray) -> torch.Tensor | None:
        """Flat gate vector -> (N, V) matrix of the virtual coordinates."""
        if not self.virtual:
            return None
        g = np.asarray(g_vec, dtype=np.float32)
        M = np.zeros((self.N, self.virtual), dtype=np.float32)
        for (i, v), q in self.chan.virt_of.items():
            M[i, v] = g[q]
        return torch.as_tensor(M, device=self.device).to(self.dtype)

    def adj_mask(self) -> torch.Tensor:
        return self.policy.adj.to(self.device).to(self.dtype)

    def ones(self) -> np.ndarray:
        """Reference gate: 1 on transmitted channels, 0 on virtual ones (the
        virtual basis is unused by the original team)."""
        g = np.ones(len(self.chan))
        if self.virtual:
            g[self.chan.virtual] = 0.0
        return g

    # ------------------------------------------------------------------
    def precompute(self, S: SampleSet, key: int = 0, live_only=True):
        """Cache psi and aux for a sample set (independent of ``g``)."""
        idx = np.where(S.live)[0] if live_only else np.arange(len(S))
        obs = torch.as_tensor(S.obs[idx], device=self.device).to(self.dtype)
        psis, auxs, alphas, vps = [], [], [], []
        with torch.no_grad():
            for s in range(0, obs.shape[0], self.chunk):
                ob = obs[s:s + self.chunk]
                p, a, al = self.policy.psi(ob)
                psis.append(p)
                auxs.append(a)
                alphas.append(al)
                if self.virtual:
                    vps.append(self.policy.virtual_psi(ob, a))
        c = dict(psi=torch.cat(psis), aux=torch.cat(auxs),
                 alpha=torch.cat(alphas), idx=idx, S=S,
                 mask=(None if getattr(S, 'mask', None) is None else
                       torch.as_tensor(S.mask[idx], dtype=torch.float32,
                                       device=self.device)))
        if self.virtual:
            c['vpsi'] = torch.cat(vps)
            # the psi tensor handed to the Fisher routines carries the virtual
            # basis as extra sender columns
            c['psi_all'] = torch.cat([c['psi'], c['vpsi']], dim=2)
        else:
            c['psi_all'] = c['psi']
        self._cache[key] = c
        return c

    def _get(self, key):
        if key not in self._cache:
            raise KeyError("call precompute() first")
        return self._cache[key]

    # ------------------------------------------------------------------
    def pi(self, g_vec: np.ndarray, key: int = 0, temperature: float = 1.0
           ) -> torch.Tensor:
        """Action distribution.  ``temperature > 1`` returns the *tempered*
        distribution used only when building the form: the Fisher information
        of a near-deterministic head vanishes, so the local model becomes blind
        exactly in the states where a removal flips the arg-max.  Tempering
        restores curvature there.  It is a search-side quantity and can never
        enter the certificate, which always uses the deployed policy."""
        with torch.no_grad():
            logits = self.logits(g_vec, key)
            return torch.softmax(logits / temperature, dim=-1)

    @contextlib.contextmanager
    def masked(self, key: int = 0):
        """Install the action mask belonging to a stored split.

        The mask is a property of the *history*, so anything evaluating the head
        on cached data has to install the cached mask rather than inherit
        whatever a rollout last left on the policy. Every route into the head
        goes through here; ``apply_mask`` raises on a shape mismatch, so a
        caller that forgets is a loud failure rather than a silently unmasked
        policy.
        """
        prev = getattr(self.policy, 'action_mask', None)
        self.policy.action_mask = self._get(key).get("mask", None)
        try:
            yield
        finally:
            self.policy.action_mask = prev

    def logits(self, g_vec: np.ndarray, key: int = 0) -> torch.Tensor:
        c = self._get(key)
        with torch.no_grad(), self.masked(key):
            return self.policy.logits_from(c["aux"], self.h(g_vec, key))

    def logits_from_h(self, h: torch.Tensor, key: int = 0) -> torch.Tensor:
        """Head applied to a caller-supplied aggregate, with the split's mask.

        Deliberately does **not** wrap in ``no_grad``: two callers need
        gradients through it -- ``rlgrad_score``'s REINFORCE estimate and the
        repair's TV objective, which is optimised. Whether to track gradients is
        the caller's decision; installing the right mask is not.
        """
        c = self._get(key)
        with self.masked(key):
            return self.policy.logits_from(c["aux"], h)

    def h(self, g_vec: np.ndarray, key: int = 0) -> torch.Tensor:
        c = self._get(key)
        with torch.no_grad():
            h = self.policy.aggregate(c["psi"], self.gate_matrix(g_vec),
                                      c["alpha"])
            if self.virtual:
                gv = self.virtual_matrix(g_vec).to(h.dtype)
                h = h + (gv.unsqueeze(0).unsqueeze(-1) * c["vpsi"]).sum(dim=2)
            return h

    # ------------------------------------------------------------------
    @staticmethod
    def _mix_pi(pi: "torch.Tensor", pi_mix: float) -> "torch.Tensor":
        """Blend each history's action distribution toward the *empirical*
        action marginal of the split: ``pi_n <- (1-a) pi_n + a mean_n pi_n``.

        Tempering (``temperature``) flattens toward the **uniform** distribution,
        which is uninformed: it puts curvature on actions the policy never takes.
        This flattens toward the distribution the policy actually realises, which
        is where a perturbation can plausibly move it. At ``a = 0`` this is
        exactly the manuscript's form. The result is still a per-receiver
        covariance of the score under a valid distribution, so it is PSD and
        block diagonal and the closed-form repair, the Schur downdate and the certificate
        are untouched --- the same guarantee structure as tempering.
        """
        if not pi_mix:
            return pi
        a = float(pi_mix)
        bar = pi.mean(dim=0, keepdim=True)             # (1, N, A)
        return (1.0 - a) * pi + a * bar

    def form(self, g_vec: np.ndarray, key: int = 0, route="auto",
             temperature: float = 1.0, weights=None,
             pi_mix: float = 0.0) -> np.ndarray:
        """The Fisher pullback form ``G`` at gate setting ``g``.

        ``weights`` re-weights the outer expectation over histories.  The
        unweighted form answers "where would behaviour change"; weighting by the
        squared advantage answers "where would *return* change", which is the
        quantity the deployment tables are about.  Any non-negative weight keeps
        the form PSD and block diagonal, so the projection, the repair and the
        downdate are unchanged (see curb/weights.py)."""
        c = self._get(key)
        pi = self._mix_pi(self.pi(g_vec, key, temperature), pi_mix)
        _mask_ctx = self.masked(key)
        if weights is not None and not torch.is_tensor(weights):
            weights = torch.as_tensor(np.asarray(weights, dtype=np.float64),
                                      device=self.device)
        Wh = self.policy.head_Wh()
        if route == "auto":
            route = "closed" if Wh is not None else "jvp"
        if route == "closed":
            if Wh is None:
                raise ValueError("closed form needs a linear head")
            # the head's sensitivity is scaled by 1/T together with the tempered
            # distribution, so the form stays the exact Fisher pullback of the
            # tempered head rather than an ad-hoc reweighting
            return form_closed_form(c["psi_all"], pi, Wh / temperature,
                                    self.chan, weights)
        if route == "jvp":
            h = self.h(g_vec, key)
            with _mask_ctx:
                return form_jvp(c["psi_all"], h, c["aux"],
                                self.policy.logits_from, pi, self.chan, weights)
        if route == "jacobian":
            with _mask_ctx:
                return self._form_jacobian(g_vec, key, pi)
        raise ValueError(route)

    def _form_jacobian(self, g_vec, key, pi):
        """General route: one Jacobian ``d logits / d h`` per receiver."""
        from .fisher import assemble_blocks, form_from_phi
        c = self._get(key)
        h = self.h(g_vec, key)
        blocks = {}
        for i in range(self.N):
            idx = self.chan.blocks[i]
            if idx.size == 0:
                continue
            aux_i = c["aux"][:, i, :]
            h_i = h[:, i, :].detach().requires_grad_(False)
            def f(x, _aux=aux_i):
                return self.policy.logits_from(_aux, x)
            J = torch.func.vmap(torch.func.jacrev(
                lambda x, a: self.policy.logits_from(a.unsqueeze(0), x.unsqueeze(0))[0]
            ))(h_i, aux_i)                                  # (n, A, d_h)
            psi_i = c["psi_all"][:, i, self.chan.col[idx], :]
            phi = torch.einsum("nad,nmd->nma", J.double(), psi_i.double())
            blocks[i] = form_from_phi(phi, pi[:, i, :], None).detach().cpu().numpy()
        return assemble_blocks(blocks, self.chan)

    # ------------------------------------------------------------------
    def alpha_bar(self, key: int = 0) -> np.ndarray:
        c = self._get(key)
        A = c["alpha"].mean(dim=0).cpu().numpy()
        out = np.zeros(len(self.chan))
        n = len(self.base_chan)
        out[:n] = A[self.base_chan.recv, self.base_chan.send]
        return out

    def message_norm(self, key: int = 0) -> np.ndarray:
        """``E[|alpha_ij| * ||m_{j->i}||]`` -- the state-dependent product."""
        c = self._get(key)
        with torch.no_grad():
            nrm = c["psi"].norm(dim=-1)                     # |alpha| * ||m||
        M = nrm.mean(dim=0).cpu().numpy()
        out = np.zeros(len(self.chan))
        n = len(self.base_chan)
        out[:n] = M[self.base_chan.recv, self.base_chan.send]
        return out

    def psi_norm_fisher(self, g_vec, key: int = 0) -> np.ndarray:
        """Diagonal of ``G`` (per-channel Fisher sensitivity)."""
        G = self.form(g_vec, key)
        return np.diagonal(G).copy()

    # ------------------------------------------------------------------
    def logp_actions(self, S: SampleSet, g_vec: np.ndarray, key: int = 0
                     ) -> np.ndarray:
        """Per-agent log-likelihood of the recorded joint action under ``g``."""
        c = self._get(key)
        logits = self.logits(g_vec, key)
        logp = torch.log_softmax(logits, dim=-1)
        a = torch.as_tensor(S.action[c["idx"]], dtype=torch.long,
                            device=self.device)
        return logp.gather(-1, a.unsqueeze(-1)).squeeze(-1).cpu().numpy()

    def joint_probs(self, g_vec: np.ndarray, key: int = 0) -> np.ndarray:
        """Explicit joint action distribution (only for tiny action spaces)."""
        pi = self.pi(g_vec, key).cpu().numpy()              # (n, N, A)
        n, N, A = pi.shape
        out = pi[:, 0, :]
        for i in range(1, N):
            out = (out[:, :, None] * pi[:, i, None, :]).reshape(n, -1)
        return out
