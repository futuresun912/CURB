"""Action masking (SMAC) must not break the Fisher pullback.

Masking sets forbidden logits to -inf, so the masked actions have ``pi = 0`` and
contribute nothing to ``diag pi - pi pi^T``. The closed form is therefore still
the exact Fisher pullback of the *masked* head -- provided the mask is applied
before the softmax and is the one belonging to the stored history. These tests
pin exactly that, because a mask silently dropped anywhere in the chain would
produce a form for a policy nobody deploys.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from curb.backbones import build
from curb.fisher import form_autodiff, form_closed_form
from curb.model import GatedTeam
from curb.sampler import SampleSet

DEV = "cpu"


def make(N=3, A=5, D=7, n=32, seed=0, with_mask=True):
    torch.manual_seed(seed)
    pol = build("tarmac", obs_dim=D, n_agents=N, n_actions=A, d_e=32, d_m=16,
                head="linear").double().eval()
    rng = np.random.default_rng(seed)
    mask = None
    if with_mask:
        mask = (rng.random((n, N, A)) > 0.4).astype(np.float32)
        mask[:, :, 0] = 1.0                    # always at least one legal action
    S = SampleSet(rng.standard_normal((n, N, D)).astype(np.float32),
                  rng.integers(0, A, size=(n, N)),
                  np.zeros(n, dtype=bool), None, np.arange(n),
                  None, None, None, mask)
    team = GatedTeam(pol, device=DEV, dtype=torch.float64)
    team.precompute(S, key=0)
    return pol, team, S


def test_mask_is_stored_and_restored():
    pol, team, S = make()
    pol.action_mask = None
    pi = team.pi(team.ones(), 0)
    m = torch.as_tensor(S.mask, dtype=torch.float64)
    # every forbidden action must have exactly zero probability
    assert float((pi * (m <= 0)).abs().max()) < 1e-12
    # and the caller's mask is not left mutated
    assert pol.action_mask is None


def test_masked_distribution_still_normalises():
    _, team, _ = make()
    pi = team.pi(team.ones(), 0)
    assert torch.allclose(pi.sum(-1), torch.ones_like(pi.sum(-1)), atol=1e-9)


def test_closed_form_matches_autodiff_under_masking():
    """The invariant SMAC rests on: the closed form is exact for the masked head."""
    pol, team, S = make()
    c = team._get(0)
    g = team.ones()
    pi = team.pi(g, 0)
    Wh = pol.head_Wh()
    G_closed = form_closed_form(c["psi_all"], pi, Wh, team.chan, None)
    prev = pol.action_mask
    try:
        G_auto = form_autodiff(c["psi_all"], team.h(g, 0), c["aux"],
                               pol.logits_from, team.chan, None,
                               mask=c["mask"], policy=pol)
    finally:
        pol.action_mask = prev
    denom = max(float(np.abs(G_auto).max()), 1e-12)
    assert np.abs(G_closed - G_auto).max() / denom < 1e-6


def test_form_differs_from_the_unmasked_one():
    """A guard against the mask being silently ignored: if it were, the masked
    and unmasked forms would coincide and the test above would pass vacuously."""
    _, team_m, _ = make(with_mask=True, seed=3)
    _, team_u, _ = make(with_mask=False, seed=3)
    Gm = team_m.form(team_m.ones(), 0)
    Gu = team_u.form(team_u.ones(), 0)
    assert np.abs(Gm - Gu).max() > 1e-8


def test_a_wrongly_shaped_mask_raises_instead_of_being_ignored():
    """The bug this suite caught: a mask that does not match the logits used to
    be dropped silently, producing the form of a policy nobody deploys."""
    pol, team, S = make()
    pol.action_mask = torch.ones(7, 99, dtype=torch.float64)
    try:
        with pytest.raises(ValueError):
            pol.logits_from(torch.zeros(4, 3, pol.d_e, dtype=torch.float64),
                            torch.zeros(4, 3, pol.d_m, dtype=torch.float64))
    finally:
        pol.action_mask = None


def test_unmasked_path_is_unchanged():
    """Environments without masking must be bit-identical to before."""
    _, team, _ = make(with_mask=False)
    c = team._get(0)
    assert c["mask"] is None
    G = team.form(team.ones(), 0)
    assert np.all(np.isfinite(G))


def test_every_head_route_installs_the_split_mask():
    """The bug that keeps recurring: something evaluates the head on cached
    histories while a *rollout's* mask is still installed on the policy.

    It has happened three times -- in the PPO update, in `rlgrad_score`, and in
    the repair's TV objective -- and each time it was caught only because
    `apply_mask` raises on a shape mismatch. This pins the contract directly:
    with a deliberately wrong mask left on the policy, every route that
    evaluates the head on a stored split must still succeed, because each one
    installs the split's own mask first.
    """
    pol, team, S = make(n=48)
    from curb.scores import rlgrad_score
    from curb.repair import exact_divergence
    g = team.ones()
    # a stale mask of the wrong batch size, exactly as a rollout would leave
    pol.action_mask = torch.ones(7, team.N, pol.A, dtype=torch.float64)
    try:
        team.logits(g, 0)
        team.pi(g, 0)
        team.logp_actions(S, g, 0)
        team.form(g, 0)
        team.logits_from_h(team.h(g, 0), 0)
        exact_divergence(team, g, 0)
        rlgrad_score(team, S, 0, ret=np.ones(len(S)))
    finally:
        pol.action_mask = None


def test_masked_context_restores_the_previous_mask():
    pol, team, _ = make()
    sentinel = torch.ones(3, team.N, pol.A, dtype=torch.float64)
    pol.action_mask = sentinel
    try:
        with team.masked(0):
            assert pol.action_mask is not sentinel
        assert pol.action_mask is sentinel
    finally:
        pol.action_mask = None


# --------------------------------------------------------------------------
# The batched evaluation rollouts must install the mask too. They did not, and
# because SMACEnv substitutes a legal action for an illegal one rather than
# raising, the failure was silent: the executed policy was not the policy under
# evaluation. Nothing was reported from that path, and these keep it that way.
# --------------------------------------------------------------------------

class _MaskEnv:
    """Minimal environment that masks actions and records what the policy saw."""

    class spec:
        n_agents = 3
        n_actions = 5
        gamma = 0.99
        max_steps = 4

    def __init__(self, B=6, seed=0):
        self.batch = B
        self.rng = np.random.default_rng(seed)
        self.N, self.A = self.spec.n_agents, self.spec.n_actions
        self.t = np.zeros(B, dtype=int)
        self.last_mask = self._draw()
        self.illegal = 0
        self.seen_masks = []

    def _draw(self):
        m = (self.rng.random((self.batch, self.N, self.A)) > 0.5).astype(np.float32)
        m[:, :, 0] = 1.0
        return m

    def reset(self, mask=None):
        self.t[:] = 0
        self.last_mask = self._draw()
        return self._obs()

    def _obs(self):
        return self.rng.standard_normal((self.batch, self.N, 7)).astype(np.float32)

    def step(self, a):
        for b in range(self.batch):
            for k in range(self.N):
                if self.last_mask[b, k, a[b, k]] <= 0:
                    self.illegal += 1
        self.t += 1
        d = self.t >= self.spec.max_steps
        self.t[d] = 0
        self.last_mask = self._draw()
        return (self._obs(), np.ones(self.batch, dtype=np.float32), d,
                {'success': np.ones(self.batch, dtype=np.float32)})


def _policy(N=3, A=5, D=7, seed=0):
    torch.manual_seed(seed)
    return build('tarmac', obs_dim=D, n_agents=N, n_actions=A, d_e=32, d_m=16,
                 head='linear').eval()


def test_evaluate_multi_never_samples_a_forbidden_action():
    from curb.eval.rollout import evaluate_multi
    env, pol = _MaskEnv(B=6), _policy()
    gates = [np.ones((3, 3), dtype=np.float32), np.zeros((3, 3), dtype=np.float32)]
    out = evaluate_multi(env, pol, gates, n_steps=25, device=DEV, seed=0)
    assert len(out) == 2
    assert env.illegal == 0, f'{env.illegal} forbidden actions were executed'


def test_evaluate_schedule_never_samples_a_forbidden_action():
    from curb.eval.rollout import evaluate_schedule
    env, pol = _MaskEnv(B=6), _policy()
    one = np.ones((3, 3), dtype=np.float32)
    sch = [[(0.0, one)], [(0.0, one), (0.5, np.zeros((3, 3), dtype=np.float32))]]
    out = evaluate_schedule(env, pol, sch, n_steps=25, device=DEV, seed=0)
    assert len(out) == 2
    assert env.illegal == 0, f'{env.illegal} forbidden actions were executed'


def test_the_guard_would_catch_a_regression():
    """Without the mask the same rollout does execute forbidden actions, so the
    two tests above are not passing for want of anything to detect."""
    from curb.eval import rollout
    env, pol = _MaskEnv(B=6), _policy()
    orig = rollout._install_mask
    try:
        rollout._install_mask = lambda *a, **k: None       # simulate the bug
        rollout.evaluate_multi(env, pol, [np.ones((3, 3), dtype=np.float32)],
                               n_steps=25, device=DEV, seed=0)
    finally:
        rollout._install_mask = orig
    assert env.illegal > 0


def test_evaluate_multi_restores_the_policys_previous_mask():
    from curb.eval.rollout import evaluate_multi
    env, pol = _MaskEnv(B=4), _policy()
    sentinel = torch.ones(4, 3, 5)
    pol.action_mask = sentinel
    evaluate_multi(env, pol, [np.ones((3, 3), dtype=np.float32)], n_steps=8,
                   device=DEV, seed=0)
    assert pol.action_mask is sentinel


def test_unmasked_environments_are_untouched():
    """An environment with no ``last_mask`` must not have one invented for it."""
    from curb.eval.rollout import evaluate_multi
    env, pol = _MaskEnv(B=4), _policy()
    env.last_mask = None
    pol.action_mask = None
    evaluate_multi(env, pol, [np.ones((3, 3), dtype=np.float32)], n_steps=8,
                   device=DEV, seed=0)
    assert pol.action_mask is None
