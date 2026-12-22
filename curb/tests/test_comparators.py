"""The comparators (curb/comparators.py) behave as their definitions say.

The central property: PH-6's empirical Fisher, with actions drawn on-policy, is
an unbiased Monte-Carlo estimate of CURB's pullback form. If that failed, the
paper's statement that OBS differs from CURB's *metric* only by sampling noise
would be false.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from curb.backbones import build
from curb.comparators import (bc_finetune, decouple_virtual, empirical_fisher,
                              euclid_gram, l0_gate_at, l0_gates)
from curb.model import GatedTeam
from curb.projection import RestrictedForm
from curb.sampler import SampleSet

DEV = 'cpu'


def _team(N=3, A=4, D=6, n=4000, seed=0, virtual=0, onpolicy=True):
    torch.manual_seed(seed)
    pol = build('tarmac', obs_dim=D, n_agents=N, n_actions=A, d_e=16, d_m=8,
                head='linear').double().eval()
    pol.virtual_basis = max(virtual, 2)
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((n, N, D)).astype(np.float32)
    with torch.no_grad():
        p = torch.softmax(pol(torch.as_tensor(obs, dtype=torch.float64)), -1).numpy()
    if onpolicy:
        act = np.stack([[rng.choice(A, p=p[t, i] / p[t, i].sum()) for i in range(N)]
                        for t in range(n)])
    else:
        # deliberately far from pi: an untrained policy is near-uniform, so
        # uniformly random actions would be nearly on-policy
        act = np.zeros((n, N), dtype=np.int64)
    S = SampleSet(obs, act, np.zeros(n, dtype=bool), None, np.arange(n))
    team = GatedTeam(pol, device=DEV, dtype=torch.float64, virtual=virtual)
    team.precompute(S, key=0)
    return pol, team, S


def test_empirical_fisher_is_unbiased_for_the_pullback():
    _, team, _ = _team(n=20000)
    G = team.form(team.ones(), 0)
    F = empirical_fisher(team, 0)
    rel = np.linalg.norm(F - G) / np.linalg.norm(G)
    assert rel < 0.08, f'empirical Fisher is {rel:.3f} from the pullback'


def test_empirical_fisher_is_biased_off_policy():
    """So the unbiasedness above is a property of on-policy actions, not an
    identity that would hold for any actions (here: always action 0)."""
    _, team, _ = _team(n=20000, onpolicy=False)
    G = team.form(team.ones(), 0)
    F = empirical_fisher(team, 0)
    assert np.linalg.norm(F - G) / np.linalg.norm(G) > 0.1


def test_euclid_gram_is_psd_and_block_diagonal():
    _, team, _ = _team(n=500)
    G = euclid_gram(team, 0)
    assert np.linalg.eigvalsh(0.5 * (G + G.T)).min() > -1e-10
    recv = team.chan.recv
    off = recv[:, None] != recv[None, :]
    assert np.abs(G[off]).max() == 0.0


def test_decoupling_freezes_the_virtual_coordinates():
    _, team, _ = _team(n=800, virtual=2)
    G = decouple_virtual(team.form(team.ones(), 0), team.chan)
    rf = RestrictedForm.from_form(G + 1e-6 * np.eye(len(G)))
    g1 = team.ones()
    S = [0]
    delta = rf.repair(g1, S)
    assert np.abs(delta[team.chan.virtual]).max() < 1e-12
    assert np.abs(delta[team.chan.real]).max() > 0     # the real survivors do move


def test_l0_gates_meet_the_budget_exactly_and_sparsify_with_lambda():
    _, team, _ = _team(n=1500)
    res = l0_gates(team, 0, 'edge', lambdas=(1e-4, 1e-2, 1.0), steps=150)
    opens = [r['expected_open'] for r in res['runs']]
    assert opens[0] >= opens[-1]
    m = res['n_groups']
    for beta in (0.75, 0.5, 0.25, 0.0):
        g, removed, lam = l0_gate_at(res, team, beta)
        assert int((g[:m] != 0).sum()) <= int(np.floor(beta * m + 1e-9))
        assert set(removed) == set(np.where(g[:m] == 0)[0])


def test_l0_send_groups_tie_a_senders_channels():
    _, team, _ = _team(n=1000)
    res = l0_gates(team, 0, 'send', lambdas=(1e-3,), steps=50)
    g, _, _ = l0_gate_at(res, team, 0.34)
    send = team.chan.send
    for j in range(team.chan.n_agents):
        vals = g[send == j]
        assert (vals == 0).all() or (vals != 0).all()


def test_bc_finetune_reduces_divergence_to_the_original_team():
    pol, team, S = _team(n=2000)
    N = team.chan.n_agents
    M = np.ones((N, N)) - np.eye(N)
    M[0, 1] = M[1, 0] = M[2, 0] = 0.0
    obs = torch.as_tensor(S.obs, dtype=torch.float64)
    with torch.no_grad():
        ref = torch.log_softmax(pol(obs), -1)

        def kl(p_):
            q = torch.log_softmax(p_(obs, torch.as_tensor(M).expand(len(obs), N, N)), -1)
            return float((ref.exp() * (ref - q)).sum(-1).sum(-1).mean())
        before = kl(pol)
    snaps = bc_finetune(pol.float(), S, M, pol.float(), device=DEV,
                        checkpoints=(10, 200), lr=3e-3, batch=512)
    pol.double()
    assert [k for k, _, _ in snaps] == [10, 200]
    after = kl(snaps[-1][1].double())
    assert after < 0.5 * before, (before, after)
