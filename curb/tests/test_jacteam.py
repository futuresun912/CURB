"""JacTeam: on a one-round policy it must reproduce the cached-psi machinery; on the
two-round MAGIC it must agree with finite differences and with the policy's own forward pass."""
import numpy as np
import torch

from curb.backbones import build
from curb.jacteam import JacTeam, jac_tv_refine
from curb.model import GatedTeam
from curb.repair import direct_tv_repair_many
from curb.sampler import SampleSet


def _team(name, cls, virtual=2, n=300, seed=0):
    torch.manual_seed(seed)
    pol = build(name, obs_dim=9, n_agents=4, n_actions=5, d_e=64, d_m=32, d_k=16)
    if hasattr(pol, 'hard'):
        pol.hard = True
    pol.eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pol.mean_h.copy_(torch.randn(4, 32) * 0.1)
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, 4, 9)).astype(np.float32)
    S = SampleSet(obs, rng.integers(0, 5, size=(n, 4)), np.zeros(n, dtype=bool))
    t = cls(pol, device='cpu', virtual=virtual)
    t.precompute(S, key=0)
    return t, S


def _same_policy(name, virtual=2):
    a, S = _team(name, GatedTeam, virtual)
    b = JacTeam(a.policy, device='cpu', virtual=virtual)
    b.precompute(S, key=0)
    return a, b, S


def test_one_round_logits_and_form_match_cached_team():
    for name in ('tarmac', 'magic'):
        a, b, S = _same_policy(name)
        rng = np.random.default_rng(1)
        g = a.ones() + 0.3 * rng.normal(size=len(a.chan))
        assert torch.allclose(a.logits(g, 0), b.logits(g, 0), atol=1e-5)
        for T in (1.0, 4.0):
            Ga, Gb = a.form(g, 0, temperature=T), b.form(g, 0, temperature=T)
            assert np.abs(Ga - Gb).max() <= 1e-5 * max(1.0, np.abs(Ga).max())
        np.testing.assert_allclose(a.logp_actions(S, g, 0), b.logp_actions(S, g, 0), atol=1e-5)


def test_one_round_refinement_matches():
    a, b, S = _same_policy('tarmac')
    Sset = np.array([0, 5])
    ga = direct_tv_repair_many(a, [Sset], key=0, iters=25, lr=0.05)[0]
    gb = jac_tv_refine(b, Sset, key=0, iters=25, lr=0.05)
    np.testing.assert_allclose(ga[0], gb[0], atol=2e-4)
    assert abs(ga[1]['best'] - gb[1]['best']) < 1e-5


def test_two_round_form_is_fisher_of_true_map():
    t, S = _team('magic2', JacTeam)
    rng = np.random.default_rng(2)
    g = t.ones() + 0.2 * rng.normal(size=len(t.chan))
    G = t.form(g, 0)
    assert np.allclose(G, G.T) and np.linalg.eigvalsh(G).min() > -1e-9
    # second-order check: KL(pi_g || pi_{g+d}) ~ 0.5 d^T G d for a small displacement
    d = 1e-2 * rng.normal(size=len(t.chan))
    p = torch.softmax(t.logits(g, 0).double(), -1)
    q = torch.softmax(t.logits(g + d, 0).double(), -1)
    kl = float((p * (torch.log(p) - torch.log(q))).sum(-1).sum(-1).mean())
    quad = 0.5 * float(d @ G @ d)
    assert abs(kl - quad) <= 0.15 * max(quad, 1e-12)
    # dense: a receiver's logits depend on other receivers' gates
    blocks = np.zeros_like(G, dtype=bool)
    for idx in t.chan.blocks:
        blocks[np.ix_(idx, idx)] = True
    assert np.abs(G[~blocks]).max() > 0


def test_two_round_euclid_and_refine():
    t, S = _team('magic2', JacTeam)
    E = t.euclid_gram(0)
    assert np.allclose(E, E.T) and np.linalg.eigvalsh(E).min() > -1e-9
    mn = t.message_norm(0)
    assert mn[:len(t.base_chan)].min() >= 0 and np.all(mn[len(t.base_chan):] == 0)
    Sset = np.array([1, 7])
    g, info = jac_tv_refine(t, Sset, key=0, iters=20)
    assert np.all(g[Sset] == 0) and info['best'] <= info['history'][0] + 1e-12
