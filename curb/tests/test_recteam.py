"""RecTeam: the replay must equal the recurrent policy's own step loop and its stateful
forward; the form must be the Fisher of the replayed map; padding, ordering and the BPTT unroll must be
consistent."""
import numpy as np
import torch

from curb.backbones import build
from curb.recteam import PrefixBatch, RecTeam, rec_tv_refine, replay
from curb.sampler import SampleSet
from curb.train.ppo_rec import unroll

N, D, A = 4, 9, 5


def _policy(seed=0):
    torch.manual_seed(seed)
    pol = build('rtarmac', obs_dim=D, n_agents=N, n_actions=A, d_e=64, d_m=32, d_k=16)
    pol.eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pol.mean_h.copy_(torch.randn(N, 32) * 0.1)
    return pol


def _samples(n=120, seed=0, tmax=6):
    rng = np.random.default_rng(seed)
    pre = [rng.normal(size=(int(rng.integers(1, tmax + 1)), N, D)).astype(np.float32) for _ in range(n)]
    absorb = np.zeros(n, dtype=bool)
    absorb[::7] = True
    obs = np.stack([p[-1] for p in pre])
    S = SampleSet(obs, rng.integers(0, A, size=(n, N)), absorb,
                  [None if absorb[i] else pre[i] for i in range(n)])
    return S


def _team(virtual=2, **kw):
    pol = _policy()
    S = _samples(**kw)
    t = RecTeam(pol, device='cpu', virtual=virtual)
    t.precompute(S, key=0)
    return t, S


def _loop(pol, prefix, M, GV):
    """The policy's own step loop on one prefix (the ``aggregate`` semantics used in rollouts)."""
    st = pol.initial_state(1, 'cpu')
    c = None
    for t in range(prefix.shape[0]):
        lg, st, psi, al, c = pol.step(torch.as_tensor(prefix[t][None]), st, M, c, GV)
    return lg[0], c[0]


def test_replay_matches_step_loop_and_ordering():
    t, S = _team()
    rng = np.random.default_rng(3)
    g = t.ones() + 0.4 * rng.normal(size=len(t.chan))
    g[[1, 6]] = 0.0                                             # removed channels
    M, GV = t._mats(t._gt(g))
    lg = t.logits(g, 0)
    hh = t.h(g, 0)
    idx = t._get(0)['idx']
    assert sorted(idx.tolist()) == np.where(S.live)[0].tolist()
    for r in (0, 5, len(idx) // 2, len(idx) - 1):
        a, c = _loop(t.policy, S.prefix[idx[r]], M, GV)
        assert torch.allclose(lg[r], a, atol=1e-5)
        assert torch.allclose(hh[r], c, atol=1e-5)
    # log-likelihoods are aligned with the recorded actions of the same samples
    lp = t.logp_actions(S, g, 0)
    r = 7
    a, _ = _loop(t.policy, S.prefix[idx[r]], M, GV)
    ref = torch.log_softmax(a, -1).gather(-1, torch.as_tensor(S.action[idx[r]])[:, None])[:, 0]
    np.testing.assert_allclose(lp[r], ref.numpy(), atol=1e-5)


def test_replay_matches_stateful_forward_with_resets():
    pol = _policy(1)
    rng = np.random.default_rng(0)
    T, B = 5, 3
    obs = torch.as_tensor(rng.normal(size=(T, B, N, D)).astype(np.float32))
    M = torch.as_tensor(rng.normal(size=(N, N)).astype(np.float32)) * (~torch.eye(N, dtype=torch.bool))
    GV = torch.as_tensor(rng.normal(size=(N, 2)).astype(np.float32))
    pol.reset_state()
    outs = [pol(obs[t], M, GV) for t in range(T)]
    pb = PrefixBatch(obs.permute(1, 0, 2, 3).contiguous(), torch.full((B,), T))
    assert torch.allclose(replay(pol, pb, M, GV)[0], outs[-1], atol=1e-5)
    # an episode end in copy 1 after step 2: the stateful forward restarts that copy from zero
    pol.reset_state()
    for t in range(T):
        out = pol(obs[t], M, GV)
        if t == 2:
            pol.reset_state(np.array([False, True, False]))
    pb1 = PrefixBatch(obs[3:, 1].unsqueeze(0).contiguous(), torch.tensor([2]))
    assert torch.allclose(replay(pol, pb1, M, GV)[0][0], out[1], atol=1e-5)
    pol.reset_state()


def test_padding_does_not_change_the_result():
    t, S = _team()
    g = t.ones()
    pb = t._get(0)['obs']
    M, GV = t._mats(t._gt(g))
    full = replay(t.policy, pb, M, GV)[0]
    part = torch.cat([replay(t.policy, pb[s:s + 16], M, GV)[0] for s in range(0, pb.shape[0], 16)])
    assert torch.allclose(full, part, atol=1e-5)


def test_form_is_fisher_of_replayed_map():
    t, S = _team(n=200)
    rng = np.random.default_rng(2)
    g0 = t.ones() + 0.2 * rng.normal(size=len(t.chan))
    G = t.form(g0, 0)
    assert np.allclose(G, G.T)
    p0 = t.pi(g0, 0).double()
    n = p0.shape[0]
    for _ in range(3):
        d = rng.normal(size=len(t.chan))
        d /= np.linalg.norm(d)
        eps = 2e-2
        q = t.pi(g0 + eps * d, 0).double()
        kl = float((p0 * (torch.log(p0) - torch.log(q))).sum(-1).sum(-1).sum() / n)
        quad = 0.5 * eps ** 2 * float(d @ G @ d)
        assert abs(kl - quad) <= 0.08 * quad + 1e-9, (kl, quad)
    # recurrence couples receivers: the form is not block diagonal
    blk = np.zeros_like(G, dtype=bool)
    for ix in t.chan.blocks:
        blk[np.ix_(ix, ix)] = True
    assert np.abs(G[~blk]).max() > 1e-8


def test_gram_refine_and_comparators_run():
    t, S = _team(n=150)
    E = t.euclid_gram(0)
    assert E.shape == (len(t.chan),) * 2 and np.all(np.linalg.eigvalsh(E) > -1e-8)
    mn, ab = t.message_norm(0), t.alpha_bar(0)
    nr = len(t.base_chan)
    assert np.all(mn[:nr] > 0) and np.all(mn[nr:] == 0) and np.all(ab[:nr] >= 0)
    Sset = np.array([0, 5])
    g, info = rec_tv_refine(t, Sset, key=0, iters=12, lr=0.05)
    assert np.all(g[Sset] == 0) and info['best'] <= info['history'][0] + 1e-9


def test_unroll_reproduces_rollout_logits():
    pol = _policy(2)
    rng = np.random.default_rng(1)
    T, B = 6, 4
    obs = torch.as_tensor(rng.normal(size=(T, B, N, D)).astype(np.float32))
    done = torch.zeros(T, B)
    done[2, 1] = 1.0
    done[4, 3] = 1.0
    st = torch.as_tensor(rng.normal(size=(B, N, 64)).astype(np.float32))
    cp = torch.as_tensor(rng.normal(size=(B, N, 32)).astype(np.float32))
    s, c, ref = st.clone(), cp.clone(), []
    for t_ in range(T):
        lg, s, _, _, c = pol.step(obs[t_], s, None, c)
        ref.append(lg)
        keep = (1.0 - done[t_]).view(-1, 1, 1)
        s, c = s * keep, c * keep
    out, _, _ = unroll(pol, obs, done, st, cp)
    assert torch.allclose(out, torch.stack(ref), atol=1e-6)
    idx = torch.tensor([3, 1])
    out2, _, _ = unroll(pol, obs[:, idx], done[:, idx], st[idx], cp[idx])
    assert torch.allclose(out2, out[:, idx], atol=1e-6)
