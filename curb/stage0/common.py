"""Frozen-policy instances: load a trained team, collect the search and
certification splits, and expose the gated team CURB operates on."""
from __future__ import annotations

import os

import numpy as np
import torch

from curb.backbones import build
from curb.config import BACKBONE_KW, make_env
from curb.model import GatedTeam
from curb.sampler import collect, split_by_episode

# Checkpoints live in <CURB_ROOT>/checkpoints/<env>/<backbone>_s<seed>.pt.
# CURB_ROOT defaults to the repository root (the parent of the `curb` package).
ROOT = os.environ.get('CURB_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SEARCH, CERT = 0, 1


def ckpt_path(env, backbone, seed, head='linear', tag=''):
    h = '' if head == 'linear' else f'_{head}'
    return f'{ROOT}/checkpoints/{env}/{backbone}{h}_s{seed}{tag}.pt'


def load_frozen(env_name, backbone, seed, head='linear', device='cuda',
                batch=None, tag=''):
    path = ckpt_path(env_name, backbone, seed, head, tag)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    meta = ck['meta']
    pol = build(backbone, obs_dim=meta['obs_dim'], n_agents=meta['n_agents'],
                n_actions=meta['n_actions'], head=head, **meta['backbone_kw'])
    # 'mean_h' is a CURB-side buffer added after these checkpoints were
    # written; it is estimated from the search split, never trained.
    pol.load_state_dict(ck['state_dict'], strict=False)
    if backbone in ('magic', 'magic2'):
        pol.hard = True
    try:
        pol.to(device).eval()
    except RuntimeError as e:              # shared GPU: fall back rather than die
        if 'out of memory' not in str(e).lower():
            raise
        torch.cuda.empty_cache()
        device = 'cpu'
        pol.to(device).eval()
        print(f'[curb] CUDA OOM loading {path}; falling back to CPU', flush=True)
    for p in pol.parameters():
        p.requires_grad_(False)
    env = make_env(env_name, seed=100000 + seed, batch=batch)
    return pol, env, meta


class _EpsMixed(torch.nn.Module):
    """(1 - eps) * pi + eps * uniform, as a logits-returning policy."""

    def __init__(self, pol, eps):
        super().__init__()
        self.pol, self.eps = pol, float(eps)
        self.N, self.A, self.adj = pol.N, pol.A, pol.adj

    @property
    def action_mask(self):
        return getattr(self.pol, 'action_mask', None)

    @action_mask.setter
    def action_mask(self, v):
        self.pol.action_mask = v

    def forward(self, obs, g=None):
        p = torch.softmax(self.pol(obs, g), -1)
        return torch.log((1 - self.eps) * p + self.eps / self.A + 1e-30)


class Instance:
    """One (environment, backbone, seed) instance with its two disjoint splits."""

    def __init__(self, env_name, backbone, seed, n_episodes=20000,
                 device='cuda', head='linear', sample_seed=None,
                 store_prefix=False, batch=512, virtual=0, tag='',
                 behaviour_eps=0.0):
        self.name = f'{env_name}/{backbone}{tag}/s{seed}'
        self.env_name, self.backbone, self.seed = env_name, backbone, seed
        self.device = device
        self.policy, self.env, self.meta = load_frozen(
            env_name, backbone, seed, head, device, batch, tag)
        device = next(self.policy.parameters()).device.type
        self.device = device
        ss = seed if sample_seed is None else sample_seed
        # behaviour_eps > 0: both splits come from an epsilon-uniform
        # mixture of the frozen policy -- an off-policy buffer, which violates
        # the on-policy assumption the estimators rest on (measured, not fixed)
        beh = self.policy if not behaviour_eps else _EpsMixed(self.policy, behaviour_eps)
        S = collect(self.env, beh, n_episodes, device=device,
                    seed=1000 + ss, store_prefix=store_prefix)
        self.S_sea, self.S_cert = split_by_episode(S, 0.5, seed=2000 + ss)
        # The number of virtual coordinates in the channel index and the number
        # the backbone's ``virtual_psi`` emits must agree *before* psi is
        # cached, or the cached tensor has the wrong width. Setting it here
        # makes that a single invariant rather than a caller's responsibility.
        self.policy.virtual_basis = max(int(virtual), 2)
        self.team = GatedTeam(self.policy, device=device, virtual=virtual)
        self.team.precompute(self.S_sea, key=SEARCH)
        self.team.precompute(self.S_cert, key=CERT)
        self.chan = self.team.chan
        self.m = len(self.chan)
        self.temperature = 1.0
        self.pi_mix = 0.0
        self.form_weights = None
        self.virtual = int(virtual)
        if self.virtual:
            from curb.virtual import estimate_h_pcs, estimate_mean_h
            estimate_mean_h(self.team, SEARCH)
            if self.virtual > 3:
                # the principal directions are constants fitted on the search
                # split; they are zero on the first pass, so refresh the cache
                # once they exist
                estimate_h_pcs(self.team, SEARCH, n_pc=self.virtual - 3)
                self.team.precompute(self.S_sea, key=SEARCH)
                self.team.precompute(self.S_cert, key=CERT)
                estimate_mean_h(self.team, SEARCH)
        self._ref_logp = {}

    # -- convenience -----------------------------------------------------
    def ones(self):
        return self.team.ones()

    def gate_of(self, S_removed):
        g = self.ones()
        g[np.asarray(S_removed, dtype=int)] = 0.0
        return g

    def virtual_matrix(self, g):
        return (None if not self.virtual
                else self.team.virtual_matrix(g).cpu().numpy())

    def gate_matrix(self, g):
        return self.team.gate_matrix(g).cpu().numpy()

    def ref_logp(self, key):
        if key not in self._ref_logp:
            S = self.S_sea if key == SEARCH else self.S_cert
            self._ref_logp[key] = self.team.logp_actions(S, self.ones(), key)
        return self._ref_logp[key]

    def D_tv(self, g, key=CERT):
        from curb.certify import tv_estimator
        S = self.S_sea if key == SEARCH else self.S_cert
        X = tv_estimator(self.team.logp_actions(S, g, key), self.ref_logp(key))
        return float(X.sum() / len(S))

    def X_values(self, g, key=CERT):
        """Per-sample estimator values, including the absorbing zeros."""
        from curb.certify import tv_estimator
        S = self.S_sea if key == SEARCH else self.S_cert
        c = self.team._get(key)
        X = np.zeros(len(S))
        X[c['idx']] = tv_estimator(self.team.logp_actions(S, g, key),
                                   self.ref_logp(key))
        return X

    def D_kl(self, g, key=CERT):
        S = self.S_sea if key == SEARCH else self.S_cert
        ref = self.team.pi(self.ones(), key)
        q = self.team.pi(g, key)
        kl = (ref * (torch.log(ref + 1e-30) - torch.log(q + 1e-30))).sum(-1).sum(-1)
        return float(kl.sum().item() / len(S))

    _DEFAULT = object()

    def form(self, g, key=SEARCH, route='auto', temperature=None,
             weights=_DEFAULT, pi_mix=None):
        T = self.temperature if temperature is None else temperature
        w = self.form_weights if weights is Instance._DEFAULT else weights
        a = self.pi_mix if pi_mix is None else pi_mix
        return self.team.form(g, key, route, temperature=T, weights=w,
                              pi_mix=a)

    # -- batched evaluation-only rollouts --------------------------------
    def eval_gates(self, gs, n_steps=2500, seed=4242, state_renorm=False):
        """Evaluate many gate vectors in one rollout (evaluation only)."""
        from curb.eval.rollout import evaluate_multi
        mats = [None if g is None else self.gate_matrix(g) for g in gs]
        vmats = ([None if g is None else self.virtual_matrix(g) for g in gs]
                 if self.virtual else None)
        self.policy.state_renorm = state_renorm
        out = evaluate_multi(self.env, self.policy, mats, n_steps=n_steps,
                             device=self.device, seed=seed, vgate_list=vmats)
        self.policy.state_renorm = False
        return out

    def eval_reference(self, n_steps=2500, seed=4242):
        N = self.team.N
        gs = [self.ones(), np.zeros(self.m)]
        out = self.eval_gates(gs, n_steps=n_steps, seed=seed)
        return dict(full=out[0], nocomm=out[1])

    def summary(self):
        return dict(name=self.name, m=self.m,
                    n_sea=len(self.S_sea), n_cert=len(self.S_cert),
                    absorb_frac=float(self.S_sea.absorbing.mean()),
                    full=self.meta['full']['metric'],
                    nocomm=self.meta['nocomm']['metric'],
                    entropy=self.meta['entropy'])
