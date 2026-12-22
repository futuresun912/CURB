"""Environment / backbone registry and the frozen experimental protocol."""
from __future__ import annotations

from dataclasses import dataclass, field

from .envs.hallway import Hallway
from .envs.lbf import LBF
from .envs.mpe_pp import PredatorPrey
from .envs.traffic import TrafficJunction
from .train.ppo import PPOConfig


@dataclass
class EnvCfg:
    ctor: object
    kwargs: dict
    ppo: dict = field(default_factory=dict)
    label: str = ""
    metric_name: str = "return"


ENVS: dict[str, EnvCfg] = {
    # flagship: communication is provably necessary (0% success at beta = 0)
    "hallway": EnvCfg(
        Hallway,
        dict(chain_lengths=(4, 5, 6, 7), batch=256, gamma=0.9),
        dict(rollout=16, updates=500, lr=3e-4, ent_coef=0.03, ent_final=0.02),
        "Hallway (4 agents)", "success %"),
    # overlapping-sensing variant: neighbours' positions are visible to more
    # than one sender, so redundancy exists by construction
    "hallway_ov": EnvCfg(
        Hallway,
        dict(chain_lengths=(4, 5, 6, 7), batch=256, gamma=0.9, overlap=2),
        dict(rollout=16, updates=500, lr=3e-4, ent_coef=0.03, ent_final=0.02),
        "Hallway-overlap (4 agents, sees 2 predecessors)", "success %"),
    "hallway6": EnvCfg(
        Hallway,
        dict(chain_lengths=(3, 4, 5, 3, 4, 5), groups=[[0, 1, 2], [3, 4, 5]],
             batch=256, gamma=0.9),
        dict(rollout=16, updates=400, lr=3e-4, ent_coef=0.04, ent_final=0.03),
        "Hallway-2x3 (6 agents, 2 groups of 3)", "success %"),
    # grouped variant: known ground-truth dependency structure for the structure-recovery check
    "hallway_grp": EnvCfg(
        Hallway,
        dict(chain_lengths=(5, 6, 5, 6, 5, 6), groups=[[0, 1], [2, 3], [4, 5]],
             batch=256, gamma=0.9),
        dict(rollout=16, updates=1500, lr=3e-4, ent_coef=0.03, ent_final=0.01),
        "Hallway-grouped (6 agents, 3 groups)", "success %"),
    "lbf": EnvCfg(
        LBF,
        dict(grid=7, n_agents=4, n_food=2, sight=1, batch=256, max_steps=25,
             gamma=0.95, max_level=3),
        dict(rollout=25, updates=1000, lr=3e-4, ent_coef=0.03, ent_final=0.015),
        "LBF (4 agents, 7x7, sight 1)", "return"),
    "mpe_pp": EnvCfg(
        PredatorPrey,
        dict(n_pred=5, batch=256, sight=0.3, max_steps=40, gamma=0.95),
        dict(rollout=32, updates=1200, lr=3e-4, ent_coef=0.02, ent_final=0.01),
        "MPE Predator-Prey (5 predators, sight 0.3)", "capture rate"),
    "traffic": EnvCfg(
        TrafficJunction,
        dict(dim=6, n_agents=5, batch=256, add_rate=0.15, max_steps=30,
             gamma=0.95, vision=0),
        dict(rollout=30, updates=1000, lr=3e-4, ent_coef=0.02, ent_final=0.01),
        "Traffic Junction (5 cars, easy)", "return"),
    # ---- candidate configurations -----------------------------------------------------
    # Controlled compensability axis (fixed in advance): the *same* task with
    # sensing overlap swept, so chi is manipulated rather than only observed.
    # overlap = 0 is `hallway` above (disjoint sensing, the control).
    "hallway_ov1": EnvCfg(
        Hallway,
        dict(chain_lengths=(4, 5, 6, 7), batch=256, gamma=0.9, overlap=1),
        dict(rollout=16, updates=500, lr=3e-4, ent_coef=0.03, ent_final=0.02),
        "Hallway-overlap 1 (sees 1 predecessor)", "success %"),
    "hallway_ov3": EnvCfg(
        Hallway,
        dict(chain_lengths=(4, 5, 6, 7), batch=256, gamma=0.9, overlap=3),
        dict(rollout=16, updates=500, lr=3e-4, ent_coef=0.03, ent_final=0.02),
        "Hallway-overlap 3 (sees 3 predecessors)", "success %"),
    # Candidates for the primary suite. Admission is decided by the gap rule of
    # fixed in advance, measured on the frozen policy *before* any CURB run.
    "mpe_pp_hard": EnvCfg(
        PredatorPrey,
        dict(n_pred=5, batch=256, sight=0.12, max_steps=40, gamma=0.95),
        dict(rollout=32, updates=1200, lr=3e-4, ent_coef=0.02, ent_final=0.01),
        "MPE Predator-Prey (5 predators, sight 0.12)", "capture rate"),
    "traffic_hard": EnvCfg(
        TrafficJunction,
        dict(dim=8, n_agents=8, batch=256, add_rate=0.30, max_steps=40,
             gamma=0.95, vision=0),
        dict(rollout=40, updates=1200, lr=3e-4, ent_coef=0.02, ent_final=0.01),
        "Traffic Junction (8 cars, hard)", "return"),
    "lbf_hard": EnvCfg(
        LBF,
        dict(grid=9, n_agents=4, n_food=3, sight=1, batch=256, max_steps=30,
             gamma=0.95, max_level=3),
        dict(rollout=30, updates=1200, lr=3e-4, ent_coef=0.03, ent_final=0.015),
        "LBF (4 agents, 9x9, 3 food, sight 1)", "return"),
}


# ---- communication-gap sweep -------------------------------------------------------
# The admission rule is fixed *before* measurement and says the choice is made
# by the communication gap alone. Two of the first candidates failed to create
# any dependence at all (traffic_hard: 21.12 vs 21.06, a relative gap of 0.003),
# so the difficulty parameter is swept and the winner is picked by the rule --
# which is what the protocol prescribes, and every point tried is reported.
for _s in (0.16, 0.20, 0.24):
    ENVS[f"mpe_pp_s{int(_s*100)}"] = EnvCfg(
        PredatorPrey,
        dict(n_pred=5, batch=256, sight=_s, max_steps=40, gamma=0.95),
        dict(rollout=32, updates=1200, lr=3e-4, ent_coef=0.02, ent_final=0.01),
        f"MPE Predator-Prey (5 predators, sight {_s})", "capture rate")

for _n, _r, _d in ((6, 0.20, 6), (6, 0.30, 6), (8, 0.20, 8)):
    ENVS[f"traffic_n{_n}r{int(_r*100)}"] = EnvCfg(
        TrafficJunction,
        dict(dim=_d, n_agents=_n, batch=256, add_rate=_r, max_steps=40,
             gamma=0.95, vision=0),
        dict(rollout=40, updates=1200, lr=3e-4, ent_coef=0.02, ent_final=0.01),
        f"Traffic Junction ({_n} cars, rate {_r})", "return")


def _smac_cfg(map_name, updates=3000, batch=8):
    """SMAC entries are added lazily: importing StarCraft II must never be a
    condition for using the rest of the suite."""
    from .envs.smac_env import SMACEnv
    return EnvCfg(
        SMACEnv,
        dict(map_name=map_name, batch=batch, gamma=0.99),
        dict(rollout=64, updates=updates, lr=5e-4, ent_coef=0.03,
             ent_final=0.005, epochs=5, minibatches=2, gae_lambda=0.95,
             value_norm=True, log_every=50),
        f"SMAC {map_name}", "win rate")


def register_smac(maps=("MMM2", "3s5z", "3s5z_vs_3s6z", "27m_vs_30m")):
    """Add the SMAC maps to ``ENVS`` if StarCraft II is actually installed."""
    try:
        from .envs.smac_env import smac_available
    except Exception:
        return []
    added = []
    for m in maps:
        if smac_available(m):
            ENVS[f"smac_{m}"] = _smac_cfg(m)
            added.append(f"smac_{m}")
    return added

BACKBONES = ["tarmac", "ic3net", "magic"]

BACKBONE_KW = {
    "tarmac": dict(d_e=64, d_m=32, d_k=16),
    "rtarmac": dict(d_e=64, d_m=32, d_k=16),
    "ic3net": dict(d_e=64, d_m=32),
    "magic": dict(d_e=64, d_m=32, d_k=16),
    "magic2": dict(d_e=64, d_m=32, d_k=16),        # two rounds of message passing
}


# ---- the standard communication benchmarks -----------------------
# Settings from MAGIC's published train_*.sh scripts (fetched 2026-09-24);
# Predator-Prey at vision 0 and simple_spread sight-limited -- both recorded
# deviations (fixed in advance). PPO budgets scale the existing environments'
# by difficulty and are fixed before any of these was trained.
from .envs.ic3net_envs import PredatorPreyIC3, TrafficJunctionIC3  # noqa: E402
from .envs.spread import SimpleSpread  # noqa: E402

ENVS["tj_medium"] = EnvCfg(
    TrafficJunctionIC3,
    dict(difficulty="medium", dim=14, n_agents=10, add_rate=0.2, max_steps=40,
         vision=1, batch=256, gamma=0.99),
    dict(rollout=40, updates=2000, lr=3e-4, ent_coef=0.02, ent_final=0.005),
    "Traffic Junction medium (IC3Net; 10 cars, 14x14)", "success")
ENVS["tj_hard"] = EnvCfg(
    TrafficJunctionIC3,
    dict(difficulty="hard", dim=18, n_agents=20, add_rate=0.05, max_steps=80,
         vision=1, batch=128, gamma=0.99),
    dict(rollout=80, updates=3000, lr=3e-4, ent_coef=0.02, ent_final=0.005),
    "Traffic Junction hard (IC3Net; 20 cars, 18x18)", "success")
ENVS["pp_medium"] = EnvCfg(
    PredatorPreyIC3,
    dict(n_agents=5, dim=10, max_steps=40, vision=0, batch=256, gamma=0.99),
    dict(rollout=40, updates=1500, lr=3e-4, ent_coef=0.02, ent_final=0.005),
    "Predator-Prey (IC3Net; 5 predators, 10x10, vision 0)", "success")
ENVS["pp_hard"] = EnvCfg(
    PredatorPreyIC3,
    dict(n_agents=10, dim=20, max_steps=80, vision=0, batch=128, gamma=0.99),
    dict(rollout=80, updates=3000, lr=3e-4, ent_coef=0.02, ent_final=0.005),
    "Predator-Prey (IC3Net; 10 predators, 20x20, vision 0)", "success")
for _n in (3, 6, 8, 10, 15, 20, 25, 30):      # 15: 210 channels; 20-30: up to 870 channels (scaling checks)
    ENVS[f"spread_n{_n}"] = EnvCfg(
        SimpleSpread,
        dict(n_agents=_n, sight=0.5, max_steps=25, batch=256, gamma=0.99),
        dict(rollout=25, updates=1500, lr=3e-4, ent_coef=0.02, ent_final=0.005),
        f"MPE simple_spread ({_n} agents, sight 0.5)", "coverage")


def _ensure(name):
    """Resolve an environment name, registering a SMAC map on demand.

    Three entry points used to call `register_smac` themselves and a fourth
    forgot, which is a `KeyError: 'smac_MMM2'` at the top of a run. A
    smoke run caught that one in a second, but the duplication is the bug, so
    the registration lives here instead. Importing StarCraft II is still never
    a condition for anything else: nothing happens below unless the caller
    actually asked for a `smac_` environment.
    """
    if name not in ENVS and name.startswith("smac_"):
        register_smac((name[len("smac_"):],))
    return ENVS[name]


def make_env(name, seed=0, batch=None, **over):
    cfg = _ensure(name)
    kw = dict(cfg.kwargs)
    kw.update(over)
    if batch is not None:
        kw["batch"] = batch
    kw["seed"] = seed
    return cfg.ctor(**kw)


def ppo_config(name, **over) -> PPOConfig:
    kw = dict(_ensure(name).ppo)
    kw.update(over)
    return PPOConfig(**kw)


# ---------------------------------------------------------------------------
# CURB protocol constants (frozen before the sweep)
PROTOCOL = dict(
    kappa=1e-3,           # lambda = kappa * max(tr(G)/|E|, eps_G)
    eps_G=1e-12,
    eta=0.05,             # certificate confidence
    split_frac=0.5,       # search : certification, disjoint by episode
    n_episodes=40000,     # geometric-time samples per split pair
    T_re=1,               # CURB re-anchors every step
    seeds=8,
)
