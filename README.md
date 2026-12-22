# CURB: Certified Communication Pruning for Frozen Multi-Agent Policies

Official code of the paper, to appear in the *Proceedings of the 26th International Conference on
Autonomous Agents and Multiagent Systems (AAMAS 2027)*, Hanoi, Vietnam.

**Lu Sun** (Tohoku University), **Jiayang Liu** (Nanyang Technological University),
**Rui Wen** (Institute of Science Tokyo)

Proofs, experimental details and additional results are in the supplementary appendix,
[CURB_AAMAS2027_supplementary.pdf](CURB_AAMAS2027_supplementary.pdf).

CURB prunes the communication channels of a **trained, frozen** multi-agent policy, with no
retraining and no evaluation of candidate configurations. It uses only stored trajectories of the
frozen team:

- **Scoring.** CURB scores channel removals with a Fisher pullback form of the receivers' policies.
- **Repair.** It re-weights the surviving channels (and optional zero-bandwidth "virtual"
  coordinates) in closed form, then refines the gates by direct minimisation of the behavioural
  total variation.
- **Certification.** It certifies the whole pruning path on a held-out split. The certificate is
  a high-probability bound on the behavioural divergence, and through it on the loss in return.

The repository implements both methods of the paper:

- **CURB**, as above.
- **CURB+**, which adds the receiver's own learned prediction ĥ_i ≈ E[h_i | τ_i] to the repair.
  - The predictor is a small on-board network on the receiver's embedding, fitted on stored data.
  - It enters the repair span with reference gate value zero, so nothing extra is transmitted
    and the certificate applies unchanged.
  - It is installed only when it predicts h_i better than CURB's fixed coordinates on held-out
    search data; otherwise CURB+ is CURB.

Since the submission, this repository has gained (see [Section 4](#4-return-certificates-larger-model-classes-link-failures)):

- **Return certificates that license pruning more often:** a finer path that starts with one-channel
  steps, a paired test for simulators that can replay their noise, and a clipped likelihood ratio for the
  certificate that uses only stored episodes of the original team.
- **Two-round and recurrent communication:** the search and the certificates run through the true
  forward pass of the policy. Several proposers can compete in one short validation rollout.
- **Unplanned link failures:** repair on the fly, with one certificate for every failure set of up to two links.
- **Smaller changes:** an optional cap on amplified gates, and a much smaller memory footprint of the
  trajectory certificate.

The repository also contains the environments and communication backbones, PPO trainers for producing
frozen policies, three pretrained demo teams, unit tests, and demos that run on a CPU.

---

## 1. Installation

Requires Python ≥ 3.10. A GPU is not needed.

```bash
git clone https://github.com/futuresun912/CURB.git
cd CURB
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
```

Tested with Python 3.12 on PyTorch 2.2 / NumPy 1.26 / SciPy 1.14 and on PyTorch 2.16 / NumPy 2.5 / SciPy 1.18.

## 2. Quick start: the small-scale demo

A pretrained frozen team is included: Hallway-ov, TarMAC backbone, seed 0, 4 agents, 12
directed channels. Run:

```bash
python scripts/demo.py
```

It takes about 35 s on CPU. It runs the full pipeline:
1. collect and split stored trajectories;
2. build three static baselines;
3. build CURB and CURB+;
4. certify every operating point;
5. evaluate everything by rollouts of the frozen team.

It prints the share of the communication benefit kept at each budget β (fraction of channels
kept) and the frontier AUC, and writes `demo_results.json`. Expected output (exact values vary
slightly with the platform):

```
[3] CURB: regime=local (entropy 0.069) -> score=curb, T*=16, V*=4; points built in 6.9s with zero candidate evaluations
    CURB+: learned prediction R^2 0.830 vs fixed basis 0.018 -> installed; 29472 predictor parameters; 14.3s
...
method                 1.00   0.75   0.50   0.25   0.10   0.00     AUC
CURB                   1.00   0.98   0.72   0.54   0.17   0.14   0.686
CURB+                  1.00   0.97   0.97   0.94   0.91   0.91   0.958
SparseGPT-style        1.00   0.75   0.01   0.00   0.00   0.00   0.314
diagonal Fisher        1.00   0.75   0.85   0.00   0.00   0.00   0.526
random                 1.00   0.98   0.85   0.00   0.00   0.00   0.583

Certificate: realised return loss <= U^J (robustly) for 30/30 gate settings (eta = 0.05).
```

The demo is **one** policy at a reduced scale (3 000 + 3 000 stored episodes, 1 500 rollout
steps). The paper's experiments use 20 000 episodes and 3 000 steps, and report statistics over
hundreds of policies. One instance illustrates the pipeline; it is not the paper's comparison.

Useful options: `--env`, `--backbone {tarmac,ic3net,magic}`, `--seed`, `--episodes`, `--steps`,
`--refine_iters`, `--eta` (see `python scripts/demo.py -h`).

## 3. Training your own frozen policies

```bash
python scripts/train_policy.py --env hallway_ov --backbone tarmac --seed 1     # ~5-10 min on CPU
python scripts/demo.py --env hallway_ov --backbone tarmac --seed 1
python scripts/train_policy.py --env lbf --backbone magic2       # two rounds of message passing
python scripts/train_policy.py --env lbf --backbone rtarmac      # recurrent, trained by PPO through time
```

- Checkpoints are written to `<CURB_ROOT>/checkpoints/<env>/<backbone>_s<seed>.pt`. `CURB_ROOT`
  defaults to this directory.
- Per-environment PPO settings are in `curb/config.py`.
- CURB needs a policy whose communication matters: the demo reports the communication benefit
  (full minus no-communication metric), and a policy trained for too few updates has none to
  prune.

**Available environments** (`curb/config.py`, `ENVS`; a few further variants are registered there):

| family | environment names |
|---|---|
| Hallway | `hallway`, `hallway_ov`, `hallway_ov1`, `hallway_ov3`, `hallway6` |
| Level-based foraging | `lbf`, `lbf_hard` |
| MPE predator–prey | `mpe_pp`, `mpe_pp_s20` |
| Traffic | `traffic`, `traffic_n6r30` |
| Simple-spread | `spread_n3`, `_n6`, `_n8`, `_n10`, `_n15`, `_n20`, `_n25`, `_n30` (up to 870 channels) |
| IC3Net predator–prey and traffic junction | `pp_medium`, `pp_hard`, `tj_medium`, `tj_hard` |
| StarCraft II (optional) | `smac_MMM2`. This requires StarCraft II and the `smac` package; set `SC2PATH`, and optionally `SMAC_SITE_PACKAGES`. |

## 4. Return certificates, larger model classes, link failures

### 4.1 Which certificate?

| data available | function | what it certifies |
|---|---|---|
| stored data of the original team | `certify_operating_points` | behavioural TV of every configuration at once |
| stored episodes of the original team | `stored_data_validation` | return loss; conservative |
| rollouts of the pruned teams | `certified_validation_rollouts(paired=False)` | return loss |
| the same, and the simulator can replay initial states and noise | `certified_validation_rollouts(paired=True)` | return loss, with fewer episodes |

The return certificates test one frozen path from the lightest pruning downward and stop at the first
failure, so extra points cost nothing. `fine_budgets` therefore puts one-channel steps before the usual
budgets.

The paired test needs an environment that can repeat its noise copy by copy, whatever the actions
(`BatchedEnv.make_replayable`). All environments of this repository can, except StarCraft II. For your own
environment, implement that method or use `paired=False`; paired rollouts are refused otherwise.

```bash
python scripts/demo_certificates.py                # about 15 s on CPU
```

```
hallway_ov/tarmac/s0: 12 channels, 7 budgets (8s)
[1] indicator: search-split TV at beta = 0.75 is 0.049 -> certified validation is likely to license pruning at a 10% tolerance
[2-3] upper bounds on the return loss, tolerance 0.071 (10% of |J0|), eta = 0.05, 10000 episodes; * = certified
kept fraction beta             0.92     0.83     0.75     0.50     0.25     0.08     0.00  licensed
stored data, no clipping     0.202    0.227    0.258    0.442    0.604    0.667    0.680       none   (1s)
stored data, clip c = 4      0.100    0.118    0.147    0.359    0.583    0.665    0.678       none   (0s)
rollouts, unpaired           0.012*   0.021*   0.025*   0.222    0.355    0.597    0.627  beta=0.75   (3s)
rollouts, paired             0.007*   0.015*   0.017*   0.217    0.352    0.596    0.618  beta=0.75   (3s)
[4] all 78 failure sets of up to two links: worst certified TV 0.159 with repair (0.01 ms per set), 0.212 without
```

On this policy the paired and unpaired tests both license removing a quarter of the channels at a 10%
tolerance. The stored-data certificate licenses nothing at 10%; at 20% (tolerance 0.142) the clipped form
would license two channels. One policy illustrates the tools; it is not a benchmark.

What to expect:
- From stored data alone, the return certificate works for light pruning on tasks whose returns have a
  narrow range compared with the mean return. Where the range is wide, or where removing even a quarter
  of the channels costs real return, expect it to license nothing. Fix the clip level before looking at the data.
- With rollouts, the certificate is much stronger. The paired test matters most when episodes are scarce.
- `validation_indicator` predicts from search data alone whether certified validation is likely to succeed.

### 4.2 Two-round and recurrent communication

`build_instance` returns the right class for the backbone: `magic2` has two rounds of message passing,
`rtarmac` a recurrent state. All later calls are the same.

```bash
python scripts/demo_proposers.py --backbone magic2      # about 25 s on CPU
python scripts/demo_proposers.py --backbone rtarmac     # about 35 s on CPU
```

The certificates are valid on these teams without change. The *search* is not always the best one: on
recurrent teams, CURB's path has the lowest behavioural TV but not always the highest return. The demo
therefore lets six proposers (`curb.proposers.METHODS`) compete per budget in one short validation
rollout, and certifies the winner on fresh data. This step does execute candidate configurations, unlike
CURB itself.

The search for recurrent teams replays every stored history for every channel at each removal step, so its
cost grows quickly with the number of channels and the episode length. The paper uses it with up to 20
channels; a small CPU run on `tj_medium` (90 channels, 40 steps) had not finished after 8 minutes.

CURB+, the gate cap and link-failure repair are implemented for one-round teams only.
`stored_data_validation` also covers two-round teams, but not recurrent ones. Anything unsupported raises
`NotImplementedError`.

### 4.3 Link failures and gate cap

```python
from curb.failures import FailureRepair, certify_failures
repair = FailureRepair(inst)                 # after run_curb(inst)
g = repair([3, 7])                           # gates when channels 3 and 7 are down
print(certify_failures(inst, 2)['worst'])    # certified TV over every set of up to two failures

out = run_curb(inst, gate_cap=1.5)           # transmitted channels' gates stay in [0, 1.5]
```

## 5. Using CURB as a library

```python
from curb.stage0.common import Instance, SEARCH, CERT
from curb.method import run_curb, run_curb_plus
from curb.certify import certify_operating_points

# frozen team + disjoint search / certification splits of stored trajectories
inst = Instance('hallway_ov', 'tarmac', 0, n_episodes=20000, device='cpu', virtual=2)

# CURB: regime rule -> V-rule -> greedy path with closed-form repair -> TV refinement -> C2
out = run_curb(inst)                  # {'config', 'V_star', 'points': one dict per budget}
# CURB+ instead (from the V = 2 basis): the receiver's learned prediction in the repair span
#   out = run_curb_plus(inst)         # adds 'installed', 'r2_pred', 'r2_basis'
gates = [p['g'] for p in out['points']]

# certify the whole family on the held-out split
X = [inst.X_values(g, CERT) for g in gates]
spec = inst.env.spec
cert = certify_operating_points(X, 0.05, spec.gamma, spec.r_max, ret_span=getattr(spec, 'ret_span', None))
print(cert.U_TV, cert.U_J)            # bounds on behavioural TV and on the return loss

print(inst.eval_gates(gates))         # optional: measure each gate setting by rollouts
```

A return certificate on a finer path, for any backbone:

```python
from curb.method import build_instance, run_curb
from curb.validation import certified_validation_rollouts, fine_budgets, stored_data_validation

inst = build_instance('hallway_ov', 'tarmac', 0, n_episodes=20000, device='cpu')
out = run_curb(inst, budgets=fine_budgets(len(inst.chan.real)))
rep = certified_validation_rollouts(inst, out['points'], tolerance=0.1, eta=0.05)   # paired
print(rep['beta'], rep['point'])      # deepest certified pruning (beta = 1, None if none)
rep = stored_data_validation(inst, out['points'], tolerance=0.1, eta=0.05, clip=4.0)
```

Call `torch.manual_seed(...)` before building an instance to make its stored episodes reproducible: the
environment is seeded by the instance, the policy's actions by PyTorch's global state.

Each point gives the kept fraction (`beta`), the removed channels (`S`), the action type chosen by
C2 (`action_type`), and the repaired gate vector `g`. Gates are in the basis the instance carries
on return: V* virtual coordinates for CURB, and for CURB+ (when installed) the basis with the
learned prediction. Certify and evaluate them before the next `run_curb`, `run_curb_plus` or `propose` on
the same instance, which start again from the V = 2 basis.

## 6. Repository structure

```
CURB/
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── THIRD_PARTY_NOTICES.md
├── CURB_AAMAS2027_supplementary.pdf   supplementary appendix of the paper
├── checkpoints/hallway_ov/  pretrained demo teams: tarmac_s0, magic2_s0, rtarmac_s0
├── results/                 per-run results and gate paths of the paper (see results/README.md)
│   ├── summarize.py         recompute the published tables from these files
│   └── replay.py            replay released gate vectors on the demo teams
├── scripts/
│   ├── demo.py              small-scale end-to-end demo (see Quick start)
│   ├── demo_certificates.py return certificates and link failures (Section 4.1, 4.3)
│   ├── demo_proposers.py    two-round and recurrent teams: propose, choose, certify (Section 4.2)
│   └── train_policy.py      PPO training of a frozen team (see Training)
└── curb/
    ├── method.py            CURB and CURB+ end to end: regime rule, V-rule, path, repair, refinement, C2
    ├── learned_basis.py     CURB+'s on-board predictor of E[h_i | tau_i] (fitted on stored data)
    ├── model.py             gated team: per-channel gates on the receivers' aggregates
    ├── fisher.py            Fisher pullback form G of the receivers' policies
    ├── projection.py        Schur removal cost C_S and the closed-form (projection) repair
    ├── path.py              greedy, re-anchored removal path (candidate sets: edge / send / recv)
    ├── paths_api.py         high-level path construction on an instance
    ├── pathcost.py          path-integral removal cost (higher-order extension)
    ├── repair.py            TV-refined repair (Adam on the realised behavioural TV)
    ├── virtual.py           zero-bandwidth virtual repair coordinates
    ├── select.py            regime rule: score (Schur vs first-order TV) and temperature
    ├── lintv.py             first-order (linearised) TV score, aggregated per receiver
    ├── weights.py           temperature selection and outer-expectation reweighting
    ├── diagnostics.py       pre-deployment diagnostics (entropy, effective sample size)
    ├── certify.py           empirical-Bernstein certificates for the path (union bound)
    ├── trajcert.py          trajectory-level certificate, certified and anytime validation
    ├── validation.py        return certificates for a path: finer path, paired test, stored data with clipping
    ├── proposers.py         several proposers compared in one short validation rollout
    ├── failures.py          link failures: on-the-fly repair and one certificate for all failure sets
    ├── jacteam.py           multi-round teams: the form and the refinement through the true Jacobian
    ├── recteam.py           recurrent teams: the same through a replay of each stored history
    ├── sampler.py           geometric-time sampling of the discounted history occupancy
    ├── comparators.py       pruning baselines (OBS/WoodFisher, SparseGPT-style, Hard-Concrete L0)
    ├── scores.py            channel-score baselines (attention, message norm, diagonal Fisher, ...)
    ├── channels.py, sets.py, linalg.py, analysis.py, io.py, quant.py   utilities
    ├── config.py            environment and backbone registry, PPO settings, numerical protocol
    ├── stage0/common.py     Instance: load a frozen team, collect and split trajectories, evaluate
    ├── eval/rollout.py      batched rollouts of many gate settings at once
    ├── train/ppo.py         MAPPO-style trainer for the communication backbones
    ├── train/ppo_rec.py     the same with backpropagation through time, for recurrent communication
    ├── backbones/           TarMAC, IC3Net, MAGIC, two-round MAGIC, recurrent TarMAC
    ├── envs/                Hallway, LBF, MPE predator–prey, Traffic, Simple-spread, IC3Net PP/TJ, SMAC
    └── tests/               unit tests
```

## 7. Tests

```bash
python -m pytest curb/tests -q          # 194 tests, 1-2 min on CPU
```

Six of them compare with a convex solver and are skipped unless the optional package `cvxpy` is installed.

The tests check, among others:
- the closed-form repair and the Schur cost against brute force;
- the block inverse and the numerically safe SPD inverse;
- that batched and single-set TV refinement agree;
- the Monte-Carlo coverage of the trajectory (also clipped), certified-validation (also paired) and
  anytime certificates;
- that the Jacobian form equals the closed form on one-round teams and the Fisher information of the true
  map on two-round and recurrent teams;
- that replaying a stored history reproduces the recurrent policy step by step;
- the regime rule;
- that the per-receiver first-order score reduces to the pooled one on single-receiver sets;
- legal-action masking;
- that paired rollouts see the same noise in every arm, copy by copy;
- that CURB+'s learned coordinate reads only the receiver's own history and leaves the policy
  unchanged at gate value zero.

## 8. Settings of the paper, and scope of this release

| setting | where |
|---|---|
| environments and training budgets | `curb/config.py`, `ENVS` |
| ridge scale, split, confidence level | `curb/config.py`, `PROTOCOL` |
| temperature grid (1, 2, 4, 8, 16) | `curb/weights.py`, `select_temperature` |
| regime threshold on the action entropy (0.05) | `curb/select.py`, `TAU_H` |
| budget grid, V-rule threshold (0.07), TV refinement (150 Adam steps, rate 0.05) | `curb/method.py` |
| finer path, clip level (4), indicator threshold | `curb/validation.py` |

**Included:** the method and everything needed to run it on any of the environments above, small-scale
demos, and the per-run results and gate paths of the paper. `python results/summarize.py` recomputes the
published tables from them in a few seconds; [results/README.md](results/README.md) describes the files and
lists the few gate paths that were not stored.

**Not included**, as it is not needed to understand or run the method:
- the large-scale experiment drivers (hundreds of policies, every baseline, every ablation);
- the job queue used to run them;
- the train-time baselines that retrain the team (budget-aware training, learned schedulers);
- the full set of trained checkpoints (only the three demo teams are included).

**Notes:**
- Code comments refer to the results of the paper by name (for example, "the closed-form
  projection repair" or "the path certificate"), not by number.
- Third-party code: `curb/envs/_ic3net_traffic_helper.py` is copied unchanged from IC3Net. The settings of the
  IC3Net predator–prey and traffic junction follow MAGIC's published scripts.

## 9. Citation

```bibtex
@inproceedings{sun2027curb,
  title     = {{CURB}: Certified Communication Pruning for Frozen Multi-Agent Policies},
  author    = {Sun, Lu and Liu, Jiayang and Wen, Rui},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and
               Multiagent Systems (AAMAS 2027)},
  address   = {Hanoi, Vietnam},
  publisher = {IFAAMAS},
  year      = {2027},
  note      = {To appear}
}
```

## 10. License

The code is released under the MIT License, see [LICENSE](LICENSE). One file comes from
[IC3Net](https://github.com/IC3Net/IC3Net), also under the MIT License; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
