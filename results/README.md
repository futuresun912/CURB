# Per-run results and gate paths

The data behind the tables and figures of the paper, one row per frozen policy and operating point (3.6 MB). Tables
are CSV files; the larger ones are gzip-compressed and open directly with `pandas.read_csv` or `gzip.open`.

```bash
python results/summarize.py            # recompute the published tables (NumPy only, a few seconds)
python results/summarize.py s8 s10     # some of them
python results/summarize.py --check    # exit code 1 if a published number is not reproduced
python results/replay.py magic2        # replay released gate vectors on a demo team (under a minute, CPU)
```

`summarize.py` prints the recomputed values and compares 417 of them with the paper; all agree to the printed digit.
One published number cannot be recomputed from this folder: the 2.03 at 250 episodes in Figure S3 pools 18 542
configurations and 20 subsamples, while `certificate_tightness.csv` holds one median per policy (their median is 2.00).

## Files

| file | content | in the paper |
|---|---|---|
| `policies.csv` | every frozen policy: metric with full and without communication, regime, temperature, on-board coordinates | Table S3 |
| `frontiers.csv.gz` | every weight-frozen method at every budget | Tables 1 and S5, Figure S2 |
| `gates.csv.gz` | the gate vectors behind the operating points (see below) | |
| `architectures.csv.gz` | two message-passing rounds, recurrent communication, MLP action heads | Table S10, Figure S4a, b, Appendix D.4 |
| `repair_variants.csv.gz` | repaired, muted and capped gates on the same removal sets, with diagnostics | Appendix D.4 |
| `repair_by_selector.csv.gz` | five repairs applied to the removal sets of seven selection rules | Figure 5c |
| `ranking_correlations.csv.gz` | partial rank correlation of each score with the realised effect of a removal | Figure 5b |
| `exhaustive_search.csv` | CURB against all subsets, 60 policies with 12 channels | Appendix D.4 |
| `certificate_coverage.csv.gz` | every certified point with its independently estimated return loss | Table S3 |
| `certificate_tightness.csv` | bound over estimate for different numbers of certification episodes | Figure S3 |
| `licensing_stored_data.csv.gz` | certificates from stored data, budget grid | Table S8 |
| `licensing_finer_path.csv.gz` | the same, clipped and validation certificates on the finer path | Table S8 |
| `licensing_discount.csv.gz` | certificates as the discount goes to 1 | Table S9 |
| `link_failures_random.csv` | random link failures with repair on the fly | Figure S4c |
| `link_failures_certified.csv` | one certificate for all sets of at most one or two failed links | Appendix D.6 |
| `stored_data_budget.csv` | search on subsamples of the stored episodes | Figure S1 |
| `budget_revealed_later.csv.gz` | one frozen policy against systems trained for one budget | Table S6 |
| `cost.csv` | run time and memory of every stage | Table S7 |
| `quantisation.csv.gz` | quantised messages | Figure 4b |

## Columns

**Policy.** `environment`, `backbone` and `seed` identify a frozen policy; `set` says which group it belongs to:

| set | policies | |
|---|---|---|
| `suite` | 258 | the main suite; `confirmation = 1` marks the 181 confirmation policies of the ΔAUC column |
| `held_out`, `further` | 96, 96 | seeds 8–11 and 12–15 |
| `mmm2`, `spread15` | 11, 8 | StarCraft II MMM2; Spread with 15 agents |
| `two_round`, `recurrent`, `mlp_head` | 40, 24, 16 | other architectures (`architecture` in `architectures.csv.gz`) |

`resolved = 1` marks policies whose communication gap is statistically resolved; the paper aggregates over these. In
the licensing files, set `a` is seeds 1–4 and set `b` is seeds 8–11. In `architectures.csv.gz`, `first_test = 1` marks the
8 policies of the first two-round test, which Table S10 leaves out.

**Environments.** `hallway`, `hallway6`, `hallway_ov`, `hallway_ov1`, `hallway_ov3`: Hallway, -6, -ov, -ov1, -ov3.
`lbf`, `lbf_hard`: LBF, -hard. `mpe_pp`, `mpe_pp_s20`: MPE-PP, -s20. `traffic`, `traffic_n6r30`: Traffic, -n6r30.
`spread_nN`: Spread with N agents. `pp_medium`, `pp_hard`: IC3Net predator–prey. `smac_MMM2`: MMM2. All but the last
are defined under the same names in `curb/config.py`. Backbones: `tarmac`, `ic3net`, `magic`, `magic2` (two rounds),
`rtarmac` (recurrent).

**Operating point.** `target_beta` is the budget (fraction of channels kept), `beta` the fraction actually kept, `removal`
the type of removal step (`edge`: single channels, `send`: whole senders, `recv`: whole receivers, `per_step`: a new
choice at every step), `n_removed` the number of removed channels.

**Outcome.** `metric` is the task metric (win rate, or the environment's own score), with standard error `metric_se`.
`share` = (metric − metric without communication) / (metric with full communication − metric without communication).
`D_TV` is the estimated behavioural total variation on the certification split and `U_TV` its upper confidence bound.
`return_loss` is the loss of discounted return measured with fresh rollouts.

**Certificates.** `loss_mean`, `loss_var`: moments of the per-episode return-weighted loss in [0, 1] (Proposition B.2),
over `n_episodes` stored episodes of the original team; `clipped_*`: the same with clip level 4 (Proposition B.5).
`full_*`, `pruned_*`, `difference_*`: moments of the validation returns, `validation_n` episodes per arm, and of their
paired difference (Remark B.3). `return_min`, `return_max`: range of the return. `certified_family`: number of
configurations in the union bound. `order`: position on the finer path; `coarse_grid = 1`: also on the budget grid.
`summarize.py` turns these into the bounds of the paper. In `certificate_coverage.csv.gz`, study
`certificate_second_run` repeats the certificate on 120 of the 387 policies; Table S3 does not count it.

**Methods.** Names follow Table S5. The CURB variants are:

| name | |
|---|---|
| `curb` | the method: closed-form repair refined on the behavioural TV, best action type per budget |
| `curb_plus` | with the receiver's learned on-board prediction in the repair |
| `curb_closed_form` | closed-form repair only, two on-board coordinates |
| `curb_two_coordinates` | refined repair, always two on-board coordinates |
| `curb_no_repair` | CURB's selection, removed channels only muted |
| `curb_single_channel`, `curb_single_channel_closed_form` | single-channel removal path only |
| `curb_same_channels_muted`, `curb_gates_capped_1.5` | CURB's removal sets, muted, or with gates capped at 1.5 |
| `per_step_variant`, `per_step_variant_no_repair`, `i2c_per_step_our_repair` | channels chosen again at every step |

**Other files.** `selection_metric` (`architectures.csv.gz`): result of the short validation rollout that the
"selection" column of Table S10 uses. `share_paired_rollout` (`repair_variants.csv.gz`): share from a second evaluation
in which the repaired and muted arms are compared; use `share` for the capped gates. `exhaustive_search.csv`: shares after
an independent re-evaluation, for CURB and for the best subset under muting and under each repair. `training_budget`
(`budget_revealed_later.csv.gz`): the budget a system was trained for. `in_pipeline = 0` (`cost.csv`): the stage is timed
but not part of the default pipeline.

## Gate vectors

`gate` in `gates.csv.gz` is a list of m + N·V numbers separated by spaces, for N agents, m = N(N − 1) channels
(`agents` and `channels` in `policies.csv`) and V on-board coordinates per receiver. V follows from the length of the
vector: it is `virtual_coordinates` of the policy (2 or 4) for `curb`, 4 for `curb_plus`, and 2 for every other method.

1. The first m entries are the channels, ordered by receiver, then by sender without the receiver itself: 1←2, 1←3, …,
   2←1, 2←3, …. A zero is a removed channel.
2. Then V entries per receiver, for the terms it computes itself without communication: its own message, the mean
   received aggregate, its own observation embedding, and the first principal direction of the received aggregate.
   With V = 2 only the first two exist. These entries are zero for methods without on-board repair.

`replay.py` reads the vectors and evaluates them on the three demo teams. The replayed shares differ from the released
ones by at most 0.012.

- **Sign of the principal direction.** With V = 4, the last entry of each receiver refers to a direction that is fitted
  again on every run and whose sign is arbitrary. Reusing such a gate vector without fixing the sign gives wrong
  results. `align_signs` in `replay.py` recovers the sign from stored data.
- **CURB+.** Its third coordinate is the learned predictor of the run. The predictors are not released, so the on-board
  entries of `curb_plus` cannot be replayed; the channel entries still show which channels were removed.
- **Only for the same policy.** A gate vector belongs to one trained policy. It means nothing for a policy that you train
  yourself, even with the same seed; run CURB on that policy instead.

**Missing gate vectors.** Some were not stored when the experiments ran:

| method | missing |
|---|---|
| all methods | 19 suite policies of seed 0. For `curb`, vectors from a later seeded re-run are given (`run = rerun`); they are close to the published run but not identical |
| `curb_plus` | 227 suite, 15 held-out, 12 further and 3 MMM2 policies. For 23 of the suite policies and all of the others, no predictor was installed, and CURB+ equals CURB |
| `i2c_static` | all policies |
| per-step methods | not applicable, as they have no fixed gate vector |

The full-communication point (`target_beta = 1`, all channels at gate 1) is left out.

## Not in this folder

- The trained policies, except for the three demo teams in `checkpoints/`.
- The runs behind some secondary results: the operating point selected with short validation rollouts (Figure 6d), budget
  schedules, off-policy buffers, the sweep over the number of on-board coordinates, selection in decision space, and
  the replication of the regime rule.
