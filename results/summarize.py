"""Recompute the published tables from the per-run results in this folder.

    python results/summarize.py              # every table
    python results/summarize.py s8 s10       # some of them (names: see TABLES at the end)
    python results/summarize.py --check      # compare with the published numbers; exit code 1 on a mismatch

Needs NumPy only. Point estimates are exact functions of the released files. The bootstrap intervals use
2 000 stratified resamples with a fixed seed; the last digit can depend on the seed.
"""
from __future__ import annotations

import csv
import gzip
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)                 # budgets: fraction of channels kept
FAMILY = {'hallway6': 'Hallway', 'hallway_ov': 'Hallway', 'hallway_ov3': 'Hallway', 'lbf': 'LBF', 'lbf_hard': 'LBF',
          'mpe_pp_s20': 'MPE', 'traffic': 'Traffic', 'traffic_n6r30': 'Traffic', 'spread_n6': 'Spread',
          'spread_n8': 'Spread', 'spread_n10': 'Spread', 'pp_medium': 'PP', 'pp_hard': 'PP'}
CHECKS = []                                             # (label, recomputed, published, decimals)


# ---------------------------------------------------------------- helpers
def load(name):
    """Rows of a table as dicts; numeric cells become floats, empty cells None."""
    path = os.path.join(HERE, name)
    op = gzip.open if name.endswith('.gz') else open
    out = []
    with op(path, 'rt', newline='') as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if v == '':
                    r[k] = None
                elif k not in ('gate',):
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            out.append(r)
    return out


def policy(r):
    return r['environment'], r['backbone'], int(r['seed'])


def iqm(x):
    """Interquartile mean: a quarter of the values is cut from each end."""
    x = np.sort(np.asarray(x, float))
    k = int(0.25 * len(x))
    return float(x[k:len(x) - k].mean())


def auc(share):
    """Area under the share of the communication benefit over the budget."""
    b = np.array(GRID[::-1])
    s = np.array([share[x] for x in b], float)
    return float(((s[1:] + s[:-1]) / 2 * np.diff(b)).sum())


def bootstrap(stat, x, y, strata, reps=2000, seed=0):
    """Point estimate and 95% interval of stat(x) - stat(y); policies resampled within configurations."""
    x, y, strata = np.asarray(x, float), np.asarray(y, float), np.asarray(strata)
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        i = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        d.append(stat(x[i]) - stat(y[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return stat(x) - stat(y), float(lo), float(hi)


def upper(n, mean, var, eta):
    """Empirical-Bernstein upper confidence bound for a variable in [0, 1]."""
    log = math.log(2.0 / eta)
    return min(1.0, mean + math.sqrt(2.0 * max(var, 0.0) * log / n) + 7.0 * log / (3.0 * (n - 1)))


def check(label, value, published, decimals=2):
    CHECKS.append((label, float(value), published, decimals))
    return value


def title(s):
    print(f'\n{s}\n' + '-' * len(s))


# ---------------------------------------------------------------- frontiers
def frontiers(sets):
    """{(set, method): {policy: {budget: share}}} for policies with a resolved communication gap."""
    ok = {(r['set'],) + policy(r) for r in load('policies.csv') if r['resolved'] == 1}
    out = defaultdict(lambda: defaultdict(dict))
    for r in load('frontiers.csv.gz'):
        if r['set'] in sets and (r['set'],) + policy(r) in ok:
            out[(r['set'], r['method'])][policy(r)][r['target_beta']] = r['share']
    return out


# method: (s.5, s.25, AUC, dAUC on the 181 confirmation policies, s.25 and AUC on held-out, AUC on further, AUC on MMM2)
S5 = {'random': (.36, .12, .42, .286, .06, .38, .39, .49), 'attention': (.47, .17, .48, .214, .10, .45, None, None),
      'message_norm': (.53, .20, .51, .184, .19, .55, .51, .62), 'rl_gradient': (.42, .15, .46, .228, .09, .44, None, None),
      'diagonal_fisher': (.56, .21, .53, .167, .20, .55, .51, .67),
      'singleton_ablation': (.52, .21, .51, .185, .22, .55, .51, .71),
      'sampled_shapley': (.55, .20, .51, .177, .23, .56, None, None),
      'candidate_search': (.58, .22, .53, .161, .22, .56, .52, None),
      'obs_woodfisher': (.54, .22, .52, .154, .11, .49, .50, .76), 'sparsegpt_style': (.72, .28, .61, .103, .24, .60, .61, .64),
      'hard_concrete_l0': (.56, .20, .51, .173, .18, .52, .51, .62), 'i2c_static': (.55, .24, .53, .181, .28, .58, .54, .61),
      'i2c_per_step': (.81, .46, .67, .037, .53, .70, .66, .67), 'curb': (.78, .55, .71, None, .56, .72, .72, .80),
      'curb_no_repair': (.54, .21, .52, .171, None, None, None, None),
      'curb_closed_form': (.75, .40, .64, .069, None, None, None, None),
      'curb_two_coordinates': (.75, .44, .64, .082, None, None, None, None),
      'curb_plus': (.86, .71, .80, -.075, .61, .76, .80, .98), 'per_step_variant': (.88, .71, .79, -.082, .66, .77, None, None),
      'per_step_variant_no_repair': (.71, .39, .63, None, .43, .64, None, None),
      'i2c_per_step_our_repair': (.87, .67, .78, None, .63, .74, None, None)}


def table_s5():
    title('Tables 1 and S5: frontier AUC of every weight-frozen method (IQM over policies)')
    F = frontiers(('suite', 'held_out', 'further', 'mmm2'))
    conf = {policy(r) for r in load('policies.csv') if r['set'] == 'suite' and r['confirmation'] == 1}
    A = {k: {p: auc(s) for p, s in v.items() if len(s) == 6 and None not in s.values()} for k, v in F.items()}
    print(f'{"method":28s}{"s.5":>6s}{"s.25":>6s}{"AUC":>7s}   {"CURB - method, 181 confirmation":32s}'
          f'{"held-out s.25/AUC":>18s}{"further":>9s}{"MMM2":>7s}')
    curb = A[('suite', 'curb')]
    for m, pub in S5.items():
        a, sh = A[('suite', m)], F[('suite', m)]
        s5, s25 = iqm([sh[p][.5] for p in a]), iqm([sh[p][.25] for p in a])
        line = f'{m:28s}{s5:6.2f}{s25:6.2f}{iqm(list(a.values())):7.3f}   '
        for x, y, lab in ((s5, pub[0], 's.5'), (s25, pub[1], 's.25'), (iqm(list(a.values())), pub[2], 'AUC')):
            check(f'S5 {m} {lab}', x, y)
        ps = sorted(p for p in conf if p in a)
        if m != 'curb':
            d = bootstrap(iqm, [curb[p] for p in ps], [a[p] for p in ps], [p[0] for p in ps], seed=2)
            line += f'{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] n={len(ps)}'.ljust(32)
            if pub[3] is not None:
                check(f'S5 {m} dAUC', d[0], pub[3], 3)
        else:
            line += ' ' * 32
        for st, pb, w in (('held_out', pub[4:6], 18), ('further', pub[6:7], 9), ('mmm2', pub[7:8], 7)):
            b = A.get((st, m), {})
            if not b:
                line += '-'.rjust(w)
                continue
            v = iqm(list(b.values()))
            q = iqm([F[(st, m)][p][.25] for p in b])
            line += (f'{q:.2f}/{v:.2f}' if st == 'held_out' else f'{v:.2f}').rjust(w)
            if st == 'held_out' and pb[0] is not None:
                check(f'S5 {m} held-out s.25', q, pb[0])
            if pb[-1] is not None:
                check(f'S5 {m} {st} AUC', v, pb[-1])
        print(line)
    fams = ('Hallway', 'LBF', 'MPE', 'Traffic', 'Spread', 'PP')
    print('\nAUC per environment family'.ljust(29) + ''.join(f'{f:>9s}' for f in fams))
    pub = {'curb': (.82, .49, .75, .76, .77, .45), 'curb_plus': (.95, .55, .78, .81, .96, .51)}
    for m in ('curb', 'curb_plus', 'sparsegpt_style', 'obs_woodfisher', 'diagonal_fisher', 'message_norm'):
        v = [iqm([x for p, x in A[('suite', m)].items() if FAMILY[p[0]] == f]) for f in fams]
        print(f'{m:28s}' + ''.join(f'{x:9.2f}' for x in v))
        for f, x, y in zip(fams, v, pub.get(m, ())):
            check(f'Table 1 {m} {f}', x, y)
    w = [A[(st, 'curb')][p] > A[(st, 'sparsegpt_style')][p] for st in ('held_out', 'further') for p in A[(st, 'curb')]]
    print(f'\nCURB beats the SparseGPT-style projection on {sum(w)} of {len(w)} held-out and further policies')
    check('Table 1 wins over SparseGPT-style', sum(w), 167, 0)


def figure_s2():
    title('Figure S2: Spread with 15 agents, 210 channels (IQM AUC, resolved policies)')
    F = frontiers(('spread15',))
    pub = {'curb': .837, 'sparsegpt_style': .733, 'obs_woodfisher': .726}
    for m in ('curb', 'sparsegpt_style', 'obs_woodfisher', 'message_norm', 'diagonal_fisher', 'random'):
        a = [auc(s) for s in F[('spread15', m)].values()]
        print(f'{m:20s}{iqm(a):.3f}  n={len(a)}')
        if m in pub:
            check(f'S2 {m}', iqm(a), pub[m], 3)


# ---------------------------------------------------------------- certificate
def table_s3():
    title('Table S3: certified operating points and robust violations')
    n, v = defaultdict(int), defaultdict(int)
    for r in load('certificate_coverage.csv.gz'):
        if r['study'] != 'certificate_second_run':
            n[r['environment']] += 1
            v[r['environment']] += int(r['robust_violation'])
    for e in sorted(n):
        print(f'{e:16s}{n[e]:7d}{v[e]:4d}')
    print(f'{"all":16s}{sum(n.values()):7d}{sum(v.values()):4d}')
    check('S3 points', sum(n.values()), 15456, 0)
    check('S3 violations', sum(v.values()), 0, 0)


def figure_s3():
    # The paper pools all 18 542 configurations and 20 subsamples (2.03 at n = 250, 1.09 at n = 10 000); this file
    # holds one median per policy, whose median is 2.00 at n = 250.
    title('Figure S3: tightness of the TV bound (median over 105 policies of bound / estimate)')
    by = defaultdict(list)
    for r in load('certificate_tightness.csv'):
        by[int(r['certification_episodes'])].append(r['median_U_TV_over_estimate'])
    for k in sorted(by):
        print(f'n = {k:6d}: {np.median(by[k]):.2f}')
    check('S3 figure n=10000', np.median(by[10000]), 1.09)


def _validation(rows, eps, paired, eta=0.05):
    """Fixed-sequence test along the path; returns the certified rows."""
    done = []
    for r in rows:
        lo, span = r['return_min'], r['return_max'] - r['return_min']
        if paired:
            z = upper(r['validation_n'], (r['difference_mean'] + span) / (2 * span), r['difference_var'] / (2 * span) ** 2, eta)
            u = (2 * z - 1) * span
        else:
            n, s2 = r['validation_n'], span ** 2
            top = upper(n, (r['full_mean'] - lo) / span, r['full_var'] / s2, eta / 2)
            low = 1 - upper(n, 1 - (r['pruned_mean'] - lo) / span, r['pruned_var'] / s2, eta / 2)
            u = (top - low) * span
        if u > eps * abs(r['return_full']):
            break
        done.append(r)
    return done


def _stored(rows, eps, clip=None, eta=0.05):
    """Fixed-sequence test on stored episodes of the original team (Propositions B.2 and B.5)."""
    done = []
    for r in rows:
        span = r['return_max'] - r['return_min']
        if clip is None:
            u = span * upper(r['n_episodes'], r['loss_mean'], r['loss_var'], eta)
        else:
            u = clip * span * upper(r['n_episodes'], r['clipped_loss_mean'], r['clipped_loss_var'], eta) - (clip - 1) * span
        if u > eps * abs(r['return_full']):
            break
        done.append(r)
    return done


def table_s8():
    title('Table S8: share of policies with licensed pruning, sets (a) | (b), eta = 0.05')
    st, fine = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in load('licensing_stored_data.csv.gz'):
        st[r['set']][policy(r)].append(r)
    for r in sorted(load('licensing_finer_path.csv.gz'), key=lambda r: r['order']):
        fine[r['set']][policy(r)].append(r)
    coarse = lambda rows: [r for r in rows if r['coarse_grid'] == 1]
    viol = [0, 0]

    def union(kind):
        def f(rows, eps):
            ok = []
            for r in rows:
                eta, d, g = 0.05 / r['certified_family'], r['return_span'], r['gamma']
                u = (2 * d / (1 - g) ** 2 * upper(r['n'], r['tv_mean'], r['tv_var'], eta) if kind == 'step'
                     else d * upper(r['n_episodes'], r['loss_mean'], r['loss_var'], eta))
                if u <= eps * abs(r['return_full']):
                    ok.append(r)
            return ok
        return f
    rows = (('Theorem 4.2 (per step)', 'coarse', st, union('step'), (0, 0, 0, 0)),
            ('Proposition B.2', 'coarse', st, union('traj'), (7, 10, 16, 24)),
            ('Proposition B.2', 'finer', fine, _stored, (14, 15, 31, 35)),
            ('Proposition B.5, clip 4', 'finer', fine, lambda x, e: _stored(x, e, 4.0), (38, 45, 50, 53)),
            ('validation', 'coarse', fine, lambda x, e: _validation(coarse(x), e, False), (58, 55, 76, 83)),
            ('validation', 'finer', fine, lambda x, e: _validation(x, e, False), (88, 82, 97, 95)),
            ('paired validation', 'coarse', fine, lambda x, e: _validation(coarse(x), e, True), (64, 67, 79, 85)),
            ('paired validation', 'finer', fine, lambda x, e: _validation(x, e, True), (94, 94, 97, 95)))
    print(f'{"certificate":26s}{"path":8s}{"eps = 10%":>12s}{"eps = 20%":>12s}')
    for lab, path, data, test, pub in rows:
        cells = []
        for eps in (0.1, 0.2):
            for s in ('a', 'b'):
                got = [test(x, eps) for x in data[s].values()]
                for d in got:
                    for r in d:
                        viol[1] += 1
                        viol[0] += r['true_loss'] - 1.96 * r['true_loss_se'] > eps * abs(r['return_full'])
                cells.append(100 * np.mean([bool(d) for d in got]))
        for c, p, w in zip(cells, pub, ('a 10%', 'b 10%', 'a 20%', 'b 20%')):
            check(f'S8 {lab} {path} {w}', c, p, 0)
        print(f'{lab:26s}{path:8s}{cells[0]:6.0f} |{cells[1]:3.0f} {cells[2]:6.0f} |{cells[3]:3.0f}')
    print(f'violations beyond evaluation uncertainty at licensed points: {viol[0]} of {viol[1]}')
    check('S8 violations', viol[0], 0, 0)
    tv = [100 * np.mean([any(r['beta'] <= .5 and upper(r['n'], r['tv_mean'], r['tv_var'], .05 / r['certified_family']) <= t
                             for r in x) for x in st[s].values()]) for t in (.1, .05) for s in ('a', 'b')]
    print(f'U_TV <= 0.10 at half the channels or fewer: {tv[0]:.0f} | {tv[1]:.0f};  U_TV <= 0.05: {tv[2]:.0f} | {tv[3]:.0f}')
    for x, p, w in zip(tv, (56, 55, 25, 26), ('.10 a', '.10 b', '.05 a', '.05 b')):
        check(f'S8 text U_TV {w}', x, p, 0)


def table_s9():
    title('Table S9: certification as the discount goes to 1, sets (a) | (b), coarse path')
    by = defaultdict(lambda: defaultdict(list))
    for r in load('licensing_discount.csv.gz'):
        for g in (['env'] if r['environment_gamma'] == 1 else []) + ([r['gamma']] if r['gamma'] >= .99 else []):
            by[(g, r['set'])][policy(r)].append(r)
    pub = {'env': (7, 10, 15, 24, 57, 55, .80, .84), .99: (6, 10, 15, 24, 59, 55, .85, .90),
           .999: (6, 10, 15, 24, 59, 57, .86, .91), 1.0: (6, 10, 15, 24, 59, 57, .86, .92)}
    print(f'{"gamma":>7s}{"B.2, 10%":>12s}{"B.2, 20%":>12s}{"valid., 10%":>13s}{"bound/|J| at 0.5":>19s}')
    for g, p in pub.items():
        out = []
        b2 = lambda r: (r['return_max'] - r['return_min']) * upper(r['n_episodes'], r['loss_mean'], r['loss_var'], .05 / r['certified_family'])
        for eps in (.1, .2):
            for s in ('a', 'b'):
                out.append(100 * np.mean([any(b2(r) <= eps * abs(r['return_full']) for r in x) for x in by[(g, s)].values()]))
        for s in ('a', 'b'):
            out.append(100 * np.mean([bool(_validation(x, .1, False)) for x in by[(g, s)].values()]))
        for s in ('a', 'b'):
            out.append(np.median([b2(r) / abs(r['return_full']) for x in by[(g, s)].values() for r in x if r['target_beta'] == .5]))
        print(f'{str(g):>7s}{out[0]:7.0f} |{out[1]:3.0f}{out[2]:8.0f} |{out[3]:3.0f}{out[4]:9.0f} |{out[5]:3.0f}{out[6]:13.2f} |{out[7]:5.2f}')
        for i, (x, y) in enumerate(zip(out, p)):
            check(f'S9 gamma {g} column {i}', x, y, 0 if i < 6 else 2)


# ---------------------------------------------------------------- other studies
ORDER = ('curb', 'curb_single_channel', 'curb_single_channel_closed_form', 'sparsegpt_style', 'diagonal_fisher', 'message_norm')


def table_s10():
    title('Table S10: two message-passing rounds and recurrent communication (mean AUC)')
    ok = {(r['set'],) + policy(r) for r in load('policies.csv') if r['resolved'] == 1}
    P = defaultdict(lambda: defaultdict(dict))
    for r in load('architectures.csv.gz'):
        if r['architecture'] != 'mlp_head' and (r['architecture'],) + policy(r) in ok:
            P[(r['architecture'], policy(r), r['first_test'])][r['method']][r['target_beta']] = r
    pub = {('two_round', 'hallway_ov'): (.672, .601, .375, .320, None), ('two_round', 'hallway_ov3'): (.820, .559, .522, .497, None),
           ('two_round', 'lbf'): (.408, .396, .424, .348, None), ('two_round', 'traffic'): (.572, .491, .556, .568, None),
           ('two_round', 'pooled'): (.616, .509, .473, .437, None),
           ('recurrent', 'hallway_ov'): (.918, .662, .641, .570, .918), ('recurrent', 'hallway_ov3'): (.261, .739, .775, .684, .811),
           ('recurrent', 'lbf'): (.673, .605, .562, .546, .689), ('recurrent', 'traffic'): (.574, .738, .692, .734, .774),
           ('recurrent', 'pooled'): (.607, .686, .668, .633, .798)}
    cols = ('curb', 'sparsegpt_style', 'diagonal_fisher', 'message_norm', 'select')

    def score(methods):
        s = {m: auc({b: r['share'] for b, r in x.items()}) for m, x in methods.items()}
        pick = {b: max(ORDER, key=lambda m: (methods[m][b]['selection_metric'], -ORDER.index(m))) for b in GRID}
        s['select'] = auc({b: methods[pick[b]][b]['share'] for b in GRID})
        return s
    S = {k: score(v) for k, v in P.items()}
    print(f'{"":11s}{"environment":13s}{"n":>3s}' + ''.join(f'{c[:15]:>17s}' for c in cols))
    for (arch, env), p in pub.items():
        v = [s for (a, q, first), s in S.items() if a == arch and first == 0 and env in (q[0], 'pooled')]
        m = [np.mean([s[c] for s in v]) for c in cols]
        print(f'{arch:11s}{env:13s}{len(v):3d}' + ''.join(f'{x:17.3f}' for x in m))
        for c, x, y in zip(cols, m, p):
            if y is not None:
                check(f'S10 {arch} {env} {c}', x, y, 3)
    v = [s for (a, q, first), s in S.items() if a == 'two_round']
    f = [s for (a, q, first), s in S.items() if a == 'two_round' and first == 1]
    best = max(np.mean([s[m] for s in v]) for m in ORDER)
    print(f'all {len(v)} two-round policies: select {np.mean([s["select"] for s in v]):.3f}, best single method {best:.3f}')
    print(f'first test ({len(f)} policies): CURB {np.mean([s["curb"] for s in f]):.3f}, SparseGPT-style '
          f'{np.mean([s["sparsegpt_style"] for s in f]):.3f}')
    check('S10 text select, two rounds', np.mean([s['select'] for s in v]), .660, 3)
    check('S10 text best single, two rounds', best, .627, 3)
    check('S10 text first test CURB', np.mean([s['curb'] for s in f]), .554, 3)
    n = [0, 0]
    for r in load('architectures.csv.gz'):
        if r['architecture'] != 'mlp_head' and r['n_removed'] > 0:
            for b in ('bound_theorem_4_2', 'bound_proposition_B_1'):
                n[1] += 1
                n[0] += r['return_loss'] - 1.96 * r['return_loss_se'] > r[b]
    print(f'return bounds violated beyond evaluation uncertainty: {n[0]} of {n[1]}')
    check('S10 violations', n[0], 0, 0)


def repair():
    title('Appendix D.4: repair against muting on the same channels')
    conf = {policy(r) for r in load('policies.csv') if r['set'] == 'suite' and r['confirmation'] == 1}
    A, C, D = (defaultdict(lambda: defaultdict(dict)) for _ in range(3))
    for r in load('repair_variants.csv.gz'):
        if policy(r) in conf:
            A[r['variant']][policy(r)][r['target_beta']] = r['share_paired_rollout']
            C[r['variant']][policy(r)][r['target_beta']] = r['share']
            D[(r['variant'], r['target_beta'])][policy(r)] = r
    ps = sorted(conf)
    a = lambda T, v: [auc(T[v][p]) for p in ps]
    for v, base, T, pub in (('refined', 'muted', A, .225), ('closed_form', 'muted', A, .224), ('capped_1.5', 'refined', C, -.008),
                            ('capped_2.0', 'refined', C, -.005)):
        d = bootstrap(iqm, a(T, v), a(T, base), [p[0] for p in ps], seed=17)
        print(f'AUC, {v} - {base}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] on {len(ps)} policies')
        check(f'D.4 {v} - {base}', d[0], pub, 3)
    med = lambda v, b, k: float(np.median([D[(v, b)][p][k] for p in ps if D[(v, b)][p][k] is not None]))
    print(f'logit shift at half the channels: {med("muted", .5, "logit_shift"):.2f} muted, {med("refined", .5, "logit_shift"):.2f} repaired')
    print(f'certified-split D_TV: {med("muted", .5, "D_TV"):.3f} muted, {med("refined", .5, "D_TV"):.3f} repaired')
    check('D.4 logit shift muted', med('muted', .5, 'logit_shift'), 2.75)
    check('D.4 logit shift repaired', med('refined', .5, 'logit_shift'), 2.28)
    check('D.4 D_TV muted', med('muted', .5, 'D_TV'), .141, 3)
    check('D.4 D_TV repaired', med('refined', .5, 'D_TV'), .088, 3)
    for b, pub in ((.5, 7), (.25, 16)):
        g = [D[('refined', b)][p] for p in ps]
        x = 100 * sum(r['gates_above_1_5'] for r in g) / sum(r['surviving_gates'] for r in g)
        print(f'surviving gates above 1.5 at beta = {b}: {x:.0f}%; negative: {sum(r["negative_gates"] for r in g):.0f}')
        check(f'D.4 gates above 1.5 at {b}', x, pub, 0)
    ok = {policy(r) for r in load('policies.csv') if r['set'] == 'mlp_head' and r['resolved'] == 1}
    M = defaultdict(lambda: defaultdict(dict))
    for r in load('architectures.csv.gz'):
        if r['architecture'] == 'mlp_head' and policy(r) in ok:
            M[r['method']][policy(r)][r['target_beta']] = r['share']
    x = [np.mean([auc(s) for s in M[m].values()]) for m in ('curb', 'curb_same_channels_muted', 'curb_gates_capped_1.5')]
    print(f'MLP action heads ({len(ok)} policies), mean AUC: repaired - muted {x[0] - x[1]:+.3f}; capped at 1.5 - repaired {x[2] - x[0]:+.3f}')
    check('D.4 MLP heads', x[0] - x[1], .177, 3)


def selectors():
    title('Appendix D.4: the repair applied to every selection rule (IQM share, 181 confirmation policies)')
    conf = {policy(r) for r in load('policies.csv') if r['set'] == 'suite' and r['confirmation'] == 1}
    T = defaultdict(lambda: defaultdict(list))
    for r in load('repair_by_selector.csv.gz'):
        if policy(r) in conf:
            for b in ('0.5', '0.25'):
                T[(r['selector'], b)][r['repair']].append(r[f'share_{b}'])
    reps = ('none', 'euclidean_projection', 'fisher_closed_form', 'fisher_tv_refined')
    print(f'{"selector":20s}{"beta":>5s}' + ''.join(f'{x:>22s}' for x in reps))
    worse = 0
    for (s, b), v in sorted(T.items()):
        q = [iqm(v[x]) for x in reps]
        worse += q[3] <= q[0] or q[3] < q[1]
        print(f'{s:20s}{b:>5s}' + ''.join(f'{x:22.3f}' for x in q))
    check('refined Fisher repair below no repair or below the Euclidean projection (cells)', worse, 0, 0)


def failures():
    title('Unplanned link failures')
    by = defaultdict(list)
    for r in load('link_failures_random.csv'):
        if r['resolved'] == 1:
            by[(r['repair'], r['failure_probability'])].append(r['share'])
    pub = {'curb': (.923, .795, .551), 'sparsegpt_style': (.887, .743, .439), 'none': (.859, .649, .313)}
    print(f'{"repair":20s}' + ''.join(f'{"p = " + str(p):>10s}' for p in (.1, .25, .5)) + '   (IQM share kept, 96 policies)')
    for m in ('curb', 'sparsegpt_style', 'obs_woodfisher', 'mean_substitution', 'none'):
        v = [iqm(by[(m, p)]) for p in (.1, .25, .5)]
        print(f'{m:20s}' + ''.join(f'{x:10.3f}' for x in v))
        for x, y, p in zip(v, pub.get(m, ()), (.1, .25, .5)):
            check(f'failures {m} p={p}', x, y, 3)
    W = defaultdict(list)
    for r in load('link_failures_certified.csv'):
        W[(int(r['max_failures']), r['repair'])].append(r)
    for (k, m), rs in sorted(W.items()):
        u = [r['worst_U_TV'] for r in rs]
        print(f'at most {k} failed link(s), repair {m:5s}: median worst certified TV {np.median(u):.3f}; '
              f'<= 0.20 on {100 * np.mean(np.array(u) <= .2):.0f}% of policies; violations {sum(r["robust_violations"] for r in rs):.0f}')
    for k, m, y in ((1, 'curb', .060), (1, 'none', .082), (2, 'curb', .108), (2, 'none', .147)):
        check(f'failures certified {k} {m}', np.median([r['worst_U_TV'] for r in W[(k, m)]]), y, 3)
    for m, y in (('curb', 85), ('none', 72)):
        check(f'failures family {m}', 100 * np.mean([r['worst_U_TV'] <= .2 for r in W[(2, m)]]), y, 0)
    check('failures violations', sum(r['robust_violations'] for v in W.values() for r in v), 0, 0)


def figure_s1():
    title('Figure S1: stored search episodes (IQM AUC, 48 policies)')
    by = defaultdict(list)
    for r in load('stored_data_budget.csv'):
        by[(r['method'], int(r['search_episodes']))].append(r['auc'])
    ns = sorted({n for _, n in by})
    print(f'{"method":18s}' + ''.join(f'{n:9d}' for n in ns))
    for m in ('curb', 'sparsegpt_style', 'diagonal_fisher'):
        print(f'{m:18s}' + ''.join(f'{iqm(by[(m, n)]):9.3f}' for n in ns))
    check('S1 CURB, 1 000 episodes', iqm(by[('curb', 1000)]), .738, 3)
    check('S1 SparseGPT-style, 10 000 episodes', iqm(by[('sparsegpt_style', 10000)]), .576, 3)


def ranking():
    title('Ranking of removal sets: partial Spearman correlation with the realised TV (mean, 398 policies)')
    pub = {'curb': .72, 'singleton_ablation': .62, 'diagonal_fisher': .57, 'message_norm': .49, 'attention': .34}
    R = [r for r in load('ranking_correlations.csv.gz') if r['target'] == 'D_TV']
    for m in ('curb', 'singleton_ablation', 'diagonal_fisher', 'message_norm', 'attention', 'rl_gradient', 'random'):
        x = [np.mean([r[m] for r in R if r['tempered'] == t]) for t in (1, 0)]
        print(f'{m:20s}{x[0]:7.3f}   (temperature 1: {x[1]:.3f})')
        if m in pub:
            check(f'ranking {m}', x[0], pub[m])
        if m == 'curb':
            check('ranking gain of tempering', x[0] - x[1], .097, 3)


def exhaustive():
    title('Against exhaustive search (60 policies with 12 channels)')
    pub = {.5: .028, .25: .098}
    R = load('exhaustive_search.csv')
    for b in (.5, .25):
        r = [x for x in R if x['beta'] == b]
        reg = [max(x['best_repaired_closed_form'], x['best_repaired_refined']) - x['curb'] for x in r]
        mut = np.array([x['curb'] - x['best_muted'] for x in r])
        print(f'beta = {b}: median regret to the best repaired subset {np.median(reg):.3f}; CURB - best muting {mut.mean():+.3f} '
              f'(at least as good on {100 * np.mean(mut >= 0):.0f}%)')
        check(f'exhaustive regret {b}', np.median(reg), pub[b], 3)
        if b == .25:
            check('exhaustive against muting', mut.mean(), .327, 3)
            check('exhaustive wins %', 100 * np.mean(mut >= 0), 90, 0)


def table_s6():
    title('Table S6: a budget revealed after training (median share, 40 retuned TarMAC bases, seeds 0-4)')
    by = defaultdict(lambda: defaultdict(list))
    for r in load('budget_revealed_later.csv.gz'):
        if r['seed'] <= 4 and r['resolved'] == 1 and r['share'] is not None:
            by[(r['method'], r['training_budget'])][r['target_beta']].append(r['share'])
    pub = {('curb_plus', None): (1.00, .98, .88, .60, .44, .30), ('retuned_base', None): (1.00, .94, .60, .17, .02, .00),
           ('budget_retrain', .5): (.96, .96, .96, .71, .23, .06), ('budget_retrain', .25): (.85, .85, .85, .85, .28, .09),
           ('commformer_style', .5): (.70, .81, .84, .53, .27, .06), ('commformer_style', .25): (.69, .81, .85, .83, .48, .38),
           ('ic3net_gate', .5): (.33, .51, .52, .37, .04, .04), ('ic3net_gate', .25): (.36, .38, .46, .51, .26, .26),
           ('schednet_style', .5): (.59, .73, .79, .24, -.01, -.01), ('schednet_style', .25): (.15, .31, .52, .65, .01, .01),
           ('ndq_style', None): (.84, .68, .49, .06, .00, .00), ('maic_style', None): (.53, .53, .53, .45, .34, .20),
           ('slim_style', None): (.72, .64, .59, .52, .22, .16)}
    print(f'{"method":18s}{"trained at":>11s}' + ''.join(f'{b:8.2f}' for b in GRID))
    for (m, bt), p in pub.items():
        v = [np.median(by[(m, bt)][b]) for b in GRID]
        print(f'{m:18s}{str(bt or "-"):>11s}' + ''.join(f'{x:8.2f}' for x in v))
        for b, x, y in zip(GRID, v, p):
            check(f'S6 {m} {bt} beta={b}', x, y)


def table_s7():
    title('Table S7: cost of the offline pipeline on a CPU (seconds)')
    T = defaultdict(dict)
    for r in load('cost.csv'):
        if r['device'] == 'cpu':
            T[(int(r['channels']), r['environment'])][r['component']] = r
    print(f'{"environment":14s}{"channels":>9s}{"search":>9s}{"CURB+":>8s}{"form, KB":>10s}')
    pub = {'hallway_ov': (4.0, 17.3), 'lbf': (6.7, 28.3), 'traffic': (18.1, 33.3), 'spread_n6': (6.0, 16.0),
           'spread_n8': (10.3, 22.4), 'smac_MMM2': (14.4, 5.0), 'spread_n15': (39.9, 42.2), 'spread_n20': (70.0, 67.3),
           'spread_n25': (129.2, 84.2), 'spread_n30': (218.9, 111.4)}
    base = ('temperature_selection', 'path_single_channel', 'path_sender', 'tv_refinement', 'virtual_coordinates',
            'certificate_samples', 'certificate_bounds')
    big = base + ('fisher_form', 'path_receiver')
    for (n, e), c in sorted(T.items()):
        keys = big if n > 210 else base + ('trajectory_certificate_2000_episodes',)
        s = sum(c[k]['seconds'] for k in keys if k in c)
        print(f'{e:14s}{n:9d}{s:9.1f}{c["curb_plus_module"]["seconds"]:8.1f}{c["fisher_form"]["form_KB"]:10.1f}')
        if n <= 210:                                    # the paper subtracts two rounded numbers: total - CURB+
            c1 = c['curb_plus_module']['seconds']
            s = round(s + c1, 1) - round(c1, 1)
        check(f'S7 {e} search', s, pub[e][0], 1)
        check(f'S7 {e} CURB+', c['curb_plus_module']['seconds'], pub[e][1], 1)


def bits():
    title('Quantised messages (TarMAC, 32 policies; mean share and mean bits per step)')
    by = defaultdict(list)
    for r in load('quantisation.csv.gz'):
        by[(r['method'], int(r['bits']), r['target_beta'])].append((r['share'], r['bits_per_step']))
    for m in ('curb_two_coordinates', 'curb_closed_form', 'message_norm'):
        for q in (4, 32):
            print(f'{m:22s}{q:3d} bits  ' + '  '.join(
                f'{b:g}: {np.mean([x[0] for x in by[(m, q, b)]]):.2f} @ {np.mean([x[1] for x in by[(m, q, b)]]):.0f}' for b in GRID))
    for b, y in ((.5, .75), (.75, .89)):
        check(f'bits CURB, 4 bits, beta={b}', np.mean([x[0] for x in by[('curb_two_coordinates', 4, b)]]), y)


TABLES = dict(s5=table_s5, figs2=figure_s2, s3=table_s3, figs3=figure_s3, s6=table_s6, s7=table_s7, s8=table_s8, s9=table_s9,
              s10=table_s10, figs1=figure_s1, repair=repair, selectors=selectors, failures=failures, ranking=ranking,
              exhaustive=exhaustive, bits=bits)


def main():
    args = [a for a in sys.argv[1:] if a != '--check']
    unknown = [a for a in args if a not in TABLES]
    if unknown:
        sys.exit(f'unknown: {" ".join(unknown)}; choose from {" ".join(TABLES)}')
    for name in args or TABLES:
        TABLES[name]()
    # a published number is matched when the recomputed one rounds to it
    bad = [c for c in CHECKS if abs(c[1] - c[2]) > 0.5 * 10 ** -c[3] + 1e-9]
    print(f'\n{len(CHECKS) - len(bad)} of {len(CHECKS)} published numbers reproduced')
    for lab, x, y, d in bad:
        print(f'  differs: {lab}: recomputed {x:.4f}, published {y}')
    if bad and '--check' in sys.argv:
        sys.exit(1)


if __name__ == '__main__':
    main()
