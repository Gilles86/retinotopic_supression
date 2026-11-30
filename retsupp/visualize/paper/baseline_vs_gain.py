"""Baseline shift vs response gain at the HP location (2026-11-12), step 1: slope of the bar response by location.

A sustained gain at HP scales the response to the bar when it crosses pRFs on the HP location; a baseline shift adds
an offset that does not depend on the bar. A sustained (block-constant) offset is not identifiable here: the cleaned
BOLD is percent signal change of each voxel's run mean (``preprocess/clean.py``, nilearn ``standardize='psc'``, plus
fMRIPrep cosine regressors), and HP is constant within a run, so each run's mean, and any constant offset with it, is
removed. What remains is the slope.

Per subject x ROI x ring location (the Fig. 3 location series, ``export_location_timeseries``: voxels with cross-run
reliability > 0 and a pRF centre within 2 deg of the location; ``raw`` = their mean BOLD, ``bar`` = the bar-only pRF
prediction from the final pRFs and per-ROI HRF), one OLS over all runs:

    raw = c_run + beta_rel(run) * bar + FIR(search onsets at this location, by item class x HP/LP) + e

with a free intercept per run (the run means are removed anyway), one bar slope per relation of the location to the run's
HP location (HP, next to HP, opposite HP), and a 10-bin FIR (0-16 s) per item class (target, distractor, neutral at
HP or LP) so the item responses do not load on the bar. Per subject x ROI the slopes are averaged over the four
locations (each location is HP, next and opposite in different runs), and the relative bar gain at HP is
100 * (beta_HP / mean(beta_next, beta_opp) - 1) [%]; also HP vs next and next vs opposite. Pooled per subject as the
median over the areas of a group. n = 28 (sub-01, sub-02 excluded).

    python -m retsupp.visualize.paper.baseline_vs_gain step1 --ts-dir /data/ds-retsupp/derivatives/paper_2026-11/location_timeseries_final2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
GROUPS = {'Early (V1–V3)': ['V1', 'V2', 'V3'], 'Dorsal (V3AB, IPS)': ['V3AB', 'IPS'],
          'Occipitotemporal (hV4, VO, LO, TO)': ['hV4', 'VO', 'LO', 'TO'], 'All areas': ROIS}
CLASSES = [f'{w}_{h}' for w in ('target', 'distractor', 'neutral') for h in ('hp', 'lp')]
N_FIR = 10


def relation(loc, hp_loc):
    d = (loc - hp_loc) % 4
    return 'hp' if d == 0 else 'opp' if d == 2 else 'next'


def fit_location(ts, trials, loc):
    """OLS of the location's raw series on run intercepts, bar x relation, and FIR per item class."""
    runs = ts[['session', 'run']].drop_duplicates().itertuples(index=False)
    blocks, ys = [], []
    for ses, run in runs:
        t = ts[(ts.session == ses) & (ts.run == run)].sort_values('tr_index')
        tri = trials[(trials.session == ses) & (trials.run == run)]
        hp_loc = tri[tri.cls.str.endswith('_hp')]['loc'].iloc[0]
        rel = relation(loc, hp_loc)
        tr = float(np.median(np.diff(t.time.to_numpy())))
        n = len(t)
        X = {}
        for r_ in ('hp', 'next', 'opp'):
            X[f'bar_{r_}'] = t.bar.to_numpy() * (rel == r_)
        for c in CLASSES:
            on = tri[(tri['loc'] == loc) & (tri.cls == c)].onset.to_numpy()
            idx = np.round(on / tr).astype(int)
            for k in range(N_FIR):
                col = np.zeros(n)
                j = idx + k
                j = j[(j >= 0) & (j < n)]
                np.add.at(col, j, 1.)
                X[f'{c}_{k}'] = col
        X[f'run_{ses}_{run}'] = np.ones(n)
        blocks.append(pd.DataFrame(X))
        ys.append(t.raw.to_numpy())
    X = pd.concat(blocks, ignore_index=True).fillna(0.)
    y = np.concatenate(ys)
    X = X.loc[:, X.abs().sum() > 0]
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
    b = dict(zip(X.columns, beta))
    return {r_: b.get(f'bar_{r_}', np.nan) for r_ in ('hp', 'next', 'opp')}


def step1(ts_dir, out, exclude=(1, 2)):
    ts_dir = Path(ts_dir)
    rows = []
    for f in sorted(ts_dir.glob('sub-*_timeseries.tsv.gz')):
        s = int(f.name[4:6])
        if s in exclude:
            continue
        ts = pd.read_csv(f, sep='\t')
        trials = pd.read_csv(ts_dir / f'sub-{s:02d}_trials.tsv', sep='\t')
        for (roi, loc), g in ts.groupby(['roi', 'loc']):
            b = fit_location(g, trials, loc)
            rows.append(dict(subject=s, roi=roi, loc=loc, n_voxels=int(g.n_voxels.iloc[0]), **{f'beta_{k}': v for k, v in b.items()}))
        print(f'sub-{s:02d} done', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out.with_name(out.stem + '_per_location.tsv'), sep='\t', index=False)
    # per subject x ROI: mean slope over the four locations, then relative gains
    a = d.groupby(['subject', 'roi'])[['beta_hp', 'beta_next', 'beta_opp']].mean().reset_index()
    lp = (a.beta_next + a.beta_opp) / 2
    a['hp_vs_lp'] = 100 * (a.beta_hp / lp - 1)
    a['hp_vs_next'] = 100 * (a.beta_hp / a.beta_next - 1)
    a['next_vs_opp'] = 100 * (a.beta_next / a.beta_opp - 1)
    a = a[(a.beta_next > 0) & (a.beta_opp > 0)]          # a ratio needs a positive bar response at LP
    a.to_csv(out.with_name(out.stem + '_per_roi.tsv'), sep='\t', index=False)
    rng = np.random.default_rng(0)
    res = []
    for name, rois in GROUPS.items():
        for col in ('hp_vs_lp', 'hp_vs_next', 'next_vs_opp'):
            s = a[a.roi.isin(rois)].groupby('subject')[col].median().dropna()
            boot = np.percentile([np.median(rng.choice(s.to_numpy(), len(s))) for _ in range(10000)], [2.5, 97.5])
            res.append(dict(group=name, contrast=col, n=len(s), median_pct=s.median(), ci_lo=boot[0], ci_hi=boot[1],
                            k_neg=int((s < 0).sum()), p=wilcoxon(s).pvalue))
    res = pd.DataFrame(res)
    res.to_csv(out, sep='\t', index=False)
    print(res.round(4).to_string(index=False))


def fit_location_split(ts, trials, loc, ycol='raw'):
    """As ``fit_location``, with each bar regressor split by display state before the HRF (``bar_on`` + ``bar_off`` =
    ``bar``, from ``modeling/display_state_split.py``): six slopes (HP / next / opposite x display on / off), their
    OLS standard errors, and the correlation of the on and off regressors after removing each run's mean."""
    runs = ts[['session', 'run']].drop_duplicates().itertuples(index=False)
    blocks, ys = [], []
    for ses, run in runs:
        t = ts[(ts.session == ses) & (ts.run == run)].sort_values('tr_index')
        tri = trials[(trials.session == ses) & (trials.run == run)]
        hp_loc = tri[tri.cls.str.endswith('_hp')]['loc'].iloc[0]
        rel = relation(loc, hp_loc)
        tr = float(np.median(np.diff(t.time.to_numpy())))
        n = len(t)
        X = {}
        for r_ in ('hp', 'next', 'opp'):
            for st in ('on', 'off'):
                X[f'bar_{r_}_{st}'] = t[f'bar_{st}'].to_numpy() * (rel == r_)
        for c in CLASSES:
            on = tri[(tri['loc'] == loc) & (tri.cls == c)].onset.to_numpy()
            idx = np.round(on / tr).astype(int)
            for k in range(N_FIR):
                col = np.zeros(n)
                j = idx + k
                j = j[(j >= 0) & (j < n)]
                np.add.at(col, j, 1.)
                X[f'{c}_{k}'] = col
        X[f'run_{ses}_{run}'] = np.ones(n)
        blocks.append(pd.DataFrame(X))
        ys.append(t[ycol].to_numpy())
    X = pd.concat(blocks, ignore_index=True).fillna(0.)
    y = np.concatenate(ys)
    X = X.loc[:, X.abs().sum() > 0]
    Xa = X.to_numpy()
    beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    res = y - Xa @ beta
    dof = max(len(y) - np.linalg.matrix_rank(Xa), 1)
    cov = np.linalg.pinv(Xa.T @ Xa) * (res @ res / dof)
    se = dict(zip(X.columns, np.sqrt(np.clip(np.diag(cov), 0, None))))
    b = dict(zip(X.columns, beta))
    out = {}
    for r_ in ('hp', 'next', 'opp'):
        for st in ('on', 'off'):
            out[f'beta_{r_}_{st}'] = b.get(f'bar_{r_}_{st}', np.nan)
            out[f'se_{r_}_{st}'] = se.get(f'bar_{r_}_{st}', np.nan)
    # collinearity of the on and off parts (all runs, each run's mean removed: the intercepts take it)
    a = ts.sort_values(['session', 'run', 'tr_index'])
    dm = lambda c: (a[c] - a.groupby(['session', 'run'])[c].transform('mean')).to_numpy()
    out['r_on_off'] = float(np.corrcoef(dm('bar_on'), dm('bar_off'))[0, 1])
    out['r_on_off_raw'] = float(np.corrcoef(a.bar_on, a.bar_off)[0, 1])
    return out


def rel_gain(a, st):
    lp = (a[f'beta_next_{st}'] + a[f'beta_opp_{st}']) / 2
    v = 100 * (a[f'beta_hp_{st}'] / lp - 1)
    return v.where((a[f'beta_next_{st}'] > 0) & (a[f'beta_opp_{st}'] > 0))


def group_test(a, col, rng):
    s = a.groupby('subject')[col].median().dropna()
    boot = np.percentile([np.median(rng.choice(s.to_numpy(), len(s))) for _ in range(10000)], [2.5, 97.5])
    return dict(n=len(s), median_pct=s.median(), ci_lo=boot[0], ci_hi=boot[1], k_neg=int((s < 0).sum()),
                p=wilcoxon(s).pvalue if len(s) > 5 else np.nan)


def step1_split(ts_dir, out, exclude=(1, 2), ycols=('raw',)):
    """Bar slopes split by display state; per subject x ROI the HP effect with the display on and off and their
    difference (off − on), pooled per subject as the median over the areas of a group, as ``step1``."""
    ts_dir = Path(ts_dir)
    rows = []
    for f in sorted(list(ts_dir.glob('sub-*_timeseries.tsv.gz')) + list(ts_dir.glob('sub-*/sub-*_timeseries.tsv.gz'))):
        s = int(f.name[4:6])
        if s in exclude:
            continue
        ts = pd.read_csv(f, sep='\t')
        trials = pd.read_csv(f.parent / f'sub-{s:02d}_trials.tsv', sep='\t')
        cols = [c for c in ts.columns if c == 'raw' or c.startswith('raw_sim_')] if ycols == ('all',) else list(ycols)
        for (roi, loc), g in ts.groupby(['roi', 'loc']):
            for yc in cols:
                b = fit_location_split(g, trials, loc, yc)
                rows.append(dict(subject=s, roi=roi, loc=loc, y=yc, n_voxels=int(g.n_voxels.iloc[0]), **b))
        print(f'sub-{s:02d} done', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out.with_name(out.stem + '_per_location.tsv'), sep='\t', index=False)
    num = [c for c in d.columns if c.startswith(('beta_', 'se_', 'r_on'))]
    a = d.groupby(['y', 'subject', 'roi'])[num].mean().reset_index()
    for st in ('on', 'off'):
        a[f'hp_vs_lp_{st}'] = rel_gain(a, st)
    a['off_minus_on'] = a.hp_vs_lp_off - a.hp_vs_lp_on
    a.to_csv(out.with_name(out.stem + '_per_roi.tsv'), sep='\t', index=False)
    rng = np.random.default_rng(0)
    res = []
    for yc, ay in a.groupby('y'):
        for name, rois in GROUPS.items():
            x = ay[ay.roi.isin(rois)]
            for col in ('hp_vs_lp_on', 'hp_vs_lp_off', 'off_minus_on'):
                res.append(dict(y=yc, group=name, contrast=col, **group_test(x, col, rng)))
    res = pd.DataFrame(res)
    res.to_csv(out, sep='\t', index=False)
    print(res[res.y == 'raw'].round(4).to_string(index=False))
    r = d[d.y == 'raw'].groupby('subject')[['r_on_off', 'r_on_off_raw']].median()
    print('r(on, off) per participant, median over areas x locations: median', r.r_on_off.median().round(3),
          'range', r.r_on_off.min().round(3), r.r_on_off.max().round(3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p1 = sp.add_parser('step1')
    p1.add_argument('--ts-dir', default='/data/ds-retsupp/derivatives/paper_2026-11/location_timeseries_final2')
    p1.add_argument('--out', default='notes/data/baseline_vs_gain_step1_n28_2026-11-12.tsv')
    p2 = sp.add_parser('split')
    p2.add_argument('--ts-dir', default='/data/ds-retsupp/derivatives/display_state_split_2026-11-30')
    p2.add_argument('--out', default='notes/data/baseline_vs_gain_split_zs_n28_2026-11-30.tsv')
    p2.add_argument('--ycols', nargs='+', default=['all'], help="'all' = raw and every raw_sim_* column")
    a = ap.parse_args()
    if a.cmd == 'step1':
        step1(a.ts_dir, Path(a.out))
    elif a.cmd == 'split':
        step1_split(a.ts_dir, Path(a.out), ycols=tuple(a.ycols))
