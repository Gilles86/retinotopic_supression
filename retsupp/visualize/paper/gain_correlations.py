"""Correlations between the three gains (HP-specific dS, target, distractor) of the joint zero-sum fits.

Under the zero-sum constraint the HP gain itself is g_HP = 3/4 dS, so any correlation with dS is the correlation with
the HP gain. Three levels, DoG pRFs (main) and DN pRFs:
* across areas: Pearson and Spearman of the nine area-level posterior means of the hierarchical model (Fig. 5);
* across participants within an area: Spearman per area, split half (one gain from the odd runs, the other from the
  even runs and vice versa, averaged) so that estimation errors are independent; mean over areas in Fisher z,
  participant-bootstrap 95% CI; also the same-fit version;
* across areas within a participant: Spearman per participant over the nine areas (split half), median over
  participants with bootstrap CI and Wilcoxon p (as ``gain_meta_zs.within_corr`` for target vs dS).

    ~/mambaforge/envs/retsupp/bin/python -m retsupp.visualize.paper.gain_correlations
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

AREAS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
SRC = {'DoG': Path('notes/data/gain_meta_zs_dog_2026-11-25'), 'DN': Path('notes/data/gain_meta_zs_dn_2026-11-26')}
PAIRS = [('dS', 'target'), ('dS', 'distractor'), ('target', 'distractor')]
OUT = Path('notes/data/gain_correlations_2026-12-10')
SEED, N_BOOT, MIN_AREAS = 0, 2000, 5   # every bootstrap interval: a fresh generator with this seed, N_BOOT resamples;
# within-participant correlations over participants with at least MIN_AREAS areas (update 22)


def rng():
    return np.random.default_rng(SEED)


def fisher_ci(r, n):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def split_rho(g, x, y):
    r1 = stats.spearmanr(g[('y_odd', x)], g[('y_even', y)]).statistic
    r2 = stats.spearmanr(g[('y_even', x)], g[('y_odd', y)]).statistic
    return (r1 + r2) / 2


def within_area(p, x, y, version, subjects=None):
    rs = {}
    for roi in AREAS:
        g = p.loc[roi]
        if subjects is not None:
            g = g.loc[[s for s in subjects if s in g.index]]
        rs[roi] = (stats.spearmanr(g[('y', x)], g[('y', y)]).statistic if version == 'same fit'
                   else split_rho(g, x, y))
    return rs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fam, src in SRC.items():
        d = pd.read_csv(src / 'estimates.tsv', sep='\t')
        d = d[~d.subject.isin([1, 2])]
        b = pd.read_csv(src / 'bayes.tsv', sep='\t')
        b = b[(b.variant == 't') & (b.level == 'area')].pivot(index='unit', columns='question', values='mean')
        p = d.pivot_table(index=['roi', 'subject'], columns='term', values=['y', 'y_odd', 'y_even']).dropna()
        q = d.pivot_table(index=['subject', 'roi'], columns='term', values=['y', 'y_odd', 'y_even']).dropna()
        subs = sorted(d.subject.unique())
        for x, y in PAIRS:
            pair = f'{x} vs {y}'
            r = stats.pearsonr(b.loc[AREAS, x], b.loc[AREAS, y]).statistic
            lo, hi = fisher_ci(r, 9)
            rows.append(dict(pRF=fam, pair=pair, level='across areas (nine area posterior means)', estimate='Pearson r',
                             value=r, lo=lo, hi=hi, ci='Fisher z 95% CI', n=9))
            sp = stats.spearmanr(b.loc[AREAS, x], b.loc[AREAS, y])
            rows.append(dict(pRF=fam, pair=pair, level='across areas (nine area posterior means)',
                             estimate='Spearman rho', value=sp.statistic, p=sp.pvalue, n=9))
            for version in ('same fit', 'split half'):
                per = within_area(p, x, y, version)
                m = np.tanh(np.mean(np.arctanh(list(per.values()))))
                boot = []
                R = rng()
                for _ in range(N_BOOT):
                    ss = R.choice(subs, len(subs))
                    # resample participants with replacement (duplicates kept by index repetition)
                    vals = []
                    for roi in AREAS:
                        g = p.loc[roi]
                        g = g.loc[[s for s in ss if s in g.index]]
                        vals.append(stats.spearmanr(g[('y', x)], g[('y', y)]).statistic if version == 'same fit'
                                    else split_rho(g, x, y))
                    boot.append(np.tanh(np.nanmean(np.arctanh(np.clip(vals, -.999, .999)))))
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                rows.append(dict(pRF=fam, pair=pair, level=f'within areas, across participants ({version})',
                                 estimate='mean Spearman rho over nine areas (Fisher z)', value=m, lo=lo, hi=hi,
                                 ci='participant bootstrap 95% CI', n=len(subs),
                                 k_areas_positive=int(sum(v > 0 for v in per.values())),
                                 per_area='; '.join(f'{k} {v:+.2f}' for k, v in per.items())))
            o = []
            for s, g in q.groupby(level=0):
                if len(g) >= MIN_AREAS:
                    o.append(split_rho(g, x, y))
            o = np.array(o)
            bm = [np.median(R.choice(o, len(o))) for R in [rng()] for _ in range(N_BOOT)]
            rows.append(dict(pRF=fam, pair=pair, level='within participants, across areas (split half)',
                             estimate='median Spearman rho over participants', value=np.median(o),
                             lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5), ci='bootstrap 95% CI', n=len(o),
                             p=stats.wilcoxon(o).pvalue, k_participants_positive=int((o > 0).sum())))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'gain_correlations.tsv', sep='\t', index=False)
    with pd.option_context('display.width', 250, 'display.max_colwidth', 60):
        print(res.drop(columns=['per_area', 'ci']).round(3).to_string())




# ---------------------------------------------------------------- control for a participant-level "modulation size"

COVARIATES = {
    'item weight': ['item_scale'],
    'bar-response amplitude': ['amplitude'],
    'item response (weight x amplitude)': ['item_drive'],
    'fit quality (median R²)': ['r2'],
    'all four': ['item_scale', 'amplitude', 'item_drive', 'r2'],
}


def cell_scale(root='/data/ds-retsupp/derivatives/per_voxel_gain_stats_zs_lm_2026-12-09'):
    """Per participant x area: the fit's item weight, median pRF amplitude and median in-sample R² of the joint fit."""
    import glob
    rows = []
    for f in sorted(glob.glob(f'{root}/sub-*/*_pervoxel.npz')):
        z = np.load(f, allow_pickle=True)
        cols = list(z['prf_cols'])
        amp = float(np.median(z['prf_joint'][:, cols.index('amplitude')]))
        rows.append(dict(subject=int(z['subject']), roi=str(z['roi']), item_scale=float(z['item_scale']),
                         amplitude=amp, item_drive=float(z['item_scale']) * amp,
                         r2=float(np.median(z['r2_joint']))))
    return pd.DataFrame(rows)


def partial_rho(x, y, Z):
    """Spearman partial correlation: Pearson of the residuals of rank(x), rank(y) on the ranks of the columns of Z."""
    if len(x) < (0 if Z is None else Z.shape[1]) + 4:
        return np.nan
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if Z is None or Z.shape[1] == 0:
        return stats.pearsonr(rx, ry).statistic
    X = np.column_stack([np.ones(len(rx))] + [stats.rankdata(c) for c in Z.T])
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    return stats.pearsonr(ex, ey).statistic


def split_partial(g, x, y, covs):
    Z = g[covs].to_numpy() if covs else None
    return (partial_rho(g[f'{x}_odd'], g[f'{y}_even'], Z) + partial_rho(g[f'{x}_even'], g[f'{y}_odd'], Z)) / 2


def controls():
    sc = cell_scale()
    sc.to_csv(OUT / 'cell_scale.tsv', sep='\t', index=False)
    rows = []
    for fam, src in SRC.items():
        d = pd.read_csv(src / 'estimates.tsv', sep='\t')
        d = d[~d.subject.isin([1, 2])]
        w = d.pivot_table(index=['subject', 'roi'], columns='term', values=['y_odd', 'y_even']).dropna()
        w.columns = [f'{t}_{v[2:]}' for v, t in w.columns]
        w = w.reset_index().merge(sc, on=['subject', 'roi'])
        subs = sorted(w.subject.unique())
        # how the gains relate to the scale measures (same-fit gains, within areas)
        for x, y in PAIRS[:2]:
            pair = f'{x} vs {y}'
            for cname, covs in [('none', [])] + list(COVARIATES.items()):
                per = {roi: split_partial(g, x, y, covs) for roi, g in w.groupby('roi')}
                m = np.tanh(np.mean(np.arctanh(list(per.values()))))
                boot = []
                R = rng()
                for _ in range(N_BOOT):
                    ss = R.choice(subs, len(subs))
                    vals = []
                    for roi, g in w.groupby('roi'):
                        gg = g.set_index('subject').loc[[s for s in ss if s in set(g.subject)]].reset_index()
                        vals.append(split_partial(gg, x, y, covs))
                    boot.append(np.tanh(np.nanmean(np.arctanh(np.clip(vals, -.999, .999)))))
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                rows.append(dict(pRF=fam, pair=pair, level='within areas, across participants (split half)',
                                 controlled_for=cname, value=m, lo=lo, hi=hi,
                                 k_areas_negative=int(sum(v < 0 for v in per.values()))))
                o = np.array([split_partial(g, x, y, covs) for s, g in w.groupby('subject') if len(g) >= MIN_AREAS])
                bm = [np.median(R.choice(o, len(o))) for R in [rng()] for _ in range(N_BOOT)]
                rows.append(dict(pRF=fam, pair=pair, level='within participants, across areas (split half)',
                                 controlled_for=cname, value=np.median(o), lo=np.percentile(bm, 2.5),
                                 hi=np.percentile(bm, 97.5), p=stats.wilcoxon(o).pvalue,
                                 k_participants_negative=int((o < 0).sum()), n=len(o)))
                print(rows[-2]['pRF'], pair, cname, f"{rows[-2]['value']:+.3f} [{rows[-2]['lo']:+.3f}, {rows[-2]['hi']:+.3f}]",
                      f"| within participants {rows[-1]['value']:+.3f} [{rows[-1]['lo']:+.3f}, {rows[-1]['hi']:+.3f}]", flush=True)
        # the scale measures against each gain (same-fit gains), within areas across participants
        g2 = d.pivot_table(index=['subject', 'roi'], columns='term', values='y').reset_index().merge(sc, on=['subject', 'roi'])
        for t in ('dS', 'target', 'distractor'):
            for c in ('item_scale', 'amplitude', 'item_drive', 'r2'):
                per = [stats.spearmanr(g[t], g[c]).statistic for _, g in g2.groupby('roi')]
                rows.append(dict(pRF=fam, pair=f'{t} vs {c}', level='within areas, across participants (same fit)',
                                 controlled_for='none', value=np.tanh(np.mean(np.arctanh(per))),
                                 k_areas_negative=int(sum(v < 0 for v in per))))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'gain_correlations_controlled.tsv', sep='\t', index=False)
    return res


def dn_controls(n_boot=1000):
    """Same split-half correlations, as partial correlations controlling for the DN pRF parameters per participant x
    area (log10 medians over voxels, notes/data/dn_params_vs_gains_2026-12-03): from the DN pRF fit without gain
    fields ('nogain', independent of the gain estimates) and from the joint DN gain-field fit ('joint')."""
    src = Path('notes/data/dn_params_vs_gains_2026-12-03')
    sets = {'b/d': ['b/d'], 'b and d': ['b', 'd'], 'b, d, b/a, d/a, size': ['b', 'd', 'b/a', 'd/a', 'sd']}
    rows = []
    for fam, gsrc in SRC.items():
        d = pd.read_csv(gsrc / 'estimates.tsv', sep='\t')
        d = d[~d.subject.isin([1, 2])]
        w0 = d.pivot_table(index=['subject', 'roi'], columns='term', values=['y_odd', 'y_even']).dropna()
        w0.columns = [f'{t}_{v[2:]}' for v, t in w0.columns]
        for which in ('nogain', 'joint'):
            dn = pd.read_csv(src / f'cells_{which}.tsv', sep='\t').drop(columns='n_vox')
            w = w0.reset_index().merge(dn, on=['subject', 'roi']).dropna()
            subs = sorted(w.subject.unique())
            for x, y in PAIRS[:2]:
                for cname, covs in [('none', [])] + list(sets.items()):
                    per = {roi: split_partial(g, x, y, covs) for roi, g in w.groupby('roi')}
                    m = np.tanh(np.mean(np.arctanh(list(per.values()))))
                    boot = []
                    R = rng()
                    for _ in range(N_BOOT):
                        ss = R.choice(subs, len(subs))
                        vals = [split_partial(g.set_index('subject').loc[[s for s in ss if s in set(g.subject)]]
                                              .reset_index(), x, y, covs) for _, g in w.groupby('roi')]
                        boot.append(np.tanh(np.nanmean(np.arctanh(np.clip(vals, -.999, .999)))))
                    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                    o = np.array([split_partial(g, x, y, covs) for _, g in w.groupby('subject') if len(g) >= MIN_AREAS])
                    bm = [np.median(R.choice(o, len(o))) for R in [rng()] for _ in range(N_BOOT)]
                    r = dict(gains_from=fam, dn_params_from=which, pair=f'{x} vs {y}', controlled_for=cname,
                             within_areas=m, wa_lo=lo, wa_hi=hi, k_areas_negative=int(sum(v < 0 for v in per.values())),
                             within_participants=np.median(o), wp_lo=np.percentile(bm, 2.5),
                             wp_hi=np.percentile(bm, 97.5), wp_p=stats.wilcoxon(o).pvalue,
                             k_participants_negative=int((o < 0).sum()), n_cells=len(w))
                    rows.append(r)
                    print(f"{fam} gains, DN {which}, {x} vs {y}, ctrl {cname}: within areas {m:+.2f} [{lo:+.2f}, {hi:+.2f}] "
                          f"({r['k_areas_negative']}/9 neg) | within participants {r['within_participants']:+.2f} "
                          f"[{r['wp_lo']:+.2f}, {r['wp_hi']:+.2f}] p={r['wp_p']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'gain_correlations_dn_controlled.tsv', sep='\t', index=False)
    return res


def cell_table():
    """Per participant x area (DoG main fit): split-half gains, the four scale measures, the fitted sustained and
    transient widths (FWHM, log2), whether either ended on a bound (sigma 0.5 or 8 deg), and the share of the fit's voxels
    with a pRF centre outside the bar aperture (eccentricity > 3.17 deg, joint-fit pRFs)."""
    import glob
    d = pd.read_csv(SRC['DoG'] / 'estimates.tsv', sep='\t')
    d = d[~d.subject.isin([1, 2])]
    w = d.pivot_table(index=['subject', 'roi'], columns='term', values=['y', 'y_odd', 'y_even']).dropna()
    w.columns = [f'{t}_{v[2:]}' if v != 'y' else t for v, t in w.columns]
    g = pd.read_csv('notes/data/gain_field_parameters_zs_lm_2026-11-13.tsv', sep='\t')
    g = g[(g.family == 'dog') & (g.model == 'm5_TDS_dS_zs')].set_index(['subject', 'roi'])
    fw = 2 * np.sqrt(2 * np.log(2))
    w['log2_sus_fwhm'] = np.log2(fw * g.sigma_AF)
    w['log2_dyn_fwhm'] = np.log2(fw * g.sigma_dyn)
    bound = lambda v: (v < 0.5 * 1.01) | (v > 8 / 1.01)
    w['sus_bound'], w['dyn_bound'] = bound(g.sigma_AF), bound(g.sigma_dyn)
    out = []
    for f in sorted(glob.glob('/data/ds-retsupp/derivatives/per_voxel_gain_stats_zs_lm_2026-12-09/sub-*/*_pervoxel.npz')):
        z = np.load(f, allow_pickle=True)
        cols = list(z['prf_cols'])
        x, y = z['prf_joint'][:, cols.index('x')], z['prf_joint'][:, cols.index('y')]
        out.append(dict(subject=int(z['subject']), roi=str(z['roi']), outside_share=float((np.hypot(x, y) > 3.17).mean())))
    w = w.reset_index().merge(pd.read_csv(OUT / 'cell_scale.tsv', sep='\t'), on=['subject', 'roi'])
    return w.merge(pd.DataFrame(out), on=['subject', 'roi'])


def corr_row(w, x, y, covs, min_areas=MIN_AREAS):
    subs = sorted(w.subject.unique())
    per = {roi: split_partial(g, x, y, covs) for roi, g in w.groupby('roi')}
    m = np.tanh(np.nanmean(np.arctanh(list(per.values()))))
    boot = []
    R = rng()
    for _ in range(N_BOOT):
        ss = R.choice(subs, len(subs))
        vals = [split_partial(g.set_index('subject').loc[[s for s in ss if s in set(g.subject)]].reset_index(), x, y, covs)
                for _, g in w.groupby('roi')]
        boot.append(np.tanh(np.nanmean(np.arctanh(np.clip(vals, -.999, .999)))))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    o = np.array([split_partial(g, x, y, covs) for _, g in w.groupby('subject') if len(g) >= min_areas])
    o = o[np.isfinite(o)]
    bm = [np.median(R.choice(o, len(o))) for R in [rng()] for _ in range(N_BOOT)]
    return dict(within_areas=m, wa_lo=lo, wa_hi=hi, k_areas_same_sign=int(sum(np.sign(v) == np.sign(m) for v in per.values())),
                within_participants=np.median(o), wp_lo=np.percentile(bm, 2.5), wp_hi=np.percentile(bm, 97.5),
                wp_p=stats.wilcoxon(o).pvalue, n_cells=len(w), n_participants_wp=len(o),
                wp_residual_df=9 - 2 - len(covs))


def checks():
    """Update 21, item 3: width covariates (a), fits with a width on a bound left out (b), target vs distractor with
    the scale measures and the outside-aperture share, and across areas without V1 and V2 (d)."""
    w = cell_table()
    w.to_csv(OUT / 'cells_u21.tsv', sep='\t', index=False)
    four = ['item_scale', 'amplitude', 'item_drive', 'r2']
    sets = {
        ('dS', 'target'): [('none', []), ('sustained width', ['log2_sus_fwhm']), ('transient width', ['log2_dyn_fwhm']),
                           ('both widths', ['log2_sus_fwhm', 'log2_dyn_fwhm']), ('four measures', four),
                           ('four measures + sustained width', four + ['log2_sus_fwhm']),
                           ('four measures + transient width', four + ['log2_dyn_fwhm']),
                           ('four measures + both widths', four + ['log2_sus_fwhm', 'log2_dyn_fwhm'])],
    }
    sets[('dS', 'distractor')] = sets[('dS', 'target')]
    sets[('target', 'distractor')] = ([('none', [])] + [(c, [c]) for c in four] + [('four measures', four),
                                       ('outside-aperture share', ['outside_share']),
                                       ('four measures + outside-aperture share', four + ['outside_share']),
                                       ('both widths', ['log2_sus_fwhm', 'log2_dyn_fwhm'])])
    rows = []
    for (x, y), cs in sets.items():
        for cname, covs in cs:
            r = dict(pair=f'{x} vs {y}', cells='all', controlled_for=cname, **corr_row(w, x, y, covs))
            rows.append(r)
            print(r['pair'], cname, f"{r['within_areas']:+.2f} [{r['wa_lo']:+.2f}, {r['wa_hi']:+.2f}] "
                  f"| wp {r['within_participants']:+.2f} [{r['wp_lo']:+.2f}, {r['wp_hi']:+.2f}] p={r['wp_p']:.3f}", flush=True)
        for cname, keep in [('sustained width not on a bound', ~w.sus_bound),
                            ('neither width on a bound', ~(w.sus_bound | w.dyn_bound))]:
            r = dict(pair=f'{x} vs {y}', cells=cname, controlled_for='none', **corr_row(w[keep], x, y, []))
            rows.append(r)
            print(r['pair'], cname, r['n_cells'], f"{r['within_areas']:+.2f} [{r['wa_lo']:+.2f}, {r['wa_hi']:+.2f}] "
                  f"| wp {r['within_participants']:+.2f} [{r['wp_lo']:+.2f}, {r['wp_hi']:+.2f}] p={r['wp_p']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'gain_correlations_checks_u21.tsv', sep='\t', index=False)
    # across areas, target vs distractor, with and without V1 and V2
    ar = []
    for fam, src in SRC.items():
        b = pd.read_csv(src / 'bayes.tsv', sep='\t')
        b = b[(b.variant == 't') & (b.level == 'area')].pivot(index='unit', columns='question', values='mean')
        for lab, areas in [('nine areas', AREAS), ('without V1 and V2', [a for a in AREAS if a not in ('V1', 'V2')])]:
            for x, y in PAIRS:
                r = stats.pearsonr(b.loc[areas, x], b.loc[areas, y]).statistic
                lo, hi = fisher_ci(r, len(areas))
                sp = stats.spearmanr(b.loc[areas, x], b.loc[areas, y])
                ar.append(dict(pRF=fam, pair=f'{x} vs {y}', areas=lab, n=len(areas), pearson_r=r, lo=lo, hi=hi,
                               spearman_rho=sp.statistic, spearman_p=sp.pvalue))
    ar = pd.DataFrame(ar)
    ar.to_csv(OUT / 'across_areas_u21.tsv', sep='\t', index=False)
    print(ar.round(3).to_string())
    print('bound cells:', int(w.sus_bound.sum()), 'sustained,', int(w.dyn_bound.sum()), 'transient,',
          int((w.sus_bound | w.dyn_bound).sum()), 'either, of', len(w))


if __name__ == '__main__':
    import sys
    if 'checks' in sys.argv[1:]:
        checks()
    elif 'dn' in sys.argv[1:]:
        dn_controls()
    elif 'controls' in sys.argv[1:]:
        controls()
    else:
        main()
