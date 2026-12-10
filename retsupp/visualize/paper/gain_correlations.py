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
RNG = np.random.default_rng(0)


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
                for _ in range(2000):
                    ss = RNG.choice(subs, len(subs))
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
                if len(g) >= 5:
                    o.append(split_rho(g, x, y))
            o = np.array(o)
            bm = [np.median(RNG.choice(o, len(o))) for _ in range(5000)]
            rows.append(dict(pRF=fam, pair=pair, level='within participants, across areas (split half)',
                             estimate='median Spearman rho over participants', value=np.median(o),
                             lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5), ci='bootstrap 95% CI', n=len(o),
                             p=stats.wilcoxon(o).pvalue, k_participants_positive=int((o > 0).sum())))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'gain_correlations.tsv', sep='\t', index=False)
    with pd.option_context('display.width', 250, 'display.max_colwidth', 60):
        print(res.drop(columns=['per_area', 'ci']).round(3).to_string())


if __name__ == '__main__':
    main()
