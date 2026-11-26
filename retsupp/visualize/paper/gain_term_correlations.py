"""Across participants, per area: do the target gain, the distractor gain and the HP reduction (dS) go together?

Input: the per-cell gains of the joint zero-sum DoG fit with odd- and even-run estimates
(``gain_meta_zs_dog_2026-11-25/estimates.tsv``: y, y_odd, y_even per subject x area x term).

The three gains of one fit share estimation error, so their correlation over the full data mixes a real relation with
error covariance. Here each pair is correlated across halves of the runs: Spearman ρ(x from odd runs, y from even runs),
averaged with ρ(x even, y odd); estimation errors of different halves are independent. The split-half reliability of each
term (ρ of odd with even) is the ceiling such a correlation can reach. Pathways and all areas: per participant the mean
over their areas, separately for each half. 95% CI by bootstrapping participants ({N_BOOT} draws).

    PYTHONPATH=. ~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.gain_term_correlations
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from retsupp.visualize.paper.gain_meta_zs import PW_OF
from retsupp.visualize.paper.paper_style import FG, ROI_ORDER, save

TERMS = {'target': 'Target', 'distractor': 'Distractor', 'dS': 'HP − LP'}
PAIRS = [('target', 'distractor'), ('target', 'dS'), ('distractor', 'dS')]
UNITS = [('all', 'All areas'), ('early', 'Early'), ('dorsal', 'Dorsal'), ('occipitotemporal', 'Occipitotemporal')] + \
        [(r, r) for r in ROI_ORDER]


def halves(est):
    """Per unit: a frame indexed by subject with columns (term, half), half in odd/even/all."""
    w = est.pivot_table(index=['subject', 'roi'], columns='term', values=['y_odd', 'y_even', 'y'])
    w.columns = [(t, {'y_odd': 'odd', 'y_even': 'even', 'y': 'all'}[h]) for h, t in w.columns]
    w = w.reset_index()
    w['pathway'] = w.roi.map(PW_OF)
    cols = [c for c in w.columns if isinstance(c, tuple)]
    out = {}
    for unit, _ in UNITS:
        if unit == 'all':
            x = w.groupby('subject')[cols].mean()
        elif unit in ('early', 'dorsal', 'occipitotemporal'):
            x = w[w.pathway == unit].groupby('subject')[cols].mean()
        else:
            x = w[w.roi == unit].set_index('subject')[cols]
        out[unit] = x.dropna()
    return out


def rho(a, b):
    return stats.spearmanr(a, b).statistic


def measures(x):
    r = {}
    for a, b in PAIRS:
        r[f'{a}|{b}'] = (rho(x[(a, 'odd')], x[(b, 'even')]) + rho(x[(a, 'even')], x[(b, 'odd')])) / 2
        r[f'{a}|{b}|same'] = rho(x[(a, 'all')], x[(b, 'all')])
    for t in TERMS:
        r[f'rel|{t}'] = rho(x[(t, 'odd')], x[(t, 'even')])
    return r


def main(a):
    est = pd.read_csv(a.estimates, sep='\t')
    est = est[~est.subject.isin([1, 2])]
    rng = np.random.default_rng(0)
    rows = []
    for unit, x in halves(est).items():
        m = measures(x)
        boot = pd.DataFrame([measures(x.iloc[rng.integers(0, len(x), len(x))]) for _ in range(a.n_boot)])
        for k, v in m.items():
            lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
            rows.append(dict(unit=unit, measure=k, rho=v, ci_lo=lo, ci_hi=hi, n=len(x)))
    r = pd.DataFrame(rows)
    r.to_csv(a.out_tsv, sep='\t', index=False, float_format='%.4f')
    figure(r, a.name)


def figure(r, name):
    cols = [f'{a}|{b}' for a, b in PAIRS] + [f'rel|{t}' for t in TERMS]
    labels = [f'{TERMS[a]}\n× {TERMS[b]}' for a, b in PAIRS] + [f'{TERMS[t]}\nodd × even' for t in TERMS]
    units = [u for u, _ in UNITS]
    piv = r.set_index(['unit', 'measure'])
    R = np.array([[piv.loc[(u, c), 'rho'] for c in cols] for u in units])
    sig = np.array([[np.sign(piv.loc[(u, c), 'ci_lo']) == np.sign(piv.loc[(u, c), 'ci_hi']) for c in cols] for u in units])
    n = [int(piv.loc[(u, cols[0]), 'n']) for u in units]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.imshow(R, cmap='RdBu_r', vmin=-.8, vmax=.8, aspect='auto')
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f'{R[i, j]:+.2f}'.replace('-', '−'), ha='center', va='center', fontsize=6.5,
                    fontweight='bold' if sig[i, j] else 'normal', color='w' if abs(R[i, j]) > .5 else FG)
    ax.set_xticks(range(len(cols)), labels, fontsize=6)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(units)), [f'{lab} ({k})' for (_, lab), k in zip(UNITS, n)], fontsize=6.5)
    ax.axvline(2.5, color='w', lw=3)
    for y in (0.5, 3.5):
        ax.axhline(y, color='w', lw=3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(1, -1.75, 'Between participants, across run halves', ha='center', fontsize=7, color=FG)
    ax.text(4, -1.75, 'Split-half reliability', ha='center', fontsize=7, color=FG)
    fig.subplots_adjust(left=.27, right=.98, top=.82, bottom=.02)
    same = r[r.measure.str.endswith('|same') & (r.unit == 'all')].set_index('measure').rho
    legend = (
        "**Supplementary Figure. Do the target gain, the distractor gain and the HP reduction go together across "
        "participants?** For each area, the pathways (per participant the mean of their areas) and all areas: Spearman "
        "correlation across participants (number in brackets) of the three gains of the joint zero-sum DoG fit (target "
        "gain, distractor gain, and the sustained gain at HP minus at LP, HP − LP). The three gains of one fit share "
        "estimation error, so each pair is correlated across halves of the runs: one gain from the odd runs with the "
        "other from the even runs, averaged over both assignments; the errors of different halves are independent. "
        "Right block, the split-half reliability of each gain (odd with even runs), the ceiling for a correlation with "
        "it. Bold, 95% bootstrap CI over participants (2000 draws) excludes 0. For comparison, over all areas the "
        "correlations within the full-data fit are " + ', '.join(
            f"{TERMS[a]} × {TERMS[b]} {same[f'{a}|{b}|same']:+.2f}" for a, b in PAIRS).replace('-', '−') +
        ", which include the shared estimation error. n = 28.")
    save(fig, name, legend)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--estimates', default='notes/data/gain_meta_zs_dog_2026-11-25/estimates.tsv')
    ap.add_argument('--out-tsv', default='notes/data/gain_term_correlations_zs_n28_2026-11-26.tsv')
    ap.add_argument('--name', default='figS_gain_term_correlations_zs_n28')
    ap.add_argument('--n-boot', type=int, default=2000)
    main(ap.parse_args())
