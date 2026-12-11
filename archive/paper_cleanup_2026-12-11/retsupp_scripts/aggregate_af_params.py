"""Aggregate AF+1 shared parameter estimates across subjects × ROIs.

For each (subject, ROI) AF pickle, extract the 8 shared parameters
(sigma_AF, g_HP, g_LP, sigma_dyn, g_HP_dyn, g_LP_dyn, sigma_T_dyn,
g_T_dyn). Compute per-ROI mean, SE, and one-sample t-stat across
subjects.

Outputs:
- ``notes/data/af_shared_params_by_subject.tsv`` (long format: one row
  per (subject, ROI, param))
- ``notes/data/af_shared_params_summary.tsv`` (one row per (ROI, param)
  with cross-subject mean ± SE + t-stat)
- ``notes/figures/af_shared_params_forest.pdf`` (forest plot per param,
  one row per ROI, 8 subjects as dots)

This is the headline cross-subject-consistency analysis for AF+1.
"""
from __future__ import annotations

import glob
import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PICKLE_GLOB = ('/data/ds-retsupp/derivatives/'
               'af_prf_joint_dynamic_v3_dog_with_target_sharedSigma_pSig0.5/'
               'sub-*/sub-*_roi-*_mode-signed_'
               'dog-dyn-v3-target-sharedSigma-af-prf-fit.pkl')
PARAMS = ['sigma_AF', 'g_HP', 'g_LP',
          'sigma_dyn', 'g_HP_dyn', 'g_LP_dyn',
          'sigma_T_dyn', 'g_T_dyn']
ROI_ORDER = ['V1', 'V2', 'V3', 'V3AB', 'hV4', 'LO', 'TO', 'VO',
             'IPS', 'SPL1', 'FEF']

OUT_BY_SUB  = Path('/Users/gdehol/git/retsupp/notes/data/'
                   'af_shared_params_by_subject.tsv')
OUT_SUMMARY = Path('/Users/gdehol/git/retsupp/notes/data/'
                   'af_shared_params_summary.tsv')
OUT_FIG = Path('/Users/gdehol/git/retsupp/notes/figures/'
               'af_shared_params_forest.pdf')

mpl.rcParams.update({
    'font.family': 'Helvetica',
    'font.sans-serif': ['Helvetica', 'Helvetica Neue', 'Arial'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': 0.8, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def parse_sub_roi(path: str):
    name = Path(path).name
    m_sub = name.split('sub-')[1].split('_')[0]
    m_roi = name.split('roi-')[1].split('_')[0]
    return int(m_sub), m_roi


def main():
    paths = sorted(glob.glob(PICKLE_GLOB))
    print(f'found {len(paths)} AF pickles')
    rows = []
    for p in paths:
        sub, roi = parse_sub_roi(p)
        with open(p, 'rb') as f:
            d = pickle.load(f)
        shared = d['shared_pars']
        for k in PARAMS:
            if k in shared:
                rows.append(dict(subject=sub, roi=roi, param=k,
                                  value=float(shared[k])))
    long = pd.DataFrame(rows)
    long.to_csv(OUT_BY_SUB, sep='\t', index=False)
    print(f'wrote {OUT_BY_SUB}  ({len(long)} rows)')
    print(f'  subjects: {sorted(long["subject"].unique())}')
    print(f'  rois:     {sorted(long["roi"].unique())}')

    # Cross-subject summary
    summary = []
    for roi in ROI_ORDER:
        for param in PARAMS:
            sub_df = long[(long['roi'] == roi) & (long['param'] == param)]
            if len(sub_df) < 3:
                continue
            vals = sub_df['value'].values
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            se = sd / np.sqrt(len(vals))
            t, p_val = stats.ttest_1samp(vals, 0.0)
            summary.append(dict(
                roi=roi, param=param, n_subjects=len(vals),
                mean=mean, sd=sd, se=se, t=float(t), p_t=float(p_val),
                min=float(np.min(vals)), max=float(np.max(vals)),
            ))
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT_SUMMARY, sep='\t', index=False)
    print(f'wrote {OUT_SUMMARY}  ({len(summary_df)} rows)')

    print('\n=== Cross-subject summary (mean ± SE, t-stat) ===')
    for param in PARAMS:
        print(f'\n--- {param} ---')
        sub_summary = summary_df[summary_df['param'] == param]
        for _, r in sub_summary.iterrows():
            stars = ('***' if r['p_t'] < 0.001
                     else '**' if r['p_t'] < 0.01
                     else '*' if r['p_t'] < 0.05
                     else '')
            print(f'  {r["roi"]:6s} n={int(r["n_subjects"])}  '
                  f'{r["mean"]:>+7.3f} ± {r["se"]:5.3f}  '
                  f't={r["t"]:>+6.2f}  p={r["p_t"]:.4f} {stars}')

    # Forest plot — one panel per param, one row per ROI
    n_params = len(PARAMS)
    n_cols = 4
    n_rows = (n_params + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 2.6 * n_rows),
                              constrained_layout=True)
    axes = axes.flatten()
    rois_present = [r for r in ROI_ORDER if r in long['roi'].unique()]

    for pi, param in enumerate(PARAMS):
        ax = axes[pi]
        for ri, roi in enumerate(rois_present):
            sub_df = long[(long['roi'] == roi) & (long['param'] == param)]
            if len(sub_df) < 1:
                continue
            vals = sub_df['value'].values
            mean = np.mean(vals)
            se = np.std(vals, ddof=1) / np.sqrt(len(vals))
            y = ri
            # Individual subject dots
            ax.scatter(vals, np.full(len(vals), y), s=10,
                       color='0.6', alpha=0.55, zorder=2)
            # Mean ± SE
            ax.errorbar([mean], [y], xerr=[se], fmt='o', color='#1F2933',
                        markersize=5, capsize=2, lw=1.0, zorder=3)
        ax.axvline(0, color='0.7', lw=0.6, ls='--', zorder=1)
        ax.set_yticks(range(len(rois_present)))
        ax.set_yticklabels(rois_present, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(param, fontsize=10, fontweight='bold')
        ax.set_xlabel('Fitted value')
        sns.despine(ax=ax, offset=3, trim=False)

    # Hide unused axes
    for k in range(len(PARAMS), len(axes)):
        axes[k].axis('off')

    fig.suptitle('AF+1 cross-subject shared parameters — '
                 f'{long["subject"].nunique()} subjects, '
                 'pSig0.5 sharedSigma fits\n'
                 'Gray dots = individual subjects; black ●± = mean ± SE',
                 fontsize=11)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)
    print(f'\nwrote {OUT_FIG}')


if __name__ == '__main__':
    main()
