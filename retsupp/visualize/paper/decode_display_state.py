"""Decoded HP-quadrant effect on frames with and without a recent search display (``decode/readout_display_state.py``).

Per participant x area: drive_bar in the quadrant facing HP minus the mean of the other three, mean over runs, in % of
the mean of the four quadrants over runs (the manuscript's decoding measure, −1.14 ± 0.39% on all frames); then over the nine areas (and over V1 to V3) per
participant; mean ± SEM over participants and one-sided Wilcoxon (HP < LP); quiet − near paired.

    python -m retsupp.visualize.paper.decode_display_state
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']


def main(tsv, out):
    d = pd.read_csv(tsv, sep='\t')
    d = d[d.roi.isin(ROIS) & ~d.subject.isin([1, 2])]
    g = d.groupby(['subject', 'roi', 'session', 'run', 'subset'])
    run = g.apply(lambda x: x.loc[x.is_hp, 'drive_bar'].mean() - x.loc[~x.is_hp, 'drive_bar'].mean(),
                  include_groups=False).rename('diff').reset_index()
    mean4 = d.groupby(['subject', 'roi', 'subset']).drive_bar.mean().rename('mean4')
    nfr = d.drop_duplicates(['subject', 'session', 'run', 'roi', 'subset']).groupby(['subset']).apply(
        lambda x: (x.n_frames / x.n_frames_run).mean(), include_groups=False)
    cell = run.groupby(['subject', 'roi', 'subset'])['diff'].mean().to_frame().join(mean4)
    cell = (100 * cell['diff'] / cell.mean4).rename('pct').reset_index()   # as the manuscript: % of the four-quadrant mean
    rows = []
    for name, rois in (('All areas', ROIS), ('Early (V1-V3)', ROIS[:3])):
        p = cell[cell.roi.isin(rois)].groupby(['subject', 'subset']).pct.mean().unstack()
        p['quiet_minus_near'] = p.quiet - p.near
        for col in ('all', 'quiet', 'near', 'quiet_minus_near'):
            v = p[col].dropna()
            alt = 'two-sided' if col == 'quiet_minus_near' else 'less'
            rows.append(dict(group=name, subset=col, n=len(v), mean=v.mean(), sem=v.sem(), k_neg=int((v < 0).sum()),
                             p=stats.wilcoxon(v, alternative=alt).pvalue, test=alt))
    r = pd.DataFrame(rows)
    r.to_csv(out, sep='\t', index=False)
    print('share of frames per subset (mean over runs):', nfr.round(3).to_dict())
    fr = d.drop_duplicates(['subject', 'session', 'run', 'roi', 'subset'])
    fr = fr[fr.roi == 'V1'].groupby(['subject', 'subset']).n_frames.sum().unstack()
    print('frames per participant (V1, summed over runs): quiet median', fr.quiet.median(), 'range', fr.quiet.min(),
          fr.quiet.max(), '; near median', fr.near.median(), '; all median', fr['all'].median())
    print(r.round(4).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tsv', default='notes/data/display_state_meta_2026-11-30/readout_display_state_jointhrf_free_2026-11-30.tsv')
    ap.add_argument('--out', default='notes/data/display_state_meta_2026-11-30/decode_display_state.tsv')
    a = ap.parse_args()
    main(a.tsv, a.out)
