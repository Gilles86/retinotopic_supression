"""Summary of ``decode/gaze_shift_check.py``: how far is the decoded bar displaced along the HP diagonal, and how much of
the decoded HP effect could such a displacement (a gaze shift towards HP) explain?

Per participant x area: the correlation curve r(d) averaged over runs, its peak d* (parabola through the best shift
and its two neighbours); the gaze displacement towards HP it implies is g = −d*. Areas with a curve peak inside the grid
only. Per participant the mean over the nine areas (and over V1 to V3); mean ± SEM, 95% CI, Wilcoxon (two-sided).

Sensitivity: the decoded HP effect (manuscript measure: HP quadrant minus the other three, mean over runs, in % of the
four-quadrant mean) after shifting the decoded frames by s towards HP; slope per degree from a line over s. A gaze
displacement g towards HP changes the HP effect by −slope · g.

    python -m retsupp.visualize.paper.gaze_shift_summary --dir notes/data/gaze_shift_check_2026-11-30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']


def peak(c):
    c = c.sort_index()
    d, r = c.index.to_numpy(), c.to_numpy()
    i = int(np.nanargmax(r))
    if i == 0 or i == len(r) - 1:
        return np.nan
    y0, y1, y2 = r[i - 1], r[i], r[i + 1]
    den = y0 - 2 * y1 + y2
    step = d[1] - d[0]
    return float(d[i] + (0. if den == 0 else .5 * (y0 - y2) / den * step))


def describe(v, name):
    v = v.dropna()
    ci = stats.t.interval(.95, len(v) - 1, loc=v.mean(), scale=v.sem())
    return dict(quantity=name, n=len(v), mean=v.mean(), sem=v.sem(), ci_lo=ci[0], ci_hi=ci[1],
                p=stats.wilcoxon(v).pvalue)


def main(d):
    d = Path(d)
    sh = pd.concat(pd.read_csv(f, sep='\t') for f in sorted(d.glob('sub-*_shift.tsv')))
    se = pd.concat(pd.read_csv(f, sep='\t') for f in sorted(d.glob('sub-*_sensitivity.tsv')))
    cur = sh.groupby(['subject', 'roi', 'axis', 'd']).r.mean()
    pk = cur.groupby(['subject', 'roi', 'axis']).apply(lambda c: peak(c.droplevel([0, 1, 2]))).rename('d_peak').reset_index()
    r0 = cur.xs(0., level='d').rename('r0')
    rows = []
    for name, rois in (('All areas', ROIS), ('Early (V1-V3)', ROIS[:3])):
        p = pk[pk.roi.isin(rois)].groupby(['subject', 'axis']).d_peak.mean().unstack()
        rows.append(describe(-p['hp'], f'{name}: gaze towards HP, g = -d* (deg)'))
        rows.append(describe(p['orth'], f'{name}: control, peak along the orthogonal diagonal (deg)'))
    # sensitivity
    g = se.groupby(['subject', 'roi', 's', 'session', 'run'])
    diff = g.apply(lambda x: x.loc[x.is_hp, 'drive_bar'].mean() - x.loc[~x.is_hp, 'drive_bar'].mean(),
                   include_groups=False).groupby(['subject', 'roi', 's']).mean()
    m4 = se.groupby(['subject', 'roi', 's']).drive_bar.mean()
    eff = (100 * diff / m4).rename('eff').reset_index()
    for name, rois in (('All areas', ROIS), ('Early (V1-V3)', ROIS[:3])):
        e = eff[eff.roi.isin(rois)].groupby(['subject', 's']).eff.mean().unstack()
        slope = e.apply(lambda row: np.polyfit(e.columns.to_numpy(), row.to_numpy(), 1)[0], axis=1)
        rows.append(describe(e[0.0], f'{name}: decoded HP effect, unshifted (%)'))
        rows.append(describe(slope, f'{name}: change of the HP effect per deg of decoded shift towards HP (%/deg)'))
        p = pk[pk.roi.isin(rois)].groupby(['subject', 'axis']).d_peak.mean().unstack()
        expl = -slope * (-p['hp'])          # HP effect a gaze displacement g = −d* would add
        rows.append(describe(expl, f'{name}: HP effect implied by each participant\'s own displacement (%)'))
    # Quadrant pattern: a displacement towards HP is antisymmetric (the opposite quadrant gains what HP loses, the two
    # neighbours do not change), so it predicts (HP − next) + (opposite − next) = 0.
    ang = {'upper_right': 45, 'upper_left': 135, 'lower_left': 225, 'lower_right': 315}
    s0 = se[se.s == 0].copy()
    s0['rel'] = ((s0.quadrant.map(ang) - s0.hp_location.map(ang)) % 360).map({0: 'hp', 90: 'next', 270: 'next', 180: 'opp'})
    run = s0.groupby(['subject', 'roi', 'session', 'run', 'rel']).drive_bar.mean().unstack()
    m4r = s0.groupby(['subject', 'roi', 'session', 'run']).drive_bar.mean()
    pct = 100 * run.sub(m4r, axis=0).groupby(['subject', 'roi']).mean().div(m4r.groupby(['subject', 'roi']).mean(), axis=0)
    for name, rois in (('All areas', ROIS), ('Early (V1-V3)', ROIS[:3])):
        q = pct[pct.index.get_level_values('roi').isin(rois)].groupby('subject').mean()
        rows.append(describe(q.hp - q.next, f'{name}: decoded HP − next (%)'))
        rows.append(describe(q.opp - q.next, f'{name}: decoded opposite − next (%)'))
        rows.append(describe(q.hp + q.opp - 2 * q.next, f'{name}: (HP − next) + (opposite − next), 0 under a gaze shift (%)'))
    out = pd.DataFrame(rows)
    out.to_csv(d / 'summary.tsv', sep='\t', index=False)
    pd.set_option('display.width', 200)
    print(out.round(4).to_string(index=False))
    print('peak r at d = 0 vs best shift, V1:', round(r0.xs('V1', level='roi').xs('hp', level='axis').mean(), 3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default='notes/data/gaze_shift_check_2026-11-30')
    main(ap.parse_args().dir)
