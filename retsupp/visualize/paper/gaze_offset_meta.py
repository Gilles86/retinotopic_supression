"""Gaze offset towards HP in the pRF model (``modeling/gaze_offset_terms.py``): estimates, jackknife SEs, group statistics.

Per subject x ROI: the joint solve of (ΔdS, ΔT, ΔD, g) around the main fit, giving g (deg, positive = pRFs, i.e. gaze,
displaced towards the run's HP location) and dS with g in the model (dS_fit + ΔdS, %), each with a leave-one-run-out
jackknife SE; also dS without g (the three-gain solve, which reproduces the fit). ``collect`` writes ``estimates.tsv``;
``bayes`` (cluster, PyMC) fits the Student-t hierarchical model of ``gain_meta_zs`` to g and to dS with g.

    python -m retsupp.visualize.paper.gaze_offset_meta collect --npz-dir <...>/gaze_offset_terms_2026-11-30 --out-dir <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']


def collect(npz_dir, out_dir, exclude=(1, 2)):
    from retsupp.visualize.paper.gain_meta_zs import jk
    rows = []
    for f in sorted(Path(npz_dir).glob('sub-*/sub-*_roi-*_gaze.npz')):
        z = np.load(f, allow_pickle=True)
        s, roi = int(z['subject']), str(z['roi'])
        if s in exclude or roi not in ROIS:
            continue
        A, b = z['A'], z['b']
        R = len(A)
        fit = dict(zip(z['fitted_names'], z['fitted']))
        full, loo, _ = jk(A, b)
        full3, loo3, _ = jk(A[:, :3, :3], b[:, :3])
        se = lambda l: np.sqrt((R - 1) / R * ((l - l.mean(0)) ** 2).sum(0))   # noqa: E731
        s4, s3 = se(loo), se(loo3)
        base = dict(subject=s, roi=roi, n_voxels=int(z['n_voxels']), lin_err=float(z['lin_err']))
        rows.append(dict(base, term='gaze', y=full[3], se=s4[3]))
        rows.append(dict(base, term='dS_with_gaze', y=100 * (fit['dS'] + full[0]), se=100 * s4[0]))
        rows.append(dict(base, term='dS_without_gaze', y=100 * (fit['dS'] + full3[0]), se=100 * s3[0]))
        rows.append(dict(base, term='dS_change', y=100 * (full[0] - full3[0]), se=np.nan))
    d = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_dir / 'estimates.tsv', sep='\t', index=False)
    print(f'{d.subject.nunique()} participants, {d[d.term == "gaze"].shape[0]} cells; lin_err max {d.lin_err.max():.2e}')
    w = d.pivot_table(index=['subject', 'roi'], columns='term', values='y')
    for name, rois in (('All areas', ROIS), ('Early (V1-V3)', ROIS[:3])):
        p = w[w.index.get_level_values('roi').isin(rois)].groupby('subject').median()
        from scipy import stats
        for t, unit in (('gaze', 'deg'), ('dS_without_gaze', '%'), ('dS_with_gaze', '%'), ('dS_change', 'pp')):
            v = p[t]
            print(f'{name:14s} {t:16s} median over participants {v.median():+.4f} {unit}, mean {v.mean():+.4f} ± '
                  f'{v.sem():.4f}, {int((v < 0).sum())}/{len(v)} below 0, Wilcoxon p = {stats.wilcoxon(v).pvalue:.3f}')


def bayes(out_dir):
    from retsupp.visualize.paper.gain_meta_zs import bayes as hb
    out_dir = Path(out_dir)
    d = pd.read_csv(out_dir / 'estimates.tsv', sep='\t')
    res = []
    for term in ('gaze', 'dS_with_gaze', 'dS_without_gaze'):
        t = d[d.term == term].copy()
        s, dg = hb(t)
        res.append(s.assign(term=term))
        print(term, dg, flush=True)
    pd.concat(res).to_csv(out_dir / 'bayes.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('collect')
    c.add_argument('--npz-dir', default='/data/ds-retsupp/derivatives/gaze_offset_terms_2026-11-30')
    c.add_argument('--out-dir', default='notes/data/gaze_offset_meta_2026-11-30')
    b = sp.add_parser('bayes')
    b.add_argument('--out-dir', default='notes/data/gaze_offset_meta_2026-11-30')
    a = ap.parse_args()
    collect(a.npz_dir, a.out_dir) if a.cmd == 'collect' else bayes(a.out_dir)
