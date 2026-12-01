"""Fig. 6e bar segments with leave-one-run-out jackknife SEs, per subject x area (2026-12-01; saved decodes only).

The segment measure of Fig. 6e (``figS_decoded_bars.one_subject_roi`` + ``pooled_condition`` + ``fig6_decoding.
sweep_segments``): outline decoder, each run scaled to a common mean intensity on the bar, each run's decoded frame minus
the mean decoded frame at the same time point over the subject's runs (balanced over HP locations), rotated so HP is
upper right, binned by bar position (7 bins), horizontal bars reflected onto vertical ones; on the bar's segment in a
quadrant, the difference in % of the mean decoded intensity on the bar. Here per subject x area (V1, V2, V3) instead of
pooled over areas, at the bins centred on ±0.9 deg: HP quadrant at +0.9, next to HP at +0.9 and −0.9, opposite at −0.9.
Jackknife: the whole computation repeated with each run left out (the HP-balanced mean recomputed without it).

    python -m retsupp.decode.segment_jackknife 3 --out <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retsupp.visualize.paper.figS_decoded_bars import APERTURE, EDGES, QUAD, one_subject_roi

D = Path('/shares/zne.uzh/gdehol/ds-retsupp')
ROIS = ['V1', 'V2', 'V3']
CENTRES = (EDGES[:-1] + EDGES[1:]) / 2
TERMS = [('seg_hp_p09', 'HP', 4), ('seg_next_p09', 'next', 4), ('seg_next_m09', 'next', 2), ('seg_opp_m09', 'Opposite', 2)]


def segments(files, grid):
    _sub, s, n, _nhp = one_subject_roi(files)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = (s / n[:, :, None, None]).reshape(2, len(CENTRES), 3, 50, 50)
    P = (m[0] + np.swapaxes(m[1], -1, -2)) / 2                     # (bin, (decoded, diff, true), 50, 50)
    X, Y = grid[:, 0].reshape(50, 50), grid[:, 1].reshape(50, 50)
    inside = np.hypot(X, Y) <= APERTURE
    out = {}
    for key, quad, b in TERMS:
        bar = (P[b, 2] > .5) & inside
        if bar.sum() < 10:
            continue
        bm = P[b, 0][bar].mean()
        names = [q for q in QUAD if q.startswith('Next')] if quad == 'next' else [quad]
        vals = []
        for qn in names:
            sx, sy = QUAD[qn]
            mk = bar & (np.sign(X) == sx) & (np.sign(Y) == sy)
            if mk.sum() >= 10:
                vals.append(P[b, 1][mk].mean())
        if vals:
            out[key] = 100 * np.mean(vals) / bm
    return out


def main(subject, root, source, decoder, out):
    rows = []
    d = root / 'derivatives' / 'decoded_final_2026-11' / source / decoder / f'sub-{subject:02d}'
    for roi in ROIS:
        fs = sorted(d.glob(f'decoded_ses-*_run-*_roi-{roi}.npz'))
        if len(fs) < 4:
            continue
        grid = np.load(fs[0])['grid']
        full = segments(fs, grid)
        loo = [segments([f for f in fs if f != g], grid) for g in fs]
        odd = [f for f in fs if int(f.stem.split('_')[2][4:]) % 2 == 1]
        even = [f for f in fs if f not in odd]
        ho, he = (segments(odd, grid) if len(odd) >= 2 else {}), (segments(even, grid) if len(even) >= 2 else {})
        R = len(fs)
        for key, _, b in TERMS:
            if key not in full:
                continue
            v = np.array([l.get(key, np.nan) for l in loo])
            if np.isnan(v).any():
                continue
            se = np.sqrt((R - 1) / R * ((v - v.mean()) ** 2).sum())
            hd = abs(ho[key] - he[key]) / 2 if key in ho and key in he else np.nan
            rows.append(dict(subject=subject, roi=roi, term=key, centre=CENTRES[b], y=full[key], se=se, halfdiff=hd,
                             n_runs=R))
        print(roi, {k: round(v, 3) for k, v in full.items()}, flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(out) / f'sub-{subject:02d}_segments.tsv', sep='\t', index=False)


def bayes(out):
    from retsupp.visualize.paper.gain_meta_zs import bayes as hb
    t = pd.concat(pd.read_csv(f, sep='\t') for f in sorted(Path(out).glob('sub-*_segments.tsv')))
    t = t[~t.subject.isin([1, 2])]
    t.to_csv(Path(out) / 'estimates.tsv', sep='\t', index=False)
    res = []
    for key, _, _ in TERMS:
        x = t[t.term == key].copy()
        s, dg = hb(x)
        res.append(s.assign(term=key))
        print(key, dg, flush=True)
    pd.concat(res).to_csv(Path(out) / 'bayes.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int, nargs='?')
    ap.add_argument('--root', type=Path, default=D)
    ap.add_argument('--source', default='jointhrf')
    ap.add_argument('--decoder', default='outline')
    ap.add_argument('--out', required=True)
    ap.add_argument('--bayes', action='store_true', help='collect the per-subject tables and fit the hierarchical model')
    a = ap.parse_args()
    bayes(a.out) if a.bayes else main(a.subject, a.root, a.source, a.decoder, a.out)
