"""Could more frequent gaze shifts towards HP explain the HP effect? A check on the saved decodes (2026-11-30).

If the eyes were (on average) displaced by g towards the HP location in a run, every pRF would sit g further towards HP
in screen coordinates than the fitted pRFs (which come from runs of all four HP locations), so the decoded bar would
appear displaced by g *away* from HP. Per run x ROI (gain-free decoder, held-out-fold pRFs; no new decoding):

1. ``shift``: the correlation between the decoded frames and the true bar frames shifted by d (−1 to +1 deg, 0.1 deg
   steps) along the diagonal towards the run's HP location (``axis = hp``; positive d = towards HP) and along the
   orthogonal diagonal (``axis = orth``, control), mean over frames with bar pixels in the aperture (Pearson r over the
   aperture pixels, as ``fig6_collect.frame_corr``). The best-matching d estimates −g.
2. ``sensitivity``: the HP-quadrant readout (``decode_final.readout``: drive on the true bar pixels per quadrant) after
   shifting the *decoded* frames by s towards HP (s = −0.5 to +0.5 deg), i.e. what a gaze displacement of −s would add
   to the measured HP effect, with the decoder's real blur and noise.

    python -m retsupp.decode.gaze_shift_check --out <tsv prefix>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from retsupp.decode.decode_final import QUADRANTS, readout
from retsupp.utils.data import Subject

D = Path('/shares/zne.uzh/gdehol/ds-retsupp')
ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
SHIFTS = np.round(np.arange(-1., 1.001, .1), 2)
SENS = np.array([-.5, -.25, 0., .25, .5])


def frame_corr(dec, par):
    d = dec - dec.mean(1, keepdims=True)
    p = par - par.mean(1, keepdims=True)
    den = np.sqrt((d ** 2).sum(1) * (p ** 2).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (d * p).sum(1) / den


def move(img, d, u, px):
    """Shift a (T, R, R) stack by d deg along unit vector u (rows = y, columns = x), bilinear."""
    return ndimage.shift(img, (0., d * u[1] / px, d * u[0] / px), order=1, mode='constant', cval=0.)


def main(root, source, decoder, out, subjects):
    shift_rows, sens_rows = [], []
    for s in subjects:
        d = root / 'derivatives' / 'decoded_final_2026-11' / source / decoder / f'sub-{s:02d}'
        files = [f for f in sorted(d.glob('decoded_ses-*_run-*_roi-*.npz')) if f.stem.split('_roi-')[1] in ROIS]
        if not files:
            continue
        sub = Subject(s, bids_folder=root)
        for f in files:
            parts = f.stem.split('_')
            ses, run, roi = int(parts[1][4:]), int(parts[2][4:]), parts[3][4:]
            z = np.load(f)
            dec, par, grid, hp = z['decoded'].astype(np.float32), z['paradigm'].astype(np.float32), z['grid'], str(z['hp_location'])
            T, R = dec.shape[0], dec.shape[1]
            px = float(np.diff(np.unique(grid[:, 0]))[0])
            ap = float(sub.get_experimental_settings(ses, run)['radius_bar_aperture'])
            inside = (np.hypot(grid[:, 0], grid[:, 1]) <= ap)
            sx, sy = QUADRANTS[hp]
            u = np.array([sx, sy]) / np.sqrt(2.)
            v = np.array([-sy, sx]) / np.sqrt(2.)
            dec_f = dec.reshape(T, -1)[:, inside]
            has = (par.reshape(T, -1)[:, inside] > 0).any(1)
            for axis, w in (('hp', u), ('orth', v)):
                for dd in SHIFTS:
                    p = move(par, dd, w, px).reshape(T, -1)[:, inside]
                    r = frame_corr(dec_f[has], p[has])
                    shift_rows.append(dict(subject=s, session=ses, run=run, roi=roi, hp_location=hp, axis=axis, d=dd,
                                           r=float(np.nanmean(r))))
            for ss in SENS:
                ro = readout(move(dec, ss, u, px), par, grid, ap, hp)
                sens_rows.append(ro.assign(subject=s, session=ses, run=run, roi=roi, s=ss, hp_location=hp))
        print(f'sub-{s:02d}: {len(files)} files', flush=True)
    pd.DataFrame(shift_rows).to_csv(f'{out}_shift.tsv', sep='\t', index=False)
    pd.concat(sens_rows).to_csv(f'{out}_sensitivity.tsv', sep='\t', index=False)
    print('Wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=D)
    ap.add_argument('--source', default='jointhrf')
    ap.add_argument('--decoder', default='free')
    ap.add_argument('--subjects', type=int, nargs='+', default=list(range(3, 31)))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    main(a.root, a.source, a.decoder, a.out, a.subjects)
