"""Decoded bar drive by display state (2026-11-30): the readout of ``decode_final.readout`` on subsets of frames.

Reads the saved decoded images of ``decode_final.py`` (no new decoding) and splits each run's frames by how long ago
a search display was on, at the frame's bar time (the TR centre, where the paradigm samples the bar):

* ``quiet``: no display on during the preceding ``--quiet`` seconds (default 4 s) up to the frame time;
* ``near``: every other frame (a display on or recently on);
* ``all``: every frame (reproduces the saved readout).

Display windows as in ``Subject.get_stimulus_with_distractors``: from each target onset to the next feedback, at most
1.5 s. Only approximate: the decoder inverts an encoding model with an HRF, so a decoded frame still carries the
responses to neighbouring frames, and the bar's drive while a display was on leaks into ``quiet`` frames.

Output: one TSV, one row per subject x run x ROI x subset x quadrant (``drive_bar``, ``n_bar_pixel_frames``, ``n_frames``).

    python -m retsupp.decode.readout_display_state --out /shares/.../decoded_final_2026-11/readout_display_state_jointhrf_free.tsv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retsupp.decode.decode_final import readout
from retsupp.utils.data import Subject

D = Path('/shares/zne.uzh/gdehol/ds-retsupp')


def display_windows(sub, ses, run, cap=1.5):
    ev = sub.get_onsets(ses, run)
    tg = ev[ev.event_type == 'target'].onset.sort_values().to_numpy()
    fb = ev[ev.event_type == 'feedback'].onset.sort_values().to_numpy()
    out = []
    for t in tg:
        nxt = fb[fb > t]
        off = min(nxt[0] if len(nxt) else t + cap, t + cap)
        out.append((t, off))
    return np.array(out)


def main(root, source, decoder, quiet, out, subjects):
    rows = []
    for s in subjects:
        d = root / 'derivatives' / 'decoded_final_2026-11' / source / decoder / f'sub-{s:02d}'
        files = sorted(d.glob('decoded_ses-*_run-*_roi-*.npz'))
        if not files:
            continue
        sub = Subject(s, bids_folder=root)
        for f in files:
            parts = f.stem.split('_')
            ses, run, roi = int(parts[1][4:]), int(parts[2][4:]), parts[3][4:]
            z = np.load(f)
            dec, par, grid, hp = z['decoded'].astype(np.float32), z['paradigm'], z['grid'], str(z['hp_location'])
            T = dec.shape[0]
            tr = sub.get_tr(ses, run)
            centre = (np.arange(T) + .5) * tr
            win = display_windows(sub, ses, run)
            on_recent = np.zeros(T, bool)
            for t0, t1 in win:
                on_recent |= (t0 <= centre) & (t1 >= centre - quiet)
            aperture = sub.get_experimental_settings(ses, run)['radius_bar_aperture']
            for name, m in (('all', np.ones(T, bool)), ('quiet', ~on_recent), ('near', on_recent)):
                if not m.any():
                    continue
                ro = readout(dec[m], par[m], grid, aperture, hp)
                rows.append(ro.assign(subject=s, session=ses, run=run, roi=roi, subset=name, n_frames=int(m.sum()),
                                      n_frames_run=T, hp_location=hp))
        print(f'sub-{s:02d}: {len(files)} files', flush=True)
    t = pd.concat(rows)
    t.to_csv(out, sep='\t', index=False)
    print('Wrote', out, len(t))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=D)
    ap.add_argument('--source', default='jointhrf')
    ap.add_argument('--decoder', default='free')
    ap.add_argument('--quiet', type=float, default=4.0)
    ap.add_argument('--subjects', type=int, nargs='+', default=list(range(3, 31)))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    main(a.root, a.source, a.decoder, a.quiet, a.out, a.subjects)
