"""Fig. 6c (decoded-bar HP effect per area) through the hierarchical model of the gain-field terms (update-3 check 6).

Per participant x area, the Fig. 6c effect (decoded intensity on the bar's pixels in the quadrant facing HP minus the
mean of the other three, in % of the mean of the four; runs averaged first, as ``fig6_decoding.quadrant_effects``),
its leave-one-run-out jackknife SE and its odd-even calibration. Then the Student-t hierarchical model of
``gain_meta_zs`` (pathway = mean of its areas) and, for comparison, the Wilcoxon table.

    PYTHONPATH=. ~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.decode_meta

Frames split by display state (``decode/readout_display_state.py``): ``--readout <that table> --subset quiet``
(no search display in the preceding 4 s), ``near`` or ``all``; ``--own`` adds the area-only fits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retsupp.visualize.paper.fig6_decoding import DECODER, QUAD_ANGLE
from retsupp.visualize.paper.gain_meta_zs import PW_OF, bayes, wilcoxon_table


CONTRAST = 'hp_vs_others'
DECODER_SEL = DECODER


def effect(g):
    """g: rows of one subject x area (some runs). HP minus mean of the others (``CONTRAST`` 'hp_vs_others'), or HP minus
    the mean of the two quadrants next to it ('hp_vs_next'), in % of the mean of the four."""
    r = g.groupby('pos').drive_bar.mean()
    r = r / r.mean() * 100 - 100
    nxt = r[['left', 'right']].mean()
    if CONTRAST == 'hp_vs_next':
        return r['hp'] - nxt
    if CONTRAST == 'opp_vs_next':
        return r['opposite'] - nxt
    if CONTRAST == 'gaze_sum':          # (HP − next) + (opposite − next): 0 under a uniform gaze shift
        return r['hp'] + r['opposite'] - 2 * nxt
    return r['hp'] - r.drop('hp').mean()


def collect(readout, exclude=(1, 2), subset=None):
    if '*' in str(readout):           # per-run readout files of decode_final (one decoder folder)
        import glob
        d = pd.concat(pd.read_csv(f, sep='\t') for f in sorted(glob.glob(str(readout))))
    else:
        d = pd.read_csv(readout, sep='\t')
    if 'decoder' not in d:            # decode/readout_display_state.py output: one decoder, frames split by subset
        d['decoder'] = DECODER
    if subset is not None:
        d = d[d.subset == subset]
    d = d[(d.decoder == DECODER_SEL) & ~d.subject.isin(exclude)].copy()
    rel = (d.quadrant.map(QUAD_ANGLE) - d.hp_location.map(QUAD_ANGLE)) % 360
    d['pos'] = rel.map({0: 'hp', 90: 'left', 180: 'opposite', 270: 'right'})
    d['runkey'] = d.session.astype(str) + '_' + d.run.astype(str)
    rows = []
    for (s, roi), g in d.groupby(['subject', 'roi']):
        keys = sorted(g.runkey.unique())
        R = len(keys)
        if R < 4:
            continue
        full = effect(g)
        loo = np.array([effect(g[g.runkey != k]) for k in keys])
        se = np.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum())
        odd = g.run % 2 == 1
        half = abs(effect(g[odd]) - effect(g[~odd])) / 2
        rows.append(dict(subject=s, roi=roi, term='decoded', y=full, se=se, halfdiff=half, n_runs=R))
    t = pd.DataFrame(rows)
    t['pathway'] = t.roi.map(PW_OF)
    return t


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    global CONTRAST, DECODER_SEL
    CONTRAST, DECODER_SEL = a.contrast, a.decoder
    t = collect(a.readout, subset=a.subset)
    t.to_csv(out / 'estimates.tsv', sep='\t', index=False)
    print('calibration (0.67 expected):', round(float(np.median(t.halfdiff / t.se)), 3),
          t.groupby('pathway').apply(lambda x: np.median(x.halfdiff / x.se), include_groups=False).round(3).to_dict())
    wilcoxon_table(t).to_csv(out / 'wilcoxon.tsv', sep='\t', index=False)
    s, dg = bayes(t)
    s.assign(variant='t').to_csv(out / 'bayes.tsv', sep='\t', index=False)
    pd.DataFrame([dg]).to_csv(out / 'bayes_diagnostics.tsv', sep='\t', index=False)
    print(s.round(3).to_string(), dg)
    if a.own:   # each area on its own data (no pooling), the single-area rule
        from retsupp.visualize.paper.fig3_meta import own_data
        own_data(t).assign(level='area').to_csv(out / 'own_data.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--readout', default='notes/data/decoding_readout_jointhrf_2026-11.tsv')
    ap.add_argument('--out', default='notes/data/decode_meta_2026-11-25')
    ap.add_argument('--subset', default=None, help='with a readout_display_state table: all, quiet or near')
    ap.add_argument('--decoder', default=DECODER, help='free (Fig. 6) or outline')
    ap.add_argument('--contrast', default='hp_vs_others', choices=['hp_vs_others', 'hp_vs_next', 'opp_vs_next', 'gaze_sum'])
    ap.add_argument('--own', action='store_true', help='also fit each area on its own data (own_data.tsv)')
    main(ap.parse_args())
