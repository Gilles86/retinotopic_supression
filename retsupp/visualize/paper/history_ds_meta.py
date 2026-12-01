"""Richter's concern: dS with trial history (``modeling/history_ds.py``): estimates, jackknife SEs, hierarchical model.

Per subject x ROI and design, the all-run solve of the gains and its leave-one-run-out jackknife SE (in %), and the
odd/even-run halves. Terms reported: dS in ``base`` (reference: the main model's gains re-solved, = the main dS),
dS in ``hist`` (with the history terms) and the history terms themselves, dS_clean / dS_prevHP in ``split`` and
``split_hist``, and the paired differences dS(hist) − dS(base) and dS_clean − dS_prevHP. ``collect`` writes
``estimates.tsv``; ``bayes`` (cluster, PyMC) fits the Student-t hierarchical model of ``gain_meta_zs`` per term.

    python -m retsupp.visualize.paper.history_ds_meta collect --npz-dir <...>/history_ds_2026-12-01 --out-dir <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
TERMS = [('base', 'dS'), ('hist', 'dS'), ('hist', 'P'), ('hist', 'Q'), ('hist', 'T_target_repeat'),
         ('hist', 'T_target_at_prev_dist'), ('hist', 'D_dist_repeat'), ('split', 'dS_clean'), ('split', 'dS_prevHP'),
         ('split_hist', 'dS_clean'), ('split_hist', 'dS_prevHP')]
DIFFS = [('dS_hist_minus_base', ('hist', 'dS'), ('base', 'dS')),
         ('dS_clean_minus_prevHP', ('split', 'dS_clean'), ('split', 'dS_prevHP'))]


def solve_runs(A, b, runs):
    R = len(A)
    full = np.linalg.solve(A.sum(0), b.sum(0))
    loo = np.array([np.linalg.solve(A.sum(0) - A[r], b.sum(0) - b[r]) for r in range(R)])
    odd = np.linalg.solve(A[0::2].sum(0), b[0::2].sum(0))
    even = np.linalg.solve(A[1::2].sum(0), b[1::2].sum(0))
    return full, loo, odd, even


def collect(npz_dir, out_dir, exclude=(1, 2)):
    rows = []
    for f in sorted(Path(npz_dir).glob('sub-*/sub-*_roi-*_history.npz')):
        z = np.load(f, allow_pickle=True)
        s, roi = int(z['subject']), str(z['roi'])
        if s in exclude or roi not in ROIS:
            continue
        sol = {}
        for d in ('base', 'hist', 'split', 'split_hist'):
            names = list(z[f'{d}_names'])
            full, loo, odd, even = solve_runs(z[f'{d}_A'], z[f'{d}_b'], None)
            for i, n in enumerate(names):
                sol[(d, n)] = (full[i], loo[:, i], odd[i], even[i])
        R = len(z['base_A'])
        base = dict(subject=s, roi=roi, n_voxels=int(z['n_voxels']), sus_err=float(z['sus_err']),
                    fit_dS=100 * float(z['fit_dS']))

        def add(term, full, loo, odd, even):
            se = np.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum())
            rows.append(dict(base, term=term, y=100 * full, se=100 * se, halfdiff=100 * abs(odd - even) / 2))
        for d, n in TERMS:
            add(f'{n} ({d})', *sol[(d, n)])
        for name, a, b in DIFFS:
            add(name, *(x - y for x, y in zip(sol[a], sol[b])))
    d = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / 'estimates.tsv', sep='\t', index=False)
    chk = d[d.term == 'dS (base)']
    print(f'{d.subject.nunique()} participants, {len(chk)} cells; base dS vs fit dS: median |diff| '
          f'{np.median(np.abs(chk.y - chk.fit_dS)):.3f} pp; sustained reconstruction error max {d.sus_err.max():.1e}')
    print('SE calibration (0.67 expected):', d.groupby('term').apply(lambda x: np.median(x.halfdiff / x.se),
                                                                     include_groups=False).round(2).to_dict())


def bayes(out_dir):
    from retsupp.visualize.paper.gain_meta_zs import bayes as hb
    out = Path(out_dir)
    d = pd.read_csv(out / 'estimates.tsv', sep='\t')
    res, diags = [], []
    for term in d.term.unique():
        s, dg = hb(d[d.term == term].copy())
        res.append(s.assign(term=term))
        diags.append({**dg, 'term': term})
        print(term, dg, flush=True)
        pd.concat(res).to_csv(out / 'bayes.tsv', sep='\t', index=False)
    pd.DataFrame(diags).to_csv(out / 'bayes_diagnostics.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('collect')
    c.add_argument('--npz-dir', required=True)
    c.add_argument('--out-dir', required=True)
    b = sp.add_parser('bayes')
    b.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    collect(a.npz_dir, a.out_dir) if a.cmd == 'collect' else bayes(a.out_dir)
