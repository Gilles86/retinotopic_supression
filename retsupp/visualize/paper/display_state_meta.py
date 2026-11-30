"""Sustained HP gain with and without a search display on (2026-11-30): estimates, recovery and hierarchical model.

Input: ``modeling/display_state_split.py`` (per subject x ROI, per-run sufficient statistics of seven gain regressors on
the main model, everything else held at its fit). The main model's free gains with the sustained field split by
display state, θ = (dS_on, dS_off, target, distractor), are re-solved by least squares (g_HP = 3/4 dS, g_LP = −1/4 dS
for each state, distractor tied), with a leave-one-run-out jackknife SE, as ``gain_meta_zs`` does for the main gains.
Terms: dS_on, dS_off, their difference dS_off − dS_on, and the unsplit dS (check: equals the main fit's dS).

Recovery: the same re-solve on each simulated dataset (``b_sim``: case ``on``, dS_true only while a display is on, or
``all``, the same dS_true on every frame; phase-randomised residuals).

``collect`` (local, small npz files): writes ``estimates.tsv`` and ``estimates_sim.tsv``. ``bayes`` (cluster, PyMC):
the Student-t hierarchical model of ``gain_meta_zs.bayes`` per term, on the data and on every simulation of each
case; writes ``bayes.tsv``.

    python -m retsupp.visualize.paper.display_state_meta collect --npz-dir /data/ds-retsupp/derivatives/display_state_split_2026-11-30
    python -m retsupp.visualize.paper.display_state_meta bayes --out-dir notes/data/display_state_meta_2026-11-30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
NAMES = ['g_HP_on', 'g_LP_on', 'g_HP_off', 'g_LP_off', 'g_T', 'g_D_HP', 'g_D_LP']
M_SPLIT = np.array([[.75, 0, 0, 0], [-.25, 0, 0, 0], [0, .75, 0, 0], [0, -.25, 0, 0],
                    [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1]])
M_JOINT = np.array([[.75, 0, 0], [-.25, 0, 0], [.75, 0, 0], [-.25, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])
TERMS = ['dS_on', 'dS_off', 'dS_off_minus_on']


def jk_terms(A, b, runs):
    """A (R, 7, 7), b (R, 7): split and unsplit re-solves, jackknife SEs, odd/even halves; values in %."""
    from retsupp.visualize.paper.gain_meta_zs import jk
    out = {}
    As, bs = np.einsum('ij,rjk,kl->ril', M_SPLIT.T, A, M_SPLIT), np.einsum('ij,rj->ri', M_SPLIT.T, b)
    full, loo, _ = jk(As, bs)
    R = len(As)
    odd = runs[:, 1] % 2 == 1
    half = [np.linalg.solve(As[m].sum(0), bs[m].sum(0)) for m in (odd, ~odd)]
    vals = {'dS_on': (full[0], loo[:, 0], half[0][0], half[1][0]),
            'dS_off': (full[1], loo[:, 1], half[0][1], half[1][1]),
            'dS_off_minus_on': (full[1] - full[0], loo[:, 1] - loo[:, 0], half[0][1] - half[0][0], half[1][1] - half[1][0]),
            'target_split': (full[2], loo[:, 2], half[0][2], half[1][2]),
            'distractor_split': (full[3], loo[:, 3], half[0][3], half[1][3])}
    Aj, bj = np.einsum('ij,rjk,kl->ril', M_JOINT.T, A, M_JOINT), np.einsum('ij,rj->ri', M_JOINT.T, b)
    fj, lj, _ = jk(Aj, bj)
    vals['dS'] = (fj[0], lj[:, 0], np.nan, np.nan)
    for k, (y, l, o, e) in vals.items():
        se = np.sqrt((R - 1) / R * ((l - l.mean()) ** 2).sum())
        out[k] = dict(y=100 * y, se=100 * se, y_odd=100 * o, y_even=100 * e, halfdiff=100 * abs(o - e) / 2)
    return out


def collect(npz_dir, out_dir, exclude=(1, 2)):
    rows, sims = [], []
    for f in sorted(Path(npz_dir).glob('sub-*/sub-*_roi-*_split.npz')):
        z = np.load(f, allow_pickle=True)
        s, roi = int(z['subject']), str(z['roi'])
        if s in exclude or roi not in ROIS:
            continue
        assert list(z['gain_names']) == NAMES
        A, b, runs = z['A'], z['b'], z['runs']
        fitted = dict(zip(z['fitted_names'], z['fitted_gains']))
        for term, v in jk_terms(A, b, runs).items():
            rows.append(dict(subject=s, roi=roi, term=term, n_voxels=int(z['n_voxels']), **v,
                             fit_dS=100 * (fitted['g_HP'] - fitted['g_LP']), power_ratio=float(z['power_ratio'])))
        for i, case in enumerate(z['cases']):
            for k in range(z['b_sim'].shape[1]):
                for term, v in jk_terms(A, z['b_sim'][i, k], runs).items():
                    if term in TERMS:
                        sims.append(dict(subject=s, roi=roi, case=str(case), sim=k, term=term, y=v['y'], se=v['se'],
                                         sim_ds=100 * float(z['sim_ds'])))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d['pathway'] = d.roi.map({a: g for g, aa in {'early': ROIS[:3], 'dorsal': ROIS[3:5],
                                                  'occipitotemporal': ROIS[5:]}.items() for a in aa})
    d.to_csv(out_dir / 'estimates.tsv', sep='\t', index=False)
    pd.DataFrame(sims).to_csv(out_dir / 'estimates_sim.tsv', sep='\t', index=False)
    chk = d[d.term == 'dS']
    print(f'{d.subject.nunique()} participants, {chk.shape[0]} cells; unsplit re-solve vs fit dS: median |diff| '
          f'{np.median(np.abs(chk.y - chk.fit_dS)):.2e} pp, max {np.abs(chk.y - chk.fit_dS).max():.2f} pp')
    cal = d[d.term.isin(TERMS)].groupby('term').apply(lambda x: np.median(x.halfdiff / x.se), include_groups=False)
    print('SE calibration (median half odd-even difference / SE, 0.67 expected):', cal.round(2).to_dict())
    print('power ratio (signal on display frames only / on every frame), median:', round(d.power_ratio.median(), 3))


def bayes(out_dir, sim_index=None):
    from retsupp.visualize.paper.gain_meta_zs import bayes as hb
    out_dir = Path(out_dir)
    d = pd.read_csv(out_dir / 'estimates.tsv', sep='\t')
    sims = pd.read_csv(out_dir / 'estimates_sim.tsv', sep='\t')
    res, diags = [], []
    ks = sorted(sims.sim.unique()) if sim_index is None else [sim_index]
    jobs = [('data', d)] + [(f'sim_{c}_{k}', sims[(sims.case == c) & (sims.sim == k)]) for c in ('on', 'all') for k in ks]
    for name, t_all in jobs:
        for term in TERMS:
            t = t_all[t_all.term == term].copy()
            s, dg = hb(t)
            res.append(s.assign(term=term, dataset=name))
            diags.append({**dg, 'term': term, 'dataset': name})
            print(name, term, dg, flush=True)
            pd.concat(res).to_csv(out_dir / 'bayes.tsv', sep='\t', index=False)
    pd.DataFrame(diags).to_csv(out_dir / 'bayes_diagnostics.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('collect')
    c.add_argument('--npz-dir', default='/data/ds-retsupp/derivatives/display_state_split_2026-11-30')
    c.add_argument('--out-dir', default='notes/data/display_state_meta_2026-11-30')
    b = sp.add_parser('bayes')
    b.add_argument('--out-dir', default='notes/data/display_state_meta_2026-11-30')
    a = ap.parse_args()
    if a.cmd == 'collect':
        collect(a.npz_dir, a.out_dir)
    else:
        bayes(a.out_dir)
