"""Recovered gains from ``modeling/recover_gradients.py`` (equal true gains in every area) through the hierarchical model.

Per scenario (linear; css = compressive spatial summation in the simulated data) and gain (dS, target, distractor):
per subject x area the refitted gain (%, as the data's estimates take the fitted gains) with the leave-one-run-out
jackknife SE of the linear re-solve around the refit; the Student-t hierarchical model of ``gain_meta_zs``
(``trialwise_meta_bayes.fit``); all areas, pathway means and the pathway − early contrasts from the posterior draws.

    python -m retsupp.visualize.paper.recover_gradients_meta --npz-dir <...>/recover_gradients_2026-12-01 --out-dir <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

TERMS = ['dS', 'target', 'distractor']
PW = {'early': ['V1', 'V2', 'V3'], 'dorsal': ['V3AB', 'IPS'], 'occipitotemporal': ['hV4', 'VO', 'LO', 'TO']}


def collect(npz_dir, exclude=(1, 2)):
    rows = []
    for f in sorted(Path(npz_dir).glob('*/sub-*/sub-*_roi-*_recovery.npz')):
        z = np.load(f, allow_pickle=True)
        s = int(z['subject'])
        if s in exclude:
            continue
        A, b = z['A'], z['b']
        R = len(A)
        loo = np.array([np.linalg.solve(A.sum(0) - A[r], b.sum(0) - b[r]) for r in range(R)])
        se = np.sqrt((R - 1) / R * ((loo - loo.mean(0)) ** 2).sum(0))
        full = np.linalg.solve(A.sum(0), b.sum(0))
        rec = dict(zip(z['rec_names'], z['rec']))
        for i, t in enumerate(TERMS):
            rows.append(dict(scenario=str(z['scenario']), subject=s, roi=str(z['roi']), term=t, y=100 * rec[t],
                             y_lin=100 * full[i], se=100 * se[i], truth=100 * dict(zip(z['truth_names'], z['truth']))[t],
                             data=100 * z['data_fit'][i], exponent=float(z['exponent']), reason=str(z['reason']),
                             nit=int(z['nit'])))
    return pd.DataFrame(rows)


def hdi(x):
    lo, hi = az.hdi(np.asarray(x), hdi_prob=.95)
    return dict(mean=float(np.mean(x)), hdi_lo=float(lo), hdi_hi=float(hi), p_gt0=float((x > 0).mean()),
                p_lt0=float((x < 0).mean()))


def main(npz_dir, out_dir):
    from retsupp.visualize.paper import trialwise_meta_bayes as tmb
    tmb.GROUPS, tmb.AREAS = PW, [a for aa in PW.values() for a in aa]
    tmb.GROUP_OF = {a: g for g, aa in PW.items() for a in aa}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = collect(npz_dir)
    d.to_csv(out / 'estimates.tsv', sep='\t', index=False)
    print(d.groupby(['scenario', 'term']).agg(n=('y', 'size'), median=('y', 'median'), truth=('truth', 'first'),
                                              lin_vs_lm=('y_lin', lambda s: 0)).to_string())
    rows = []
    for (sc, term), t in d.groupby(['scenario', 'term']):
        t = t[np.isfinite(t.se) & (t.se > 0)].reset_index(drop=True)
        idata, areas, groups = tmb.fit(t[['subject', 'roi', 'y', 'se']], likelihood='t')
        post = idata.posterior
        mu = post['mu'].values.ravel()
        ga = {g: post['group_avg'].sel(group=g).values.ravel() for g in groups}
        rows.append(dict(scenario=sc, term=term, unit='all', **hdi(mu)))
        for g in groups:
            rows.append(dict(scenario=sc, term=term, unit=g, **hdi(ga[g])))
        for g in ('dorsal', 'occipitotemporal'):
            if g in ga and 'early' in ga:
                rows.append(dict(scenario=sc, term=term, unit=f'{g} - early', **hdi(ga[g] - ga['early'])))
        print(sc, term, 'divergences', int(idata.sample_stats['diverging'].sum()), flush=True)
        pd.DataFrame(rows).to_csv(out / 'bayes.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    main(a.npz_dir, a.out_dir)
