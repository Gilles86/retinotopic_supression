"""Cross-validated bar prediction for the item-location time series (input of ``baseline_vs_gain step1``).

Takes an existing ``export_location_timeseries`` output (``--ts-in``; same voxels, same ``raw``) and replaces its
``bar`` column with the bar-only prediction of plain DoG pRFs (no gain fields) fitted on *other* runs: the three-fold
fits of ``cv/fit_prf_cv_roi_hrf_joint.py`` (family dog, tag final2, stage 3: all pRF parameters and one HRF per ROI,
fitted on the bar + item paradigm of the fold's training runs; folds = ``make_fold_assignments``, one run of each HP
condition held out per fold). Each run's bar prediction comes from the fold in which that run was held out.

The voxels of each location are rebuilt exactly as in ``export_location_timeseries`` (the ``--root`` fit's voxels,
cross-run reliability > 0, pRF centre of that fit within 2° of the location, nearest location) and checked against
``n_voxels`` of ``--ts-in``. Voxels without a fold fit are left out of the average (counted in ``n_voxels_cv``).

Writes ``<out-dir>/<subdir>/sub-XX_timeseries.tsv.gz`` (the input's columns, ``bar`` replaced, ``bar_insample`` = the
old one, ``n_voxels_cv``) and copies ``sub-XX_trials.tsv``.

    python -m retsupp.visualize.paper.export_location_bar_cv 3
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

D = '/shares/zne.uzh/gdehol/ds-retsupp/derivatives'
REF = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm_ref'


def fold_pars(deriv, subject, fold, stem):
    d = Path(deriv) / 'prf_cv_roi_jointhrf' / f'sub-{subject:02d}'
    f = d / f'sub-{subject:02d}_fold-{fold}_{stem}_pars.pkl.gz'
    ids = pd.read_csv(str(f).replace('_pars.pkl.gz', '_cvr2.tsv.gz'), sep='\t').voxel_index.to_numpy()
    p = pd.read_pickle(f).reset_index(drop=True)
    p.index = ids
    return p


def main(subject, bids, ts_in, subdir, root, stem='dog_final2_stage-3', resolution=50, grid_radius=5.0):
    from retsupp.modeling.cv.fit_prf_cv import make_fold_assignments
    from retsupp.modeling.cv.fit_prf_cv_roi_hrf_joint import flex_factory
    from retsupp.modeling.fit_af_prf_cv_v2 import get_ring_positions
    from retsupp.modeling.fit_prf import MODEL_CFG
    from retsupp.utils.data import Subject
    from retsupp.visualize.paper.export_location_timeseries import load_root_fit

    deriv = Path(bids) / 'derivatives'
    sub = Subject(subject, bids)
    ts = pd.read_csv(Path(ts_in) / f'sub-{subject:02d}_timeseries.tsv.gz', sep='\t')
    ring = get_ring_positions()
    rel = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(
        (deriv / 'prf_cv_roi_reliability' / f'sub-{subject:02d}').glob('*_reliability.tsv.gz'))])
    rel = rel.groupby('voxel_index').reliability.mean()

    folds = make_fold_assignments(sub)
    fold_of = {tuple(map(int, r)): k for k, runs in enumerate(folds) for r in runs}
    fp = {k: fold_pars(deriv, subject, k, stem) for k in range(len(folds))}

    gx, gy = sub.get_extended_grid_coordinates(resolution=resolution, grid_radius=grid_radius)
    grid = np.stack((gx.ravel(), gy.ravel()), 1).astype(np.float32)
    bar_par = {}
    for ses, run in fold_of:
        bar_par[(ses, run)] = sub.get_bar_stimulus(session=ses, run=run, resolution=resolution,
                                                   grid_radius=grid_radius).astype(np.float32).reshape(-1, grid.shape[0])
    factory = flex_factory(MODEL_CFG[4], grid, 0.2, 2., .1)

    out = []
    for (roi, loc), g in ts.groupby(['roi', 'loc']):
        fit = load_root_fit(deriv, root, 'm7_full', subject, roi)
        ids = np.asarray(fit['voxel_ids'])
        p7 = fit['fit_pars_per_fold'][0]
        dist = np.hypot(p7.x.to_numpy()[:, None] - ring[:, 0], p7.y.to_numpy()[:, None] - ring[:, 1])
        ok = (rel.reindex(ids).to_numpy() > 0) & (dist.min(1) < 2) & (dist.argmin(1) == loc)
        vox = ids[ok]
        assert len(vox) == int(g.n_voxels.iloc[0]), (roi, loc, len(vox), g.n_voxels.iloc[0])
        g = g.copy()
        g['bar_insample'] = g.bar
        n_cv = []
        for (ses, run), gr in g.groupby(['session', 'run']):
            k = fold_of[(int(ses), int(run))]
            have = [v for v in vox if v in fp[k].index]
            n_cv.append(len(have))
            if not have:
                g.loc[gr.index, 'bar'] = np.nan
                continue
            model = factory(None, bar_par[(ses, run)])
            pars = fp[k].loc[have, list(model.parameter_labels)].astype(np.float32)
            pred = np.asarray(model.predict(paradigm=bar_par[(ses, run)], parameters=pars))
            pred = pred.mean(1)[gr.tr_index.to_numpy()]
            g.loc[gr.index, 'bar'] = pred
        g['n_voxels_cv'] = min(n_cv)
        out.append(g)
        r = np.corrcoef(g.bar.to_numpy(), g.bar_insample.to_numpy())[0, 1]
        print(f'{roi} loc {loc}: {len(vox)} voxels, {min(n_cv)} with fold fits; r(cv, in-sample bar) = {r:.3f}', flush=True)
    o = Path(D) / 'paper_2026-11' / subdir
    o.mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_csv(o / f'sub-{subject:02d}_timeseries.tsv.gz', sep='\t', index=False, float_format='%.5g')
    shutil.copy(Path(ts_in) / f'sub-{subject:02d}_trials.tsv', o / f'sub-{subject:02d}_trials.tsv')
    print('Saved', o, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--ts-in', default=f'{D}/paper_2026-11/location_timeseries_zs_lm_2026-11-16')
    ap.add_argument('--subdir', default='location_timeseries_zs_lm_barcv_2026-11-30')
    ap.add_argument('--root', nargs='+', default=[REF])
    a = ap.parse_args()
    main(a.subject, a.bids_folder, a.ts_in, a.subdir, a.root)
