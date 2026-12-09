"""Per-voxel least-squares statistics of the gains on the main joint fit, with each voxel's pRF at three stages.

For update 19 (Ningkai: pRFs near and beyond the bar aperture). Per subject × area, on the main model (zero-sum joint
fit, view root ``..._zs_lm_ref``; pRFs, HRF, widths and item weight held at the fit), the five gains (sustained at HP
and LP, target, distractor at HP and LP) enter the prediction linearly (``fit_width_profiles``). Stored **per voxel**
and per run: A (R, V, 5, 5), b (R, V, 5), c (R, V), so that the gains can be re-solved for any subset of voxels offline.

Also per voxel: the pRF (x, y, sd and the DoG surround) at three stages,
* ``m4``: the whole-brain pRF fit (DoG, flexible HRF per voxel; bar plus the eight items at the bar's contrast), the
  fit that ranks the voxels;
* ``m00``: the joint fit's first step, the bar alone;
* ``m0``: bar plus items with a free item weight (the start of the gain-field models);
* ``joint``: the final joint fit (pRFs and gain fields together);
and the in-sample R² of the joint fit.

Output ``derivatives/<output-subdir>/sub-XX/sub-XX_roi-R_pervoxel.npz``.

    python -m retsupp.modeling.per_voxel_gain_stats 3 --rois V1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import retsupp.modeling.fit_fixed_group_mechanisms as fgm
from retsupp.modeling.fit_af_prf_cv_v2 import build_data_and_paradigm
from retsupp.modeling.fit_width_profiles import GAINS, ROIS, design, set_gain
from retsupp.modeling.roi_hrf import load_table as load_hrf_table
from retsupp.utils.data import Subject

PRF_COLS = ['x', 'y', 'sd', 'srf_amplitude', 'srf_size', 'amplitude', 'baseline']
REF = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm_ref'
BASE = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf'


def stage_pars(bids_folder, model, subject, roi, voxel_ids):
    p = Path(bids_folder) / 'derivatives' / BASE / model / f'sub-{subject:02d}' / f'sub-{subject:02d}_roi-{roi}_cv-fits.pkl'
    import pickle
    with open(p, 'rb') as f:
        d = pickle.load(f)
    pos = {v: i for i, v in enumerate(d['voxel_ids'])}
    pars = d['fit_pars_per_fold'][0].reset_index(drop=True)
    ix = [pos[v] for v in voxel_ids]
    return pars.iloc[ix][[c for c in PRF_COLS if c in pars]].to_numpy(np.float64)


def fit_roi(sub, roi, data, out_dir, m4):
    bold, paradigm, _ci, _di, _ti, _grid, run_meta = data
    model = fgm.build_full_model(sub, data, roi)
    fit, pars, _w, _n = fgm.base_parameters(sub, model, roi, 'm7_full', None, REF)
    vox = np.asarray(fit['voxel_ids'])
    Y = bold[:, vox].astype(np.float64)

    def pred(p):
        return np.asarray(model.predict(paradigm=paradigm, parameters=p), dtype=np.float64)

    full = pred(pars)
    r2 = 1 - ((Y - full) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    names = list(GAINS)
    _P0, X, R = design(pred, pars, names, Y)                                  # X (k, T, V), R (T, V)
    A = np.stack([np.einsum('ktv,ltv->vkl', X[:, rm.start:rm.stop], X[:, rm.start:rm.stop]) for rm in run_meta])
    b = np.stack([np.einsum('ktv,tv->vk', X[:, rm.start:rm.stop], R[rm.start:rm.stop]) for rm in run_meta])
    c = np.stack([(R[rm.start:rm.stop] ** 2).sum(0) for rm in run_meta])
    fitted = np.array([float(pars[GAINS[n][0]].iloc[0]) for n in names])
    joint = pars[PRF_COLS].to_numpy(np.float64)
    out = dict(subject=sub.subject_id, roi=roi, voxel_ids=vox, gain_names=np.array(names), A=A, b=b, c=c,
               fitted_gains=fitted, r2_joint=r2, prf_cols=np.array(PRF_COLS), prf_joint=joint,
               prf_m00=stage_pars(sub.bids_folder, 'm00_bar', sub.subject_id, roi, vox),
               prf_m0=stage_pars(sub.bids_folder, 'm0_prf', sub.subject_id, roi, vox),
               prf_m4=np.stack([m4[k][vox] for k in ('x', 'y', 'sd', 'r2')], 1),
               sigma_AF=float(pars['sigma_AF'].iloc[0]), sigma_dyn=float(pars['sigma_dyn'].iloc[0]),
               item_scale=float(pars['item_scale'].iloc[0]),
               runs=np.array([[rm.session, rm.run] for rm in run_meta]))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f'sub-{sub.subject_id:02d}_roi-{roi}_pervoxel.npz', **out)
    g = np.linalg.solve(A.sum((0, 1)), b.sum((0, 1)))
    print(f'sub-{sub.subject_id:02d} {roi}: {len(vox)} voxels; re-solved ' + ', '.join(
        f'{n} {x:+.4f} (fit {f:+.4f})' for n, x, f in zip(names, g, fitted)), flush=True)


def main(subject, bids_folder, rois, output_subdir, hrf_table):
    fgm.BASE_ROOT = BASE
    fgm.HRF_TABLE = load_hrf_table(hrf_table)
    sub = Subject(subject, bids_folder=Path(bids_folder))
    out_dir = Path(bids_folder) / 'derivatives' / output_subdir / f'sub-{subject:02d}'
    todo = [r for r in rois if not (out_dir / f'sub-{subject:02d}_roi-{r}_pervoxel.npz').exists()
            and fgm.fit_path(bids_folder, 'm7_full', subject, r, REF).exists()]
    if not todo:
        print('Nothing to do')
        return
    import pandas as pd
    m4 = pd.DataFrame(sub.get_prf_parameters_volume(model=4, return_images=False))
    m4 = {k: m4[k].to_numpy() for k in ('x', 'y', 'sd', 'r2')}
    bold, paradigm, ci, di, ti, grid, _masker, run_meta = build_data_and_paradigm(
        sub, resolution=50, grid_radius=5.0, item_shape='rectangle')
    data = (bold, paradigm, ci, di, ti, grid, run_meta)
    for roi in todo:
        fit_roi(sub, roi, data, out_dir, m4)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--rois', nargs='+', default=ROIS)
    ap.add_argument('--output-subdir', default='per_voxel_gain_stats_zs_lm_2026-12-09')
    ap.add_argument('--hrf-table', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/paper_2026-11/roi_hrf_dog_final2.tsv')
    a = ap.parse_args()
    main(a.subject, a.bids_folder, a.rois, a.output_subdir, a.hrf_table)
