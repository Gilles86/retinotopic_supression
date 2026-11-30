"""Gaze towards HP in the pRF model (2026-11-30): a run-wise translation of all pRFs along the diagonal towards HP.

If participants fixated a little closer to the HP location, the retinal image would move by −g, so in screen
coordinates every pRF moves by the same vector, +g along the diagonal from fixation towards the run's HP location (a
uniform translation: pRFs do not converge on HP). Per subject x ROI, on the main model (zero-sum joint
DoG fit, read as m7_full from the zero-sum view root), linearised around the fit:

    Y − P_fit ≈ ΔdS X_dS + ΔT X_T + ΔD X_D + g X_g

X_dS, X_T, X_D: the main model's free gains (zero-sum sustained field, target, tied distractor), exact (the prediction is
linear in the gains); X_g: the change of the prediction when every voxel's pRF centre moves by the same vector, h along the
diagonal towards the run's HP location (central difference, ±h), i.e. a gaze offset of g towards HP. Stored per run: A_r, b_r (four terms), c_r, so
the joint solve (dS = dS_fit + ΔdS together with g), the solve without g, and jackknife SEs are done offline.
``lin_err``: ‖forward − backward difference‖ / ‖X_g‖ over all rows and voxels.

    python -m retsupp.modeling.gaze_offset_terms 3 --rois V1     # canary
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import retsupp.modeling.fit_fixed_group_mechanisms as fgm
from retsupp.decode.decode_final import QUADRANTS
from retsupp.modeling.fit_af_prf_cv_v2 import build_data_and_paradigm
from retsupp.modeling.fit_width_profiles import GAINS, H, run_stats, set_gain
from retsupp.modeling.roi_hrf import load_table as load_hrf_table
from retsupp.utils.data import Subject

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'hV4', 'LO', 'TO', 'VO', 'IPS']
REF = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm_ref'
TERMS = ['dS', 'target', 'distractor', 'gaze']


def main(subject, bids_folder, rois, output_subdir, overlay_root, hrf_table, h):
    fgm.BASE_ROOT = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf'
    fgm.HRF_TABLE = load_hrf_table(hrf_table)
    sub = Subject(subject, bids_folder=Path(bids_folder))
    out_dir = Path(bids_folder) / 'derivatives' / output_subdir / f'sub-{subject:02d}'
    out_dir.mkdir(parents=True, exist_ok=True)
    bold, paradigm, ci, di, ti, grid, _m, run_meta = build_data_and_paradigm(sub, resolution=50, grid_radius=5.0,
                                                                            item_shape='rectangle')
    data = (bold, paradigm, ci, di, ti, grid, run_meta)
    for roi in rois:
        if not fgm.fit_path(bids_folder, 'm7_full', subject, roi, overlay_root).exists():
            print('skip', roi, flush=True)
            continue
        model = fgm.build_full_model(sub, data, roi)
        fit, pars, _w, _n = fgm.base_parameters(sub, model, roi, 'm7_full', None, overlay_root)
        Y = bold[:, np.asarray(fit['voxel_ids'])].astype(np.float64)

        def pred(p):
            return np.asarray(model.predict(paradigm=paradigm, parameters=p), dtype=np.float64)

        P = pred(pars)
        p0 = pars.copy()
        for n in GAINS:
            p0 = set_gain(p0, n, 0.)
        P0 = pred(p0)
        X = {n: (pred(set_gain(p0, n, H)) - P0) / H for n in GAINS}
        x_ds = .75 * X['g_HP'] - .25 * X['g_LP']
        x_d = X['g_D_HP'] + X['g_D_LP']
        # gaze: each run's rows from the prediction with all pRFs moved towards that run's HP location
        xg, fwd, bwd = np.zeros_like(P), np.zeros_like(P), np.zeros_like(P)
        for hp in {rm.hp for rm in run_meta}:
            u = np.array(QUADRANTS[hp], float) / np.sqrt(2.)
            pp, pm = pars.copy(), pars.copy()
            pp['x'] += h * u[0]
            pp['y'] += h * u[1]
            pm['x'] -= h * u[0]
            pm['y'] -= h * u[1]
            Pp, Pm = pred(pp), pred(pm)
            for rm in run_meta:
                if rm.hp == hp:
                    sl = slice(rm.start, rm.start + rm.n_T)
                    xg[sl] = (Pp[sl] - Pm[sl]) / (2 * h)
                    fwd[sl], bwd[sl] = (Pp[sl] - P[sl]) / h, (P[sl] - Pm[sl]) / h
        lin = float(np.linalg.norm(fwd - bwd) / max(np.linalg.norm(xg), 1e-12))   # curvature over the step, relative
        Xs = np.stack([x_ds, X['g_T'], x_d, xg])
        A, b, c = run_stats(Xs, Y - P, run_meta)
        fitted = dict(dS=float(pars['g_HP'].iloc[0] - pars['g_LP'].iloc[0]), target=float(pars['g_T_dyn'].iloc[0]),
                      distractor=float(pars['g_HP_dyn'].iloc[0]))
        np.savez_compressed(out_dir / f'sub-{subject:02d}_roi-{roi}_gaze.npz', subject=subject, roi=roi,
                            n_voxels=Y.shape[1], terms=np.array(TERMS), A=A, b=b, c=c, lin_err=lin, h=h,
                            fitted_names=np.array(list(fitted)), fitted=np.array(list(fitted.values())),
                            runs=np.array([[rm.session, rm.run] for rm in run_meta]),
                            hp=np.array([rm.hp for rm in run_meta]))
        delta = np.linalg.solve(A.sum(0), b.sum(0))
        print(f'{roi}: {Y.shape[1]} voxels; lin_err {lin:.2e}; joint Δ: ' + ', '.join(
            f'{t} {v:+.4f}' for t, v in zip(TERMS, delta)) + f"; fit dS {fitted['dS']:+.4f}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--rois', nargs='+', default=ROIS)
    ap.add_argument('--output-subdir', default='gaze_offset_terms_2026-11-30')
    ap.add_argument('--overlay-root', default=REF)
    ap.add_argument('--hrf-table', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/paper_2026-11/roi_hrf_dog_final2.tsv')
    ap.add_argument('--h', type=float, default=0.02, help='pRF displacement (deg) for the gaze derivative')
    a = ap.parse_args()
    main(a.subject, a.bids_folder, a.rois, a.output_subdir, a.overlay_root, a.hrf_table, a.h)
