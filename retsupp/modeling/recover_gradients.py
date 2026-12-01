"""Are the hierarchy gradients of the gains model artefacts? Recovery from simulations with equal true gains (2026-12-01).

Per subject x ROI, from the main model (zero-sum joint DoG fit, read as m7_full from the zero-sum view root; its pRFs,
per-ROI HRF, item weight and field widths):

* truth: the fit with every area's gains replaced by the same values, the all-area means of the data:
  dS = −3.2% (g_HP = 3/4 dS, g_LP = −1/4 dS), target +23.5%, distractor +4.7% (HP and LP, tied);
* ``--scenario linear``: BOLD = the model's prediction under the truth;
  ``--scenario css``: compressive spatial summation in the simulated data: before the HRF, each voxel's neural
  response (its pRF output, gain fields included, baseline removed) goes through sign(x)·|x|^n, rescaled to the
  response's own SD, with an exponent n per area (``EXPONENTS``); amplitude, baseline and HRF as in the fit;
* noise: the fit's residual (data minus the fit's prediction), phase-randomised per run with one set of phases for all
  voxels (residual spectra and spatial correlations kept);
* refit as for the data: joint Levenberg-Marquardt over every voxel's pRF and the shared terms (zero-sum constraint,
  zero-sum bounds; ``joint_lm.polish_lm``), started from the real fit (the data's fits came through the ladder from
  two starts; here one start, the real optimum);
* SEs: on the refit, the per-run sufficient statistics of the three free gains (as ``fit_width_profiles``), so
  ``gain_meta_zs``-style jackknife SEs follow offline.

Output ``derivatives/<output-subdir>/<scenario>/sub-XX/sub-XX_roi-R_recovery.npz``: true and refitted shared terms,
the refit's SSE, A_r / b_r of the gains around the refit, the exponent.

    python -m retsupp.modeling.recover_gradients 3 --rois V1 --scenario css     # canary
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from retsupp.modeling.fit_af_prf_cv_v2 import build_data_and_paradigm, fixed_pars_for, get_ring_positions, shared_pars_for
from retsupp.modeling.fit_cv_ladder_nested import build_model, raw_bounds, sign_pattern_of, zs_bounds
from retsupp.modeling.fit_baseline_terms import phase_randomise
from retsupp.modeling.joint_lm import polish_lm
from retsupp.modeling.roi_hrf import hrf_model as roi_hrf_model, load_table as load_hrf_table
from retsupp.utils.data import Subject

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'hV4', 'LO', 'TO', 'VO', 'IPS']
REF = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm_ref'
MODEL = 'm5_TDS_dS_zs'
TRUTH = dict(dS=-0.032, target=0.235, distractor=0.047)
# User-specified, declining along the hierarchy (sub-linear spatial summation grows from V1 to higher areas, Kay et
# al., 2013, J Neurophysiol).
EXPONENTS = {'V1': .9, 'V2': .75, 'V3': .6, 'V3AB': .5, 'hV4': .5, 'LO': .45, 'TO': .4, 'VO': .45, 'IPS': .4}
GAIN_COLS = ['g_HP', 'g_LP', 'g_HP_dyn', 'g_LP_dyn', 'g_T_dyn']


def with_gains(pars, dS, target, distractor):
    p = pars.copy()
    p['g_HP'], p['g_LP'] = .75 * dS, -.25 * dS
    p['g_T_dyn'] = target
    p['g_HP_dyn'] = p['g_LP_dyn'] = distractor
    return p


def css_predict(model, paradigm, pars, n):
    """The model's prediction with a power nonlinearity on the neural response before the HRF (n = 1: the model)."""
    par_ = model._get_paradigm(model.get_paradigm(paradigm))[np.newaxis]
    P = model._get_parameters(pars).values[np.newaxis].astype(np.float32)
    labels = list(model.parameter_labels)
    std = P.copy()
    std[..., labels.index('baseline')] = 0.
    std[..., labels.index('amplitude')] = 1.
    neural = model._predict_no_hrf(tf.constant(par_), tf.constant(std), None).numpy()     # (1, T, V)
    if n != 1:
        sd0 = neural.std(1, keepdims=True)
        out = np.sign(neural) * np.abs(neural) ** n
        sd1 = out.std(1, keepdims=True)
        neural = out * np.where(sd1 > 0, sd0 / np.where(sd1 > 0, sd1, 1), 0)
    conv = model.hrf_model.convolve(tf.constant(neural.astype(np.float32))).numpy()
    conv = conv * P[:, np.newaxis, :, labels.index('amplitude')] + P[:, np.newaxis, :, labels.index('baseline')]
    return conv[0].astype(np.float64)


def gain_stats(model, paradigm, pars, Y, run_meta, H=.5):
    """Per-run A_r, b_r of the three free gains (dS along the zero-sum direction, target, tied distractor) around
    ``pars``, all gains at 0 in P_0."""
    def pred(p):
        return np.asarray(model.predict(paradigm=paradigm, parameters=p), dtype=np.float64)
    p0 = pars.copy()
    p0[GAIN_COLS] = 0.
    P0 = pred(p0)
    X = np.stack([(pred(with_gains(p0, H, 0, 0)) - P0) / H, (pred(with_gains(p0, 0, H, 0)) - P0) / H,
                  (pred(with_gains(p0, 0, 0, H)) - P0) / H])
    R = Y - P0
    A = np.stack([np.einsum('ktv,ltv->kl', X[:, rm.start:rm.start + rm.n_T], X[:, rm.start:rm.start + rm.n_T])
                  for rm in run_meta])
    b = np.stack([np.einsum('ktv,tv->k', X[:, rm.start:rm.start + rm.n_T], R[rm.start:rm.start + rm.n_T])
                  for rm in run_meta])
    return A, b


def main(subject, bids_folder, rois, scenario, output_subdir, root, hrf_table, max_iter, seed):
    bids = Path(bids_folder)
    deriv = bids / 'derivatives'
    table = load_hrf_table(hrf_table)
    sub = Subject(subject, bids_folder=bids)
    out_dir = deriv / output_subdir / scenario / f'sub-{subject:02d}'
    out_dir.mkdir(parents=True, exist_ok=True)
    bold, paradigm, ci, di, ti, grid, _m, run_meta = build_data_and_paradigm(sub, resolution=50, grid_radius=5.0,
                                                                            item_shape='rectangle')
    rng = np.random.default_rng(seed + 1000 * subject)
    sp = sign_pattern_of(MODEL)
    for roi in rois:
        out = out_dir / f'sub-{subject:02d}_roi-{roi}_recovery.npz'
        pkl = deriv / root / 'm7_full' / f'sub-{subject:02d}' / f'sub-{subject:02d}_roi-{roi}_cv-fits.pkl'
        if out.exists() or not pkl.exists():
            print('skip', roi, 'done' if out.exists() else 'no fit', flush=True)
            continue
        with open(pkl, 'rb') as f:
            fit = pickle.load(f)
        ids = np.asarray(fit['voxel_ids'])
        model = build_model(grid_coords=grid, paradigm=paradigm, condition_indicator=ci, dynamic_indicator=di,
                            target_indicator=ti, ring_positions=get_ring_positions(), hrf_model=roi_hrf_model(sub, roi, table),
                            sign_pattern=sp, item_scale='free')
        labels = list(model.parameter_labels)
        pars = fit['fit_pars_per_fold'][0].reindex(columns=labels).astype(np.float32).reset_index(drop=True)
        Y = bold[:, ids].astype(np.float64)
        P_fit = np.asarray(model.predict(paradigm=paradigm, parameters=pars), dtype=np.float64)
        dev = np.abs(css_predict(model, paradigm, pars, 1.) - P_fit).max() / np.abs(P_fit).max()
        assert dev < 1e-4, f'manual prediction differs from the model: {dev}'
        truth = with_gains(pars, **TRUTH)
        n = EXPONENTS[roi] if scenario == 'css' else 1.
        signal = css_predict(model, paradigm, truth, n)
        Ysim = signal + phase_randomise(Y - P_fit, run_meta, rng)
        fixed = fixed_pars_for(sp, 'free') or []
        shared = shared_pars_for(sp, 'free')
        free_sh = [p for p in shared if p != 'sigma_T_dyn']
        free_pv = [p for p in labels if p not in shared and p not in fixed]
        zb = zs_bounds()
        t0 = time.time()
        refit, info = polish_lm(model, Ysim, paradigm, pars.copy(), free_sh, free_pv,
                                bounds=raw_bounds(model, pars, free_sh, bounds=zb), max_iter=max_iter, fix=('zerosum', None))
        refit = refit.reindex(columns=labels)
        A, b = gain_stats(model, paradigm, refit, Ysim, run_meta)
        g = np.linalg.solve(A.sum(0), b.sum(0))
        rec = dict(dS=float(refit.g_HP.iloc[0] - refit.g_LP.iloc[0]), target=float(refit.g_T_dyn.iloc[0]),
                   distractor=float(refit.g_HP_dyn.iloc[0]))
        np.savez_compressed(out, subject=subject, roi=roi, scenario=scenario, exponent=n, n_voxels=len(ids),
                            truth_names=np.array(list(TRUTH)), truth=np.array(list(TRUTH.values())),
                            rec_names=np.array(list(rec)), rec=np.array(list(rec.values())),
                            data_fit=np.array([float(pars.g_HP.iloc[0] - pars.g_LP.iloc[0]), float(pars.g_T_dyn.iloc[0]),
                                               float(pars.g_HP_dyn.iloc[0])]),
                            A=A, b=b, gain_names=np.array(['dS', 'target', 'distractor']),
                            sse_start=info['sse_start'], sse_final=info['sse_final'], nit=info['nit'],
                            reason=str(info.get('reason')), seconds=time.time() - t0,
                            runs=np.array([[rm.session, rm.run] for rm in run_meta]))
        print(f'{roi} ({scenario}, n = {n}): {len(ids)} voxels, {time.time() - t0:.0f} s, {info["reason"]}; refit '
              + ', '.join(f'{k} {100 * v:+.2f}' for k, v in rec.items()) + '; linear re-solve '
              + ', '.join(f'{100 * v:+.2f}' for v in g), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--rois', nargs='+', default=ROIS)
    ap.add_argument('--scenario', choices=['linear', 'css'], required=True)
    ap.add_argument('--output-subdir', default='recover_gradients_2026-12-01')
    ap.add_argument('--root', default=REF)
    ap.add_argument('--hrf-table', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/paper_2026-11/roi_hrf_dog_final2.tsv')
    ap.add_argument('--max-iter', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    main(a.subject, a.bids_folder, a.rois, a.scenario, a.output_subdir, a.root, a.hrf_table, a.max_iter, a.seed)
