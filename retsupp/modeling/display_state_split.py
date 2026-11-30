"""Is the HP reduction of the bar's drive present while no search display is on? (2026-11-30)

Per subject, on the main model (zero-sum joint DoG fit, read as m7_full from the zero-sum view root), every stimulus
frame is split by display state *before* the HRF. The model works on TR frames; a frame's display fraction f(t) is
the fraction of its TR window during which a search display was on, exactly as the paradigm encodes it (the item
pixels carry f(t), ``Subject.get_stimulus_with_distractors``: on from the target onset to the next feedback, at most
1.5 s). Bar pixels are split into f(t)·bar (display on) and (1 − f(t))·bar (display off); item pixels exist only while a
display is on. Because the predicted neural response is linear in the stimulus frame and in the gains (no clamp active),
the two parts of every regressor add up to the unsplit one exactly (checked: ``split_err``).

Outputs ``derivatives/<output-subdir>/sub-XX/``:

* ``sub-XX_timeseries.tsv.gz``: per ROI x ring location (the voxels of ``export_location_timeseries``: the fit's voxels,
  cross-run reliability > 0, pRF centre within 2° of the location), the voxels' mean BOLD (``raw``), the bar-only
  prediction with every gain at 0 (``bar`` = ``bar_on`` + ``bar_off``), its display-on and display-off parts, the display
  fraction ``f`` and simulated series ``raw_sim_<case>_<k>`` (recovery, below); plus ``sub-XX_trials.tsv``.
* ``sub-XX_roi-R_split.npz``: per-run sufficient statistics (A_r, b_r, c_r) of seven gain regressors, all gains 0 in
  P_0: g_HP and g_LP with display on, the same with display off, g_T, g_D_HP, g_D_LP; the fitted gains; and ``b_sim``
  (case, sim, run, 7) for the recovery.

Recovery: Y_sim = P_0 + g_T X_T + g_D X_D (the fit's transient gains) + dS_true X_dS(case) + E*, with E* the fit's
residual (Y − the fit's prediction) phase-randomised per run (one phase spectrum per run, shared by all voxels), and
case ``on`` (dS_true only on display-on frames) or ``all`` (the same dS_true on every frame).

    python -m retsupp.modeling.display_state_split 3 --rois V1    # canary
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import retsupp.modeling.fit_fixed_group_mechanisms as fgm
from retsupp.modeling.fit_af_prf_cv_v2 import build_data_and_paradigm, get_ring_positions
from retsupp.modeling.fit_baseline_terms import phase_randomise
from retsupp.modeling.fit_width_profiles import GAINS, H, run_stats, set_gain
from retsupp.modeling.roi_hrf import load_table as load_hrf_table
from retsupp.utils.data import Subject

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'hV4', 'LO', 'TO', 'VO', 'IPS']
REF = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm_ref'
NAMES = ['g_HP_on', 'g_LP_on', 'g_HP_off', 'g_LP_off', 'g_T', 'g_D_HP', 'g_D_LP']
ITEM_R = 3.2   # deg: item pixels lie beyond the bar aperture (3.17 deg), the nearest item pixel at 4 − 0.75 deg
CASES = ('on', 'all')


def main(subject, bids_folder, rois, output_subdir, overlay_root, hrf_table, ts_ref, n_sim, sim_ds, seed):
    fgm.BASE_ROOT = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf'   # fallback, as fit_width_profiles
    fgm.HRF_TABLE = load_hrf_table(hrf_table)
    bids = Path(bids_folder)
    deriv = bids / 'derivatives'
    sub = Subject(subject, bids_folder=bids)
    out_dir = deriv / output_subdir / f'sub-{subject:02d}'
    out_dir.mkdir(parents=True, exist_ok=True)
    bold, paradigm, ci, di, ti, grid, _masker, run_meta = build_data_and_paradigm(
        sub, resolution=50, grid_radius=5.0, item_shape='rectangle')
    data = (bold, paradigm, ci, di, ti, grid, run_meta)

    item_px = np.hypot(grid[:, 0], grid[:, 1]) > ITEM_R
    f = np.clip(paradigm[:, item_px].max(1), 0., 1.).astype(np.float32)        # display fraction per frame
    bar = paradigm * (~item_px)[None]
    items = paradigm * item_px[None]
    par_on = f[:, None] * bar + items
    par_off = (1. - f)[:, None] * bar
    par_bar_on, par_bar_off = f[:, None] * bar, (1. - f)[:, None] * bar
    zero = np.zeros_like(paradigm)
    print(f'display on: {(f > 0).mean():.1%} of frames, mean fraction {f.mean():.3f}', flush=True)

    rel = pd.concat([pd.read_csv(x, sep='\t') for x in sorted(
        (deriv / 'prf_cv_roi_reliability' / f'sub-{subject:02d}').glob('*_reliability.tsv.gz'))])
    rel = rel.groupby('voxel_index').reliability.mean()
    ring = get_ring_positions()
    old = None
    if ts_ref and (Path(ts_ref) / f'sub-{subject:02d}_timeseries.tsv.gz').exists():
        old = pd.read_csv(Path(ts_ref) / f'sub-{subject:02d}_timeseries.tsv.gz', sep='\t')
    rng = np.random.default_rng(seed + subject)
    rows = []
    for roi in rois:
        if not fgm.fit_path(bids_folder, 'm7_full', subject, roi, overlay_root).exists():
            print('skip', roi, flush=True)
            continue
        model = fgm.build_full_model(sub, data, roi)
        fit, pars, _w, _n = fgm.base_parameters(sub, model, roi, 'm7_full', None, overlay_root)
        ids = np.asarray(fit['voxel_ids'])
        Y = bold[:, ids].astype(np.float64)

        def pred(p, par):
            return np.asarray(model.predict(paradigm=par, parameters=p), dtype=np.float64)

        p0 = pars.copy()
        for n in GAINS:
            p0 = set_gain(p0, n, 0.)
        base = pred(p0, zero)
        b_on, b_off = pred(p0, par_bar_on) - base, pred(p0, par_bar_off) - base
        P0 = pred(p0, paradigm)
        X = {}
        for n, src in (('g_HP', 'g_HP'), ('g_LP', 'g_LP')):
            ph = set_gain(p0, src, H)
            X[f'{n}_on'] = (pred(ph, par_on) - pred(p0, par_on)) / H
            X[f'{n}_off'] = (pred(ph, par_off) - pred(p0, par_off)) / H
            full = (pred(ph, paradigm) - P0) / H
            err = np.abs(X[f'{n}_on'] + X[f'{n}_off'] - full).max() / max(np.abs(full).max(), 1e-12)
            print(f'{roi} {n}: split_err {err:.1e}', flush=True)
        for n in ('g_T', 'g_D_HP', 'g_D_LP'):
            X[n] = (pred(set_gain(p0, n, H), paradigm) - P0) / H
        Xs = np.stack([X[n] for n in NAMES])
        A, b, c = run_stats(Xs, Y - P0, run_meta)
        fitted = {n: float(pars[GAINS[n][0]].iloc[0]) for n in GAINS}

        # Recovery: the fit's transient gains, dS_true on display frames only or on every frame.
        E = Y - pred(pars, paradigm)
        x_ds_on = .75 * X['g_HP_on'] - .25 * X['g_LP_on']
        x_ds_off = .75 * X['g_HP_off'] - .25 * X['g_LP_off']
        trans = fitted['g_T'] * X['g_T'] + fitted['g_D_HP'] * X['g_D_HP'] + fitted['g_D_LP'] * X['g_D_LP']
        sig = {'on': sim_ds * x_ds_on, 'all': sim_ds * (x_ds_on + x_ds_off)}
        b_sim = np.zeros((len(CASES), n_sim, len(run_meta), len(NAMES)))
        sims = {}
        for i, case in enumerate(CASES):
            for k in range(n_sim):
                Ysim = P0 + trans + sig[case] + phase_randomise(E, run_meta, rng)
                b_sim[i, k] = run_stats(Xs, Ysim - P0, run_meta)[1]
                sims[f'raw_sim_{case}_{k}'] = Ysim
        np.savez_compressed(out_dir / f'sub-{subject:02d}_roi-{roi}_split.npz', subject=subject, roi=roi,
                            n_voxels=Y.shape[1], gain_names=np.array(NAMES), A=A, b=b, c=c, b_sim=b_sim,
                            cases=np.array(CASES), sim_ds=sim_ds, fitted_names=np.array(list(fitted)),
                            fitted_gains=np.array(list(fitted.values())),
                            runs=np.array([[rm.session, rm.run] for rm in run_meta]),
                            power_ratio=float((sig['on'] ** 2).sum() / (sig['all'] ** 2).sum()))
        g = np.linalg.solve(A.sum(0), b.sum(0))
        print(f'{roi}: {Y.shape[1]} voxels; re-solved ' + ', '.join(f'{n} {v:+.4f}' for n, v in zip(NAMES, g))
              + f"; fit g_HP {fitted['g_HP']:+.4f} g_LP {fitted['g_LP']:+.4f}", flush=True)

        # Item-location series (as export_location_timeseries).
        dist = np.hypot(pars.x.to_numpy()[:, None] - ring[:, 0], pars.y.to_numpy()[:, None] - ring[:, 1])
        loc_v = dist.argmin(1)
        ok = (rel.reindex(ids).to_numpy() > 0) & (dist.min(1) < 2)
        for loc in range(len(ring)):
            vox = np.flatnonzero(ok & (loc_v == loc))
            if not len(vox):
                continue
            cols = dict(raw=Y[:, vox].mean(1), bar_on=b_on[:, vox].mean(1), bar_off=b_off[:, vox].mean(1),
                        **{k: v[:, vox].mean(1) for k, v in sims.items()})
            cols['bar'] = cols['bar_on'] + cols['bar_off']
            for rm in run_meta:
                kk = np.arange(rm.n_T)
                tr = sub.get_tr(rm.session, rm.run)
                rows.append(pd.DataFrame(dict(subject=subject, roi=roi, loc=loc, n_voxels=len(vox), session=rm.session,
                                              run=rm.run, hp=int(np.argmax(ci[rm.start]) == loc), tr_index=kk,
                                              time=(kk + .5) * tr, f=f[rm.start + kk],
                                              **{c_: v[rm.start + kk] for c_, v in cols.items()})))
            if old is not None:
                o = old[(old.roi == roi) & (old['loc'] == loc)]
                if len(o) and int(o.n_voxels.iloc[0]) == len(vox):
                    print(f'  {roi} loc {loc}: {len(vox)} voxels; r(bar, old bar) = '
                          f'{np.corrcoef(cols["bar"], o.bar.to_numpy())[0, 1]:.4f}, '
                          f'max |raw - old raw| = {np.abs(cols["raw"] - o.raw.to_numpy()).max():.2e}', flush=True)
                else:
                    print(f'  {roi} loc {loc}: {len(vox)} voxels, old export has '
                          f'{int(o.n_voxels.iloc[0]) if len(o) else 0}', flush=True)
    pd.concat(rows).to_csv(out_dir / f'sub-{subject:02d}_timeseries.tsv.gz', sep='\t', index=False, float_format='%.6g')
    if ts_ref:
        tri = Path(ts_ref) / f'sub-{subject:02d}_trials.tsv'
        if tri.exists():
            pd.read_csv(tri, sep='\t').to_csv(out_dir / f'sub-{subject:02d}_trials.tsv', sep='\t', index=False)
    print('Saved', out_dir, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--rois', nargs='+', default=ROIS)
    ap.add_argument('--output-subdir', default='display_state_split_2026-11-30')
    ap.add_argument('--overlay-root', default=REF)
    ap.add_argument('--hrf-table', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/paper_2026-11/roi_hrf_dog_final2.tsv')
    ap.add_argument('--ts-ref', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/paper_2026-11/'
                    'location_timeseries_zs_lm_2026-11-16')
    ap.add_argument('--n-sim', type=int, default=4)
    ap.add_argument('--sim-ds', type=float, default=-0.032, help='dS_true of the recovery (group estimate, as a fraction)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    main(a.subject, a.bids_folder, a.rois, a.output_subdir, a.overlay_root, a.hrf_table, a.ts_ref, a.n_sim, a.sim_ds,
         a.seed)
