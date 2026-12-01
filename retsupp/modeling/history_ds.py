"""Is the HP reduction (dS) the single-trial history effect? (Richter's concern, 2026-12-01)

The HP location more often held the distractor on the previous trial, and a location that just held the distractor
gets less gain on the next trial. Two checks on the main model (zero-sum joint DoG fit, read as m7_full from the
zero-sum view root), with every parameter except the gains held at the fit, so the prediction is linear in the gains
(the decomposition of ``fit_trialwise_af_gains``: per-voxel HRF kernels, AF-weighted ring drives, trial pulses):

1. ``split``: the sustained HP − LP gain (zero-sum, dS) split by trial history before the HRF. Every frame belongs to
   the trial whose search display came last (from its onset to the next trial's onset): ``clean`` when that trial's
   previous distractor was not at the HP location (at an LP location, absent, or first trial of the run), ``prevHP``
   when it was; frames before a run's first trial are ``other``. dS_clean is the HP reduction estimated only where
   the previous distractor was not at HP (as Richter et al., eLife RP101733, Fig. 4 suppl. 3, which dropped those
   trials).
2. ``hist``: dS estimated together with the trial-history terms of Fig. 7: the gain at the previous distractor's
   location and at the previous target's location when they hold a neutral item now (P, Q), and the change of the
   target gain when the target repeats or appears at the previous distractor's location and of the distractor gain
   when the distractor repeats (modulators centred within the gain).

Designs, each on Y minus the prediction with every gain at 0, all gains free (target T, one distractor gain D for HP
and LP as in the main model):

    base        dS, T, D
    hist        dS, T, D, P, Q, T×target_repeat, T×target_at_prev_dist, D×dist_repeat
    split       dS_clean, dS_prevHP, dS_other, T, D
    split_hist  dS_clean, dS_prevHP, dS_other, T, D, P, Q, T×target_repeat, T×target_at_prev_dist, D×dist_repeat

Per design and run: A_r = X'X, b_r = X'(Y − P_0) over the ROI's voxels (unweighted, as the main jackknife), so the
all-run solve and the leave-one-run-out jackknife are done offline. Output
``derivatives/<output-subdir>/sub-XX/sub-XX_roi-R_history.npz``.

    python -m retsupp.modeling.history_ds 3 --rois V1    # canary
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import retsupp.modeling.fit_trialwise_af_gains as ftg
from retsupp.modeling.cv_helpers import CONDITIONS
from retsupp.utils.data import Subject

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'hV4', 'LO', 'TO', 'VO', 'IPS']
REF = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm_ref'
HIST = ['P', 'Q', 'T_target_repeat', 'T_target_at_prev_dist', 'D_dist_repeat']
DESIGNS = {
    'base': ['dS', 'T', 'D'],
    'hist': ['dS', 'T', 'D'] + HIST,
    'split': ['dS_clean', 'dS_prevHP', 'dS_other', 'T', 'D'],
    'split_hist': ['dS_clean', 'dS_prevHP', 'dS_other', 'T', 'D'] + HIST,
}


def frame_classes(sub, trials, n_t):
    """Per frame: 0 other (before the run's first display), 1 clean, 2 prevHP; and the run index of every frame."""
    cls = np.zeros(n_t, int)
    run_id = np.full(n_t, -1)
    offset = 0
    for i, ((ses, run), g) in enumerate(trials.groupby(['session', 'run'], sort=False)):
        tr, n_vol = sub.get_tr(ses, run), sub.get_n_volumes(ses, run)
        centre = (np.arange(n_vol) + .5) * tr
        on = g.onset.to_numpy()
        k = np.searchsorted(on, centre, side='right') - 1          # last trial whose display began before the frame
        prev_hp = (g.prev_dist_ch.to_numpy() == g.hp_ch.to_numpy()) & (g.prev_dist_ch.to_numpy() >= 0)
        c = np.where(k < 0, 0, np.where(prev_hp[np.clip(k, 0, None)], 2, 1))
        cls[offset:offset + n_vol] = c
        run_id[offset:offset + n_vol] = i
        offset += n_vol
    assert offset == n_t and (run_id >= 0).all()
    return cls, run_id


def dense(regs, weights, shape):
    out = np.zeros(shape)
    for (st, win), wgt in zip(regs, weights):
        if wgt != 0:
            out[st:st + len(win)] += wgt * win
    return out


def centred(meta, trials, kinds, mod):
    sel = meta.kind.isin(kinds).to_numpy()
    v = meta.merge(trials[['trial_idx', mod]], on='trial_idx', how='left')[mod].to_numpy(float)
    v = np.where(sel, v - v[sel].mean(), 0.)
    return v


def main(subject, bids_folder, rois, output_subdir, roots, hrf_table):
    from retsupp.modeling.fit_af_prf_cv_v2 import build_data_and_paradigm
    from retsupp.modeling.roi_hrf import load_table
    bids = Path(bids_folder)
    ftg.LADDER_ROOTS = tuple(bids / 'derivatives' / r for r in roots)
    ftg.HRF_TABLE = load_table(hrf_table)
    ftg.VOXELS, ftg.MIN_VOXELS, ftg.RT_MODULATOR = 'ladder', 0, 'zlogrt'
    sub = Subject(subject, bids_folder=bids)
    out_dir = bids / 'derivatives' / output_subdir / f'sub-{subject:02d}'
    out_dir.mkdir(parents=True, exist_ok=True)
    bold, paradigm, cond_ind, dyn_ind, tgt_ind, grid, _m, run_meta = build_data_and_paradigm(
        sub, resolution=50, grid_radius=5.0, item_shape='rectangle')
    paradigm, grid = np.asarray(paradigm), np.asarray(grid)
    trials, u, n_t = ftg.build_trials(sub)
    assert n_t == paradigm.shape[0]
    trials = ftg.add_rt_bins(trials)
    cls, run_id = frame_classes(sub, trials, n_t)
    n_runs = run_id.max() + 1
    print('frames: other / clean / prevHP', np.bincount(cls, minlength=3), flush=True)
    print('trials with the previous distractor at HP:', int(((trials.prev_dist_ch == trials.hp_ch)
                                                             & (trials.prev_dist_ch >= 0)).sum()), 'of', len(trials))
    data = (bold, paradigm, cond_ind, dyn_ind, grid, tgt_ind)
    for roi in rois:
        try:
            af, model, pars = ftg.load_ladder_fit(sub, roi, data)
        except ftg.NoFit as e:
            print('skip', roi, e, flush=True)
            continue
        vox = af['voxel_mask_indices']
        Y = bold[:, vox].astype(np.float64)
        beta = float(pars['item_scale'].iloc[0])
        par_s = paradigm * (1.0 + (beta - 1.0) * model._tf_item_mask.numpy())[np.newaxis, :]
        amp = pars['amplitude'].values.astype(np.float32)
        kern = ftg.voxel_kernels(model, pars, n_t, length=24)
        D, D_glob = ftg.ring_drives(model, pars, par_s, grid, float(pars['sigma_dyn'].iloc[0]))
        S = ftg.sustained_drives(model, pars, par_s, grid, float(pars['sigma_AF'].iloc[0]))
        hp_of_frame = np.argmax(cond_ind, 1)
        sus_hp = S[hp_of_frame, np.arange(n_t)]
        sus_lp = S.sum(0) - sus_hp
        gains = ['g_HP', 'g_LP', 'g_HP_dyn', 'g_LP_dyn', 'g_T_dyn']
        fit = {g: float(pars[g].iloc[0]) for g in gains}
        p00 = pars.copy()
        p00[gains] = 0.
        P00 = model.predict(parameters=p00).values.astype(np.float64)
        R = Y - P00
        # check: the sustained part of the fit is reproduced by the linear pieces
        pns = pars.copy()
        pns[['g_HP', 'g_LP']] = 0.
        sus_fit = model.predict(parameters=pars).values - model.predict(parameters=pns).values
        sus_lin = ftg.convolve_cols((fit['g_HP'] * sus_hp + fit['g_LP'] * sus_lp).astype(np.float32), kern, amp)
        err = float(np.abs(sus_lin - sus_fit).max() / max(np.abs(sus_fit).max(), 1e-12))
        x_ds = (.75 * sus_hp - .25 * sus_lp).astype(np.float32)
        cols = {'dS': ftg.convolve_cols(x_ds, kern, amp).astype(np.float64)}
        for c, name in ((1, 'dS_clean'), (2, 'dS_prevHP'), (0, 'dS_other')):
            cols[name] = ftg.convolve_cols(x_ds * (cls == c)[:, None], kern, amp).astype(np.float64)
        regs, meta = ftg.trial_regressors(trials, u, D, D_glob, kern, amp, hp_neutral=False, prev_target_neutral=True)
        kind = meta.kind.to_numpy()
        shape = Y.shape
        cols['T'] = dense(regs, (kind == 'T').astype(float), shape)
        cols['D'] = dense(regs, np.isin(kind, ['D_HP', 'D_LP']).astype(float), shape)
        cols['P'] = dense(regs, (kind == 'P').astype(float), shape)
        cols['Q'] = dense(regs, (kind == 'Q').astype(float), shape)
        cols['T_target_repeat'] = dense(regs, centred(meta, trials, ['T'], 'mod_target_repeat'), shape)
        cols['T_target_at_prev_dist'] = dense(regs, centred(meta, trials, ['T'], 'mod_target_at_prev_dist'), shape)
        cols['D_dist_repeat'] = dense(regs, centred(meta, trials, ['D_HP', 'D_LP'], 'mod_dist_repeat'), shape)
        out = dict(subject=subject, roi=roi, n_voxels=len(vox), sus_err=err, fit_dS=fit['g_HP'] - fit['g_LP'],
                   fit_T=fit['g_T_dyn'], fit_D=fit['g_HP_dyn'], frame_counts=np.bincount(cls, minlength=3))
        for dname, names in DESIGNS.items():
            X = np.stack([cols[n] for n in names])
            A = np.stack([np.einsum('ktv,ltv->kl', X[:, run_id == r], X[:, run_id == r]) for r in range(n_runs)])
            b = np.stack([np.einsum('ktv,tv->k', X[:, run_id == r], R[run_id == r]) for r in range(n_runs)])
            out[f'{dname}_A'], out[f'{dname}_b'], out[f'{dname}_names'] = A, b, np.array(names)
            g = np.linalg.solve(A.sum(0), b.sum(0))
            print(f'{roi} {dname}: ' + ', '.join(f'{n} {100 * v:+.2f}' for n, v in zip(names, g)), flush=True)
        print(f"{roi}: {len(vox)} voxels; sustained reconstruction error {err:.1e}; fit dS {100 * out['fit_dS']:+.2f}, "
              f"T {100 * fit['g_T_dyn']:+.2f}, D {100 * fit['g_HP_dyn']:+.2f}", flush=True)
        np.savez_compressed(out_dir / f'sub-{subject:02d}_roi-{roi}_history.npz', **out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--rois', nargs='+', default=ROIS)
    ap.add_argument('--output-subdir', default='history_ds_2026-12-01')
    ap.add_argument('--root', nargs='+', default=[REF])
    ap.add_argument('--hrf-table', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/paper_2026-11/roi_hrf_dog_final2.tsv')
    a = ap.parse_args()
    main(a.subject, a.bids_folder, a.rois, a.output_subdir, a.root, a.hrf_table)
