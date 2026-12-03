"""Is the DN pool tilt (``dn_pool_field``) recoverable? Simulate with a known κ or κ_T, refit, one scenario per call.

Per subject x ROI, from the zero-sum joint DN fit (pRFs, per-ROI HRF, widths, item weight): truth = that fit with the
gains replaced by group values (``TRUTH``; sustained scenarios at 1x and 4x dS) and the tilt at −1, 0 or +1; noise = the
fit's residual, phase-randomised per run (the same noise for every scenario of a cell); refit by joint LM from the real
fit's pRFs and gains with the tilt at 0, +1 and −1, lowest SSE kept (as the ladder does), plus the model without tilt.
The simulated data are otherwise the DN model's own: this tests identifiability, not model misfit.

    python -m retsupp.modeling.recover_dn_pool_field 3 --roi V1 --scenario 0
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from retsupp.modeling.dn_attention_field import DNDynamicAttentionFieldPRF2D
from retsupp.modeling.dn_pool_field import KAPPA_NAME, KAPPA_T_NAME, DNPoolField
from retsupp.modeling.fit_af_prf_cv_v2 import build_data_and_paradigm, fixed_pars_for, get_ring_positions, shared_pars_for
from retsupp.modeling.fit_baseline_terms import phase_randomise
from retsupp.modeling.fit_cv_ladder_nested import raw_bounds, sign_pattern_of, zs_bounds
from retsupp.modeling.joint_lm import polish_lm
from retsupp.modeling.roi_hrf import hrf_model as roi_hrf_model, load_table as load_hrf_table
from retsupp.utils.data import Subject

ROOT = 'af_prf_cv_ladder_nested_full_bounded_maxsd20_dn_reliable_roihrf_zs_lm'
MODEL = 'm5_TDS_dS_zs'
TRUTH = dict(dS=-.08, target=.85, distractor=.28)   # about the group medians of the DN fits (gain_meta_zs_dn_2026-11-26)
SCENARIOS = [(KAPPA_NAME, k, f) for f in (1, 4) for k in (-1., 0., 1.)] + [(KAPPA_T_NAME, k, 1) for k in (-1., 0., 1.)]


def main(subject, roi, scenario, bids_folder, output_subdir, hrf_table, max_iter, ftol, seed):
    deriv = Path(bids_folder) / 'derivatives'
    out = deriv / output_subdir / f'sub-{subject:02d}' / f'sub-{subject:02d}_roi-{roi}_scenario-{scenario}.json'
    if out.exists():
        print('done', out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tilt, kappa, factor = SCENARIOS[scenario]
    pkl = deriv / ROOT / MODEL / f'sub-{subject:02d}' / f'sub-{subject:02d}_roi-{roi}_cv-fits.pkl'
    with open(pkl, 'rb') as f:
        fit = pickle.load(f)
    ids = np.asarray(fit['voxel_ids'])
    sub = Subject(subject, bids_folder=Path(bids_folder))
    bold, paradigm, ci, di, ti, grid, _m, run_meta = build_data_and_paradigm(sub, resolution=50, grid_radius=5.0,
                                                                            item_shape='rectangle')
    sp = sign_pattern_of(MODEL)
    kw = dict(grid_coordinates=grid, paradigm=paradigm, hrf_model=roi_hrf_model(sub, roi, load_hrf_table(hrf_table)),
              condition_indicator=ci, dynamic_indicator=di, target_indicator=ti, ring_positions=get_ring_positions(),
              sign_pattern=sp, item_scale_mode='free')
    parent, model = DNDynamicAttentionFieldPRF2D(**kw), DNPoolField(free=tilt, **kw)
    labels = list(model.parameter_labels)
    base = fit['fit_pars_per_fold'][0].reset_index(drop=True).reindex(columns=labels).astype(np.float32)
    base[[KAPPA_NAME, KAPPA_T_NAME]] = 0.
    Y = bold[:, ids].astype(np.float64)

    def pred(m, p):
        return np.asarray(m.predict(paradigm=paradigm, parameters=p.reindex(columns=list(m.parameter_labels))), dtype=np.float64)
    P = pred(parent, base)
    dev = np.abs(pred(model, base) - P).max()
    assert dev <= 1e-4 * max(1, np.abs(P).max()), f'tilt 0 differs from the parent: {dev}'
    r2 = 1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    print(f'sub-{subject:02d} {roi}: {len(ids)} voxels, median train R2 {np.median(r2):.3f}', flush=True)
    truth = base.copy()
    ds = factor * TRUTH['dS']
    truth['g_HP'], truth['g_LP'], truth['g_T_dyn'] = .75 * ds, -.25 * ds, TRUTH['target']
    truth['g_HP_dyn'] = truth['g_LP_dyn'] = TRUTH['distractor']
    truth[tilt] = kappa
    Ysim = pred(model, truth) + phase_randomise(Y - P, run_meta, np.random.default_rng(seed + 1000 * subject))
    shared = shared_pars_for(sp, 'free')
    fixed = fixed_pars_for(sp, 'free') or []
    zb = zs_bounds()
    sh = [p for p in shared if p != 'sigma_T_dyn']

    def refit(m, start, extra):
        lab = list(m.parameter_labels)
        free = sh + extra
        pv = [p for p in lab if p not in shared and p not in fixed and p not in (KAPPA_NAME, KAPPA_T_NAME)]
        init = start.reindex(columns=lab)
        p, i = polish_lm(m, Ysim, paradigm, init.copy(), free, pv, bounds=raw_bounds(m, init, free, bounds=zb),
                         max_iter=max_iter, ftol=ftol, fix=('zerosum', None))
        q = p.iloc[0]
        return dict(sse=i['sse_final'], nit=i['nit'], reason=i['reason'], seconds=i['seconds'],
                    dS=float(q.g_HP - q.g_LP), target=float(q.g_T_dyn), distractor=float(q.g_HP_dyn), sigma_AF=float(q.sigma_AF),
                    sigma_dyn=float(q.sigma_dyn), item_scale=float(q.item_scale), tilt=float(q[tilt]) if extra else 0.)
    t0 = time.time()
    fits = {'none': refit(parent, base, [])}
    for s in (0., 1., -1.):
        b = base.copy()
        b[tilt] = s
        fits[f'start{s:+.0f}'] = refit(model, b, [tilt])
        print(s, fits[f'start{s:+.0f}'], flush=True)
    best = min((k for k in fits if k != 'none'), key=lambda k: fits[k]['sse'])
    truth0 = truth.iloc[0]
    rec = dict(subject=subject, roi=roi, scenario=scenario, tilt=tilt, true=kappa, factor=factor, n_voxels=len(ids),
               median_r2=float(np.median(r2)), best=best, fits=fits, sse_truth=float(((Ysim - pred(model, truth)) ** 2).sum()),
               true_dS=ds, true_target=TRUTH['target'], true_distractor=TRUTH['distractor'],
               true_sigma_AF=float(truth0.sigma_AF), true_sigma_dyn=float(truth0.sigma_dyn), seconds=time.time() - t0)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec))
    tmp.rename(out)
    print(f'{tilt} true {kappa:+.0f} (x{factor}): {fits[best]["tilt"]:+.2f} from {best}, {rec["seconds"]:.0f} s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--roi', required=True)
    ap.add_argument('--scenario', type=int, required=True)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--output-subdir', default='recover_dn_pool_field_2026-12-03')
    ap.add_argument('--hrf-table', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/paper_2026-11/roi_hrf_dn_final2.tsv')
    ap.add_argument('--max-iter', type=int, default=300)
    ap.add_argument('--ftol', type=float, default=1e-10)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    main(a.subject, a.roi, a.scenario, a.bids_folder, a.output_subdir, a.hrf_table, a.max_iter, a.ftol, a.seed)
