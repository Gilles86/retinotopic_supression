"""One well-fitted early-visual voxel: BOLD time course and pRF prediction over one held-out run.

pRF: the difference-of-Gaussians pRF with one HRF per subject × area (the pRF of the gain-field fits), fitted on the
training runs of each cross-validation fold (``cv/fit_prf_cv_roi_hrf_joint``, family dog, tag final2, stage 3).
Voxel: among the V1 and V2 voxels with cross-run reliability > 0 in every fold, the one with the highest held-out R²
averaged over the three folds. Run: the first run held out in fold ``--fold``; the prediction comes from that fold's
fit, which never saw the run.

    # cluster (srun), writes a small npz
    python -m retsupp.visualize.paper.example_voxel_timecourse compute 3 --out notes/data/example_voxel_sub-03.npz
    # local
    python -m retsupp.visualize.paper.example_voxel_timecourse plot --npz notes/data/example_voxel_sub-03.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TR = 1.6


def cmd_compute(a):
    from nilearn import maskers
    from retsupp.modeling.cv.fit_prf_cv import load_runs, make_fold_assignments
    from retsupp.modeling.cv.fit_prf_cv_roi_hrf_joint import FAMILY, flex_factory, r2
    from retsupp.modeling.fit_prf import MODEL_CFG
    from retsupp.utils.data import Subject

    s = a.subject
    deriv = Path(a.bids_folder) / 'derivatives'
    d = deriv / 'prf_cv_roi_jointhrf' / f'sub-{s:02d}'
    cv = [pd.read_csv(d / f'sub-{s:02d}_fold-{k}_dog_final2_stage-3_cvr2.tsv.gz', sep='\t') for k in range(3)]
    rel = [pd.read_csv(deriv / 'prf_cv_roi_reliability' / f'sub-{s:02d}' / f'sub-{s:02d}_fold-{k}_reliability.tsv.gz',
                       sep='\t').set_index('voxel_index').reliability for k in range(3)]
    t = cv[0][['voxel_index', 'roi']].copy()
    for k in range(3):
        assert np.array_equal(cv[k].voxel_index, t.voxel_index)
        t[f'test{k}'], t[f'train{k}'] = cv[k].r2_test.to_numpy(), cv[k].r2_train.to_numpy()
        t[f'rel{k}'] = rel[k].reindex(t.voxel_index).to_numpy()
    ok = t.roi.isin(['V1', 'V2']) & (t[[f'rel{k}' for k in range(3)]] > 0).all(1)
    t['test_mean'] = t[[f'test{k}' for k in range(3)]].mean(1)
    row = t[ok].sort_values('test_mean', ascending=False).iloc[0]
    i = int(row.name)                                     # position in the fold tables = row of the pars pickles
    k = a.fold
    sub = Subject(s, Path(a.bids_folder))
    run = sorted(make_fold_assignments(sub)[k])[0]
    masker = maskers.NiftiMasker(mask_img=sub.get_bold_mask(session=1, run=sub.get_runs(1)[0]))
    masker.fit()
    bold, par, grid = load_runs(sub, masker, 50, 'full', [run])
    y = bold[:, int(row.voxel_index)]
    pars = pd.read_pickle(d / f'sub-{s:02d}_fold-{k}_dog_final2_stage-3_pars.pkl.gz').reset_index(drop=True)
    model = flex_factory(MODEL_CFG[FAMILY['dog'][1]], grid, .2, 2., .1)(y[:, None], par)
    labels = list(model.parameter_labels)
    pred = np.asarray(model.predict(parameters=pars.iloc[[i]][labels].reset_index(drop=True))).ravel()
    r2_run = float(r2(y[:, None], pred[:, None])[0])
    meta = dict(subject=s, voxel_index=int(row.voxel_index), roi=row.roi, fold=k, session=int(run[0]), run=int(run[1]),
                r2_train=float(row[f'train{k}']), r2_test=float(row[f'test{k}']), r2_test_mean_folds=float(row.test_mean),
                r2_this_run=r2_run, **{p: float(pars.iloc[i][p]) for p in labels})
    np.savez(a.out, bold=y, pred=pred, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))


def cmd_plot(a):
    import matplotlib.pyplot as plt
    from retsupp.visualize.paper.paper_style import FG, offset_spines, save
    PRF = '#00796B'   # teal, as the DoG pRF in Fig. 2
    z = np.load(a.npz)
    m = json.loads(str(z['meta']))
    y, p = z['bold'], z['pred']
    t = np.arange(len(y)) * TR
    fig, ax = plt.subplots(figsize=(7.0, 1.9))
    ax.plot(t, y, color=FG, lw=.7, label='BOLD (cleaned)')
    ax.plot(t, p, color=PRF, lw=1.3, label='pRF prediction (held-out run)')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('BOLD (% signal change)')
    ax.set_xlim(0, t[-1])
    ax.legend(frameon=False, fontsize=6.5, loc='upper right', ncol=2)
    ax.set_title(f"Sub-{m['subject']:02d}, {m['roi']} voxel {m['voxel_index']}, session {m['session']} run {m['run']}: "
                 f"R² this run {m['r2_this_run']:.2f}; fold {m['fold']}: in-sample {m['r2_train']:.2f}, "
                 f"held-out {m['r2_test']:.2f}", fontsize=7, loc='left')
    offset_spines(ax)
    fig.tight_layout()
    legend = (f"**Supplementary Figure S. One voxel's time course and its pRF prediction.** Participant sub-{m['subject']:02d}, "
              f"one {m['roi']} voxel (BOLD-mask index {m['voxel_index']}; among the V1 and V2 voxels with cross-run "
              f"reliability > 0 in every fold, the one with the highest held-out R² averaged over the three folds). Black, "
              f"the cleaned BOLD signal over one full run (session {m['session']}, run {m['run']}, {len(y)} volumes, TR 1.6 s); "
              f"teal, the prediction of the difference-of-Gaussians pRF with one HRF per participant × area (the pRF used "
              f"for the gain fields; stimulus: the mapping bar and the eight search items), fitted on the training runs of "
              f"cross-validation fold {m['fold']}, in which this run was held out. R² on this run {m['r2_this_run']:.2f}; "
              f"over the fold's training runs (in-sample) {m['r2_train']:.2f}, over its held-out runs {m['r2_test']:.2f} "
              f"(mean held-out R² over the three folds {m['r2_test_mean_folds']:.2f}). A selected, well-fitted voxel, "
              f"not a typical one.")
    save(fig, a.name, legend)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('compute')
    p.add_argument('subject', type=int)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    p.add_argument('--out', required=True)
    p = sp.add_parser('plot')
    p.add_argument('--npz', required=True)
    p.add_argument('--name', default='figS_example_voxel_timecourse_sub-03')
    a = ap.parse_args()
    {'compute': cmd_compute, 'plot': cmd_plot}[a.cmd](a)
