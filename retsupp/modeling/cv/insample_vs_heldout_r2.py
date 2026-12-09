"""In-sample (training-run) against held-out R² of the pRF cross-validation, same voxels.

For each subject × fold × ROI and pRF model, on the voxels whose cross-run reliability in the fold's training runs is
> 0 (the selection of Fig. 2d and of the model comparison table): the median and the 90th percentile over voxels of the
R² on the training runs (in-sample) and on the held-out runs. Models: m1-m6 of ``fit_prf_cv_roi`` (canonical or
per-voxel flexible HRF) and stage 3 of ``fit_prf_cv_roi_hrf_joint`` (one HRF per subject × ROI, tag final2) for the
DoG, DN and Gaussian pRFs, written as model ``dog_roihrf`` etc.

Run on the cluster (srun, a few minutes), plot or tabulate locally::

    python -m retsupp.modeling.cv.insample_vs_heldout_r2 --out notes/data/prf_cv_insample_vs_heldout_r2.tsv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS = range(3)


def summarise(t, keep, roi, **labels):
    rows = []
    for name in ['all', *pd.unique(roi[keep])]:
        k = keep & (np.ones_like(keep) if name == 'all' else roi == name)
        tr, te = t.r2_train.to_numpy()[k], t.r2_test.to_numpy()[k]
        rows.append(dict(**labels, roi=name, n_voxels=int(k.sum()),
                         train_median=np.nanmedian(tr), train_p90=np.nanpercentile(tr, 90),
                         test_median=np.nanmedian(te), test_p90=np.nanpercentile(te, 90)))
    return rows


def main(bids_folder, out, subjects):
    d = Path(bids_folder) / 'derivatives'
    rows = []
    for s in subjects:
        for f in FOLDS:
            stem = f'sub-{s:02d}_fold-{f}'
            rel_fn = d / 'prf_cv_roi_reliability' / f'sub-{s:02d}' / f'{stem}_reliability.tsv.gz'
            if not rel_fn.exists():
                continue
            rel = pd.read_csv(rel_fn, sep='\t').set_index('voxel_index')
            fns = {str(m): d / 'prf_cv_roi' / f'sub-{s:02d}' / f'{stem}_model-{m}_cvr2.tsv.gz' for m in range(1, 7)}
            fns |= {f'{fam}_roihrf': d / 'prf_cv_roi_jointhrf' / f'sub-{s:02d}' / f'{stem}_{fam}_final2_stage-3_cvr2.tsv.gz'
                    for fam in ('dog', 'dn', 'gauss')}
            for m, fn in fns.items():
                if not fn.exists():
                    continue
                t = pd.read_csv(fn, sep='\t')
                r = rel.reindex(t.voxel_index)
                keep = (r.reliability.to_numpy() > 0) & np.isfinite(t.r2_test.to_numpy())
                rows += summarise(t, keep, t.roi.astype(str).to_numpy(), subject=s, fold=f, model=m)
    pd.DataFrame(rows).to_csv(out, sep='\t', index=False)
    print(f'wrote {out} ({len(rows)} rows)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bids-folder', default='/shares/zne.uzh/gdehol/ds-retsupp')
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 31)))
    a = ap.parse_args()
    main(a.bids_folder, a.out, a.subjects)
