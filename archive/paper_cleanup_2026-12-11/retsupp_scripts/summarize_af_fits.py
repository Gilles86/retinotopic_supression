"""Cross-model AF-fit summary.

Walks every ``derivatives/af_prf_joint*`` directory under the chosen BIDS
folder, reads each per-(subject, ROI) ``*-af-prf-fit.pkl``, and produces
one row per fit with:

  * subject, roi
  * model variant tag (the deriv directory name, normalised)
  * voxel encoder kind (Gaussian | DoG | DivNorm)
  * with_target / shared_target_sigma / with_repeat_split flags
  * all shared_pars (sigma_AF, g_HP, g_LP, sigma_dyn, g_HP_dyn,
    g_LP_dyn, g_T_dyn, sigma_T_dyn, g_HP_dyn_repeat, g_LP_dyn_repeat)
  * r2_mean, r2_median, n_voxels
  * mtime of the fit file (epoch)

Pivots and basic ROI/model summaries are printed; the long-format TSV is
written to ``notes/data/af_fits_all.tsv``.

Usage::

    python -m retsupp.visualize.paper.summarize_af_fits \\
        --bids-folder /data/ds-retsupp \\
        --out notes/data/af_fits_all.tsv
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

PARSE_RE = re.compile(r"sub-(\d+)_roi-([^_]+)_mode-")
SHARED_KEYS = [
    'sigma_AF', 'g_HP', 'g_LP',
    'sigma_dyn', 'g_HP_dyn', 'g_LP_dyn',
    'g_T_dyn', 'sigma_T_dyn',
    'g_HP_dyn_repeat', 'g_LP_dyn_repeat',
]


def collect(deriv_root: Path) -> pd.DataFrame:
    af_dirs = sorted(deriv_root.glob('af_prf_joint*'))
    rows = []
    for d in af_dirs:
        variant = d.name
        for f in sorted(glob.glob(str(d / 'sub-*/sub-*-af-prf-fit.pkl'))):
            m = PARSE_RE.search(os.path.basename(f))
            if not m:
                continue
            sub = int(m.group(1))
            roi = m.group(2)
            try:
                with open(f, 'rb') as fh:
                    d_pkl = pickle.load(fh)
            except Exception:
                continue
            sh = d_pkl.get('shared_pars', {})
            sigma_AF = float(sh.get('sigma_AF', np.nan))
            if not np.isfinite(sigma_AF):
                # skip broken fits (NaN sigma_AF means GD collapsed)
                continue
            r2 = np.asarray(d_pkl.get('r2', []))
            row = dict(
                subject=sub, roi=roi, variant=variant,
                voxel_kernel=d_pkl.get('voxel_kernel', 'unknown'),
                with_target=bool(d_pkl.get('with_target', False)),
                shared_target_sigma=bool(
                    d_pkl.get('shared_target_sigma', False)),
                with_repeat_split=bool(d_pkl.get('with_repeat_split', False)),
                model_version=d_pkl.get('model_version', ''),
                resolution=int(d_pkl.get('resolution', 0)),
                n_voxels=len(d_pkl.get('fit_pars', [])),
                r2_mean=float(np.nanmean(r2)) if r2.size else np.nan,
                r2_median=float(np.nanmedian(r2)) if r2.size else np.nan,
                mtime=os.path.getmtime(f),
            )
            for k in SHARED_KEYS:
                row[k] = float(sh.get(k, np.nan))
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df['g_HP_minus_g_LP_static'] = df['g_HP'] - df['g_LP']
    df['g_HP_minus_g_LP_dyn'] = df['g_HP_dyn'] - df['g_LP_dyn']
    df['sigma_dyn_minus_static'] = df['sigma_dyn'] - df['sigma_AF']
    return df


def print_summaries(df: pd.DataFrame) -> None:
    print(f"\nTotal valid fits: {len(df):,}")
    print(f"Unique subjects: {df['subject'].nunique()}, "
          f"ROIs: {df['roi'].nunique()}, "
          f"variants: {df['variant'].nunique()}")
    print("\nFits per variant (rows: variant, cols: ROI):")
    pivot = (df.pivot_table(index='variant', columns='roi',
                             values='subject', aggfunc='count',
                             fill_value=0))
    with pd.option_context('display.max_columns', None,
                           'display.width', 160):
        print(pivot)
    print("\nMean r² per variant (across all fits in that variant):")
    print(df.groupby('variant')['r2_mean'].agg(['mean', 'median',
                                                 'count']).round(3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bids-folder', default='/data/ds-retsupp')
    p.add_argument('--out', default='notes/data/af_fits_all.tsv')
    a = p.parse_args()
    deriv = Path(a.bids_folder) / 'derivatives'
    df = collect(deriv)
    if df.empty:
        raise SystemExit(f"No AF fits found under {deriv}/af_prf_joint*")
    out = Path(a.out)
    if not out.is_absolute():
        out = Path(__file__).resolve().parents[3] / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep='\t', index=False)
    print_summaries(df)
    print(f"\nWrote {out}")


if __name__ == '__main__':
    main()
