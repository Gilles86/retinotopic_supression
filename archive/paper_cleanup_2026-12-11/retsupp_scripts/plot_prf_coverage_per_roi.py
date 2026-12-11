"""Per-ROI PRF coverage / R² / parameter summary, across all subjects.

Produces `notes/figures/prf_coverage_per_roi.pdf` with multiple pages:
  1. Voxel counts at increasing R² thresholds, per ROI per subject.
  2. R² distributions per ROI (across-subject violins).
  3. PRF size (sd), eccentricity, and amplitude — per-ROI distributions.
  4. Visual-field coverage examples: PRF centers (x, y) for 4 example
     subjects, one panel per ROI, colored by R².

Includes the 8 retinotopic ROIs (Benson) plus the Wang-only ROIs
(IPS combined, SPL1, FEF).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from nilearn import image

from retsupp.utils.data import Subject

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'notes' / 'figures' / 'prf_coverage_per_roi.pdf'
TSV = REPO / 'notes' / 'data' / 'prf_coverage_summary.tsv'

ROI_BENSON = ['V1', 'V2', 'V3', 'V3AB', 'hV4', 'LO', 'TO', 'VO']
ROI_WANG = ['IPS', 'SPL1', 'FEF']
ROI_ORDER = ROI_BENSON + ROI_WANG
SUBJECTS = list(range(1, 31))
EXAMPLE_SUBJECTS = [2, 18, 28, 30]
R2_THRS = [0.05, 0.10, 0.20]


def load_one_subject(s, model=4):
    """Return list of (roi, x, y, sd, amplitude, r2) per voxel."""
    sub = Subject(s, '/data/ds-retsupp')
    try:
        prf = sub.get_prf_parameters_volume(model=model, return_images=True)
    except Exception as e:
        print(f'  sub-{s:02d}: PRF unavailable ({e})')
        return None
    rows = []
    for roi in ROI_ORDER:
        try:
            mask_img = sub.get_retinotopic_roi(roi=roi, bold_space=True)
        except Exception as e:
            continue
        m = mask_img.get_fdata().astype(bool)
        out = {}
        for par in ['x', 'y', 'sd', 'amplitude', 'r2']:
            if par not in prf.index:
                continue
            par_img = image.resample_to_img(
                prf[par], target_img=mask_img,
                interpolation='linear',
                force_resample=True, copy_header=True,
            )
            out[par] = par_img.get_fdata()[m]
        n = len(out.get('r2', []))
        if n == 0:
            continue
        for i in range(n):
            rows.append({
                'subject': s, 'roi': roi,
                'x': float(out['x'][i]) if 'x' in out else np.nan,
                'y': float(out['y'][i]) if 'y' in out else np.nan,
                'sd': float(out['sd'][i]) if 'sd' in out else np.nan,
                'amplitude': float(out['amplitude'][i]) if 'amplitude' in out else np.nan,
                'r2': float(out['r2'][i]),
            })
    return pd.DataFrame(rows) if rows else None


def main():
    print('Loading per-subject PRF voxels...')
    dfs = []
    for s in SUBJECTS:
        d = load_one_subject(s)
        if d is not None and len(d) > 0:
            dfs.append(d)
            print(f'  sub-{s:02d}: {len(d)} voxels across ROIs')
    df = pd.concat(dfs, ignore_index=True)
    n_sub = df.subject.nunique()
    print(f'\nTotal: n_subjects={n_sub}, n_voxels={len(df)}')

    TSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TSV, sep='\t', index=False)
    print(f'wrote {TSV}')

    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT) as pdf:
        # ---------- Page 1: voxel counts at R² thresholds ----------
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
        for ax, thr in zip(axes, R2_THRS):
            counts = (df[df['r2'] > thr]
                      .groupby(['subject', 'roi']).size().unstack(fill_value=0)
                      .reindex(columns=ROI_ORDER, fill_value=0))
            for i, roi in enumerate(ROI_ORDER):
                vals = counts[roi].values
                xs = np.full(len(vals), i)
                color = 'C0' if roi in ROI_BENSON else 'C3'
                ax.scatter(xs, vals, color=color, alpha=0.5, s=20,
                           edgecolor='k', linewidth=0.3)
                ax.scatter([i], [np.median(vals)], marker='_', s=300,
                           color='k', lw=2.5, zorder=10)
            ax.set_xticks(range(len(ROI_ORDER)))
            ax.set_xticklabels(ROI_ORDER, rotation=30, fontsize=9)
            ax.set_title(f'voxels with r² > {thr}')
            ax.set_ylabel('voxels per subject')
            ax.grid(alpha=0.2, axis='y')
            ax.scatter([], [], color='C0', label='Benson', s=20,
                       edgecolor='k', linewidth=0.3)
            ax.scatter([], [], color='C3', label='Wang', s=20,
                       edgecolor='k', linewidth=0.3)
            ax.legend(loc='upper right', fontsize=8)
        fig.suptitle(
            f'PRF voxel counts at R² thresholds  (n_subjects={n_sub})',
            fontsize=12, weight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        pdf.savefig(fig); plt.close(fig)

        # ---------- Page 2: R² distributions per ROI ----------
        fig, ax = plt.subplots(figsize=(13, 5.5))
        per_sub_med_r2 = (df.groupby(['subject', 'roi'])['r2'].median()
                          .unstack().reindex(columns=ROI_ORDER))
        for i, roi in enumerate(ROI_ORDER):
            vals = per_sub_med_r2[roi].dropna().values
            xs = np.full(len(vals), i)
            color = 'C0' if roi in ROI_BENSON else 'C3'
            ax.scatter(xs, vals, color=color, alpha=0.5, s=24,
                       edgecolor='k', linewidth=0.3)
            ax.scatter([i], [np.median(vals)], marker='_', s=350,
                       color='k', lw=2.5, zorder=10)
            ax.text(i, max(vals) * 1.05 if len(vals) else 0.05,
                    f'med={np.median(vals):.3f}',
                    ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(ROI_ORDER)))
        ax.set_xticklabels(ROI_ORDER, rotation=20)
        ax.set_ylabel('per-subject median PRF R²')
        ax.set_title('R² across ROIs (one point per subject)')
        ax.grid(alpha=0.2, axis='y')
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---------- Page 3: PRF parameters (sd, eccentricity, amplitude) ----------
        df['eccen'] = np.sqrt(df['x']**2 + df['y']**2)
        # Restrict to "good" voxels for parameter summaries
        good = df[df['r2'] > 0.10].copy()
        per_sub_sd = good.groupby(['subject','roi'])['sd'].median().unstack().reindex(columns=ROI_ORDER)
        per_sub_ecc = good.groupby(['subject','roi'])['eccen'].median().unstack().reindex(columns=ROI_ORDER)
        per_sub_amp = good.groupby(['subject','roi'])['amplitude'].median().unstack().reindex(columns=ROI_ORDER)
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
        for ax, data, ylabel in zip(axes,
                                      [per_sub_sd, per_sub_ecc, per_sub_amp],
                                      ['PRF σ (deg)',
                                       'PRF eccentricity (deg)',
                                       'PRF amplitude']):
            for i, roi in enumerate(ROI_ORDER):
                v = data[roi].dropna().values
                color = 'C0' if roi in ROI_BENSON else 'C3'
                ax.scatter(np.full(len(v), i), v, color=color, alpha=0.5,
                           s=22, edgecolor='k', linewidth=0.3)
                if len(v):
                    ax.scatter([i], [np.median(v)], marker='_', s=350,
                               color='k', lw=2.5, zorder=10)
            ax.set_xticks(range(len(ROI_ORDER)))
            ax.set_xticklabels(ROI_ORDER, rotation=30, fontsize=9)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2, axis='y')
        fig.suptitle('PRF parameters per ROI (median across r² > 0.10 voxels per subject)',
                      fontsize=12, weight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        pdf.savefig(fig); plt.close(fig)

        # ---------- Page 4: Field coverage examples ----------
        for s in EXAMPLE_SUBJECTS:
            sub = df[(df.subject == s) & (df['r2'] > 0.05)]
            if len(sub) == 0: continue
            fig, axes = plt.subplots(2, 6, figsize=(17, 6))
            for ax, roi in zip(axes.flat, ROI_ORDER + ['']*(12-len(ROI_ORDER))):
                if roi == '':
                    ax.axis('off'); continue
                sr = sub[sub.roi == roi]
                if len(sr) == 0:
                    ax.text(0.5, 0.5, 'no voxels', ha='center', va='center',
                            transform=ax.transAxes)
                    ax.set_title(roi); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
                    ax.set_aspect('equal'); continue
                # PRF disks: center (x, y), size = sd (capped at 4°)
                for _, vox in sr.iterrows():
                    sd = min(vox['sd'], 4.0)
                    c = plt.cm.viridis(min(vox['r2'] / 0.5, 1.0))
                    ax.add_patch(Circle((vox['x'], vox['y']), sd,
                                         fill=False, edgecolor=c, lw=0.5,
                                         alpha=0.4))
                ax.add_patch(Circle((0, 0), 4.0, fill=False,
                                     edgecolor='gray', lw=1.0, ls='--',
                                     alpha=0.6))
                ax.scatter([0], [0], color='black', marker='+', s=40)
                ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_aspect('equal')
                ax.set_title(f'{roi} (n={len(sr)})', fontsize=10)
                ax.grid(alpha=0.15)
            fig.suptitle(f'sub-{s:02d}  PRF coverage (r²>0.05)  '
                         f'colored by r² (yellow=high)',
                          fontsize=12, weight='bold')
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            pdf.savefig(fig); plt.close(fig)

    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
