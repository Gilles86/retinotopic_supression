"""Figure: the basic pRF model fits well and shows the expected retinotopy.

a, b  Polar angle and eccentricity of the pRF centres on the inflated fsaverage
      surface (medial view, both hemispheres) for one example subject, shown
      where R^2 exceeds the threshold.
c     pRF size (sd) as a function of eccentricity per ROI (mean +- 95% CI over
      subjects of per-subject medians).
d     R^2 of the pRF fit per ROI (per-subject median, dots; mean, bar).

Model 4 (DoG with flexible HRF), mean-over-runs fit. Voxel table:
``notes/data/prf_coverage_summary.tsv`` (``plot_prf_coverage_per_roi.py``).

``python -m retsupp.visualize.paper.plot_prf_overview --subject 23``
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, plotting

REPO = Path(__file__).resolve().parents[3]
ROI_ORDER = ['V1', 'V2', 'V3', 'hV4', 'VO', 'LO', 'TO', 'V3AB', 'IPS',
             'SPL1', 'FEF']
FG = '#1F2933'
MUTED = '#9AA5B1'
R2_THR = 0.1
ECC_BINS = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])

mpl.rcParams.update({
    'font.family': 'Helvetica',
    'font.sans-serif': ['Helvetica', 'Helvetica Neue', 'TeX Gyre Heros', 'Arial'],
    'font.size': 7, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def load_surf(sub: int, bids: Path, desc: str, hemi: str) -> np.ndarray:
    p = (bids / f'derivatives/prf/model4/sub-{sub:02d}/'
         f'sub-{sub:02d}_desc-{desc}.optim.nilearn_space-fsaverage_hemi-{hemi}.func.gii')
    return nib.load(p).darrays[0].data.astype(float)


def surface_panel(fig, axes, sub, bids, what, cmap, vmin, vmax, fsavg):
    """Medial view of both hemispheres for ``what`` in {'theta', 'ecc'}."""
    for ax, hemi, h in zip(axes, ('L', 'R'), ('left', 'right')):
        data = load_surf(sub, bids, what, hemi)
        r2 = load_surf(sub, bids, 'r2', hemi)
        data = np.where(r2 > R2_THR, data, np.nan)
        plotting.plot_surf(
            fsavg[f'infl_{h}'], surf_map=data, bg_map=fsavg[f'sulc_{h}'],
            hemi=h, view='medial', cmap=cmap, vmin=vmin, vmax=vmax,
            colorbar=False, axes=ax, figure=fig, darkness=0.6,
            bg_on_data=False)


def colorbar(fig, ax_pos, cmap, vmin, vmax, label, ticks, ticklabels=None):
    cax = fig.add_axes(ax_pos)
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_ticks(ticks)
    if ticklabels:
        cb.set_ticklabels(ticklabels)
    cb.set_label(label, labelpad=1)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.6)


def size_vs_ecc(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df['r2'] > R2_THR)].copy()
    d['ecc'] = np.hypot(d['x'], d['y'])
    d = d[d['ecc'] < ECC_BINS[-1]]
    d['bin'] = pd.cut(d['ecc'], ECC_BINS, labels=0.5 * (ECC_BINS[1:] + ECC_BINS[:-1]))
    g = (d.groupby(['roi', 'subject', 'bin'], observed=True)['sd'].median()
         .rename('sd').reset_index())
    g['bin'] = g['bin'].astype(float)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--subject', type=int, default=23)
    ap.add_argument('--bids', type=Path, default=Path('/data/ds-retsupp'))
    ap.add_argument('--tsv', type=Path, default=REPO / 'notes/data/prf_coverage_summary.tsv')
    ap.add_argument('--out', type=Path, default=REPO / 'notes/figures/paper/prf_overview')
    a = ap.parse_args()

    df = pd.read_csv(a.tsv, sep='\t')
    fsavg = datasets.fetch_surf_fsaverage('fsaverage')
    cols = dict(zip(ROI_ORDER, plt.cm.viridis(np.linspace(0, 0.92, len(ROI_ORDER)))))

    fig = plt.figure(figsize=(7.25, 4.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1], hspace=0.55, wspace=0.55,
                          left=0.07, right=0.99, top=0.93, bottom=0.1)

    # a, b: surface maps.
    top_a = gs[0, :2].subgridspec(1, 2, wspace=-0.15)
    top_b = gs[0, 2:].subgridspec(1, 2, wspace=-0.15)
    ax_a = [fig.add_subplot(top_a[0, i], projection='3d') for i in range(2)]
    ax_b = [fig.add_subplot(top_b[0, i], projection='3d') for i in range(2)]
    surface_panel(fig, ax_a, a.subject, a.bids, 'theta', 'hsv', -np.pi, np.pi, fsavg)
    surface_panel(fig, ax_b, a.subject, a.bids, 'ecc', 'viridis_r', 0, 3.5, fsavg)
    fig.canvas.draw()
    for axes, title in ((ax_a, 'Polar angle'), (ax_b, 'Eccentricity')):
        x0 = axes[0].get_position().x0
        x1 = axes[1].get_position().x1
        fig.text((x0 + x1) / 2, 0.955, title, ha='center', fontsize=8)
    pa = ax_a[0].get_position()
    pb = ax_b[0].get_position()
    wa = ax_a[1].get_position().x1 - pa.x0
    wb = ax_b[1].get_position().x1 - pb.x0
    colorbar(fig, [pa.x0 + 0.25 * wa, pa.y0 - 0.03, 0.5 * wa, 0.015], 'hsv', -np.pi,
             np.pi, 'Angle from right horizontal meridian', [-np.pi, 0, np.pi],
             ['−180°', '0°', '180°'])
    colorbar(fig, [pb.x0 + 0.25 * wb, pb.y0 - 0.03, 0.5 * wb, 0.015], 'viridis_r', 0,
             3.5, 'Eccentricity (°)', [0, 1, 2, 3])
    for ax, letter in ((ax_a[0], 'a'), (ax_b[0], 'b')):
        fig.text(ax.get_position().x0 - 0.02, 0.965, letter, fontsize=9,
                 fontweight='bold', va='bottom', ha='right')
    fig.text(0.5, 0.995, f'Example subject (sub-{a.subject:02d}), R² > {R2_THR}',
             ha='center', va='top', fontsize=6.5, color=MUTED)

    # c: size vs eccentricity.
    ax = fig.add_subplot(gs[1, :2])
    g = size_vs_ecc(df)
    for roi in ROI_ORDER:
        d = g[g['roi'] == roi]
        s = d.groupby('bin')['sd'].agg(['mean', 'sem', 'count'])
        s = s[s['count'] >= 5]
        ax.plot(s.index, s['mean'], color=cols[roi], lw=1.2, label=roi)
        ax.fill_between(s.index, s['mean'] - 1.96 * s['sem'],
                        s['mean'] + 1.96 * s['sem'], color=cols[roi], alpha=0.12, lw=0)
    ax.set_xlabel('Eccentricity (°)')
    ax.set_ylabel('pRF size, sd (°)')
    ax.legend(ncol=2, frameon=False, fontsize=6, loc='upper left', handlelength=1,
              columnspacing=0.8, labelspacing=0.2)
    ax.text(-0.14, 1.06, 'c', transform=ax.transAxes, fontsize=9, fontweight='bold')

    # d: R^2 per ROI.
    ax = fig.add_subplot(gs[1, 2:])
    sub_med = df.groupby(['roi', 'subject'])['r2'].median().reset_index()
    rng = np.random.default_rng(0)
    for i, roi in enumerate(ROI_ORDER):
        v = sub_med.loc[sub_med['roi'] == roi, 'r2'].to_numpy()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=6, color=cols[roi],
                   alpha=0.7, lw=0)
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color=FG, lw=1.2)
    ax.set_xticks(range(len(ROI_ORDER)))
    ax.set_xticklabels(ROI_ORDER, rotation=90)
    ax.set_ylabel('R² (per-subject median)')
    ax.text(-0.14, 1.06, 'd', transform=ax.transAxes, fontsize=9, fontweight='bold')

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix('.pdf'))
    fig.savefig(a.out.with_suffix('.png'))
    print(f'Saved {a.out}.pdf/.png')


if __name__ == '__main__':
    main()
