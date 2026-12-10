"""Relations between the gains (update 21): split-half scatter panels and the supplementary figure.

Per participant × area, two points: the x gain from the odd runs against the y gain from the even runs, and vice
versa (``y_odd`` / ``y_even`` of the joint zero-sum fit's per-run least-squares solution, gain_meta_zs estimates.tsv),
so that the estimation errors of the two gains are independent. On top, small: the area-level posterior means with
95% HDIs of the hierarchical model (bayes.tsv, Student-t, level area), as in Fig. 5b, c.

    ~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.gain_relations
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SRC = {'dog': Path('notes/data/gain_meta_zs_dog_2026-11-25'), 'dn': Path('notes/data/gain_meta_zs_dn_2026-11-26')}
COR = Path('notes/data/gain_correlations_2026-12-10')
LABEL = {'target': 'Target gain (%)', 'distractor': 'Distractor gain (%)', 'dS': 'HP − LP gain, dS (pp)'}
LIMS = {'dog': {'target': (-40, 120), 'distractor': (-30, 50), 'dS': (-30, 20)},
        'dn': {'target': (-60, 200), 'distractor': (-40, 70), 'dS': (-40, 25)}}


def load(fam):
    d = pd.read_csv(SRC[fam] / 'estimates.tsv', sep='\t')
    d = d[~d.subject.isin([1, 2])]
    w = d.pivot_table(index=['roi', 'subject'], columns='term', values=['y_odd', 'y_even']).dropna()
    b = pd.read_csv(SRC[fam] / 'bayes.tsv', sep='\t')
    b = b[(b.variant == 't') & (b.level == 'area')].set_index(['question', 'unit'])
    return w, b


def relation_panel(ax, fam, x, y, dot_s=4.0, mean_ms=3.2, lims=None):
    """Split-half dots coloured by area, area-level posterior means (small) with 95% HDIs, zero on both axes."""
    from retsupp.visualize.paper.paper_style import ROI_COLORS, ROI_ORDER
    w, b = load(fam)
    xl, yl = lims or (LIMS[fam][x], LIMS[fam][y])
    for roi in ROI_ORDER:
        g = w.loc[roi]
        xs = np.r_[g[('y_odd', x)], g[('y_even', x)]]
        ys = np.r_[g[('y_even', y)], g[('y_odd', y)]]
        xc, yc = np.clip(xs, *xl), np.clip(ys, *yl)
        out = (xc != xs) | (yc != ys)
        ax.scatter(xc[~out], yc[~out], s=dot_s, color=ROI_COLORS[roi], alpha=.4, lw=0, zorder=1)
        ax.scatter(xc[out], yc[out], s=dot_s * 1.3, marker='^', color=ROI_COLORS[roi], alpha=.4, lw=0, zorder=1,
                   clip_on=False)
    for roi in ROI_ORDER:
        t, dd = b.loc[(x, roi)], b.loc[(y, roi)]
        ax.errorbar(t['mean'], dd['mean'], xerr=[[t['mean'] - t.hdi_lo], [t.hdi_hi - t['mean']]],
                    yerr=[[dd['mean'] - dd.hdi_lo], [dd.hdi_hi - dd['mean']]], fmt='o', ms=mean_ms,
                    color=ROI_COLORS[roi], mec='w', mew=.5, lw=.8, capsize=0, zorder=3)
    ax.axhline(0, color='.55', lw=.6, zorder=0)
    ax.axvline(0, color='.55', lw=.6, zorder=0)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xlabel(LABEL[x])
    ax.set_ylabel(LABEL[y])


def area_key(fig, x, y, fontsize=6.5, groups=None):
    """Area colours in one row, grouped by pathway; x, y in inches from the bottom left of the figure."""
    from retsupp.visualize.paper.paper_style import ROI_COLORS, ROI_GROUPS
    W, H = fig.get_size_inches()
    r = fig.canvas.get_renderer()
    for gname, rois in groups or ROI_GROUPS:
        t = fig.text(x / W, y / H, gname, fontsize=fontsize, color='.4', va='center')
        x += t.get_window_extent(r).width / fig.dpi + .1
        for roi in rois:
            fig.text(x / W, y / H, '●', fontsize=fontsize, color=ROI_COLORS[roi], va='center')
            t = fig.text((x + .1) / W, y / H, roi, fontsize=fontsize, color=ROI_COLORS[roi], va='center')
            x += .1 + t.get_window_extent(r).width / fig.dpi + .1
        x += .15


def f2(v):
    return (f'{v:+.3f}' if abs(v) < .005 else f'{v:+.2f}').replace('-', '−').replace('+0.', '+.').replace('−0.', '−.')


def fmt(v, lo, hi):
    return f'{f2(v)} [{f2(lo)}, {f2(hi)}]'


def pv(p):
    return 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.')


def correlations_text(pair, fam_label='DoG'):
    """The three levels for one pair, from gain_correlations.tsv."""
    c = pd.read_csv(COR / 'gain_correlations.tsv', sep='\t')
    c = c[(c.pRF == fam_label) & (c.pair == pair)]
    a = c[c.estimate == 'Pearson r'].iloc[0]
    sp = c[c.estimate == 'Spearman rho'].iloc[0]
    wa = c[c.level.str.contains('within areas, across participants \\(split')].iloc[0]
    wp = c[c.level.str.startswith('within participants')].iloc[0]
    k = wa.k_areas_positive
    sign_k = int(k) if wa.value > 0 else 9 - int(k)
    return (f"across the nine area means Pearson r = {fmt(a.value, a.lo, a.hi)} (Fisher-z 95% CI), Spearman ρ = "
            f"{f2(sp.value)} ({pv(sp.p)}); within areas, across participants ρ = {fmt(wa.value, wa.lo, wa.hi)} "
            f"(participant-bootstrap 95% CI; {'positive' if wa.value > 0 else 'negative'} in {sign_k} of 9 areas); "
            f"within participants, across areas, median ρ = {fmt(wp.value, wp.lo, wp.hi)} ({pv(wp.p)}, Wilcoxon)")


def controlled_text(pair):
    """Partial correlations within areas (split half) from the controlled tables."""
    c = pd.read_csv(COR / 'gain_correlations_checks_u21.tsv', sep='\t')
    c = c[(c.pair == pair) & (c.cells == 'all')].set_index('controlled_for')
    d = pd.read_csv(COR / 'gain_correlations_dn_controlled.tsv', sep='\t')
    d = d[(d.gains_from == 'DoG') & (d.dn_params_from == 'nogain') & (d.pair == pair)].set_index('controlled_for')
    parts = []
    names = {'four measures': 'item weight, pRF amplitude, their product and R²',
             'outside-aperture share': 'the share of voxels with a pRF centre outside the aperture',
             'sustained width': 'the fitted sustained width', 'transient width': 'the fitted transient width',
             'both widths': 'both fitted widths', 'four measures + both widths': 'all four measures and both widths'}
    for k, lab in names.items():
        if k in c.index:
            r = c.loc[k]
            parts.append(f'{lab}, {fmt(r.within_areas, r.wa_lo, r.wa_hi)}')
    if pair.startswith('dS') and 'b, d, b/a, d/a, size' in d.index:
        r = d.loc['b, d, b/a, d/a, size']
        parts.append(f'the DN pRF parameters (b, d, b/a, d/a, size; DN fit without gain fields), '
                     f'{fmt(r.within_areas, r.wa_lo, r.wa_hi)}')
    return 'Partial correlations within areas, controlling for ' + '; for '.join(parts)


def cmd_supplement(a):
    import matplotlib.pyplot as plt
    from retsupp.visualize.paper.paper_style import DOUBLE, offset_spines, save
    panels = [('a', 'dog', 'target', 'distractor', 'Target and distractor gain, DoG pRFs'),
              ('b', 'dn', 'target', 'distractor', 'Target and distractor gain, DN pRFs'),
              ('c', 'dog', 'target', 'dS', 'Target gain and HP − LP gain, DoG pRFs'),
              ('d', 'dog', 'distractor', 'dS', 'Distractor gain and HP − LP gain, DoG pRFs')]
    W, H = DOUBLE, 5.5
    fig = plt.figure(figsize=(W, H))
    aw, ah = 2.7, 1.75
    xs, ys = [.65, 4.25], [H - .35 - ah, H - .35 - ah - .85 - ah]
    for k, (lab, fam, x, y, title) in enumerate(panels):
        ax = fig.add_axes([xs[k % 2] / W, ys[k // 2] / H, aw / W, ah / H])
        relation_panel(ax, fam, x, y)
        if y == 'dS':
            ax.set_ylabel('HP − LP gain, dS (pp)\n< 0: less gain at HP')
        ax.set_title(title, fontsize=7, loc='left', pad=6)
        fig.text((xs[k % 2] - .5) / W, (ys[k // 2] + ah + .2) / H, lab, fontsize=9, fontweight='bold', va='bottom')
        offset_spines(ax)
    area_key(fig, .55, .15)
    c = pd.read_csv(COR / 'gain_correlations.tsv', sep='\t')
    dn_ds = {p: c[(c.pRF == 'DN') & (c.pair == p) & c.level.str.contains(r'within areas, across participants \(split')
                  ].iloc[0] for p in ('dS vs target', 'dS vs distractor')}
    legend = (
        "**Fig. SX | Relations between the gains.** Each panel plots one gain against another, per participant and "
        "area, with the two gains estimated from independent halves of the runs: one point with the x gain from the odd "
        "runs and the y gain from the even runs, and one with the reverse, so two points per participant and area "
        "(triangles, beyond the axis limits). Colours, areas (key below). Large points and bars, the area-level "
        "posterior means and 95% HDIs of the hierarchical model, as in Fig. 5b, c. Lines, zero. dS, the sustained gain "
        "at the HP location minus that at the LP locations, in percentage points; below zero, less gain at HP. The "
        "gains come from the joint zero-sum gain-field fits (pRFs, widths and item weight fitted on all runs; the "
        "halves differ only in the gains). "
        f"**a**, Target (x) against distractor gain (y), DoG pRFs: {correlations_text('target vs distractor', 'DoG')}. "
        f"{controlled_text('target vs distractor')}. "
        f"**b**, The same with DN pRFs: {correlations_text('target vs distractor', 'DN')}. "
        f"**c**, Target gain (x) against dS (y), DoG pRFs: {correlations_text('dS vs target', 'DoG')}. "
        f"{controlled_text('dS vs target')}. With DN pRFs, within areas ρ = "
        f"{fmt(dn_ds['dS vs target'].value, dn_ds['dS vs target'].lo, dn_ds['dS vs target'].hi)}. "
        f"**d**, Distractor gain (x) against dS (y), DoG pRFs: {correlations_text('dS vs distractor', 'DoG')}. "
        f"{controlled_text('dS vs distractor')}. With DN pRFs, within areas ρ = "
        f"{fmt(dn_ds['dS vs distractor'].value, dn_ds['dS vs distractor'].lo, dn_ds['dS vs distractor'].hi)}. "
        "Correlations within areas: Spearman per area over participants, mean over the nine areas in Fisher z; within "
        "participants: Spearman per participant over the nine areas, median over participants; partial correlations "
        "on ranks. n = 28.")
    save(fig, a.name, legend)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default='figS_gain_relations_u21_n28')
    cmd_supplement(ap.parse_args())
