"""Supplementary figure: the HP reduction with and without a search display on (2026-11-30).

a, Sustained HP − LP gain of the main model split by display state (dS_on, dS_off; hierarchical Student-t model),
all areas and pathways, with the recovery simulations (dS_true = −3.2% only while a display is on, or on every frame).
b, Bar-response slope at HP relative to LP, display on vs off (``baseline_vs_gain split``), per participant.
c, Decoded HP-quadrant effect on frames with no display in the preceding 4 s vs the other frames.

    python -m retsupp.visualize.paper.figS_display_state
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retsupp.visualize.paper.paper_style import DOUBLE, FG, HP, LP_NEXT, MUTED, letter, offset_spines, save

D = 'notes/data/display_state_meta_2026-11-30'
UNITS = [('all', 'All areas'), ('early', 'Early'), ('dorsal', 'Dorsal'), ('occipitotemporal', 'Occ.-temporal')]
GROUPS = {'All areas': 'All areas', 'Early (V1–V3)': 'Early', 'Dorsal (V3AB, IPS)': 'Dorsal',
          'Occipitotemporal (hV4, VO, LO, TO)': 'Occ.-temporal'}


def panel_a(ax, b):
    b = b[b.level.isin(['overall', 'group'])].copy()
    b['case'] = b.dataset.str.replace(r'_\d$', '', regex=True)
    for i, (u, lab) in enumerate(UNITS):
        for j, (term, col, dx) in enumerate((('dS_on', LP_NEXT, -.16), ('dS_off', HP, .16))):
            r = b[(b.case == 'data') & (b.term == term) & (b.unit == u)].iloc[0]
            ax.errorbar(i + dx, r['mean'], yerr=[[r['mean'] - r.hdi_lo], [r.hdi_hi - r['mean']]], fmt='o', ms=4.5,
                        color=col, lw=1.3, capsize=0, zorder=3)
            for case, mk in (('sim_on', 'v'), ('sim_all', '^')):
                s = b[(b.case == case) & (b.term == term) & (b.unit == u)]['mean']
                ax.plot(np.full(len(s), i + dx + .09), s, mk, ms=2.6, color=MUTED, mfc='none', mew=.6, zorder=2)
    ax.axhline(0, color='.6', lw=.7, ls='--', zorder=0)
    ax.axhline(-3.2, color=MUTED, lw=.5, ls=':', zorder=0)
    ax.set_xticks(range(len(UNITS)))
    ax.set_xticklabels([l for _, l in UNITS], fontsize=6.5)
    ax.set_ylabel('Sustained HP − LP gain (%)')
    ax.text(.02, .04, 'Display on', color=LP_NEXT, transform=ax.transAxes, fontsize=6.5)
    ax.text(.02, .12, 'Display off', color=HP, transform=ax.transAxes, fontsize=6.5)
    for k, (mk, lab) in enumerate((('v', 'Simulated: effect only with display on'), ('^', 'Simulated: effect on every frame'))):
        y = .1 - k * .07
        ax.plot([.6], [y], mk, ms=2.6, color=MUTED, mfc='none', mew=.6, transform=ax.transAxes, clip_on=False)
        ax.text(.62, y, lab, color=MUTED, transform=ax.transAxes, fontsize=5.5, va='center')
    offset_spines(ax)


def panel_b(ax, pr):
    x = pr[pr.y == 'raw']
    rows = []
    for name, rois in (('All areas', None),):
        g = x if rois is None else x[x.roi.isin(rois)]
        s = g.groupby('subject')[['hp_vs_lp_on', 'hp_vs_lp_off']].median()
        rows.append(s)
    s = rows[0]
    for k, (c, col) in enumerate((('hp_vs_lp_on', LP_NEXT), ('hp_vs_lp_off', HP))):
        v = s[c].dropna()
        ax.plot(np.full(len(v), k) + np.random.default_rng(k).uniform(-.12, .12, len(v)), v, 'o', ms=2.2, color=col,
                alpha=.5, mew=0)
        ax.plot([k - .22, k + .22], [v.median()] * 2, color=col, lw=1.8)
    ax.axhline(0, color='.6', lw=.7, ls='--', zorder=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Display on', 'Display off'], fontsize=6.5)
    ax.set_xlim(-.6, 1.6)
    ax.set_ylim(-40, 40)
    ax.set_ylabel('Bar slope at HP vs LP (%)')
    offset_spines(ax)


def panel_c(ax, r):
    run = r[r.roi.isin(['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']) & ~r.subject.isin([1, 2])]
    g = run.groupby(['subject', 'roi', 'session', 'run', 'subset'])
    diff = g.apply(lambda x: x.loc[x.is_hp, 'drive_bar'].mean() - x.loc[~x.is_hp, 'drive_bar'].mean(),
                   include_groups=False).groupby(['subject', 'roi', 'subset']).mean()
    m4 = run.groupby(['subject', 'roi', 'subset']).drive_bar.mean()
    p = (100 * diff / m4).groupby(['subject', 'subset']).mean().unstack()
    for k, (c, lab, col) in enumerate((('near', 'Display on or\nwithin 4 s', LP_NEXT), ('quiet', 'No display\nfor ≥ 4 s', HP))):
        v = p[c]
        ax.plot(np.full(len(v), k) + np.random.default_rng(k).uniform(-.12, .12, len(v)), v, 'o', ms=2.2, color=col,
                alpha=.5, mew=0)
        ax.errorbar(k, v.mean(), yerr=v.sem(), fmt='o', ms=4.5, color=col, lw=1.3, capsize=0, zorder=3)
    ax.axhline(0, color='.6', lw=.7, ls='--', zorder=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Display on\nor < 4 s ago', 'None for\n≥ 4 s'], fontsize=6)
    ax.set_xlim(-.6, 1.6)
    ax.set_ylabel('Decoded bar, HP quadrant\nvs other three (%)')
    offset_spines(ax)


def main():
    b = pd.read_csv(f'{D}/bayes.tsv', sep='\t')
    pr = pd.read_csv(f'{D}/barslope_split_per_roi.tsv', sep='\t')
    r = pd.read_csv(f'{D}/readout_display_state_jointhrf_free_2026-11-30.tsv', sep='\t')
    fig = plt.figure(figsize=(DOUBLE, 2.2))
    W, H = fig.get_size_inches()
    at = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    ax = at(.55, .45, 3.0, 1.5)
    panel_a(ax, b)
    letter(ax, 'a', x=-.14, y=1.03)
    ax.set_title('Sustained gain split by display state', fontsize=7, color=FG, loc='left', pad=4)
    ax = at(4.15, .45, 1.1, 1.5)
    panel_b(ax, pr)
    letter(ax, 'b', x=-.45, y=1.03)
    ax.set_title('Bar slope', fontsize=7, color=FG, loc='left', pad=4)
    ax = at(5.9, .45, 1.1, 1.5)
    panel_c(ax, r)
    letter(ax, 'c', x=-.45, y=1.03)
    ax.set_title('Decoding', fontsize=7, color=FG, loc='left', pad=4)
    save(fig, 'figS_display_state_n28', open(f'{D}/figS_display_state_legend.md').read()
         if __import__('os').path.exists(f'{D}/figS_display_state_legend.md') else 'Legend: see README.')


if __name__ == '__main__':
    main()
