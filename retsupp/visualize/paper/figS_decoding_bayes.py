"""Supplementary decoding figures on the hierarchical model (update 15, 2026-12-01).

``s5``: decoding with Gaussian and DN pRFs. Per pRF model (DoG, Gaussian, DN; joint per-area HRF) and decoder (a every
pixel free; b bar outline given): in early visual cortex (V1–V3, the early pathway of the model pooling over areas),
HP minus the other three quadrants, HP minus next to HP and opposite minus next to HP; and V3 on its own data (HP
minus the other three). Posterior mean and 95% HDI; stars, posterior probability of the sign shown.

``s14``: decoded HP effect per area (HP minus the other three quadrants), each area fitted on its own data, both
decoders (filled: every pixel free; open: bar outline given); dots, participants (free decoder).

Inputs: ``decode_meta`` outputs ``<dir>/<source>_<decoder>_<contrast>/`` (bayes.tsv, own_data.tsv, estimates.tsv).

    python -m retsupp.visualize.paper.figS_decoding_bayes s5 --dir notes/data/decode_meta_u15_2026-12-01
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retsupp.visualize.paper.paper_style import DOUBLE, FG, HP, LOC_COLORS, LOC_TEXT, ROI_X, letter, offset_spines, roi_axis, save

ROIS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
MODELS = [('jointhrf', 'DoG'), ('gauss_jointhrf', 'Gaussian'), ('dn_jointhrf', 'DN')]
DECODERS = [('free', 'Every pixel decoded'), ('outline', 'Bar outline given')]


def stars(P):
    return '***' if P > .9995 else '**' if P > .995 else '*' if P > .975 else ''


def fP(P):
    return 'P > .999' if P > .9995 else f'P = {P:.3f}'.replace('0.', '.', 1)


def load(d, src, dec, contrast):
    p = Path(d) / f'{src}_{dec}_{contrast}'
    b = pd.read_csv(p / 'bayes.tsv', sep='\t')
    own = pd.read_csv(p / 'own_data.tsv', sep='\t').set_index('unit') if (p / 'own_data.tsv').exists() else None
    est = pd.read_csv(p / 'estimates.tsv', sep='\t')
    return b[b.level.isin(['overall', 'group'])].set_index('unit'), own, est


def point(ax, x, r, color, sign=-1, marker='o', mfc=None, ms=4.5):
    P = r.p_lt0 if sign < 0 else r.p_gt0
    ax.errorbar(x, r['mean'], yerr=[[r['mean'] - r.hdi_lo], [r.hdi_hi - r['mean']]], fmt=marker, ms=ms, color=color,
                mfc=mfc or color, mec=color if mfc == 'w' else 'w', mew=.8 if mfc == 'w' else .6, lw=1.2, capsize=0,
                zorder=4, alpha=1 if max(r.p_lt0, r.p_gt0) > .975 else .55)
    st = stars(max(r.p_lt0, r.p_gt0))
    if st:
        down = r['mean'] < 0
        ax.text(x, r.hdi_lo - .25 if down else r.hdi_hi + .25, st, ha='center', va='top' if down else 'bottom',
                fontsize=7, color=FG)
    return P


def s5(d, name):
    series = [('hp_vs_others', 'HP − other three', HP), ('hp_vs_next', 'HP − next to HP', '#3F1F5C'),
              ('opp_vs_next', 'Opposite − next to HP', LOC_TEXT['opposite']), ('v3', 'V3 alone, HP − other three', FG)]
    fig = plt.figure(figsize=(DOUBLE, 2.5))
    W, H = fig.get_size_inches()
    rows = []
    for j, (dec, dlab) in enumerate(DECODERS):
        ax = fig.add_axes([(.55 + j * 3.45) / W, .55 / H, 3.0 / W, 1.6 / H])
        for i, (src, mlab) in enumerate(MODELS):
            for k, (c, lab, col) in enumerate(series):
                x = i + (k - 1.5) * .17
                if c == 'v3':
                    _b, own, _e = load(d, src, dec, 'hp_vs_others')
                    r = own.loc['V3']
                    unit = 'V3 (own data)'
                else:
                    b, _o, _e = load(d, src, dec, c)
                    r = b.loc['early']
                    unit = 'early'
                point(ax, x, r, col, marker='D' if c == 'v3' else 'o', ms=3.8 if c == 'v3' else 4.5)
                rows.append(dict(figure='S5', decoder=dec, prf_model=mlab, contrast=c, unit=unit, mean=r['mean'],
                                 hdi_lo=r.hdi_lo, hdi_hi=r.hdi_hi, p_lt0=r.p_lt0, p_gt0=r.p_gt0))
        ax.axhline(0, color='.75', lw=.6, ls='--', zorder=0)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([f'{m}\npRFs' for _, m in MODELS], fontsize=6.5)
        ax.set_xlim(-.6, len(MODELS) - .4)
        ax.set_ylim(-4.5, 3.)
        ax.set_yticks([-4, -2, 0, 2])
        ax.set_yticklabels(['−4', '−2', '0', '2'])
        if j == 0:
            ax.set_ylabel('Decoded intensity,\ndifference (% of mean)', fontsize=7)
        ax.set_title(dlab, fontsize=7, color=FG, loc='left', pad=4)
        offset_spines(ax)
        letter(ax, 'ab'[j], x=-.13 if j == 0 else -.05, y=1.05)
    import matplotlib.lines as mlines
    for k, (c, lab, col) in enumerate(series):
        x0 = (.6 + k * 1.75) / W
        fig.lines.append(mlines.Line2D([x0], [2.42 / H], marker='D' if c == 'v3' else 'o', ms=3.5, color=col, lw=0,
                                       transform=fig.transFigure))
        fig.text(x0 + .08 / W, 2.42 / H, lab, fontsize=6.5, color=col, va='center')
    save(fig, name, 'Legend: see README.')
    return pd.DataFrame(rows)


def s14(d, name):
    fig = plt.figure(figsize=(DOUBLE * .62, 2.1))
    W, H = fig.get_size_inches()
    ax = fig.add_axes([.6 / W, .55 / H, (W - .9) / W, 1.3 / H])
    rows = []
    rng = np.random.default_rng(3)
    for j, (dec, dlab) in enumerate(DECODERS):
        _b, own, est = load(d, 'jointhrf', dec, 'hp_vs_others')
        for r in ROIS:
            if r not in own.index:
                continue
            x = ROI_X[r] + (-.16 if j == 0 else .16)
            if j == 0:
                v = est[est.roi == r].y.clip(-7.6, 7.6)
                ax.scatter(x - .14 + rng.uniform(-.06, .06, len(v)), v, s=3, color=HP, alpha=.3, lw=0, zorder=2)
            o = own.loc[r]
            point(ax, x, o, HP, mfc=None if j == 0 else 'w', ms=4)
            rows.append(dict(figure='S14', decoder=dec, unit=r, n=int(o.n), mean=o['mean'], hdi_lo=o.hdi_lo,
                             hdi_hi=o.hdi_hi, p_lt0=o.p_lt0, p_gt0=o.p_gt0))
    ax.axhline(0, color='.75', lw=.6, ls='--', zorder=0)
    ax.set_ylim(-8, 8)
    ax.set_yticks([-6, -3, 0, 3, 6])
    ax.set_yticklabels(['−6', '−3', '0', '3', '6'])
    ax.set_ylabel('HP − other three\n(% of mean)', fontsize=7)
    offset_spines(ax)
    roi_axis(ax, rotate=False, fontsize=6.5)
    for k, (lab, mfc) in enumerate((('Every pixel decoded', HP), ('Bar outline given', 'w'))):
        ax.plot([.5 + k * .27], [1.1], 'o', ms=4, color=HP, mfc=mfc, mew=.8, transform=ax.transAxes, clip_on=False)
        ax.text(.515 + k * .27, 1.1, lab, transform=ax.transAxes, fontsize=6.5, color=HP, va='center')
    save(fig, name, 'Legend: see README.')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('which', choices=['s5', 's14'])
    ap.add_argument('--dir', default='notes/data/decode_meta_u15_2026-12-01')
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    if a.which == 's5':
        t = s5(a.dir, a.name or 'figS5_decoding_prf_models_n28')
    else:
        t = s14(a.dir, a.name or 'figS14_decoding_per_area_n28')
    t.to_csv(Path(a.dir) / f'{a.which}_numbers.tsv', sep='\t', index=False)
    print(t.round(3).to_string(index=False))
