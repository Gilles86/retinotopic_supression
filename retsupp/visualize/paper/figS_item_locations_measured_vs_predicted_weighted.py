"""Supplementary figure (update 6, A4): measured vs model-predicted location contrasts in early visual cortex, each
participant weighted by the precision of their estimate.

Inputs: ``notes/data/u6_A4_measured_vs_predicted_2026-11-26/A4_cells.tsv`` (per participant: all-run value and
leave-one-run-out jackknife SE of measured, predicted and measured − predicted) and ``A4_own_data.tsv`` (Student-t
model, y ~ StudentT(ν, μ, √(SE² + τ²)), no pooling over areas; V1 to V3 pooled by voxels).

    PYTHONPATH=. ~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.figS_item_locations_measured_vs_predicted_weighted
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retsupp.visualize.paper.paper_style import FG, HP, MUTED, offset_spines, save

SRC = [('measured', 'Measured', FG), ('predicted', 'Predicted', HP), ('measured − predicted', 'Measured − predicted', MUTED)]
CONTRASTS = [('HP − next', 'HP − next'), ('next − opposite', 'Next − opposite'), ('HP − opposite', 'HP − opposite')]


def fmt(r):
    return (f"{r['mean']:+.1f}% [{r.hdi_lo:+.1f}, {r.hdi_hi:+.1f}], P = {max(r.p_gt0, r.p_lt0):.3f}"
            .replace('-', '−'))


def main(a):
    cells = pd.read_csv(f'{a.data}/A4_cells.tsv', sep='\t')
    post = pd.read_csv(f'{a.data}/A4_own_data.tsv', sep='\t')
    unit = a.unit
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    rng = np.random.default_rng(0)
    lo, hi = -60, 40
    for i, (c, clab) in enumerate(CONTRASTS):
        for j, (src, slab, col) in enumerate(SRC):
            x = i * 4 + j
            t = cells[(cells.source == src) & (cells.term == f'{c} ({unit})')]
            y = t.y.clip(lo, hi)
            w = 1 / (t.se ** 2 + np.median(t.se) ** 2)        # dot size: precision (display only)
            ax.scatter(x + rng.uniform(-.25, .25, len(y)), y, s=4 + 30 * w / w.max(), color=col, alpha=.35, lw=0)
            r = post[(post.source == src) & (post.term == f'{c} ({unit})')].iloc[0]
            pr = max(r.p_gt0, r.p_lt0)
            ax.errorbar(x, r['mean'], yerr=[[r['mean'] - r.hdi_lo], [r.hdi_hi - r['mean']]], fmt='o', ms=5,
                        color=col, mec='w', mew=.7, lw=1.5, alpha=1 if pr > .975 else .5, zorder=5)
            if pr > .975:
                ax.text(x, hi, '*' if pr < .995 else '**' if pr < .9995 else '***', ha='center', va='bottom',
                        color=col, fontsize=8)
        ax.text(i * 4 + 1, lo - 13, clab, ha='center', va='top', fontsize=7, color=FG)
    ax.axhline(0, color='.7', lw=.6, ls='--', zorder=0)
    ax.set_xticks([i * 4 + j for i in range(3) for j in range(3)])
    ax.set_xticklabels(['M', 'P', 'M − P'] * 3, fontsize=6)
    ax.set_ylim(lo, hi + 8)
    ax.set_xlim(-.8, 10.8)
    ax.set_ylabel('% of mean response' if unit == 'rel' else '% signal change')
    for k, (src, slab, col) in enumerate(SRC):
        ax.text(1.0, .30 - .09 * k, slab, transform=ax.transAxes, ha='right', fontsize=6.5, color=col)
    offset_spines(ax)
    fig.subplots_adjust(left=.17, right=.97, bottom=.22, top=.93)
    g = lambda src, c: post[(post.source == src) & (post.term == f'{c} ({unit})')].iloc[0]
    cal = cells[cells.source == 'measured'].groupby('term').apply(
        lambda x: np.nanmedian(x.halfdiff / x.se), include_groups=False)
    legend = (
        "**Supplementary Figure. Measured and predicted responses at the item locations in early visual cortex, each "
        "participant weighted by the precision of their estimate.** Responses at the four ring locations (HP, the two "
        "locations next to HP, the location opposite HP; items pooled), deconvolved as in Fig. 3 and averaged from 3.2 "
        "to 6.4 s, in V1 to V3 pooled by voxels, on the voxels of the gain-field model (main model's selection, pRF "
        "centre near an item location). "
        + ("Relative units as Fig. 3e: % of the participant's mean response over the twelve item × location cells. "
           if unit == 'rel' else "In % signal change. ")
        + "M, measured; P, predicted: the noise-free prediction of the zero-sum gain-field model (sustained HP − LP "
        "field as fitted; target, distractor and item terms as fitted), analysed in exactly the same way; M − P, their "
        "difference per participant. Each participant's value has a leave-one-run-out jackknife SE (the deconvolution "
        "refitted with each run left out, the same runs for M and P). The prediction comes from the fit to all runs, "
        "so its SE reflects only which trials and runs enter the deconvolution, not the uncertainty of the fit. Dots, "
        "participants (size: precision; values beyond the axis drawn at its edge); points and bars, the posterior mean "
        "and 95% HDI of y ~ Student-t(ν, μ, √(SE² + τ²)) fitted to the 28 participants, no pooling over areas; "
        "stars, posterior probability of the sign > .975 (*), > .995 (**), > .9995 (***). "
        f"HP − next: measured {fmt(g('measured', 'HP − next'))}, predicted {fmt(g('predicted', 'HP − next'))}, "
        f"difference {fmt(g('measured − predicted', 'HP − next'))}. "
        f"Next − opposite: measured {fmt(g('measured', 'next − opposite'))}, predicted "
        f"{fmt(g('predicted', 'next − opposite'))}, difference {fmt(g('measured − predicted', 'next − opposite'))}. "
        f"HP − opposite: measured {fmt(g('measured', 'HP − opposite'))}, predicted "
        f"{fmt(g('predicted', 'HP − opposite'))}, difference {fmt(g('measured − predicted', 'HP − opposite'))}. "
        f"Half the odd − even-run difference over the SE (measured): median "
        f"{', '.join(f'{v:.2f}' for v in cal[[f'{c} ({unit})' for c, _ in CONTRASTS]])} (0.67 expected). n = 28.")
    save(fig, a.name + ('' if unit == 'rel' else '_abs'), legend)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='notes/data/u6_A4_measured_vs_predicted_2026-11-26')
    ap.add_argument('--unit', default='rel', choices=['rel', 'abs'])
    ap.add_argument('--name', default='figS_item_locations_measured_vs_predicted_weighted_n28')
    main(ap.parse_args())
