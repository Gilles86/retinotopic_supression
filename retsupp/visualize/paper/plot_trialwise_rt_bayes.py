"""Figure: trial-by-trial attention-field gains predict response time
(Bayesian hierarchical model, one per ROI; ``trialwise_rt_bayes.py``).

a-d  Population slope of RT on each trial-wise gain component, per ROI along
     the hierarchy: target gain; distractor gain averaged over HP and LP
     trials, 0.5 (D_HP + D_LP); HP - LP distractor slope (does a stronger
     distractor response cost more at the learned location?); global gain.
e-f  Distractor slopes on HP- and LP-distractor trials separately.
g    Model-implied RT as a function of distractor gain, V1 vs SPL1.
h    Trial-history covariates (same in every ROI model; V1 shown).

Slopes are on within-cell z(log RT) per SD of gain; they are converted to
ms with the mean within-cell SD of log RT and the median RT (exact
exponential back-transform at that RT).

``python -m retsupp.visualize.paper.plot_trialwise_rt_bayes``
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
ROI_ORDER = ['V1', 'V2', 'V3', 'hV4', 'VO', 'LO', 'TO', 'V3AB', 'IPS',
             'SPL1', 'FEF']
GROUPS = [('Early visual', 0, 2), ('Ventral', 3, 4), ('Lateral', 5, 6),
          ('Dorsal', 7, 10)]
PAL = {'fg': '#1F2933', 'muted': '#9AA5B1', 'T': '#F77F00',
       'D_HP': '#D62828', 'D_LP': '#0077B6', 'G': '#616E7C',
       'D_avg': '#3D5A80', 'D_HP-D_LP': '#7B2CBF'}
TITLES = {'T': 'Target gain', 'D_avg': 'Distractor gain, HP/LP mean',
          'D_HP-D_LP': 'Distractor, HP − LP', 'G': 'Global gain',
          'D_HP': 'Distractor, HP trials',
          'D_LP': 'Distractor, LP trials'}

mpl.rcParams.update({
    'font.family': 'Helvetica',
    'font.sans-serif': ['Helvetica', 'Helvetica Neue', 'TeX Gyre Heros', 'Arial'],
    'font.size': 7, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.labelpad': 3,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'lines.linewidth': 1.2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})


def rt_scale(trials: pd.DataFrame) -> tuple[float, float]:
    """(mean within-cell SD of log RT, median RT in ms)."""
    t = trials[trials['roi'] == trials['roi'].iloc[0]].copy()
    rt = t['rt'] * (1000 if t['rt'].median() < 10 else 1)
    t['lr'] = np.log(rt)
    sd = (t.groupby(['subject', 'session', 'run', 'trial_type'])['lr']
          .std().groupby('subject').mean().mean())
    return float(sd), float(rt.median())


def to_ms(b, sd, rt_med):
    return (np.exp(np.asarray(b) * sd) - 1) * rt_med


def despine(ax, left=True):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_position(('outward', 4))
    ax.spines['bottom'].set_position(('outward', 4))
    if not left:
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', left=False, labelleft=False)


def roi_axis(ax, labels=True):
    ax.set_xlim(-0.6, len(ROI_ORDER) - 0.4)
    ax.set_xticks(range(len(ROI_ORDER)))
    ax.set_xticklabels(ROI_ORDER if labels else [])
    ax.tick_params(axis='x', labelrotation=90)
    for _, lo, hi in GROUPS[1:]:
        ax.axvline(lo - 0.5, color='#E4E7EB', lw=0.6, zorder=0)
    ax.axhline(0, color=PAL['fg'], lw=0.6, zorder=1)


def fmt_p(p):
    return '<.001' if p < 0.001 else f'{p:.3f}'.lstrip('0')


def p_bayes(row):
    """Posterior probability of the opposite sign (one-sided)."""
    return min(row['p_gt0'], row['p_lt0'])


def forest(ax, s: pd.DataFrame, term: str, sd, rt_med):
    d = s[s['term'] == term].set_index('roi').loc[ROI_ORDER]
    x = np.arange(len(d))
    m, lo, hi = (to_ms(d[c], sd, rt_med) for c in ('mean', 'hdi_lo', 'hdi_hi'))
    sig = (d['hdi_lo'] > 0) | (d['hdi_hi'] < 0)
    col = PAL[term]
    ax.vlines(x, lo, hi, color=col, lw=1.1, zorder=2)
    ax.scatter(x[sig], m[sig], s=16, color=col, zorder=3, lw=0)
    ax.scatter(x[~sig], m[~sig], s=16, facecolor='white', edgecolor=col,
               lw=0.9, zorder=3)
    for xi, h, (_, row) in zip(x, hi, d.iterrows()):
        p = p_bayes(row)
        ax.text(xi, h + 0.8, fmt_p(p), rotation=90, ha='center',
                va='bottom', fontsize=5.5,
                color=col if p < 0.025 else PAL['muted'])
    roi_axis(ax)


def group_labels(ax, y):
    for name, lo, hi in (GROUPS[0], GROUPS[-1]):
        ax.text((lo + hi) / 2, y, name, ha='center', va='bottom',
                color=PAL['muted'], fontsize=6.5,
                transform=ax.get_xaxis_transform())


def key(ax, x, y, col):
    tf = ax.transAxes
    ax.scatter([x], [y], s=16, color=col, transform=tf, lw=0, clip_on=False)
    ax.text(x + 0.05, y, '95% HDI excludes 0', transform=tf, va='center',
            fontsize=6.5, color=PAL['fg'])
    ax.scatter([x], [y - 0.08], s=16, facecolor='white', edgecolor=col,
               lw=0.9, transform=tf, clip_on=False)
    ax.text(x + 0.05, y - 0.08, 'Includes 0', transform=tf, va='center',
            fontsize=6.5, color=PAL['fg'])


def implied(ax, s, roi, sd, rt_med, show_labels):
    g = np.linspace(-2, 2, 50)
    d = s[s['roi'] == roi].set_index('term')
    for term, lab in (('D_LP', 'LP'), ('D_HP', 'HP')):
        b, lo, hi = d.loc[term, ['mean', 'hdi_lo', 'hdi_hi']]
        col = PAL[term]
        y = to_ms(b * g, sd, rt_med)
        band = np.sort(np.vstack([to_ms(lo * g, sd, rt_med),
                                  to_ms(hi * g, sd, rt_med)]), axis=0)
        ax.fill_between(g, band[0], band[1], color=col, alpha=0.18, lw=0)
        ax.plot(g, y, color=col, lw=1.3)
        if show_labels:
            ax.text(2.1, y[-1], f'{lab} {fmt_p(p_bayes(d.loc[term]))}',
                    color=col, va='center', fontsize=6.5, fontweight='bold')
    ax.axhline(0, color=PAL['fg'], lw=0.6, zorder=0)
    ax.axvline(0, color='#E4E7EB', lw=0.6, zorder=0)
    ax.set_xlim(-2.1, 2.1)
    ax.set_xticks([-2, 0, 2])
    ax.set_title(roi, loc='left', pad=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summary-dir', default=REPO / 'notes/data/rt_bayes_distonly',
                    help='Directory with roi-*_summary.tsv (distractor trials only).')
    ap.add_argument('--trials', default=REPO / 'notes/data/trialwise_af_trial_table.tsv.gz')
    ap.add_argument('--out', default=REPO / 'notes/figures/paper/trialwise_rt_bayes')
    a = ap.parse_args()

    files = sorted(Path(a.summary_dir).glob('roi-*_summary.tsv'))
    s = pd.concat([pd.read_csv(f, sep='\t') for f in files], ignore_index=True)
    missing = set(ROI_ORDER) - set(s['roi'])
    if missing:
        raise SystemExit(f'Missing ROI summaries: {sorted(missing)}')
    trials = pd.read_csv(a.trials, sep='\t')
    sd, rt_med = rt_scale(trials[trials['trial_type'].isin(['HP', 'LP'])])
    print(f'Within-cell SD(log RT) = {sd:.3f}; median RT = {rt_med:.0f} ms; '
          f'1 SD of z(log RT) = {to_ms(1, sd, rt_med):.0f} ms')

    fig = plt.figure(figsize=(7.25, 5.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.02], hspace=0.62)
    top = outer[0].subgridspec(1, 4, wspace=0.2)
    bot = outer[1].subgridspec(
        1, 8, width_ratios=[1, 1, 0.3, 0.62, 0.42, 0.62, 0.45, 1.0], wspace=0.18)

    # a-d: the components along the hierarchy (shared y).
    axs = [fig.add_subplot(top[0, 0])]
    axs += [fig.add_subplot(top[0, i], sharey=axs[0]) for i in range(1, 4)]
    for i, (ax, term) in enumerate(zip(axs, ['T', 'D_avg', 'D_HP-D_LP', 'G'])):
        forest(ax, s, term, sd, rt_med)
        ax.set_title(TITLES[term], color=PAL[term], loc='left', pad=12)
        group_labels(ax, 1.0)
        despine(ax, left=(i == 0))
    axs[0].set_ylabel('RT change\n(ms per SD of gain)')
    lim = max(abs(np.array(axs[0].get_ylim())))
    axs[0].set_ylim(-lim, lim * 1.3)
    axs[0].text(-0.5, lim * 1.28, 'Slower', color=PAL['muted'], va='top',
                fontsize=6.5)
    axs[0].text(-0.5, -lim * 0.98, 'Faster', color=PAL['muted'],
                va='bottom', fontsize=6.5)
    axs[2].text(5, -lim * 0.95, 'Above 0: distractor response\ncosts more at the HP location',
                fontsize=6.5, color=PAL['D_HP-D_LP'], ha='center', va='bottom')
    key(axs[3], 0.04, 0.2, PAL['G'])
    axs[3].text(0.04, 0.04, 'Numbers: P(opposite sign)', transform=axs[3].transAxes,
                fontsize=6.5, color=PAL['fg'], va='center')

    # e, f: the two distractor slopes separately.
    e1 = fig.add_subplot(bot[0, 0], sharey=axs[0])
    e2 = fig.add_subplot(bot[0, 1], sharey=axs[0])
    for ax, term, left in ((e1, 'D_HP', True), (e2, 'D_LP', False)):
        forest(ax, s, term, sd, rt_med)
        ax.set_title(TITLES[term], color=PAL[term], loc='left', pad=12)
        group_labels(ax, 1.0)
        despine(ax, left=left)
    e1.set_ylabel('RT change\n(ms per SD of gain)')
    axes_e = e1

    # g: implied RT vs distractor gain.
    f1 = fig.add_subplot(bot[0, 3])
    f2 = fig.add_subplot(bot[0, 5], sharey=f1)
    f2.patch.set_alpha(0)
    implied(f1, s, 'V1', sd, rt_med, show_labels=True)
    implied(f2, s, 'SPL1', sd, rt_med, show_labels=True)
    f1.set_ylabel('RT change (ms)')
    despine(f1)
    despine(f2, left=False)
    fig.canvas.draw()
    fig.text(0.5 * (f1.get_position().x0 + f2.get_position().x1), 0.035,
             'Distractor gain (SD)', ha='center', fontsize=8)

    # h: trial-history covariates (V1 model; identical in all ROI models).
    g = fig.add_subplot(bot[0, 7])
    cov = [('target_repeat', 'Target repeat'),
           ('dist_repeat', 'Distractor repeat'),
           ('target_at_prev_dist', 'Target at prev. distr.'),
           ('log_trial', 'Trial number (log)')]
    dv = s[s['roi'] == 'V1'].set_index('term')
    for i, (term, lab) in enumerate(cov):
        m, lo, hi = (to_ms(dv.loc[term, c], sd, rt_med)
                     for c in ('mean', 'hdi_lo', 'hdi_hi'))
        sig = dv.loc[term, 'hdi_lo'] > 0 or dv.loc[term, 'hdi_hi'] < 0
        g.hlines(i, lo, hi, color=PAL['fg'], lw=1.1)
        g.scatter([m], [i], s=16, color=PAL['fg'] if sig else 'white',
                  edgecolor=PAL['fg'], lw=0.9, zorder=3)
        g.text(-46, i - 0.22, lab, fontsize=6.5, color=PAL['fg'],
               va='bottom', ha='left')
        g.text(27, i, fmt_p(p_bayes(dv.loc[term])), fontsize=5.5,
               color=PAL['fg'] if sig else PAL['muted'], va='center',
               ha='right')
    g.axvline(0, color=PAL['fg'], lw=0.6, zorder=0)
    g.set_xlim(-46, 27)
    g.set_xticks([-40, -20, 0])
    g.set_ylim(len(cov) - 0.5, -0.9)
    g.set_yticks([])
    g.spines['left'].set_visible(False)
    g.set_xlabel('RT change (ms)')
    g.set_title('Trial history', loc='left', pad=12)
    despine(g, left=False)

    for ax, letter in zip(axs + [e1, e2, f1, g], 'abcdefgh'):
        ax.text(-0.02 if ax not in axs[1:] else -0.02, 1.2, letter,
                transform=ax.transAxes, fontsize=9, fontweight='bold',
                va='bottom', ha='right')

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out.with_suffix(f'.{ext}'))
    print(f'Saved {out}.pdf/.png')


if __name__ == '__main__':
    main()
