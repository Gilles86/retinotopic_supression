"""Target gain against distractor gain across areas and participants (co-author check, update 18, step 2).

Gains per participant × area from the joint zero-sum fits (``gain_meta_zs`` estimates.tsv: the fit's own gains, with a
leave-one-run-out jackknife SE and odd / even-run re-solves), DoG pRFs (main) and DN pRFs.

* Across areas: the area-level posterior means of the hierarchical model of the gain fields (as in Fig. 5: pathways
  fixed, areas and participants random, Student-t), fitted separately for the target and the distractor gain.
  Pearson and Spearman correlation of the nine pairs of posterior means (Fisher-z 95% CI), and the posterior of the
  Pearson correlation with each draw of the target model paired with one draw of the distractor model (the two models
  are independent, so this propagates their uncertainty, not the dependence of the two estimates).
* Within areas, across participants: Spearman per area, averaged over the nine areas in Fisher-z (participant
  bootstrap CI). Because the target and distractor gains of one cell come from the same fit, their estimation errors
  are correlated; the split-half version correlates the target gain of the odd runs with the distractor gain of the
  even runs and vice versa (mean of the two), so that the errors are independent.

Subcommands: ``bayes`` (cluster, PyMC: area draws), ``stats`` (local), ``figure`` (local).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PW = {'early': ['V1', 'V2', 'V3'], 'dorsal': ['V3AB', 'IPS'], 'occipitotemporal': ['hV4', 'VO', 'LO', 'TO']}
PW_OF = {a: g for g, aa in PW.items() for a in aa}
AREAS = [a for aa in PW.values() for a in aa]
EST = {'dog': 'notes/data/gain_meta_zs_dog_2026-11-25/estimates.tsv',
       'dn': 'notes/data/gain_meta_zs_dn_2026-11-26/estimates.tsv'}
LEGEND = """
**Supplementary Figure S. Target and distractor gains across areas.** Gain-field model fits (zero-sum sustained field,
pRFs and gain fields fitted jointly), left with DoG pRFs (the main model), right with DN pRFs; n = 28. Small dots,
participant × area estimates (triangles, beyond the axis); large points and bars, the area-level posterior means and
95% HDIs of the hierarchical model of Fig. 5 (pathways fixed, areas and participants random, Student-t, each estimate
weighted by its leave-one-run-out SE), fitted separately for the target and the distractor gain. Text: Pearson
correlation of the nine area means (Fisher-z 95% CI) and the mean over areas of the Spearman correlation across
participants, with the target gain from odd runs paired with the distractor gain from even runs and vice versa, so that
the estimation errors of the two gains are independent (participant bootstrap 95% CI).
"""
LABEL = {'dog': 'DoG pRFs (main model)', 'dn': 'DN pRFs'}


def cmd_bayes(a):
    from retsupp.visualize.paper import trialwise_meta_bayes as tmb
    tmb.GROUPS, tmb.AREAS, tmb.GROUP_OF = PW, AREAS, PW_OF
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for fam, fn in EST.items():
        d = pd.read_csv(fn, sep='\t')
        draws, rows, diags = {}, [], []
        for term in ('target', 'distractor'):
            t = d[d.term == term][['subject', 'roi', 'y', 'se']].reset_index(drop=True)
            idata, areas, groups = tmb.fit(t, likelihood='t', seed=0)
            s, dg = tmb.summarize(idata, t, areas, groups, term, 't')
            rows.append(s)
            diags.append({**dg, 'family': fam})
            draws[term] = idata.posterior['area_mean'].stack(s=('chain', 'draw')).transpose('s', 'area').values
            print(fam, term, dg, flush=True)
        np.savez(out / f'area_draws_{fam}.npz', areas=np.array(areas), **draws)
        pd.concat(rows).to_csv(out / f'bayes_{fam}.tsv', sep='\t', index=False)
        pd.DataFrame(diags).to_csv(out / f'bayes_diagnostics_{fam}.tsv', sep='\t', index=False)


def fisher_ci(r, n):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def within_area_rho(d, version):
    """Per area Spearman across participants; mean over areas in Fisher z."""
    p = d.pivot_table(index=['roi', 'subject'], columns='term', values=['y', 'y_odd', 'y_even']).dropna()
    per = {}
    for roi in AREAS:
        g = p.loc[roi]
        if version == 'same fit':
            per[roi] = stats.spearmanr(g[('y', 'target')], g[('y', 'distractor')]).statistic
        else:
            r1 = stats.spearmanr(g[('y_odd', 'target')], g[('y_even', 'distractor')]).statistic
            r2 = stats.spearmanr(g[('y_even', 'target')], g[('y_odd', 'distractor')]).statistic
            per[roi] = (r1 + r2) / 2
    return per, p


def cmd_stats(a):
    out = Path(a.out)
    rows, area_rows = [], []
    rng = np.random.default_rng(0)
    for fam, fn in EST.items():
        d = pd.read_csv(fn, sep='\t')
        z = np.load(out / f'area_draws_{fam}.npz')
        areas = list(z['areas'])
        mt, md = z['target'].mean(0), z['distractor'].mean(0)
        r = stats.pearsonr(mt, md).statistic
        rs = stats.spearmanr(mt, md).statistic
        lo, hi = fisher_ci(r, len(areas))
        T, D = z['target'], z['distractor']
        Tc, Dc = T - T.mean(1, keepdims=True), D - D.mean(1, keepdims=True)
        rpost = (Tc * Dc).sum(1) / np.sqrt((Tc ** 2).sum(1) * (Dc ** 2).sum(1))
        import arviz as az
        plo, phi = az.hdi(rpost, hdi_prob=.95)
        rows.append(dict(family=fam, level='across areas (nine area-level posterior means)', estimate='Pearson r',
                         value=r, lo=lo, hi=hi, ci='Fisher z 95% CI', n=len(areas)))
        rows.append(dict(family=fam, level='across areas (nine area-level posterior means)', estimate='Spearman rho',
                         value=rs, lo=np.nan, hi=np.nan, ci='', n=len(areas),
                         p=stats.spearmanr(mt, md).pvalue))
        rows.append(dict(family=fam, level='across areas, posterior of Pearson r (draws paired)', estimate='Pearson r',
                         value=rpost.mean(), lo=plo, hi=phi, ci='95% HDI', n=len(areas), p_gt0=(rpost > 0).mean()))
        for roi, i in zip(areas, range(len(areas))):
            area_rows.append(dict(family=fam, roi=roi, target_mean=mt[i], distractor_mean=md[i]))
        for version in ('same fit', 'split half (target odd / distractor even and vice versa)'):
            per, p = within_area_rho(d, version)
            m = np.tanh(np.mean(np.arctanh(list(per.values()))))
            subs = p.index.get_level_values('subject').unique().to_numpy()
            boots = []
            for _ in range(2000):
                bs = rng.choice(subs, len(subs))
                vals = []
                for roi in AREAS:
                    g = p.loc[roi]
                    g = g.loc[[s for s in bs if s in g.index]]
                    if version == 'same fit':
                        v = stats.spearmanr(g[('y', 'target')], g[('y', 'distractor')]).statistic
                    else:
                        v = (stats.spearmanr(g[('y_odd', 'target')], g[('y_even', 'distractor')]).statistic
                             + stats.spearmanr(g[('y_even', 'target')], g[('y_odd', 'distractor')]).statistic) / 2
                    vals.append(np.arctanh(np.clip(v, -.999, .999)))
                boots.append(np.tanh(np.nanmean(vals)))
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            k_pos = sum(v > 0 for v in per.values())
            rows.append(dict(family=fam, level=f'within area, across participants: {version}',
                             estimate='mean Spearman rho (Fisher z) over nine areas', value=m, lo=lo, hi=hi,
                             ci='participant bootstrap 95% CI', n=len(subs), k_areas_positive=k_pos,
                             per_area='; '.join(f'{k} {v:+.2f}' for k, v in per.items())))
    pd.DataFrame(rows).to_csv(out / 'correlations.tsv', sep='\t', index=False)
    pd.DataFrame(area_rows).to_csv(out / 'area_means.tsv', sep='\t', index=False)
    print(pd.DataFrame(rows)[['family', 'level', 'estimate', 'value', 'lo', 'hi']].round(3).to_string())


def scatter_panel(ax, fam, out, fontsize=5.5, label_offsets=None, dots=True, labels=True, text=True, lims=None,
                  halo=False):
    """Target gain (x) against distractor gain (y): participant × area dots, area-level posterior means with 95% HDIs
    (bayes_{fam}.tsv in out) and the across- and within-area correlations (correlations.tsv in out)."""
    import matplotlib.patheffects as pe
    from retsupp.visualize.paper.paper_style import ROI_COLORS
    out = Path(out)
    d = pd.read_csv(EST[fam], sep='\t')
    b = pd.read_csv(out / f'bayes_{fam}.tsv', sep='\t')
    b = b[b.level == 'area'].set_index(['question', 'unit'])
    p = d.pivot_table(index=['roi', 'subject'], columns='term', values='y').reset_index()
    xl, yl = lims or (((-40, 120), (-25, 45)) if fam == 'dog' else ((-60, 200), (-40, 70)))
    for roi in AREAS if dots else []:
        g = p[p.roi == roi]
        x, y = g.target.clip(*xl), g.distractor.clip(*yl)
        out_ = (g.target != x) | (g.distractor != y)
        ax.scatter(x[~out_], y[~out_], s=5, color=ROI_COLORS[roi], alpha=.35, lw=0, zorder=1)
        ax.scatter(x[out_], y[out_], s=7, marker='^', color=ROI_COLORS[roi], alpha=.35, lw=0, zorder=1)
    for roi in AREAS:
        t, dd = b.loc[('target', roi)], b.loc[('distractor', roi)]
        ax.errorbar(t['mean'], dd['mean'], xerr=[[t['mean'] - t.hdi_lo], [t.hdi_hi - t['mean']]],
                    yerr=[[dd['mean'] - dd.hdi_lo], [dd.hdi_hi - dd['mean']]], fmt='o', ms=4.5,
                    color=ROI_COLORS[roi], mec='w', mew=.5, lw=.9, capsize=0, zorder=3)
        if labels:
            ax.annotate(roi, (t['mean'], dd['mean']), xytext=(label_offsets or {}).get(roi, (3, 3)),
                        textcoords='offset points', fontsize=fontsize, color=ROI_COLORS[roi], zorder=4,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground='w')] if halo else None)
    ax.axhline(0, color='0.7', lw=.6, zorder=0)
    ax.axvline(0, color='0.7', lw=.6, zorder=0)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xlabel('Target gain (%)')
    c = pd.read_csv(out / 'correlations.tsv', sep='\t')
    c = c[c.family == fam]
    ra = c[c.level.str.startswith('across areas (nine')].iloc[0]
    rw = c[c.level.str.contains('split half')].iloc[0]
    if text:
        ax.text(.02, .98, f'Across areas r = {ra.value:+.2f} [{ra.lo:+.2f}, {ra.hi:+.2f}]\n'
                          f'Within areas ρ = {rw.value:+.2f} [{rw.lo:+.2f}, {rw.hi:+.2f}]'.replace('-', '−'),
                transform=ax.transAxes, va='top', fontsize=fontsize)
    return ra, rw, c


def cmd_figure(a):
    import matplotlib.pyplot as plt
    from retsupp.visualize.paper.paper_style import ROI_COLORS, offset_spines, save
    out = Path(a.out)
    fams = ['dog', 'dn']
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.7))
    for ax, fam in zip(axes, fams):
        scatter_panel(ax, fam, out)
        ax.set_title(LABEL[fam], fontsize=8)
        offset_spines(ax)
    axes[0].set_ylabel('Distractor gain (%)')
    fig.subplots_adjust(bottom=.17, wspace=.3)
    save(fig, a.name, LEGEND)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['bayes', 'stats', 'figure'])
    ap.add_argument('--out', default='notes/data/target_vs_distractor_u18_2026-12-09')
    ap.add_argument('--name', default='figS_target_vs_distractor_u18_n28')
    a = ap.parse_args()
    {'bayes': cmd_bayes, 'stats': cmd_stats, 'figure': cmd_figure}[a.cmd](a)
