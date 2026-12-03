"""Do the DN pRF parameters (b, d, b/d) go with the attentional gains? (question of T. Knapen, exploratory)

DN: N = (a C + b) / (c |a| S + d) - b/d. Multiplying a, b and d by one constant leaves N unchanged, so b and d alone
are set only up to a free scale per voxel. Scale-free: b/d (in units of BOLD), b/a and d/a. Raw b and d are reported too.

Parameters, per subject x area the median over voxels of the log10 (reliable voxels of the ladder, rf_amplitude > 0):
  joint   DN zero-sum joint gain-field fit (pRFs and gains fitted together; voxels of the fit)
  nogain  DN pRFs without gain fields, per-area HRF, three cross-validation folds (mean over folds); same voxels
Gains per subject x area (%): target, distractor, dS (HP - LP) of the joint zero-sum fit, DoG (main) or DN pRFs.
Independent-data check: parameters of a fold's training runs vs gains re-solved from its held-out runs (per-run
A, b of the DoG fit; pRFs, widths and item weight of the all-runs fit held), rho averaged over folds.

Levels: area (across participants in each area, BH over nine areas), pooled (both variables ranked within area, then
one correlation over all cells: between-participant only), withinsub (Spearman over areas in each participant, Wilcoxon
over participants), areas (medians of the nine areas), blob (all cells). Blob and pooled: participant-bootstrap CI and
p. ``partial`` = same after removing ranks of log pRF size and log n voxels.

    PYTHONPATH=. ~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.dn_params_vs_gains
"""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from retsupp.modeling.cv.fit_prf_cv import make_fold_assignments
from retsupp.utils.data import Subject
from retsupp.visualize.paper.gain_meta_zs import M, NAMES
from retsupp.visualize.paper.paper_style import ROI_ORDER, ROI_X

D = Path('/data/ds-retsupp/derivatives')
JOINT = D / 'af_prf_cv_ladder_nested_full_bounded_maxsd20_dn_reliable_roihrf_zs_lm' / 'm5_TDS_dS_zs'
NOGAIN = D / 'prf_cv_roi_jointhrf'
DOGW = D / 'field_widths_zs_lm_2026-11-14'
OUT = Path('notes/data/dn_params_vs_gains_2026-12-03')
PARS = ['b', 'd', 'b/d', 'b/a', 'd/a']
TERMS = ['target', 'distractor', 'dS']
RNG = np.random.default_rng(0)
FLOOR = 1e-3


def logs(v, amp):
    v = v[v[amp] > 0]
    b, d, a = (np.log10(v[c].clip(lower=FLOOR)) if c != amp else np.log10(v[c])
               for c in ('neural_baseline', 'surround_baseline', amp))
    return pd.DataFrame({'b': b, 'd': d, 'b/d': b - d, 'b/a': b - a, 'd/a': d - a, 'sd': np.log10(v.sd)}).assign(
        subject=v.subject, roi=v.roi)


def cells(x):
    return x.groupby(['subject', 'roi']).median().reset_index()


def load():
    j = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(JOINT.glob('sub-*/*_cv-params.tsv'))])
    n = j.groupby(['subject', 'roi']).size().rename('n_vox').reset_index()
    joint = cells(logs(j, 'amplitude')).merge(n)
    key = j[['subject', 'roi', 'voxel_id']].rename(columns={'voxel_id': 'voxel_index'})
    fold = []
    for s in sorted(j.subject.unique()):
        for k in range(3):
            st = NOGAIN / f'sub-{s:02d}' / f'sub-{s:02d}_fold-{k}_dn_final2_stage-3'
            r = pd.read_csv(f'{st}_cvr2.tsv.gz', sep='\t')[['voxel_index']]
            p = pd.read_pickle(f'{st}_pars.pkl.gz').reset_index(drop=True)
            assert len(r) == len(p)
            v = key[key.subject == s].merge(pd.concat([r, p], axis=1), on='voxel_index')
            assert len(v) >= .95 * (key.subject == s).sum(), (s, k, len(v))
            fold.append(cells(logs(v, 'rf_amplitude')).assign(fold=k))
    fold = pd.concat(fold)
    nogain = fold.groupby(['subject', 'roi'])[PARS + ['sd']].mean().reset_index().merge(n)
    return dict(joint=joint, nogain=nogain), fold


def gains(fam):
    f = {'dog': 'gain_meta_zs_dog_2026-11-25', 'dn': 'gain_meta_zs_dn_2026-11-26'}[fam]
    e = pd.read_csv(f'notes/data/{f}/estimates.tsv', sep='\t')
    return e.pivot(index=['subject', 'roi'], columns='term', values='y').reset_index()


def heldout_gains():
    rows = []
    for f in sorted(glob.glob(f'{DOGW}/sub-*/*_widthprof.npz')):
        z = np.load(f, allow_pickle=True)
        s, roi = int(z['subject']), str(z['roi'])
        if s in (1, 2) or roi not in ROI_ORDER:
            continue
        assert list(z['gain_names']) == NAMES
        runs = [tuple(int(i) for i in r) for r in z['runs']]
        A, b = np.einsum('ij,rjk,kl->ril', M.T, z['A'], M), np.einsum('ij,rj->ri', M.T, z['b'])
        for k, fr in enumerate(make_fold_assignments(Subject(s, '/data/ds-retsupp'))):
            ix = np.array([r in [tuple(q) for q in fr] for r in runs])
            g = 100 * np.linalg.lstsq(A[ix].sum(0), b[ix].sum(0), rcond=None)[0]
            rows.append(dict(subject=s, roi=roi, fold=k, dS=g[0], target=g[1], distractor=g[2]))
    return pd.DataFrame(rows)


def rho(a, b):
    return stats.spearmanr(a, b).statistic


def resid(v, X):
    X = np.column_stack([np.ones(len(v))] + [stats.rankdata(x) for x in X])
    r = stats.rankdata(v)
    return r - X @ np.linalg.lstsq(X, r, rcond=None)[0]


def within_rank(d, c):
    return d.groupby('roi')[c].transform(lambda x: (x.rank() - .5) / len(x))


def boot(d, f, n=2000):
    g = {s: x for s, x in d.groupby('subject')}
    k = list(g)
    v = np.array([f(pd.concat([g[s] for s in RNG.choice(k, len(k))])) for _ in range(n)])
    return *np.percentile(v, [2.5, 97.5]), min(1, 2 * min(((v <= 0).sum() + 1), ((v >= 0).sum() + 1)) / (n + 1))


def analyse(P, G):
    rows = []
    for (src, fam, par, term) in [(s, f, p, t) for s in P for f in G for p in PARS for t in TERMS]:
        d = P[src].merge(G[fam], on=['subject', 'roi'])
        d = d[~d.subject.isin([1, 2])].rename(columns={par: 'x', term: 'y'})
        base = dict(params=src, gains=fam, par=par, term=term)
        for a in ROI_ORDER:
            q = d[d.roi == a]
            r, p = stats.spearmanr(q.x, q.y)
            rows.append(dict(base, level='area', unit=a, rho=r, p=p, n=len(q)))
        d['xr'], d['yr'] = within_rank(d, 'x'), within_rank(d, 'y')
        c = [within_rank(d, 'sd'), within_rank(d, 'n_vox')]
        for nm, x, y in [('pooled', d.xr, d.yr), ('pooled_partial', resid(d.xr, c), resid(d.yr, c)), ('blob', d.x, d.y),
                         ('blob_partial', resid(d.x, [d.sd, d.n_vox]), resid(d.y, [d.sd, d.n_vox]))]:
            e = pd.DataFrame(dict(subject=d.subject.values, x=np.asarray(x), y=np.asarray(y)))
            lo, hi, p = boot(e, lambda q: np.corrcoef(stats.rankdata(q.x), stats.rankdata(q.y))[0, 1])
            rows.append(dict(base, level=nm, unit='all', rho=rho(e.x, e.y), lo=lo, hi=hi, p=p, n=len(e)))
        ws = d.groupby('subject').apply(lambda q: rho(q.x, q.y) if len(q) >= 6 else np.nan).dropna()
        rows.append(dict(base, level='withinsub', unit='all', rho=ws.median(), p=stats.wilcoxon(ws).pvalue, n=len(ws)))
        m = d.groupby('roi')[['x', 'y', 'sd']].median()
        r, p = stats.spearmanr(m.x, m.y)
        rows.append(dict(base, level='areas', unit='all', rho=r, p=p, n=9))
        rows.append(dict(base, level='areas_sizectrl', unit='all', rho=np.corrcoef(resid(m.x, [m.sd]), resid(m.y, [m.sd]))[0, 1], n=9))
    r = pd.DataFrame(rows)
    k = r.level == 'area'
    r.loc[k, 'q'] = r[k].groupby(['params', 'gains', 'par', 'term']).p.transform(lambda x: multipletests(x, method='fdr_bh')[1])
    return r


def reliability(fold):
    rows = []
    for par in PARS:
        w = fold.pivot_table(index=['subject', 'roi'], columns='fold', values=par).reset_index()
        for a in ROI_ORDER:
            q = w[w.roi == a]
            rows.append(dict(par=par, roi=a, rho=np.mean([rho(q[i], q[j]) for i, j in ((0, 1), (0, 2), (1, 2))])))
    return pd.DataFrame(rows)


def heldout(fold, h):
    rows = []
    for par in PARS:
        for term in TERMS:
            m = fold[['subject', 'roi', 'fold', par]].merge(h[['subject', 'roi', 'fold', term]], on=['subject', 'roi', 'fold'])
            m['x'] = m.groupby(['roi', 'fold'])[par].rank(pct=True)
            m['y'] = m.groupby(['roi', 'fold'])[term].rank(pct=True)
            f = lambda q: np.corrcoef(q.x, q.y)[0, 1]
            lo, hi, p = boot(m, f)
            rows.append(dict(par=par, term=term, rho=f(m), lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows)


def spread(y, gap):
    """Label heights at least gap apart, in the order of y, centred on the values they belong to."""
    o = np.argsort(y)
    v = np.asarray(y, float)[o].copy()
    for _ in range(500):
        for k in range(len(v) - 1):
            m = gap - (v[k + 1] - v[k])
            if m > 1e-9:
                v[k] -= m / 2
                v[k + 1] += m / 2
    out = np.empty_like(v)
    out[o] = v
    return out


def med_ci(v):
    v = np.asarray(v)
    b = np.median(RNG.choice(v, (4000, len(v))), axis=1)
    return np.median(v), *np.percentile(b, [2.5, 97.5])


def figure(d, r):
    from retsupp.visualize.paper.paper_style import DISTRACTOR, DOUBLE, FG, HP, MUTED, TARGET, letter, offset_spines, roi_axis, save
    col = dict(target=TARGET, distractor=DISTRACTOR, dS=HP)
    title = dict(target='Target gain', distractor='Distractor gain', dS='HP − LP gain')
    z = r[(r.params == 'joint') & (r.gains == 'dog') & (r.par == 'b/d')]
    num = lambda v: f'{v:.2f}'.replace('-', '−').replace('0.', '.')
    fig = plt.figure(figsize=(DOUBLE, 8.6))
    gs = fig.add_gridspec(4, 3, left=.085, right=.975, top=.935, bottom=.08, hspace=.85, wspace=.36, height_ratios=[1, 1.1, .85, .85])
    by = pd.read_csv(OUT / 'bayes_slopes.tsv', sep='\t')
    by = by[by.xerr]
    pfmt = lambda v: 'p < .001' if v < .001 else f'p = {v:.3f}'.replace('0.', '.') if v < .01 else f'p = {v:.2f}'.replace('0.', '.')
    two = lambda v: ('<.01' if v < .005 else '>.99' if v > .995 else f'{v:.2f}'.replace('0.', '.'))

    def row_of(ax, label, xs, vals, first):
        tr = ax.get_xaxis_transform()
        for x, v in zip(xs, vals):
            ax.text(x, 1.03, two(v), transform=tr, fontsize=5.5, ha='center', va='bottom', color='.3')
        if first:
            ax.text(-.06, 1.03, label, transform=ax.transAxes, fontsize=5.5, ha='right', va='bottom', color='.3')

    XT = [-2, 0, 2]
    for j, t in enumerate(TERMS):
        c = col[t]
        ax = fig.add_subplot(gs[0, j])
        ax.axhline(0, color=MUTED, lw=.6, ls='--', zorder=0)
        ax.scatter(d['b/d'], d[t], s=9, color=c, alpha=.4, lw=0, clip_on=False)
        ax.set_yscale('symlog', linthresh=20, linscale=.7)
        yt = [-100, -20, 0, 20, 100, 500]
        ax.set_yticks(yt, [f'{v}'.replace('-', '−') for v in yt])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_ylim(-700, 600)
        ax.set_title(title[t], color=c, fontsize=8, pad=5, fontweight='bold')
        q = z[(z.term == t) & (z.level != 'area')].set_index('level')
        ax.text(.02, .02, f"ρ = {num(q.rho['blob'])}, {pfmt(q.p['blob'])}", transform=ax.transAxes, fontsize=7, color=FG)
        ax.set_xlim(-3.8, 3.8)
        ax.set_xticks(XT, [f'{10.**v:g}' for v in XT])
        ax.set_xlabel('b/d (log scale)')
        offset_spines(ax)
        if j == 0:
            ax.set_ylabel('Gain (%)')
            letter(ax, 'a', x=-.2, y={'a': 1.2, 'b': 1.09, 'c': 1.2, 'd': 1.2}['a'])

        ax = fig.add_subplot(gs[1, j])
        ax.axhline(0, color=MUTED, lw=.6, ls='--', zorder=0)
        pts = {}
        for a in ROI_ORDER:
            w = d[d.roi == a]
            (x, x0, x1), (y, y0, y1) = med_ci(w['b/d']), med_ci(w[t])
            ax.plot([x0, x1], [y, y], color=c, lw=.8, alpha=.45)
            ax.plot([x, x], [y0, y1], color=c, lw=.8, alpha=.45)
            ax.plot(x, y, 'o', ms=4.5, mfc=c, mec=FG, mew=.6, zorder=4)
            pts[a] = (x, y)
        ax.set_xlim(-2.9, 4.)
        lo, hi = ax.get_ylim()
        if t == 'distractor':
            lo, hi = -15, hi
        pad = .14 * (hi - lo)
        lo -= pad
        ax.set_ylim(lo, hi)
        side = [a for a in ROI_ORDER if a not in ('IPS',)]
        ys = spread([pts[a][1] for a in side], .085 * (hi - lo))
        ys = ys + max(0, lo + .03 * (hi - lo) - ys.min()) - max(0, ys.max() - hi)
        for a, yl in zip(side, ys):
            ax.plot([pts[a][0], 2.62], [pts[a][1], yl], color='.75', lw=.5, zorder=1)
            ax.text(2.7, yl, a, fontsize=6.5, va='center', color=FG, zorder=5,
                    bbox=dict(fc='w', ec='none', pad=.4))
        ax.annotate('IPS', pts['IPS'], xytext=(4, 4), textcoords='offset points', fontsize=6.5, color=FG)
        ax.text(.02, .02, f"ρ = {num(q.rho['areas'])}, {pfmt(q.p['areas'])}", transform=ax.transAxes, fontsize=7, color=FG)
        ax.set_xticks(XT, [f'{10.**v:g}' for v in XT])
        ax.set_xlabel('b/d (log scale)')
        offset_spines(ax)
        if j == 0:
            ax.set_ylabel('Median gain (%)')
            letter(ax, 'b', x=-.2, y={'a': 1.2, 'b': 1.09, 'c': 1.2, 'd': 1.2}['b'])

        ax = fig.add_subplot(gs[2, j])
        ax.axhline(0, color=MUTED, lw=.6, ls='--', zorder=0)
        for a in ROI_ORDER:
            w = d[d.roi == a].dropna(subset=['b/d', t])
            x, y = w['b/d'].values, w[t].values
            b = []
            for _ in range(2000):
                i = RNG.integers(0, len(w), len(w))
                b.append(rho(x[i], y[i]))
            l, h = np.nanpercentile(b, [2.5, 97.5])
            ax.plot([ROI_X[a]] * 2, [l, h], color=c, lw=1.1, alpha=.6)
            ax.plot(ROI_X[a], z[(z.term == t) & (z.unit == a)].rho.item(), 'o', ms=4.5, mfc=c, mec=FG, mew=.6, zorder=4)
        ax.set_ylim(-1.05, .85)
        ax.set_yticks([-.8, -.4, 0, .4, .8], ['−.8', '−.4', '0', '.4', '.8'])
        offset_spines(ax)
        roi_axis(ax)
        p = z[(z.term == t) & (z.level == 'pooled')].iloc[0]
        ax.axhspan(p.lo, p.hi, color=c, alpha=.13, lw=0, zorder=0)
        ax.axhline(p.rho, color=c, lw=.9, zorder=1)
        ax.text(.985, .02, f'All areas: ρ = {num(p.rho)}, {pfmt(p.p)}', transform=ax.transAxes, fontsize=6.5, color=FG, ha='right', va='bottom')
        if j == 0:
            ax.set_ylabel('Spearman ρ')
            letter(ax, 'c', x=-.2, y={'a': 1.2, 'b': 1.09, 'c': 1.2, 'd': 1.2}['c'])
        row_of(ax, 'p', [ROI_X[a] for a in ROI_ORDER], [z[(z.term == t) & (z.unit == a)].p.item() for a in ROI_ORDER], j == 0)

        ax = fig.add_subplot(gs[3, j])
        ax.axhline(0, color=MUTED, lw=.6, ls='--', zorder=0)
        xs = {'All': -2.2, **ROI_X}
        for u, x in xs.items():
            for src, dx in (('joint', -1), ('nogain', 1)):
                dx = dx * (.28 if u == 'All' else .17)
                w = by[(by.term == t) & (by.unit == u) & (by.params == src)].iloc[0]
                ax.plot([x + dx] * 2, [w.lo, w.hi], color=c, lw=1.6 if u == 'All' else 1., alpha=.6 if src == 'joint' else .4)
                ax.plot(x + dx, w['mean'], 'o', ms=5. if u == 'All' else 4., mfc=c if src == 'joint' else 'w', mec=FG if src == 'joint' else c,
                        mew=.7, zorder=4)
        ax.set_ylim(-.5, .8)
        ax.set_yticks([-.4, 0, .4, .8], ['−.4', '0', '.4', '.8'])
        offset_spines(ax)
        roi_axis(ax, group_fontsize=5.5)
        ax.set_xlim(-2.9, max(ROI_X.values()) + .6)
        ax.set_xticks([xs[u] for u in xs], ['All areas'] + ROI_ORDER)
        row_of(ax, 'P(> 0)', list(xs.values()), [by[(by.term == t) & (by.unit == u) & (by.params == 'joint')].p_pos.item() for u in xs], j == 0)
        if j == 0:
            ax.set_ylabel('Slope (SD per SD)')
            letter(ax, 'd', x=-.2, y={'a': 1.2, 'b': 1.09, 'c': 1.2, 'd': 1.2}['d'])
        if j == 2:
            for yy, lab, mf, me in ((.86, 'pRFs fitted with gains', c, FG), (.70, 'pRFs fitted without', 'w', c)):
                ax.plot(.36, yy, 'o', ms=4, mfc=mf, mec=me, mew=.7, transform=ax.transAxes)
                ax.text(.4, yy, lab, transform=ax.transAxes, fontsize=6, va='center', color=FG)
    heads = ['Every participant × area', 'Area medians: do areas with a higher b/d have a higher gain?',
             'Within each area: do participants with a higher b/d have a higher gain? (rank correlation)',
             'The same question in one hierarchical model with measurement error in b/d and gain (slope, 0 = no relation)']
    fig.canvas.draw()
    for k, (h, dy) in enumerate(zip(heads, (.034, .016, .026, .026))):
        bb = gs[k, 0].get_position(fig)
        fig.text(.085, bb.y1 + dy, h, fontsize=7.5, fontweight='bold', color=FG, va='bottom', ha='left')
    save(fig, 'figS_dn_bd_vs_gains_n28', f"""**The ratio of the DN activation and normalization constants (b/d) and the attentional gains.** b/d: median over voxels of log b/d per participant × area, zero-sum joint DN gain-field fit (only ratios are identified: a, b and d share one free scale). Gains: zero-sum joint DoG gain-field fit. a, Every participant × area ({len(d)} pairs, {d.subject.nunique()} participants); y axis linear within ±20%, logarithmic beyond; ρ, Spearman correlation over all pairs (participant bootstrap: target p = {z[(z.level=='blob')&(z.term=='target')].p.item():.2f}, distractor p = {z[(z.level=='blob')&(z.term=='distractor')].p.item():.2f}, HP − LP p = {z[(z.level=='blob')&(z.term=='dS')].p.item():.2f}). b, Median over participants per area with bootstrapped 95% CIs; ρ, Spearman correlation over the nine areas. c, Spearman correlation across participants in each area with bootstrapped 95% CIs; line and band, the correlation over all areas after ranking both variables within each area, with its participant-bootstrap 95% CI; numbers above, uncorrected p. No area survives Benjamini-Hochberg correction over the nine areas (smallest q = {z[z.level == 'area'].q.min():.2f}). d, Hierarchical model over all areas and participants, one per gain: slope of gain on b/d between participants, within area, with partial pooling over areas, a participant offset, Student-t residuals, the jackknife standard error of every gain and the jackknife standard error (over training folds) of every log b/d (errors in variables). Both variables are in robust SD of the area (log b/d winsorised at 3 SD). Points and lines, posterior mean and 95% HDI; All areas, the mean slope; numbers above, posterior probability of a positive slope (filled symbols). Filled, b/d from the joint DN fit with gain fields (its b/d error is taken from the fold fits); open, from DN pRFs fitted without gain fields. All areas, filled / open: {'; '.join(f"{title[t].lower().replace('hp − lp', 'HP − LP')} " + ' / '.join(f"{w['mean']:.2f} [{w.lo:.2f}, {w.hi:.2f}], P(> 0) = {w.p_pos:.2f}" for w in [by[(by.term == t) & (by.unit == 'All') & (by.params == m)].iloc[0] for m in ('joint', 'nogain')]) for t in TERMS)}. Exploratory.""")


if __name__ == '__main__':
    import sys
    if '--plot-only' in sys.argv:
        figure(pd.read_csv(OUT / 'cells_joint.tsv', sep='\t').merge(gains('dog'), on=['subject', 'roi']),
               pd.read_csv(OUT / 'correlations.tsv', sep='\t'))
        sys.exit()
    P, fold = load()
    G = {f: gains(f) for f in ('dog', 'dn')}
    r = analyse(P, G)
    for k, v in P.items():
        v.to_csv(OUT / f'cells_{k}.tsv', sep='\t', index=False)
    r.to_csv(OUT / 'correlations.tsv', sep='\t', index=False)
    rel = reliability(fold); rel.to_csv(OUT / 'reliability.tsv', sep='\t', index=False)
    h = heldout(fold, heldout_gains()); h.to_csv(OUT / 'heldout.tsv', sep='\t', index=False)
    figure(P['joint'].merge(G['dog'], on=['subject', 'roi']), r)
    pd.set_option('display.width', 250)
    print(rel.pivot(index='par', columns='roi', values='rho')[ROI_ORDER].round(2))
    s = P['joint'].merge(P['nogain'], on=['subject', 'roi'], suffixes=('', '_n'))
    print('joint vs nogain', {p: round(np.mean([rho(q[p], q[p + '_n']) for _, q in s.groupby('roi')]), 2) for p in PARS})
    print(h.round(3).to_string())
    print(r[r.level != 'area'].round(3).pivot_table(index=['params', 'gains', 'term', 'par'], columns='level', values=['rho', 'p']).to_string())
    a = r[(r.level == 'area') & (r.gains == 'dog')]
    print(a[a.par.isin(['b', 'b/d'])].pivot_table(index=['params', 'par', 'term'], columns='unit', values='rho')[ROI_ORDER].round(2).to_string())
    a = r[r.level == 'area']
    print('p<.05:', a.groupby(['params', 'gains']).p.apply(lambda x: ((x < .05).sum(), len(x))), a[a.q < .05].round(3).to_string())
