"""Widths of the sustained and transient gain fields per area (co-author check, update 18, step 1).

Input: ``fit_width_profiles`` outputs on a zero-sum joint fit (DoG main model: ``field_widths_zs_lm_2026-11-14``), one
npz per participant × area with the fitted widths (``sigma_AF`` sustained, ``sigma_dyn`` transient; bounds 0.5 and 8°
in σ) and the per-run least-squares statistics of each field's gains on a 17-point width grid (σ 0.5-8°, log-spaced),
every other parameter held at the fit.

Subcommands
-----------
collect   (local, light) per cell: the fitted σ and FWHM (2.355 σ), whether it sits on a bound, a leave-one-run-out
          jackknife SE of log2 width (the width minimising the profile, refined by a parabola in log σ, recomputed
          without each run; floored at one grid step, 0.25 log2 units, so that cells on a bound are not given a
          spuriously small SE), and dS re-solved at every grid width (target and distractor gains held at the fit)
          with its jackknife SE. Also the descriptive table (median and bootstrap CI per area), the Friedman tests and
          the group widths (the profile summed over participants, as in update 4, against the median of the
          per-participant widths).
bayes     (cluster, PyMC) the hierarchical model of the gain fields (trialwise_meta_bayes: pathways fixed, areas and
          participants random, Student-t, sqrt(SE² + τ²)) on log2 FWHM per field, with and without the SEs and
          without the cells on a bound; pathway contrasts; slope on log2 mean pRF size (gain_meta_zs.slope_model);
          dS per pathway at fixed sustained widths.
figure    (local) supplementary figure: width per area, both fields.

    python -m retsupp.visualize.paper.field_width_stats collect --root /data/ds-retsupp/derivatives/field_widths_zs_lm_2026-11-14 \\
        --out notes/data/field_width_stats_u18_2026-12-09
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FWHM = 2 * np.sqrt(2 * np.log(2))
PW = {'early': ['V1', 'V2', 'V3'], 'dorsal': ['V3AB', 'IPS'], 'occipitotemporal': ['hV4', 'VO', 'LO', 'TO']}
PW_OF = {a: g for g, aa in PW.items() for a in aa}
AREAS = [a for aa in PW.values() for a in aa]
V_SUS = np.array([[0.75], [-0.25]])                    # (g_HP, g_LP) per unit dS (zero-sum direction)
M_DYN = np.array([[1., 0.], [0., 1.], [0., 1.]])       # (g_T, g_D_HP, g_D_LP) from (g_T, g_D)
LO_B, HI_B = 0.5, 8.0
SE_FLOOR = 0.25                                         # one grid step in log2 σ
LEGEND = """
**Supplementary Figure S. Widths of the gain fields per area.** Main model (DoG pRFs, zero-sum sustained field, pRFs and
gain fields fitted jointly), n = 28 (21-28 participants per area). Left, the sustained field; right, the transient field
of the target and the distractor (one width). Dots, the fitted width (FWHM = 2.355 σ) per participant (open circles,
fits that ended on a bound of the fit, σ = 0.5° or 8°, dotted lines); black bars, the median over participants;
diamonds and bars, the area-level posterior mean and 95% HDI of log2 FWHM in the hierarchical model of the gain fields
(each fit weighted by a leave-one-run-out jackknife SE of its width), back-transformed. Purple dashed line, the 5.7°
between neighbouring possible HP locations (diagonals of the 4° ring).
"""
SIZE_TABLE = 'notes/data/hierarchy_gain_terms_zs_lm_2026-11-13_n28_prf_size_axis.tsv'


def solve_profile(A, b, c, M):
    """A (G, R, k, k), b (G, R, k), c (G, R) -> full-data SSE (G,), gains (G, m); leave-one-run-out SSE (R, G) and
    gains (R, G, m)."""
    A2 = np.einsum('ki,grkl,lj->grij', M, A, M)
    b2 = np.einsum('ki,grk->gri', M, b)

    def solve(As, bs, cs):
        g = np.linalg.solve(As, bs[..., None])[..., 0]
        return cs - np.einsum('gi,gi->g', bs, g), g

    sse, g = solve(A2.sum(1), b2.sum(1), c.sum(1))
    R = A.shape[1]
    loo = [solve(A2.sum(1) - A2[:, r], b2.sum(1) - b2[:, r], c.sum(1) - c[:, r]) for r in range(R)]
    return sse, g, np.stack([l[0] for l in loo]), np.stack([l[1] for l in loo])


def refined_argmin(x, y):
    """Minimum of y over the grid x, refined by a parabola through the minimum and its neighbours."""
    i = int(np.argmin(y))
    if i in (0, len(x) - 1):
        return x[i]
    x0, x1, x2 = x[i - 1:i + 2]
    y0, y1, y2 = y[i - 1:i + 2]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    bq = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / den
    if a <= 0:
        return x[i]
    return float(np.clip(-bq / (2 * a), x0, x2))


def jk_se(v):
    R = len(v)
    return float(np.sqrt((R - 1) / R * ((v - v.mean()) ** 2).sum()))


def collect_cells(root, exclude=(1, 2)):
    cells, sens = [], []
    for f in sorted(glob.glob(f'{root}/sub-*/*_widthprof.npz')):
        z = np.load(f, allow_pickle=True)
        s, roi = int(z['subject']), str(z['roi'])
        if s in exclude or roi not in AREAS:
            continue
        lg = np.log2(z['grid'])
        fg = np.asarray(z['fitted_gains'], float)
        base = dict(subject=s, roi=roi, pathway=PW_OF[roi], n_voxels=int(z['n_voxels']),
                    dS=100 * (fg[0] - fg[1]), target=100 * fg[2], distractor=100 * fg[3])
        for field, M, wcol in (('sustained', V_SUS, 'sigma_AF'), ('transient', M_DYN, 'sigma_dyn')):
            key = 'sus' if field == 'sustained' else 'dyn'
            sse, g, loo_sse, loo_g = solve_profile(z[f'{key}_A'], z[f'{key}_b'], z[f'{key}_c'], M)
            sig = float(z[wcol])
            loo_min = np.array([refined_argmin(lg, l) for l in loo_sse])
            bound = 'low' if sig <= LO_B * 1.01 else 'high' if sig >= HI_B * 0.99 else ''
            cells.append(dict(base, field=field, sigma=sig, fwhm=FWHM * sig, log2_fwhm=np.log2(FWHM * sig),
                              bound=bound, at_bound=bool(bound), profile_min_log2_sigma=refined_argmin(lg, sse),
                              se_log2_raw=jk_se(loo_min), se=max(jk_se(loo_min), SE_FLOOR)))
            if field == 'sustained':
                for k, sg in enumerate(z['grid']):
                    sens.append(dict(subject=s, roi=roi, pathway=PW_OF[roi], sigma=sg, fwhm=FWHM * sg,
                                     y=100 * g[k, 0], se=100 * jk_se(loo_g[:, k, 0])))
    return pd.DataFrame(cells), pd.DataFrame(sens)


def median_ci(x, n_boot=5000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    boots = np.median(rng.choice(x, (n_boot, len(x))), axis=1)
    return np.median(x), *np.percentile(boots, [2.5, 97.5])


def describe(c):
    rows = []
    units = [(a, [a]) for a in AREAS] + [(g, aa) for g, aa in PW.items()] + [('all cells', AREAS)]
    for field, cf in c.groupby('field'):
        for unit, aa in units:
            x = cf[cf.roi.isin(aa)]
            m, lo, hi = median_ci(x.fwhm)
            rows.append(dict(field=field, unit=unit, n_cells=len(x), n_participants=x.subject.nunique(),
                             median_sigma=m / FWHM, ci_lo_sigma=lo / FWHM, ci_hi_sigma=hi / FWHM,
                             median_fwhm=m, ci_lo_fwhm=lo, ci_hi_fwhm=hi,
                             n_low_bound=int((x.bound == 'low').sum()), n_high_bound=int((x.bound == 'high').sum()),
                             pct_at_bound=100 * x.at_bound.mean(),
                             median_fwhm_excl_bound=x.loc[~x.at_bound, 'fwhm'].median()))
        # median of per-participant medians (over areas), the alternative to the summed profile
        pp = cf.groupby('subject').fwhm.median()
        m, lo, hi = median_ci(pp)
        rows.append(dict(field=field, unit='participant medians (over areas)', n_cells=len(cf),
                         n_participants=len(pp), median_sigma=m / FWHM, ci_lo_sigma=lo / FWHM, ci_hi_sigma=hi / FWHM,
                         median_fwhm=m, ci_lo_fwhm=lo, ci_hi_fwhm=hi))
        for g, aa in PW.items():
            pp = cf[cf.roi.isin(aa)].groupby('subject').fwhm.median()
            m, lo, hi = median_ci(pp)
            rows.append(dict(field=field, unit=f'participant medians, {g}', n_cells=int(cf.roi.isin(aa).sum()),
                             n_participants=len(pp), median_sigma=m / FWHM, ci_lo_sigma=lo / FWHM,
                             ci_hi_sigma=hi / FWHM, median_fwhm=m, ci_lo_fwhm=lo, ci_hi_fwhm=hi))
    return pd.DataFrame(rows)


def friedman(c):
    rows = []
    for field, cf in c.groupby('field'):
        w = cf.pivot_table(index='subject', columns='roi', values='log2_fwhm')[AREAS].dropna()
        st = stats.friedmanchisquare(*[w[a] for a in AREAS])
        k = len(AREAS)
        rows.append(dict(field=field, test='Friedman over nine areas', n_participants=len(w), df=k - 1,
                         chi2=st.statistic, p=st.pvalue, kendall_W=st.statistic / (len(w) * (k - 1))))
        wp = cf.assign(pw=cf.roi.map(PW_OF)).pivot_table(index='subject', columns='pw', values='log2_fwhm',
                                                         aggfunc='median')[list(PW)].dropna()
        st = stats.friedmanchisquare(*[wp[g] for g in PW])
        rows.append(dict(field=field, test='Friedman over three pathways (participant medians)',
                         n_participants=len(wp), df=2, chi2=st.statistic, p=st.pvalue,
                         kendall_W=st.statistic / (len(wp) * 2)))
        # without the cells on a bound: only participants with all nine areas interior
        wi = cf[~cf.at_bound].pivot_table(index='subject', columns='roi', values='log2_fwhm').reindex(
            columns=AREAS).dropna()
        if len(wi) >= 5:
            st = stats.friedmanchisquare(*[wi[a] for a in AREAS])
            rows.append(dict(field=field, test='Friedman over nine areas, no cell on a bound', n_participants=len(wi),
                             df=k - 1, chi2=st.statistic, p=st.pvalue, kendall_W=st.statistic / (len(wi) * (k - 1))))
    return pd.DataFrame(rows)


def group_profile(profiles_tsv, n_boot=500, seed=0):
    """The update 4 group width: training error above its minimum, summed over participants (and areas), minimum over
    the grid; bootstrap over participants. Reproduced here so that the number has its derivation next to it."""
    pr = pd.read_csv(profiles_tsv, sep='\t')
    pr = pr[~pr.subject.isin([1, 2]) & pr.roi.isin(AREAS)]
    rng = np.random.default_rng(seed)
    rows = []
    for field in ('sus', 'dyn'):
        for unit, aa in [('all areas', AREAS)] + list(PW.items()):
            P = pr[(pr.field == field) & pr.roi.isin(aa)].groupby(['subject', 'sigma']).dsse.sum().unstack()
            best = P.sum().idxmin()
            subs = P.index.to_numpy()
            boots = np.array([P.loc[rng.choice(subs, len(subs))].sum().idxmin() for _ in range(n_boot)])
            rows.append(dict(field='sustained' if field == 'sus' else 'transient', unit=unit, n_participants=len(P),
                             group_fwhm=FWHM * best, boot_lo_fwhm=FWHM * np.percentile(boots, 2.5),
                             boot_hi_fwhm=FWHM * np.percentile(boots, 97.5)))
    return pd.DataFrame(rows)


def cmd_collect(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c, sens = collect_cells(a.root)
    c.to_csv(out / 'cells.tsv', sep='\t', index=False)
    sens.to_csv(out / 'dS_by_sustained_width_cells.tsv', sep='\t', index=False)
    describe(c).to_csv(out / 'widths_by_area.tsv', sep='\t', index=False)
    friedman(c).to_csv(out / 'friedman.tsv', sep='\t', index=False)
    if a.profiles:
        group_profile(a.profiles).to_csv(out / 'group_profile_width.tsv', sep='\t', index=False)
    print(f'{c.subject.nunique()} participants, {len(c) // 2} cells -> {out}')


# ---------------------------------------------------------------- cluster: hierarchical models

def hier(t, use_se=True, seed=0):
    import arviz as az
    from retsupp.visualize.paper import trialwise_meta_bayes as tmb
    tmb.GROUPS, tmb.AREAS, tmb.GROUP_OF = PW, AREAS, PW_OF
    tt = t[['subject', 'roi', 'y', 'se']].reset_index(drop=True)
    idata, areas, groups = tmb.fit(tt, likelihood='t', use_se=use_se, seed=seed)
    s, diag = tmb.summarize(idata, tt, areas, groups, 'x', 'x')
    post = idata.posterior
    extra = []

    def add(level, unit, x):
        x = np.asarray(x).ravel()
        lo, hi = az.hdi(x, hdi_prob=.95)
        extra.append(dict(level=level, unit=unit, mean=x.mean(), hdi_lo=lo, hdi_hi=hi, p_gt0=(x > 0).mean(),
                          p_lt0=(x < 0).mean()))
    ga = post['group_avg']
    for g1, g2 in [('early', 'dorsal'), ('early', 'occipitotemporal'), ('dorsal', 'occipitotemporal')]:
        add('contrast', f'{g1} - {g2}', ga.sel(group=g1) - ga.sel(group=g2))
    add('sd', 'sd_area', post['sd_area'])
    add('sd', 'sd_subject', post['sd_subject'])
    am = post['area_mean'].stack(s=('chain', 'draw')).values               # (area, S)
    add('spread', 'max - min of the nine area means', am.max(0) - am.min(0))
    s = pd.concat([s.drop(columns=['question', 'variant']), pd.DataFrame(extra)], ignore_index=True)
    return s, diag


def cmd_bayes(a):
    from retsupp.visualize.paper.gain_meta_zs import hdi, slope_model
    out = Path(a.out)
    c = pd.read_csv(out / 'cells.tsv', sep='\t')
    rows, diags = [], []
    for field, cf in c.groupby('field'):
        t = cf.assign(y=cf.log2_fwhm)
        for variant, tt, kw in [('with SE', t, {}), ('without SE', t, dict(use_se=False)),
                                ('with SE, no cell on a bound', t[~t.at_bound], {})]:
            s, dg = hier(tt, **kw)
            rows.append(s.assign(field=field, variant=variant, y='log2 FWHM'))
            diags.append({**dg, 'field': field, 'variant': variant})
            print(field, variant, dg, flush=True)
    pd.concat(rows).to_csv(out / 'bayes_log2_fwhm.tsv', sep='\t', index=False)
    # slope of width on the area's mean pRF size, per doubling of pRF size
    size = pd.read_csv(a.size_table, sep='\t').set_index('roi').prf_size_deg
    x_of = np.log2(size).to_dict()
    srows = []
    for field, cf in c.groupby('field'):
        for yname, t in [('log2 FWHM (doublings)', cf.assign(y=cf.log2_fwhm)),
                         ('FWHM (deg)', cf.assign(y=cf.fwhm, se=cf.fwhm * np.log(2) * cf.se))]:
            for sub, tt in [('all cells', t), ('no cell on a bound', t[~t.at_bound])]:
                b, al, div = slope_model(tt, x_of, AREAS)
                srows.append(dict(field=field, y=yname, cells=sub, quantity='slope per doubling of pRF size',
                                  divergences=div, **hdi(b)))
                print(field, yname, sub, srows[-1], flush=True)
    pd.DataFrame(srows).to_csv(out / 'slope_on_prf_size.tsv', sep='\t', index=False)
    # dS at fixed sustained widths (target and distractor gains held at the fit)
    sens = pd.read_csv(out / 'dS_by_sustained_width_cells.tsv', sep='\t')
    drows = []
    for fw in a.fwhm_grid:
        sg = sens.loc[(sens.fwhm - fw).abs().idxmin(), 'sigma']
        t = sens[np.isclose(sens.sigma, sg)]
        s, dg = hier(t)
        drows.append(s.assign(fwhm=FWHM * sg, term='dS', divergences=dg['divergences'], rhat_max=dg['rhat_max']))
        print('dS at FWHM', FWHM * sg, dg, flush=True)
    pd.concat(drows).to_csv(out / 'bayes_dS_by_sustained_width.tsv', sep='\t', index=False)
    pd.DataFrame(diags).to_csv(out / 'bayes_diagnostics.tsv', sep='\t', index=False)


def cmd_fixedsus(a):
    """dS, target and distractor gain re-solved together at fixed sustained widths (``fit_width_profiles
    --fixed-sus-fwhm``), leave-one-run-out jackknife SEs, and the hierarchical model per gain and width (cluster)."""
    from retsupp.visualize.paper.gain_meta_zs import M
    out = Path(a.out)
    rows = []
    for f in sorted(glob.glob(f'{a.root}/sub-*/*_fixedsus.npz')):
        z = np.load(f, allow_pickle=True)
        s, roi = int(z['subject']), str(z['roi'])
        if s in (1, 2) or roi not in AREAS:
            continue
        for w, fw in enumerate(z['fwhm']):
            A = np.einsum('ij,rjk,kl->ril', M.T, z['A'][w], M)
            b = np.einsum('ij,rj->ri', M.T, z['b'][w])
            full = np.linalg.solve(A.sum(0), b.sum(0))
            loo = np.stack([np.linalg.solve(A.sum(0) - A[r], b.sum(0) - b[r]) for r in range(len(A))])
            R = len(A)
            se = np.sqrt((R - 1) / R * ((loo - loo.mean(0)) ** 2).sum(0))
            for k, term in enumerate(['dS', 'target', 'distractor']):
                rows.append(dict(subject=s, roi=roi, pathway=PW_OF[roi], fwhm=float(fw), term=term,
                                 y=100 * full[k], se=100 * se[k]))
    c = pd.DataFrame(rows)
    c.to_csv(out / 'fixed_sustained_width_cells.tsv', sep='\t', index=False)
    print(f'{c.subject.nunique()} participants, {len(c) // (3 * c.fwhm.nunique())} cells', flush=True)
    res, diags = [], []
    for (fw, term), t in c.groupby(['fwhm', 'term']):
        sm, dg = hier(t)
        res.append(sm.assign(fwhm=fw, term=term))
        diags.append({**dg, 'fwhm': fw, 'term': term})
        print(fw, term, dg, flush=True)
    pd.concat(res).to_csv(out / 'bayes_fixed_sustained_width.tsv', sep='\t', index=False)
    pd.DataFrame(diags).to_csv(out / 'bayes_fixed_sustained_width_diagnostics.tsv', sep='\t', index=False)


def cmd_peak(a):
    """Overall sustained FWHM of the hierarchical model, three treatments of the fits on a bound, and the share of the
    field's peak left at the neighbouring possible HP location (5.7° = 4·√2 away): exp(−d² / (2σ²)) per posterior draw."""
    import arviz as az
    from retsupp.visualize.paper import trialwise_meta_bayes as tmb
    tmb.GROUPS, tmb.AREAS, tmb.GROUP_OF = PW, AREAS, PW_OF
    out = Path(a.out)
    c = pd.read_csv(out / 'cells.tsv', sep='\t')
    c = c[c.field == 'sustained'].assign(y=lambda d: d.log2_fwhm)
    whole_grid = np.log2(HI_B / LO_B)                       # 4 log2 units: the whole width range of the fit
    variants = {'(a) all fits, jackknife SE (update 18)': c,
                '(b) without the fits on a bound': c[~c.at_bound],
                '(c) fits on a bound with SE = whole grid (4 log2 units)': c.assign(
                    se=np.where(c.at_bound, whole_grid, c.se))}
    dist = 4 * np.sqrt(2)
    rows = []
    for name, t in variants.items():
        tt = t[['subject', 'roi', 'y', 'se']].reset_index(drop=True)
        idata, _a, _g = tmb.fit(tt, likelihood='t', seed=0)
        post = idata.posterior
        for unit, x in [('all areas', post['mu'])] + [(g, post['group_avg'].sel(group=g)) for g in PW]:
            x = np.asarray(x).ravel()
            fw = 2 ** x
            share = np.exp(-dist ** 2 / (2 * (fw / FWHM) ** 2))
            r = dict(variant=name, unit=unit, n_fits=len(t), divergences=int(idata.sample_stats['diverging'].sum()),
                     rhat_max=float(az.summary(idata, var_names=['mu']).r_hat.max()))
            for k, v in (('fwhm', fw), ('share_of_peak_at_5p7', share)):
                lo, hi = az.hdi(v, hdi_prob=.95)
                r.update({f'{k}_mean': float(np.mean(v)), f'{k}_median': float(np.median(v)), f'{k}_hdi_lo': lo,
                          f'{k}_hdi_hi': hi})
            rows.append(r)
            print(r, flush=True)
    pd.DataFrame(rows).to_csv(out / 'sustained_fwhm_bound_treatments.tsv', sep='\t', index=False)


def cmd_contrasts(a):
    """Pathway contrasts of the sustained log2 FWHM under the three treatments of the fits on a bound (as cmd_peak)."""
    out = Path(a.out)
    c = pd.read_csv(out / 'cells.tsv', sep='\t')
    c = c[c.field == 'sustained'].assign(y=lambda d: d.log2_fwhm)
    whole_grid = np.log2(HI_B / LO_B)
    variants = {'(a) all fits, jackknife SE (update 18)': c,
                '(b) without the fits on a bound': c[~c.at_bound],
                '(c) fits on a bound with SE = whole grid (4 log2 units)': c.assign(
                    se=np.where(c.at_bound, whole_grid, c.se))}
    rows, diags = [], []
    for name, t in variants.items():
        s, dg = hier(t)
        rows.append(s.assign(variant=name, n_fits=len(t)))
        diags.append({**dg, 'variant': name})
        print(name, dg, flush=True)
    pd.concat(rows).to_csv(out / 'sustained_contrasts_bound_treatments.tsv', sep='\t', index=False)
    pd.DataFrame(diags).to_csv(out / 'sustained_contrasts_bound_treatments_diagnostics.tsv', sep='\t', index=False)


# ---------------------------------------------------------------- figure

def cmd_figure(a):
    import matplotlib.pyplot as plt
    from retsupp.visualize.paper.paper_style import ROI_COLORS, offset_spines, save
    out = Path(a.out)
    c = pd.read_csv(out / 'cells.tsv', sep='\t')
    b = pd.read_csv(out / 'bayes_log2_fwhm.tsv', sep='\t')
    b = b[(b.variant == 'with SE') & (b.level == 'area')]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    rng = np.random.default_rng(1)
    titles = {'sustained': 'Sustained field', 'transient': 'Transient field (target and distractor)'}
    for ax, field in zip(axes, ['sustained', 'transient']):
        cf = c[c.field == field]
        for i, roi in enumerate(AREAS):
            x = cf[cf.roi == roi]
            jit = i + rng.uniform(-.22, .22, len(x))
            col = ROI_COLORS[roi]
            ax.scatter(jit[~x.at_bound], x.fwhm[~x.at_bound], s=7, color=col, alpha=.55, lw=0, zorder=2)
            ax.scatter(jit[x.at_bound], x.fwhm[x.at_bound], s=9, facecolor='none', edgecolor=col, lw=.6, alpha=.8,
                       zorder=2)
            m, lo, hi = median_ci(x.fwhm)
            ax.plot([i - .3, i + .3], [m, m], color='k', lw=1.4, zorder=3)
            bb = b[(b.field == field) & (b.unit == roi)].iloc[0]
            ax.errorbar(i + .36, 2 ** bb['mean'], yerr=[[2 ** bb['mean'] - 2 ** bb.hdi_lo],
                                                        [2 ** bb.hdi_hi - 2 ** bb['mean']]],
                        fmt='D', ms=3, color='k', mfc='w', lw=.9, capsize=0, zorder=4)
        for yb in (LO_B * FWHM, HI_B * FWHM):
            ax.axhline(yb, color='0.6', lw=.6, ls=':', zorder=1)
        ax.axhline(4 * np.sqrt(2), color='#7B3294', lw=.7, ls='--', zorder=1)
        ax.set_yscale('log')
        ax.set_ylim(1.0, 24)
        ax.set_yticks([1, 2, 5, 10, 20])
        ax.set_yticklabels(['1', '2', '5', '10', '20'])
        ax.set_xticks(range(len(AREAS)))
        ax.set_xticklabels(AREAS, rotation=0)
        ax.set_title(titles[field], fontsize=8)
        offset_spines(ax)
    axes[0].set_ylabel('Field width, FWHM (°)')
    axes[0].text(-0.4, 4 * np.sqrt(2) * 1.06, 'Neighbouring possible HP locations', color='#7B3294', fontsize=6, ha='left',
                 va='bottom')
    axes[0].text(8.6, HI_B * FWHM * 0.9, 'Bounds of the fit', color='0.45', fontsize=6, ha='right', va='top')
    fig.subplots_adjust(bottom=.12, wspace=.12)
    save(fig, a.name, LEGEND)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('collect')
    p.add_argument('--root', required=True)
    p.add_argument('--profiles', default='notes/data/width_profiles_zero_sum_2026-11-14_profiles.tsv')
    p.add_argument('--out', required=True)
    p = sp.add_parser('bayes')
    p.add_argument('--out', required=True)
    p.add_argument('--size-table', default=SIZE_TABLE)
    p.add_argument('--fwhm-grid', type=float, nargs='+', default=[1.98, 2.80, 3.33, 4.71, 5.60, 6.66])
    p = sp.add_parser('contrasts')
    p.add_argument('--out', required=True)
    p = sp.add_parser('peak')
    p.add_argument('--out', required=True)
    p = sp.add_parser('fixedsus')
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('figure')
    p.add_argument('--out', required=True)
    p.add_argument('--name', default='figS_field_widths_by_area_u18_n28')
    a = ap.parse_args()
    {'collect': cmd_collect, 'bayes': cmd_bayes, 'fixedsus': cmd_fixedsus, 'peak': cmd_peak, 'contrasts': cmd_contrasts, 'figure': cmd_figure}[a.cmd](a)
