"""DN parameters against the attentional gains, mixed models with and without area (co-author check, update 18, step 3).

Per participant × area: the median over the fit's voxels of log10 b, d, b/d, b/a and d/a of the DN pRF (Aqil et al.,
2021), from the DN joint gain-field fit (``joint``) or from DN pRFs fitted without gain fields (``nogain``, per-area HRF,
mean over three folds; the same voxels), as built by ``dn_params_vs_gains`` (``notes/data/dn_params_vs_gains_2026-12-03``,
cells_joint.tsv / cells_nogain.tsv). Only b/d, b/a and d/a are identified: a, b and d share one free scale per voxel,
so raw b and d carry that scale.

Gains (%) per cell: dS, target, distractor of the zero-sum joint fit with DoG pRFs (main model) or DN pRFs, with their
jackknife SEs (``gain_meta_zs`` estimates.tsv).

Model, per parameter × gain × pRF family of the gains × parameter source:

    gain[s, a] ~ Student-t(ν, α + β·x[s, a] + [γ_area] + w_s, sqrt(SE² + τ²)),  w_s ~ N(0, σ_s)

with x the parameter z-scored over the cells (β in % of gain per SD of the log10 parameter), participant as random
effect, and the nine areas as fixed effects (sum-to-zero) or not. With area in the model, β is the relation within
areas; without it, β also carries differences between areas. ``bayes`` runs the PyMC models (cluster); ``freq`` the
same two models by REML (statsmodels MixedLM, unweighted) as a check (local, light).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

AREAS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
SRC = Path('notes/data/dn_params_vs_gains_2026-12-03')
EST = {'dog': 'notes/data/gain_meta_zs_dog_2026-11-25/estimates.tsv',
       'dn': 'notes/data/gain_meta_zs_dn_2026-11-26/estimates.tsv'}
PARS = ['b', 'd', 'b/d', 'b/a', 'd/a']
TERMS = ['dS', 'target', 'distractor']


def table(source, gains):
    p = pd.read_csv(SRC / f'cells_{source}.tsv', sep='\t')
    g = pd.read_csv(EST[gains], sep='\t')
    t = g.merge(p, on=['subject', 'roi'])
    return t[t.roi.isin(AREAS)].reset_index(drop=True)


def fit_one(t, par, area_fe, seed=0):
    import arviz as az
    import pymc as pm
    x = t[par].to_numpy()
    x = (x - x.mean()) / x.std()
    y, se = t.y.to_numpy(), t.se.to_numpy()
    subs = sorted(t.subject.unique())
    si = t.subject.map({s: i for i, s in enumerate(subs)}).to_numpy()
    ai = t.roi.map({a: i for i, a in enumerate(AREAS)}).to_numpy()
    sy = float(np.std(y))
    with pm.Model():
        al = pm.Normal('alpha', 0, 2 * sy)
        be = pm.Normal('beta', 0, 2 * sy)
        sd_s = pm.HalfNormal('sd_subject', sy)
        tau = pm.HalfNormal('tau', sy)
        w = sd_s * pm.Normal('w_z', 0, 1, shape=len(subs))
        mu = al + be * x + w[si]
        if area_fe:
            g_raw = pm.Normal('g_raw', 0, 2 * sy, shape=len(AREAS) - 1)
            g = pm.math.concatenate([g_raw, -g_raw.sum(keepdims=True)])
            mu = mu + g[ai]
        pm.StudentT('y', nu=pm.Gamma('nu', 2, .1), mu=mu, sigma=pm.math.sqrt(se ** 2 + tau ** 2), observed=y)
        idata = pm.sample(draws=2000, tune=2000, chains=4, target_accept=.99, random_seed=seed, progressbar=False,
                          nuts_sampler='nutpie')
    b = idata.posterior['beta'].values.ravel()
    lo, hi = az.hdi(b, hdi_prob=.95)
    s = az.summary(idata, var_names=['beta', 'alpha', 'sd_subject', 'tau'])
    return dict(beta=b.mean(), hdi_lo=lo, hdi_hi=hi, p_gt0=(b > 0).mean(),
                divergences=int(idata.sample_stats['diverging'].sum()), rhat_max=float(s.r_hat.max()),
                ess_bulk_min=float(s.ess_bulk.min()))


def cmd_bayes(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fn = out / f'bayes_{a.source}_{a.gains}.tsv'
    t0 = table(a.source, a.gains)
    for term in TERMS:
        t = t0[t0.term == term]
        for par in PARS:
            for area_fe in (False, True):
                r = fit_one(t, par, area_fe)
                rows.append(dict(source=a.source, gains=a.gains, term=term, par=par,
                                 area_fixed_effect=area_fe, n_cells=len(t), n_participants=t.subject.nunique(), **r))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(fn, sep='\t', index=False)


def cmd_freq(a):
    import statsmodels.formula.api as smf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in ('joint', 'nogain'):
        for gains in ('dog', 'dn'):
            t0 = table(source, gains)
            for term in TERMS:
                t = t0[t0.term == term].copy()
                for par in PARS:
                    t['x'] = (t[par] - t[par].mean()) / t[par].std(ddof=0)
                    for area_fe, f in ((False, 'y ~ x'), (True, 'y ~ x + C(roi, Sum)')):
                        m = smf.mixedlm(f, t, groups=t.subject).fit(reml=True)
                        lo, hi = m.conf_int().loc['x']
                        rows.append(dict(source=source, gains=gains, term=term, par=par, area_fixed_effect=area_fe,
                                         beta=m.params['x'], ci_lo=lo, ci_hi=hi, p=m.pvalues['x'], n_cells=len(t)))
    pd.DataFrame(rows).to_csv(out / 'mixedlm_unweighted.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['bayes', 'freq'])
    ap.add_argument('--source', choices=['joint', 'nogain'], default='nogain')
    ap.add_argument('--gains', choices=['dog', 'dn'], default='dog')
    ap.add_argument('--out', default='notes/data/dn_bd_mixed_u18_2026-12-09')
    a = ap.parse_args()
    {'bayes': cmd_bayes, 'freq': cmd_freq}[a.cmd](a)
