"""One hierarchical model per gain that splits the b/d-gain relation into three levels, each with its own correlation.

    latent log b/d  X[s,a] = m0 + Ax[a] + Sx[s] + Cx[s,a]          x_obs ~ N(X, se_x)
    latent gain     Y[s,a] = g0 + Ay[a] + Sy[s] + Cy[s,a]          y_obs ~ t(Y, se_y)
    corr(Ax, Ay) = rho_area (9 areas), corr(Sx, Sy) = rho_subject (participants, shared over areas),
    corr(Cx, Cy) = rho_cell (participant-specific deviation within an area); each rho ~ U(-1, 1).

SDs of Cx, Cy differ per area (the gains of some areas are far noisier). y, se_y: zero-sum joint DoG fit, run jackknife.
x, se_x: as in dn_params_vs_gains_bayes (log10 b/d winsorised at 3 robust SD within area), here not standardised.
``--recover``: simulated data with known correlations, real design and SEs.

    PYTHONPATH=. ~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.dn_params_vs_gains_bayes_levels [--recover]
"""
import sys

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from retsupp.visualize.paper.dn_params_vs_gains_bayes import EST, OUT, mad
from retsupp.visualize.paper.paper_style import ROI_ORDER

RHO = ['rho_area', 'rho_subject', 'rho_cell']


def table(src, term):
    e = pd.read_csv(EST, sep='\t')
    fo = pd.read_csv(f'{OUT}/cells_folds.tsv', sep='\t').groupby(['subject', 'roi'])['b/d']
    v = fo.apply(lambda q: 2 / 3 * ((q - q.mean()) ** 2).sum()).rename('vx').reset_index()
    v['vx'] = (2 * v.vx + 4 * v.groupby('roi').vx.transform('median')) / 6
    c = pd.read_csv(f'{OUT}/cells_{src}.tsv', sep='\t').merge(v, on=['subject', 'roi'])
    t = e[e.term == term].merge(c[['subject', 'roi', 'b/d', 'vx']], on=['subject', 'roi']).reset_index(drop=True)
    g = t.groupby('roi')['b/d']
    med, s = g.transform('median'), g.transform(mad)
    t['x'] = t['b/d'].clip(med - 3 * s, med + 3 * s)
    t['sx'] = np.sqrt(t.vx)
    k = mad(t.y)
    t['yz'], t['sy'] = t.y / k, t.se / k
    return t


def fit(t, seed=0, draws=6000):
    areas = [a for a in ROI_ORDER if a in set(t.roi)]
    subs = sorted(t.subject.unique())
    ai = t.roi.map({a: i for i, a in enumerate(areas)}).values
    si = t.subject.map({s: i for i, s in enumerate(subs)}).values
    A, S, N = len(areas), len(subs), len(t)
    with pm.Model():
        r = {n: pm.Uniform(n, -1, 1) for n in RHO}
        za, za2 = pm.Normal('za', 0, 1, shape=A), pm.Normal('za2', 0, 1, shape=A)
        zs, zs2 = pm.Normal('zs', 0, 1, shape=S), pm.Normal('zs2', 0, 1, shape=S)
        zc = pm.Normal('zc', 0, 1, shape=N)
        sxa, sya = pm.HalfNormal('sxa', 1), pm.HalfNormal('sya', 1.5)
        sxs, sys_ = pm.HalfNormal('sxs', .5), pm.HalfNormal('sys', .7)
        sxc, syc = pm.HalfNormal('sxc', 1, shape=A), pm.HalfNormal('syc', 2, shape=A)
        X = pm.Normal('m0', 1, 1) + sxa * za[ai] + sxs * zs[si] + sxc[ai] * zc
        pm.Normal('xo', X, t.sx.values, observed=t.x.values)
        o = lambda n: pm.math.sqrt(1 - r[n] ** 2)
        Y = (pm.Normal('g0', 0, 1) + sya * (r['rho_area'] * za + o('rho_area') * za2)[ai]
             + sys_ * (r['rho_subject'] * zs + o('rho_subject') * zs2)[si] + syc[ai] * r['rho_cell'] * zc)
        pm.StudentT('yo', nu=pm.Gamma('nu', 2, .1), mu=Y,
                    sigma=pm.math.sqrt(t.sy.values ** 2 + syc[ai] ** 2 * (1 - r['rho_cell'] ** 2)), observed=t.yz.values)
        return pm.sample(draws, tune=3000, chains=4, target_accept=.99, random_seed=seed, progressbar=False, nuts_sampler='nutpie')


def rows_of(id_, **kw):
    s = az.summary(id_, var_names=RHO + ['sxa', 'sya', 'sxs', 'sys', 'sxc', 'syc'], round_to='none')
    out = []
    for n in RHO:
        q = id_.posterior[n].values.ravel()
        lo, hi = az.hdi(q, hdi_prob=.95)
        out.append(dict(kw, level=n[4:], mean=q.mean(), lo=lo, hi=hi, p_pos=(q > 0).mean(),
                        div=int(id_.sample_stats.diverging.sum()), rhat=s.r_hat.max(), ess=s.ess_bulk.min()))
    return out


def main():
    rows = []
    for src in ('joint', 'nogain'):
        for term in ('target', 'distractor', 'dS'):
            t = table(src, term)
            for lab, q in (('all', t), ('no IPS', t[t.roi != 'IPS'].reset_index(drop=True))):
                rows += rows_of(fit(q), params=src, term=term, areas=lab)
                pd.DataFrame(rows).to_csv(f'{OUT}/bayes_levels.tsv', sep='\t', index=False, float_format='%.4f')
                print(pd.DataFrame(rows[-3:]).round(3).to_string(header=False), flush=True)


def recover():
    base = table('nogain', 'target')
    rng, rows = np.random.default_rng(1), []
    areas, subs = list(ROI_ORDER), sorted(base.subject.unique())
    for true in ([0, 0, 0], [.7, 0, 0], [0, .6, 0], [0, 0, .4]):
        for rep in range(3):
            t = base.copy()
            def pair(n, r):
                z = rng.normal(size=(2, n))
                return z[0], r * z[0] + np.sqrt(1 - r ** 2) * z[1]
            ax, ay = (dict(zip(areas, v)) for v in pair(9, true[0]))
            sx, sy = (dict(zip(subs, v)) for v in pair(len(subs), true[1]))
            cx, cy = pair(len(t), true[2])
            t['x'] = 1 + .4 * t.roi.map(ax) + .15 * t.subject.map(sx) + .25 * cx + rng.normal(size=len(t)) * t.sx
            t['yz'] = .5 * t.roi.map(ay) + .4 * t.subject.map(sy) + .7 * cy + rng.normal(size=len(t)) * t.sy
            for q in rows_of(fit(t, draws=2000), rep=rep):
                q['true'] = true[RHO.index('rho_' + q['level'])]
                q['scenario'] = str(true)
                rows.append(q)
    r = pd.DataFrame(rows)
    r['covered'] = (r.lo <= r.true) & (r.true <= r.hi)
    r.to_csv(f'{OUT}/bayes_levels_recovery.tsv', sep='\t', index=False, float_format='%.4f')
    print(r.groupby(['scenario', 'level'])[['true', 'mean', 'lo', 'hi', 'covered', 'rhat', 'div']].mean().round(2).to_string())


if __name__ == '__main__':
    recover() if '--recover' in sys.argv else main()
