"""Hierarchical errors-in-variables model of gain on b/d, one model per gain term over all participants x areas.

    y[s,a]  ~ StudentT(nu, alpha[a] + w[s] + beta[a] z[s,a], sqrt(se_y^2 + tau[a]^2)),   beta[a] ~ N(mu, sd_beta)
    x[s,a]  ~ N(m[a] + sx[a] z[s,a], se_x),   z ~ N(0, 1)                                     (--x-error, default)

y, se_y: gain of the zero-sum joint DoG fit and its run-jackknife SE, both divided by the area's robust SD (1.4826 MAD)
of the gains. x: log10 b/d (median over voxels), winsorised at 3 robust SD and divided by the area's robust SD. se_x:
delete-one-fold jackknife over the three training folds of the DN pRFs without gains (variance shrunk towards the area
median, weights 2 and 4, because each has 2 df); the joint DN fit has no folds, so it gets the same se_x. beta: SD of
gain per SD of true b/d, between participants within an area. The model without x error uses normal scores of the ranks.
The errors of x and y are taken as independent (they come from the same runs; see heldout.tsv for separate runs).

    PYTHONPATH=. ~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.dn_params_vs_gains_bayes
"""
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats

from retsupp.visualize.paper.paper_style import ROI_ORDER

OUT = 'notes/data/dn_params_vs_gains_2026-12-03'
EST = 'notes/data/gain_meta_zs_dog_2026-11-25/estimates.tsv'


def fit(t, xerr, seed=0):
    subs = sorted(t.subject.unique())
    ai = t.roi.map({a: i for i, a in enumerate(ROI_ORDER)}).values
    si = t.subject.map({s: i for i, s in enumerate(subs)}).values
    with pm.Model():
        mu = pm.Normal('mu', 0, .5)
        beta = pm.Deterministic('beta', mu + pm.HalfNormal('sd_beta', .3) * pm.Normal('bz', 0, 1, shape=9))
        alpha = pm.Normal('alpha', 0, 2, shape=9)
        w = pm.HalfNormal('sd_s', .5) * pm.Normal('wz', 0, 1, shape=len(subs))
        tau = pm.HalfNormal('tau', 1, shape=9)
        if xerr:
            z = pm.Normal('z', 0, 1, shape=len(t))
            m = pm.Normal('m', 0, 1, shape=9)
            sx = pm.HalfNormal('sx', 1, shape=9)
            pm.Normal('xobs', m[ai] + sx[ai] * z, t.sex.values, observed=t.xz.values)
        else:
            z = t.x.values
        pm.StudentT('y', nu=pm.Gamma('nu', 2, .1), mu=alpha[ai] + w[si] + beta[ai] * z,
                    sigma=pm.math.sqrt(t.sez.values ** 2 + tau[ai] ** 2), observed=t.yz.values)
        return pm.sample(10000, tune=3000, chains=4, target_accept=.99, random_seed=seed, progressbar=False,
                         nuts_sampler='nutpie')


def mad(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def main():
    e = pd.read_csv(EST, sep='\t')
    fo = pd.read_csv(f'{OUT}/cells_folds.tsv', sep='\t').groupby(['subject', 'roi'])['b/d']
    v = fo.apply(lambda q: 2 / 3 * ((q - q.mean()) ** 2).sum()).rename('vx').reset_index()
    v['vx'] = (2 * v.vx + 4 * v.groupby('roi').vx.transform('median')) / 6
    rows = []
    for src in ('joint', 'nogain'):
        c = pd.read_csv(f'{OUT}/cells_{src}.tsv', sep='\t').merge(v, on=['subject', 'roi'])
        for term in ('target', 'distractor', 'dS'):
            t = e[e.term == term].merge(c[['subject', 'roi', 'b/d', 'vx']], on=['subject', 'roi']).reset_index(drop=True)
            g = t.groupby('roi')
            sc = g.y.transform(mad)
            t['yz'], t['sez'] = (t.y - g.y.transform('median')) / sc, t.se / sc
            t['x'] = g['b/d'].transform(lambda q: stats.norm.ppf((q.rank() - .5) / len(q)))
            t['x'] = t.x / g['x'].transform('std')
            sx = g['b/d'].transform(mad)
            t['xz'] = ((t['b/d'] - g['b/d'].transform('median')) / sx).clip(-3, 3)
            t['sex'] = np.sqrt(t.vx) / sx
            for xerr in (True, False):
                id_ = fit(t, xerr)
                names = ['mu', 'beta', 'tau', 'sd_s', 'nu', 'sd_beta'] + (['sx'] if xerr else [])
                s = az.summary(id_, var_names=names, round_to='none')
                diag = dict(div=int(id_.sample_stats.diverging.sum()), rhat=s.r_hat.max(), ess=s.ess_bulk.min())
                print(src, term, xerr, diag, 'median se_x', round(t.sex.median(), 2), flush=True)
                for u, q in [('All', id_.posterior.mu.values.ravel())] + [
                        (a, id_.posterior.beta.values[..., i].ravel()) for i, a in enumerate(ROI_ORDER)]:
                    lo, hi = az.hdi(q, hdi_prob=.95)
                    rows.append(dict(params=src, term=term, xerr=xerr, unit=u, mean=q.mean(), lo=lo, hi=hi,
                                     p_pos=(q > 0).mean(), n=len(t), **diag))
    r = pd.DataFrame(rows)
    r.to_csv(f'{OUT}/bayes_slopes.tsv', sep='\t', index=False, float_format='%.4f')
    print(r[r.unit == 'All'].round(3).to_string())


if __name__ == '__main__':
    main()
