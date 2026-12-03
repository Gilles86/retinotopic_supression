"""Reliability of the gains of the zero-sum joint DoG fit: odd vs even runs, session 1 vs 2 (per-run A, b re-solved).

pRFs, HRF, widths and item weight are those of the all-runs fit, so this is the reliability of the gains given the fit.
Across participants per area: Spearman rho, ICC(2,1)-style absolute agreement omitted; Spearman-Brown for the full data.
"""
import glob

import numpy as np
import pandas as pd
from scipy import stats

from retsupp.visualize.paper.gain_meta_zs import M, NAMES
from retsupp.visualize.paper.paper_style import ROI_ORDER

rng = np.random.default_rng(0)
rows = []
for f in sorted(glob.glob('/data/ds-retsupp/derivatives/field_widths_zs_lm_2026-11-14/sub-*/*_widthprof.npz')):
    z = np.load(f, allow_pickle=True)
    s, roi = int(z['subject']), str(z['roi'])
    if s in (1, 2) or roi not in ROI_ORDER:
        continue
    assert list(z['gain_names']) == NAMES
    A, b = np.einsum('ij,rjk,kl->ril', M.T, z['A'], M), np.einsum('ij,rj->ri', M.T, z['b'])
    ses, run = z['runs'][:, 0], z['runs'][:, 1]
    for split, m in (('oddeven', run % 2 == 1), ('session', ses == ses.min())):
        g = [100 * np.linalg.lstsq(A[k].sum(0), b[k].sum(0), rcond=None)[0] for k in (m, ~m)]
        for i, t in enumerate(('HP-LP', 'target', 'distractor')):
            rows.append(dict(subject=s, roi=roi, split=split, term=t, h1=g[0][i], h2=g[1][i]))
d = pd.DataFrame(rows)
out = []
for (sp, t), q in d.groupby(['split', 'term']):
    groups = [(a, q[q.roi == a]) for a in ROI_ORDER]
    k = q.copy()
    for c in ('h1', 'h2'):
        k[c] = k.groupby('roi')[c].rank(pct=True)
    groups += [('pooled within area', k), ('mean over areas', q.assign(**{c: k[c] for c in ('h1', 'h2')}).groupby('subject')[['h1', 'h2']].mean().reset_index())]
    for u, w in groups:
        r = stats.spearmanr(w.h1, w.h2)[0]
        S = w.subject.unique(); ix = {s: np.flatnonzero(w.subject.values == s) for s in S}
        bs = []
        for _ in range(1000):
            i = np.concatenate([ix[s] for s in rng.choice(S, len(S))])
            bs.append(stats.spearmanr(w.h1.values[i], w.h2.values[i])[0])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append(dict(split=sp, term=t, unit=u, n=len(w), rho=r, lo=lo, hi=hi, sb=2 * r / (1 + r)))
o = pd.DataFrame(out)
o.to_csv('notes/data/gain_reliability_zs_n28_2026-12-03.tsv', sep='\t', index=False, float_format='%.3f')
print(o.pivot_table(index=['split', 'term'], columns='unit', values='rho').round(2)[ROI_ORDER + ['pooled within area', 'mean over areas']].to_string())
print(o[~o.unit.isin(ROI_ORDER)].round(2).to_string())
