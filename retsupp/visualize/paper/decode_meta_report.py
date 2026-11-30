"""Table: decoded HP-quadrant effect, hierarchical model (pooled rows) and area-only fits (area rows) next to the
Wilcoxon statistics (mean ± SEM over participants, one-sided, HP < LP), for frame subsets (``decode_meta --subset``).

    python -m retsupp.visualize.paper.decode_meta_report --dir notes/data/decode_meta_display_state_2026-11-30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

PW = {'early': ['V1', 'V2', 'V3'], 'dorsal': ['V3AB', 'IPS'], 'occipitotemporal': ['hV4', 'VO', 'LO', 'TO']}
ROIS = [a for aa in PW.values() for a in aa]


def fP(p):
    return '> .999' if p > .999 else '< .001' if p < .001 else f'{p:.3f}'.lstrip('0')


def table(sub_dir):
    e = pd.read_csv(sub_dir / 'estimates.tsv', sep='\t')
    b = pd.read_csv(sub_dir / 'bayes.tsv', sep='\t')
    b = b[b.level.isin(['overall', 'group'])].set_index('unit')
    own = pd.read_csv(sub_dir / 'own_data.tsv', sep='\t').set_index('unit')
    rows = []
    for unit, rois, lab in [('all', ROIS, 'All areas')] + [(g, aa, g.capitalize()) for g, aa in PW.items()] + \
            [(a, [a], a) for a in ROIS]:
        v = e[e.roi.isin(rois)].groupby('subject').y.mean()
        r = (b.loc[unit] if unit in b.index else own.loc[unit])
        rows.append(dict(unit=lab, model='hierarchical' if unit in b.index else 'area-only', n=len(v),
                         mean=r['mean'], hdi_lo=r.hdi_lo, hdi_hi=r.hdi_hi, P_lt0=r.p_lt0,
                         wil_mean=v.mean(), wil_sem=v.sem(), k_neg=int((v < 0).sum()),
                         wil_p=stats.wilcoxon(v, alternative='less').pvalue))
    return pd.DataFrame(rows)


def main(d):
    d = Path(d)
    out = []
    for s in ('all', 'quiet', 'near'):
        if (d / s / 'bayes.tsv').exists():
            out.append(table(d / s).assign(frames=s))
    t = pd.concat(out)
    t.to_csv(d / 'report.tsv', sep='\t', index=False)
    for s, g in t.groupby('frames', sort=False):
        print(f'\n{s} frames: unit | model | posterior mean [95% HDI] | P(<0) || Wilcoxon: mean ± SEM, k/n below 0, p (one-sided)')
        for _, r in g.iterrows():
            print(f"{r.unit:17s} | {r.model:12s} | {r['mean']:+.2f} [{r.hdi_lo:+.2f}, {r.hdi_hi:+.2f}] | {fP(r.P_lt0)} || "
                  f"{r.wil_mean:+.2f} ± {r.wil_sem:.2f}, {r.k_neg}/{r.n}, p = {r.wil_p:.4f}".replace('-', '−'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default='notes/data/decode_meta_display_state_2026-11-30')
    main(ap.parse_args().dir)
