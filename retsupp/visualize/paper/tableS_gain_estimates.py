"""Supplementary table of all gain-field estimates (joint zero-sum DoG fit, n = 28), from saved posterior summaries.

No fitting. Pooled rows (all areas, pathways): the hierarchical Student-t model of ``gain_meta_zs`` (variant 't'),
``bayes.tsv`` levels 'overall' and 'group'. Area rows: the same model fitted to each area on its own
(``no_pooling_per_area.tsv``, columns 'alone*'). Pathway contrasts: ``pathway_contrasts.tsv``; dS slope on log2 mean pRF
size: ``hierarchy.tsv``. n per area from ``estimates.tsv``.

    python -m retsupp.visualize.paper.tableS_gain_estimates
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from retsupp.visualize.paper.gain_meta_zs import PW

TERMS = [('target', 'Target gain', +1), ('distractor', 'Distractor gain', +1), ('dS', 'dS (HP − LP)', -1)]
PATHS = [('all', 'All areas', 'overall'), ('early', 'Early', 'group'), ('dorsal', 'Dorsal', 'group'),
         ('occipitotemporal', 'Occipitotemporal', 'group')]
AREAS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
CRED = .975


def fP(p):
    return '> .999' if p > .999 else '< .001' if p < .001 else f'{p:.3f}'.lstrip('0')


def pk(key, p):
    return f'{key} > .999' if p > .999 else f'{key} = {fP(p)}'


def num(x, nd=1):
    nd = 2 if 0 < abs(x) < .05 else nd   # no '−0.0'
    return f'{x:+.{nd}f}'.replace('-', '−')


def load_alone(path):
    """Area-only fits in one format: mean, hdi_lo, hdi_hi, p_gt0, p_lt0 per (term, roi). The DoG file stores them as
    'alone*' columns next to the pooled values, with alone_P = P(sign of the posterior mean); the DN and Gaussian
    files store p_gt0 / p_lt0 directly."""
    a = pd.read_csv(path, sep='\t')
    if 'alone' in a:
        pos = a.alone > 0
        a = pd.DataFrame(dict(term=a.term, roi=a.roi, mean=a.alone, hdi_lo=a.alone_lo, hdi_hi=a.alone_hi,
                              p_gt0=a.alone_P.where(pos, 1 - a.alone_P), p_lt0=a.alone_P.where(~pos, 1 - a.alone_P)))
    else:
        a = a.rename(columns={'unit': 'roi'})
    return a.set_index(['term', 'roi'])


def build(meta):
    meta = Path(meta)
    b = pd.read_csv(meta / 'bayes.tsv', sep='\t')
    b = b[b.variant == 't']
    alone = load_alone(meta / 'no_pooling_per_area.tsv')
    est = pd.read_csv(meta / 'estimates.tsv', sep='\t')
    n = est.groupby(['term', 'roi']).subject.nunique()
    rows = []
    for unit, lab, level in PATHS:
        areas = AREAS if unit == 'all' else PW[unit]
        r = dict(row=lab, source='hierarchical model', n=int(est[est.roi.isin(areas)].subject.nunique()))
        for term, _, sgn in TERMS:
            x = b[(b.question == term) & (b.level == level) & (b.unit == unit)].iloc[0]
            P = x.p_gt0 if sgn > 0 else x.p_lt0
            r.update({f'{term}_mean': x['mean'], f'{term}_lo': x.hdi_lo, f'{term}_hi': x.hdi_hi, f'{term}_P': P})
        rows.append(r)
    for a in AREAS:
        r = dict(row=a, source='area-only fit', n=int(n.loc[('target', a)]))
        for term, _, sgn in TERMS:
            x = alone.loc[(term, a)]
            P = x.p_gt0 if sgn > 0 else x.p_lt0
            r.update({f'{term}_mean': x['mean'], f'{term}_lo': x.hdi_lo, f'{term}_hi': x.hdi_hi, f'{term}_P': P})
            assert int(n.loc[(term, a)]) == r['n']
        rows.append(r)
    t = pd.DataFrame(rows)
    for term, _, _ in TERMS:
        # credible either way: P > .975 in the column's direction, or P < .025 (credibly of the opposite sign)
        t[f'{term}_credible'] = (t[f'{term}_P'] > CRED) | (t[f'{term}_P'] < 1 - CRED)
    return t, pd.read_csv(meta / 'pathway_contrasts.tsv', sep='\t'), pd.read_csv(meta / 'hierarchy.tsv', sep='\t')


def markdown(t, title):
    head = ('| | n | ' + ' | '.join(f'{lab}: mean | 95% HDI | P({">" if s > 0 else "<"} 0)' for _, lab, s in TERMS) + ' |')
    out = [f'### {title}', '', head, '|' + '---|' * (2 + 3 * len(TERMS))]
    for _, r in t.iterrows():
        cells = []
        for term, _, _ in TERMS:
            c = r[f'{term}_credible']
            m = num(r[f'{term}_mean']) + '%'
            cells += [f'**{m}**' if c else m, f'[{num(r[f"{term}_lo"])}, {num(r[f"{term}_hi"])}]',
                      (f'**{fP(r[f"{term}_P"])}**' if c else fP(r[f'{term}_P']))]
        out.append(f"| {r.row} | {r.n} | " + ' | '.join(cells) + ' |')
        if r.row == 'Occipitotemporal':
            out.append('| *Single areas, each fitted on its own* |' + ' |' * (1 + 3 * len(TERMS)))
    return '\n'.join(out) + '\n'


def caption(t):
    ns = ', '.join(f'{a} {int(t.set_index("row").loc[a, "n"])}' for a in AREAS)
    pn = ', '.join(f'{lab.lower()} {int(t.set_index("row").loc[lab, "n"])}' for _, lab, _ in PATHS[1:])
    return (
        '**Supplementary Table S3. Gain-field estimates (joint zero-sum fits).** Target gain, distractor gain and '
        'dS = g_HP − g_LP of the zero-sum sustained field, in % of the pRF drive. DoG pRFs (top) are the main analysis '
        '(Fig. 5); Gaussian and divisive-normalization (DN) pRFs are robustness checks (Supplementary Figs. S3, S4), fitted '
        'with the same voxels, HRFs and procedure. Gains are in % of each model\'s own drive, which differs between pRF '
        'models (no surround with Gaussian pRFs, normalized drive with DN pRFs), so DN and Gaussian gains are not on the '
        'same scale as DoG gains; compare signs and the pattern over areas, not sizes. Posterior mean, 95% highest-density '
        'interval (HDI) and posterior probability of the sign (P(> 0) for target and distractor, P(< 0) for dS); bold: '
        'credible, P > .975, or P < .025 for a gain credibly of the opposite sign (target gain below 0 in early areas '
        'with Gaussian pRFs and in V1 with DoG pRFs). Rows All areas, Early, Dorsal and Occipitotemporal come from the hierarchical model '
        '(Student-t likelihood with scale √(SE² + residual variance), SE = leave-one-run-out jackknife SE; pathway means, '
        'area deviations and participant deviations; PyMC with nutpie, 4 × 2,000 draws); All areas is the mean of the '
        'nine area means and a pathway is the mean of its areas\' means. Rows V1 to TO come from the same model fitted '
        'to each area on its own (no pooling over areas); single-area statements rest on these rows. n = participants '
        f'contributing: per area {ns}; per pathway (an estimate in at least one of its areas) {pn}; 28 in all, the same '
        'for the three pRF models. Early: V1, V2, V3; dorsal: V3AB, IPS; occipitotemporal: hV4, VO, LO, TO.\n')


FAMILIES = [('DoG pRFs (main analysis)', 'notes/data/gain_meta_zs_dog_2026-11-25'),
            ('Gaussian pRFs (robustness check)', 'notes/data/gain_meta_zs_gauss_2026-11-26'),
            ('DN pRFs (robustness check)', 'notes/data/gain_meta_zs_dn_2026-11-26')]


def main(a):
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks, mds = [], []
    for title, meta in FAMILIES:
        tf, pcf, hf = build(meta)
        if meta == a.meta:
            t, pc, h = tf, pcf, hf
        blocks.append(tf.assign(prf_model=title.split(' (')[0]))
        mds.append(markdown(tf, title))
    for b_ in blocks[1:]:
        assert (b_.n.values == blocks[0].n.values).all(), 'n differs between pRF models'
    pd.concat(blocks).to_csv(out.with_suffix('.csv'), index=False)
    md = caption(t) + '\n' + '\n'.join(mds)
    assert '—' not in md
    out.with_suffix('.md').write_text(md)
    print(md)
    print('Wrote', out.with_suffix('.csv'), out.with_suffix('.md'))

    lines = []
    for term, _, sgn in TERMS:
        key = 'P(>0)' if sgn > 0 else 'P(<0)'
        for _, lab, _ in PATHS:
            r = t.set_index('row').loc[lab]
            lines.append(f"{term} | {lab.lower()} | {num(r[f'{term}_mean'])} | [{num(r[f'{term}_lo'])}, "
                         f"{num(r[f'{term}_hi'])}] | {pk(key, r[f'{term}_P'])}")
        for c in ('dorsal - early', 'occipitotemporal - early'):
            x = pc[(pc.term == term) & (pc.contrast == c)].iloc[0]
            # P in pathway_contrasts is P(> 0) of (pathway - early); for dS positive = smaller reduction.
            lines.append(f"{term} | {c.replace(' - ', ' − ')} | {num(x['mean'])} | [{num(x.hdi_lo)}, {num(x.hdi_hi)}] | "
                         f"{pk('P(>0)', x.P)}")
    s = h[(h.term == 'dS') & (h.areas == 'all nine') & (h.quantity == 'slope per doubling')].iloc[0]
    lines.append(f"dS | slope per doubling of pRF size | {num(s['mean'])} | [{num(s.hdi_lo)}, {num(s.hdi_hi)}] | "
                 f"{pk('P(>0)', s.P)}")
    ti = t.set_index('row')
    cred = {term: [x for x in AREAS if ti.loc[x, f'{term}_P'] > CRED] for term, _, _ in TERMS}
    opp = {term: [x for x in AREAS if ti.loc[x, f'{term}_P'] < 1 - CRED] for term, _, _ in TERMS}
    lines.append('credible single areas: ' + ', '.join(f"{k} = {', '.join(v) or 'none'}" for k, v in cred.items()))
    if any(opp.values()):
        lines.append('credibly of the opposite sign: ' + ', '.join(f"{k} = {', '.join(v)}" for k, v in opp.items() if v))
    block = '\n'.join(lines)
    out.with_name(out.stem + '_paste.txt').write_text(block + '\n')
    print('\n' + block)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--meta', default='notes/data/gain_meta_zs_dog_2026-11-25')
    ap.add_argument('--out', default='notes/figures/paper_2026-11/tableS_gain_estimates_n28')
    main(ap.parse_args())
