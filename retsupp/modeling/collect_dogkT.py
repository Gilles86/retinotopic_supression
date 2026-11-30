"""Collect the target centre/surround tilt fits (m6_TDS_dS_dogkT_zs) next to the main model (m5_TDS_dS_zs).

One row per subject x ROI: the shared terms of both fits, κ_T, the target gain on the centre ((1 + κ_T) g_T) and on
the surround ((1 − κ_T) g_T) pooling, the training SSE of both and of every start, and the terms on a bound.

    python -m retsupp.modeling.collect_dogkT --root <zero-sum root> --rois V1 --out notes/data/dogkT_V1_2026-11-30.tsv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MODEL, PARENT = 'm6_TDS_dS_dogkT_zs', 'm5_TDS_dS_zs'
SHARED = ['sigma_AF', 'g_HP', 'g_LP', 'sigma_dyn', 'g_HP_dyn', 'g_LP_dyn', 'g_T_dyn', 'item_scale']


def shared_row(root, model, sub, roi):
    d = Path(root) / model / f'sub-{sub:02d}'
    tsv, meta = d / f'sub-{sub:02d}_roi-{roi}_cv-params.tsv', d / f'sub-{sub:02d}_roi-{roi}_meta.json'
    if not (tsv.exists() and meta.exists()):
        return None
    p = pd.read_csv(tsv, sep='\t', nrows=1).iloc[0]
    m = json.load(open(meta))
    info = m['optimizer_info'][0]
    out = {c: float(p[c]) for c in SHARED + ['kappa_T'] if c in p}
    out.update(n_vox=m['n_vox'], sse=info['sse_final'], start=info.get('start'), on_bound=';'.join(info.get('on_bound', [])))
    for c in info.get('candidates', []):
        out[f"sse_{c['start']}"] = c['sse_final']
        if 'kappa_T' in c:
            out[f"kappa_T_{c['start']}"] = c['kappa_T']
    return out


def main(a):
    rows = []
    for sub in range(3, 31):
        for roi in a.rois:
            r = shared_row(a.root, MODEL, sub, roi)
            if r is None:
                continue
            b = shared_row(a.root, PARENT, sub, roi) or {}
            r = dict(subject=sub, roi=roi, **r, **{f'm5_{k}': v for k, v in b.items() if k in SHARED + ['sse']})
            r['g_T_centre'] = (1 + r['kappa_T']) * r['g_T_dyn']
            r['g_T_surround'] = (1 - r['kappa_T']) * r['g_T_dyn']
            r['dsse_rel'] = (r['m5_sse'] - r['sse']) / r['m5_sse'] if 'm5_sse' in r else float('nan')
            rows.append(r)
    t = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, sep='\t', index=False)
    print(f'{len(t)} rows -> {a.out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/'
                    'af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm')
    ap.add_argument('--rois', nargs='+', default=['V1'])
    ap.add_argument('--out', default='notes/data/dogkT_V1_2026-11-30.tsv')
    main(ap.parse_args())
