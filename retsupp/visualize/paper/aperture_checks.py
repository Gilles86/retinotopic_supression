"""pRFs near and beyond the bar aperture (update 19, items 5b-5d; Ningkai).

Input: ``per_voxel_gain_stats`` on the main joint fit (``derivatives/per_voxel_gain_stats_zs_lm_2026-12-09``): per voxel
the per-run least-squares statistics of the five gains (pRFs, HRF, widths, item weight held at the joint fit) and the
voxel's pRF at four stages: ``m4`` the whole-brain pRF fit (bar plus the eight items at the bar's contrast), ``m00`` the
joint fit's bar-only step, ``m0`` bar plus items with a free item weight, ``joint`` the final joint fit.

collect (cluster; reads the per-voxel npz)
  5b  per area and eccentricity bin of the joint-fit centre (< 3.17° inside the aperture, 3.17-5° near the item ring,
      > 5° beyond): number and share of voxels, median in-sample R² of the joint fit, median centre σ and FWHM.
  5c  per participant × area (V1-V3), the gains dS, target and distractor re-solved on voxel subsets (the main model's
      constraints: zero-sum sustained field, one distractor gain), with leave-one-run-out jackknife SEs.
  5d  for voxels whose joint-fit centre is outside the aperture: the centre at each stage, its displacement between
      stages, and whether it lies within 1° of one of the eight item locations (4° ring, 45° steps).
bayes (cluster, PyMC) the hierarchical model of the gain fields for each subset × gain (V1-V3: one pathway, areas and
      participants random).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

FWHM = 2 * np.sqrt(2 * np.log(2))
APERTURE, RING_OUT, ITEM_ECC, NEAR_ITEM = 3.17, 5.0, 4.0, 1.0
AREAS = ['V1', 'V2', 'V3', 'V3AB', 'IPS', 'hV4', 'VO', 'LO', 'TO']
EARLY = ['V1', 'V2', 'V3']
M = np.array([[.75, 0, 0], [-.25, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])   # gains = M @ (dS, T, D)
TERMS = ['dS', 'target', 'distractor']
ITEMS = np.array([(ITEM_ECC * np.cos(np.deg2rad(45 * i)), ITEM_ECC * np.sin(np.deg2rad(45 * i))) for i in range(8)])


def near_item(x, y):
    d = np.sqrt((x[:, None] - ITEMS[None, :, 0]) ** 2 + (y[:, None] - ITEMS[None, :, 1]) ** 2)
    return d.min(1) < NEAR_ITEM


def solve(A, b, keep):
    """A (R, V, 5, 5), b (R, V, 5) -> (dS, T, D) and their jackknife SE over runs, on the voxels in keep."""
    Ar = np.einsum('ij,rjk,kl->ril', M.T, A[:, keep].sum(1), M)
    br = np.einsum('ij,rj->ri', M.T, b[:, keep].sum(1))
    full = np.linalg.solve(Ar.sum(0), br.sum(0))
    R = len(Ar)
    loo = np.stack([np.linalg.solve(Ar.sum(0) - Ar[r], br.sum(0) - br[r]) for r in range(R)])
    se = np.sqrt((R - 1) / R * ((loo - loo.mean(0)) ** 2).sum(0))
    return 100 * full, 100 * se


def cmd_collect(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vox_rows, gain_rows = [], []
    for f in sorted(glob.glob(f'{a.root}/sub-*/*_pervoxel.npz')):
        z = np.load(f, allow_pickle=True)
        s, roi = int(z['subject']), str(z['roi'])
        if s in (1, 2) or roi not in AREAS:
            continue
        cols = list(z['prf_cols'])
        st = {'joint': z['prf_joint'], 'm00': z['prf_m00'], 'm0': z['prf_m0']}
        xy = {k: (v[:, cols.index('x')], v[:, cols.index('y')], v[:, cols.index('sd')]) for k, v in st.items()}
        xy['m4'] = (z['prf_m4'][:, 0], z['prf_m4'][:, 1], z['prf_m4'][:, 2])
        x, y, sd = xy['joint']
        ecc = np.hypot(x, y)
        v = pd.DataFrame(dict(subject=s, roi=roi, voxel=z['voxel_ids'], r2_joint=z['r2_joint'], r2_m4=z['prf_m4'][:, 3],
                              ecc=ecc, sd=sd))
        for k, (xx, yy, ss) in xy.items():
            v[f'x_{k}'], v[f'y_{k}'], v[f'sd_{k}'] = xx, yy, ss
            v[f'ecc_{k}'] = np.hypot(xx, yy)
            v[f'near_item_{k}'] = near_item(xx, yy)
        vox_rows.append(v)
        if roi not in EARLY:
            continue
        outside = ecc >= APERTURE
        small = FWHM * sd < 1.0
        subsets = {
            'all voxels': np.ones(len(ecc), bool),
            '(i) centre inside the aperture': ~outside,
            '(ii) centre outside the aperture': outside,
            '(iii) without small pRFs outside (FWHM < 1°)': ~(outside & small),
            '(iv) without outside voxels near an item (joint fit)': ~(outside & v.near_item_joint.to_numpy()),
            '(v) without outside voxels near an item (whole-brain fit)': ~(outside & v.near_item_m4.to_numpy()),
            '(vi) without outside voxels near an item only with items in the stimulus': ~(
                outside & v.near_item_m4.to_numpy() & ~v.near_item_m00.to_numpy()),
        }
        for name, keep in subsets.items():
            if keep.sum() < 5:
                continue
            g, se = solve(z['A'], z['b'], keep)
            for k, t in enumerate(TERMS):
                gain_rows.append(dict(subject=s, roi=roi, subset=name, n_voxels=int(keep.sum()), n_total=len(keep),
                                      term=t, y=g[k], se=se[k]))
    vox = pd.concat(vox_rows, ignore_index=True)
    vox.to_csv(out / 'voxels.tsv.gz', sep='\t', index=False)
    pd.DataFrame(gain_rows).to_csv(out / 'gains_by_subset.tsv', sep='\t', index=False)

    # 5b
    vox['bin'] = pd.cut(vox.ecc, [0, APERTURE, RING_OUT, np.inf], right=False,
                        labels=['inside aperture (< 3.17°)', 'near the item ring (3.17-5°)', 'beyond (≥ 5°)'])
    rows = []
    for roi in AREAS:
        r = vox[vox.roi == roi]
        for b, g in r.groupby('bin', observed=False):
            share_pp = r.groupby('subject').apply(lambda q: (q.bin == b).mean())
            rows.append(dict(roi=roi, bin=b, n_voxels=len(g), share_pooled=len(g) / len(r),
                             share_median_participants=share_pp.median(), n_participants=r.subject.nunique(),
                             median_r2=g.r2_joint.median(), median_sigma=g.sd.median(),
                             median_fwhm=FWHM * g.sd.median()))
    pd.DataFrame(rows).to_csv(out / 'eccentricity_bins.tsv', sep='\t', index=False)

    # 5d
    o = vox[vox.ecc >= APERTURE]
    rows = []
    for roi in EARLY + ['all areas']:
        q = o if roi == 'all areas' else o[o.roi == roi]
        r = dict(roi=roi, n_voxels=len(q), n_participants=q.subject.nunique())
        for k in ('m4', 'm00', 'm0', 'joint'):
            r[f'share_near_item_{k}'] = q[f'near_item_{k}'].mean()
        for a_, b_ in (('m4', 'm00'), ('m00', 'm0'), ('m0', 'joint'), ('m4', 'joint'), ('m00', 'joint')):
            dd = np.hypot(q[f'x_{a_}'] - q[f'x_{b_}'], q[f'y_{a_}'] - q[f'y_{b_}'])
            r[f'disp_{a_}_{b_}_median'] = dd.median()
            r[f'disp_{a_}_{b_}_p90'] = dd.quantile(.9)
            r[f'disp_{a_}_{b_}_share_gt1'] = (dd > 1).mean()
        r['share_near_item_m4_not_m00'] = (q.near_item_m4 & ~q.near_item_m00).mean()
        r['share_near_item_m00_not_m4'] = (~q.near_item_m4 & q.near_item_m00).mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / 'outside_aperture_stages.tsv', sep='\t', index=False)
    # same, with "outside" defined at the bar-only stage
    print(f'{vox.subject.nunique()} participants, {len(vox)} voxels -> {out}')


def cmd_bayes(a):
    from retsupp.visualize.paper import trialwise_meta_bayes as tmb
    out = Path(a.out)
    d = pd.read_csv(out / 'gains_by_subset.tsv', sep='\t')
    tmb.GROUPS, tmb.AREAS, tmb.GROUP_OF = {'early': EARLY}, EARLY, {r: 'early' for r in EARLY}
    res, diags = [], []
    for (sub_, term), t in d.groupby(['subset', 'term']):
        tt = t[['subject', 'roi', 'y', 'se']].reset_index(drop=True)
        idata, areas, groups = tmb.fit(tt, likelihood='t', seed=0)
        s, dg = tmb.summarize(idata, tt, areas, groups, term, 't')
        res.append(s.assign(subset=sub_, n_cells=len(t), median_voxels=t.n_voxels.median()))
        diags.append({**dg, 'subset': sub_})
        print(sub_, term, dg, flush=True)
    pd.concat(res).to_csv(out / 'bayes_gains_by_subset.tsv', sep='\t', index=False)
    pd.DataFrame(diags).to_csv(out / 'bayes_gains_by_subset_diagnostics.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['collect', 'bayes'])
    ap.add_argument('--root', default='/shares/zne.uzh/gdehol/ds-retsupp/derivatives/per_voxel_gain_stats_zs_lm_2026-12-09')
    ap.add_argument('--out', default='notes/data/aperture_checks_u19_2026-12-09')
    a = ap.parse_args()
    {'collect': cmd_collect, 'bayes': cmd_bayes}[a.cmd](a)
