"""Which subjects have the most convincing polar-angle maps? Score subjects, render candidates, assemble a PDF.

Score (surface, fsnative, the m4 pRF fit that the Fig. 2a flat maps show), on vertices of V1-V3 (neuropythy
``inferred_varea``) whose atlas eccentricity (``inferred_eccen``) lies inside the bar aperture (<= 3.17°):

* ``coverage``: share of those vertices with pRF R² >= .10 (how much of V1-V3 is coloured on the map);
* ``median_r2``: median pRF R² over them;
* ``angle_err``: median absolute difference (deg) between the pRF polar angle and the neuropythy inferred angle
  over the vertices with R² >= .10 (how cleanly the meridian reversals follow the template);
* ``contra``: share of those vertices with the pRF centre in the contralateral hemifield.

Rank = mean of the four ranks (coverage, median R², angle error ascending, contralateral share). ``pycortex_flat``: the subject
already has a flat surface in the pycortex store (others need autoflatten on the cluster first).

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python retsupp/visualize/pycortex/polar_angle_candidates.py score
    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python retsupp/visualize/pycortex/polar_angle_candidates.py pdf \\
        --subjects 23 3 17 ...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.freesurfer import read_morph_data

BIDS = Path('/data/ds-retsupp')
FS = BIDS / 'derivatives' / 'fmriprep' / 'sourcedata' / 'freesurfer'
PRF = BIDS / 'derivatives' / 'prf' / 'model4'
STORE = Path('/Users/gdehol/pycortex/db')
APERTURE, R2_MIN = 3.17, .10
SCORES = Path('notes/data/polar_angle_candidates_2026-12-09.tsv')
MAP_DIR = Path('notes/figures/polar_angle_candidates_2026-12-09')
PDF = Path('notes/figures/paper_2026-11/polar_angle_candidates_2026-12-09.pdf')


def gii(s, par, hemi):
    fn = PRF / f'sub-{s:02d}' / f'sub-{s:02d}_desc-{par}.optim.nilearn_space-fsnative_hemi-{hemi}.func.gii'
    return nib.load(fn).darrays[0].data.astype(float)


def score(s):
    rows = {}
    tot = dict(n=0, cov=0, r2=[], err=[], contra=[])
    for h, H in (('lh', 'L'), ('rh', 'R')):
        surf = FS / f'sub-{s:02d}' / 'surf'
        va = np.round(read_morph_data(surf / f'{h}.inferred_varea')).astype(int)
        ecc_a = read_morph_data(surf / f'{h}.inferred_eccen')
        ang_a = read_morph_data(surf / f'{h}.inferred_angle')   # neuropythy: 0 upper VM, +90 right HM, 180 lower VM
        r2, theta = gii(s, 'r2', H), gii(s, 'theta', H)
        if len(r2) != len(va):
            raise ValueError(f'sub-{s:02d} {h}: pRF surface data ({len(r2)}) and atlas ({len(va)}) differ in vertices')
        keep = np.isin(va, [1, 2, 3]) & (ecc_a > 0) & (ecc_a <= APERTURE)
        good = keep & (r2 >= R2_MIN) & np.isfinite(theta)
        ang_p = np.rad2deg(np.pi / 2 - theta)                    # pRF angle in neuropythy's convention
        if h == 'lh':                                            # left hemisphere maps the right field (+ angles)
            ang_a_s = np.abs(ang_a)
        else:
            ang_a_s = -np.abs(ang_a)
        d = np.abs((ang_p - ang_a_s + 180) % 360 - 180)
        tot['n'] += keep.sum()
        tot['cov'] += good.sum()
        tot['r2'].append(np.nan_to_num(r2[keep]))
        tot['err'].append(d[good])
        x = np.cos(theta[good])
        tot['contra'].append(x > 0 if h == 'lh' else x < 0)
    return dict(subject=s, n_vertices=int(tot['n']), coverage=tot['cov'] / tot['n'],
                median_r2=float(np.median(np.concatenate(tot['r2']))),
                angle_err=float(np.median(np.concatenate(tot['err']))),
                contra=float(np.concatenate(tot['contra']).mean()))


def cmd_score(_):
    subs = sorted(int(p.name.split('-')[1]) for p in PRF.glob('sub-*')
                  if (p / f'{p.name}_desc-theta.optim.nilearn_space-fsnative_hemi-L.func.gii').exists())
    subs = [s for s in subs if (FS / f'sub-{s:02d}' / 'surf' / 'lh.inferred_angle').exists()]
    rows = []
    for s in subs:
        try:
            rows.append(score(s))
        except ValueError as e:
            print('skipped:', e)
    t = pd.DataFrame(rows)
    ranks = pd.concat([t.coverage.rank(ascending=False), t.median_r2.rank(ascending=False),
                       t.angle_err.rank(), t.contra.rank(ascending=False)], axis=1)
    t['mean_rank'] = ranks.mean(1)
    t['pycortex_flat'] = [(STORE / f'retsupp.sub-{s:02d}' / 'surfaces' / 'flat_lh.gii').exists() for s in t.subject]
    t = t.sort_values('mean_rank').reset_index(drop=True)
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(SCORES, sep='\t', index=False)
    print(t.round(3).to_string(index=False))


def cmd_pdf(a):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    t = pd.read_csv(SCORES, sep='\t').set_index('subject')
    PDF.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(PDF) as pdf:
        for s in a.subjects:
            panels = [('areas', 'Visual areas'), ('angle', 'Polar angle'), ('ecc', 'Eccentricity')]
            fig = plt.figure(figsize=(11.7, 8.3))
            r = t.loc[s]
            rank = list(t.index).index(s) + 1
            ref = ' (current Fig. 2a)' if s == 23 else ''
            fig.suptitle(f'Sub-{s:02d}{ref}: rank {rank} of {len(t)} | V1-V3 inside the aperture: '
                         f'{100 * r.coverage:.0f}% of vertices with R² ≥ .10, median R² {r.median_r2:.3f}, '
                         f'polar-angle error vs. atlas {r.angle_err:.0f}°, contralateral {100 * r.contra:.0f}%',
                         fontsize=10)
            for i, (side, lab) in enumerate([('medial', 'Inflated, medial'), ('lateral', 'Inflated, lateral')]):
                ax = fig.add_axes([.02 + i * .25, .62, .23, .3])
                ax.imshow(Image.open(MAP_DIR / f'sub-{s:02d}_flatwindow_{side}.png'))
                ax.set_title(lab, fontsize=9)
                ax.axis('off')
            for i, (p, lab) in enumerate(panels):
                ax = fig.add_axes([.02 + i * .33, .04, .31, .55])
                ax.imshow(Image.open(MAP_DIR / f'sub-{s:02d}_{p}_flat.png'))
                ax.set_title(lab, fontsize=9)
                ax.axis('off')
            fig.text(.55, .75, 'Flattened occipital cortex, left hemisphere on the left.\n'
                     'Colour fades in from R² = .05 to .20 (m4 pRF fit, as Fig. 2a).\n'
                     'White lines: neuropythy area borders.', fontsize=8, va='center')
            pdf.savefig(fig)
            plt.close(fig)
    print('wrote', PDF)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('score')
    p = sp.add_parser('pdf')
    p.add_argument('--subjects', type=int, nargs='+', required=True)
    a = ap.parse_args()
    {'score': cmd_score, 'pdf': cmd_pdf}[a.cmd](a)
