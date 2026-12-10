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
                     'Colour fades in from R² = .05 to .20.\n'
                     'Difference-of-Gaussians pRF, flexible HRF, all runs (as Fig. 2a).\n'
                     'White lines: neuropythy area borders.', fontsize=8, va='center')
            pdf.savefig(fig)
            plt.close(fig)
    print('wrote', PDF)


# ---------------------------------------------------------------- one participant: R² map and a cleaner polar angle

R2_CLEAN = .10
FIG_DIR = Path('notes/figures/paper_2026-11')


def lab_wheel(n=256, L=66., C=62.):
    """Cyclic, nearly isoluminant hue wheel built in CIELAB (constant lightness and chroma), as a ListedColormap."""
    from matplotlib.colors import ListedColormap
    h = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = C * np.cos(h), C * np.sin(h)
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    finv = lambda t: np.where(t ** 3 > .008856, t ** 3, (t - 16 / 116) / 7.787)
    X, Y, Z = .95047 * finv(fx), np.full(n, finv(np.float64(fy))), 1.08883 * finv(fz)
    M = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]])
    rgb = M @ np.stack([X, Y, Z])
    rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - .055)
    return ListedColormap(np.clip(rgb.T, 0, 1), name='lab_wheel')


def angle_unit(theta):
    """pRF polar angle (atan2(y, x)) -> [0, 1): 0 upper vertical meridian, .25 right horizontal, .5 lower, .75 left."""
    return np.mod(np.pi / 2 - theta, 2 * np.pi) / (2 * np.pi)


def clean_angle_rgb(s, cx, border, cmap, unit=None, r2_min=None):
    import cortex
    from retsupp.visualize.pycortex import render_fig1_prf as r1
    unit = unit or angle_unit
    r2_min = R2_CLEAN if r2_min is None else r2_min
    vals, keep = [], []
    for H in 'LR':
        r2, ecc, th = gii(s, 'r2', H), gii(s, 'ecc', H), gii(s, 'theta', H)
        vals.append(unit(np.nan_to_num(th)))
        keep.append(np.nan_to_num(r2) >= r2_min)
        keep[-1] &= np.nan_to_num(ecc, nan=99) <= r1.ECC_MAX_SHOWN
    v, k = np.concatenate(vals), np.concatenate(keep)
    curv = cortex.db.get_surfinfo(cx, smooth=r1.CURV['smooth']).data
    grey = np.repeat(((curv > 0) * r1.CURV['contrast'] + r1.CURV['brightness'])[:, None], 3, 1)
    out = np.where(k[:, None], cmap(v)[:, :3], grey)
    out[border] = 1.
    return (out * 255).astype(np.uint8)


def flat_png(rgb, cx, fn, xlim, ylim, height=2400):
    import cortex
    import matplotlib.pyplot as plt
    ds = cortex.VertexRGB(rgb[:, 0], rgb[:, 1], rgb[:, 2], cx)
    fig = cortex.quickflat.make_figure(ds, with_rois=False, with_sulci=False, with_labels=False, with_curvature=False,
                                       with_colorbar=False, height=height, nanmean=True)
    fig.axes[0].set_xlim(*xlim)
    fig.axes[0].set_ylim(*ylim)
    fig.savefig(fn, dpi=300, transparent=True, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def cmd_participant(a):
    import matplotlib.pyplot as plt
    from PIL import Image
    from retsupp.visualize.pycortex import render_fig1_prf as r1
    from retsupp.visualize.pycortex.render_fig3_flat import crop_box, flat_border
    s, cx = a.subject, f'retsupp.sub-{a.subject:02d}'
    border = flat_border(s, cx)
    xlim, ylim = crop_box(s, cx, 12.)
    npy = a.neuropythy
    cmap = lab_wheel()
    r2_clean = .15 if npy else R2_CLEAN
    r2_fn = MAP_DIR / f'sub-{s:02d}_r2_flat.png'
    clean_fn = MAP_DIR / f'sub-{s:02d}_angle_clean{"_neuropythy_r15" if npy else ""}_flat.png'
    if not r2_fn.exists():
        flat_png(r1.vertex_rgb(s, cx, 'r2', border), cx, r2_fn, xlim, ylim)
    if npy:
        from retsupp.visualize.pycortex.polar_angle_wheel import PALETTES, mirror_unit
        cmap = PALETTES['neuropythy']
    if not clean_fn.exists():
        flat_png(clean_angle_rgb(s, cx, border, cmap, unit=mirror_unit if npy else None, r2_min=r2_clean), cx,
                 clean_fn, xlim, ylim)
    src = {p: MAP_DIR for p in ('areas', 'r2', 'ecc', 'angle')}
    if npy:   # eccentricity and polar angle exactly as Fig. 2a (neuropythy colours, colour from R² = .15 to .20)
        src.update(ecc=Path('notes/figures/fig2_maps_neuropythy_r215'), angle=Path('notes/figures/fig2_maps_neuropythy_r215'))
    panels = [('areas', 'Visual areas'), ('r2', 'Variance explained (R²)'), ('ecc', 'Eccentricity'),
              ('angle', 'Polar angle (as Fig. 2a)'),
              ('angle_clean_neuropythy_r15' if npy else 'angle_clean',
               f'Polar angle, R² ≥ {r2_clean:.2f}' + ('' if npy else ', cyclic map'))]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, (p, lab) in zip(axes.ravel(), panels):
        ax.imshow(Image.open(src.get(p, MAP_DIR) / f'sub-{s:02d}_{p}_flat.png'))
        ax.set_title(lab, fontsize=7.5)
        ax.axis('off')
    # keys: R² ramp, eccentricity, the cyclic wheel
    key = axes[1, 2]
    key.axis('off')
    if npy:
        from retsupp.visualize.pycortex.polar_angle_wheel import key_disk
        kd = key.inset_axes([.08, .2, .42, .56])
        key_disk(kd, cmap)
        kd.set_xlim(-1.5, 1.5)
        kd.set_ylim(-1.5, 1.5)
        kd.set_aspect('equal')
        kd.axis('off')
        for t in kd.texts:
            t.set_fontsize(6)
        kd.set_title('Polar-angle key', fontsize=6.5)
    w = key.inset_axes([.05, .25, .5, .5], projection='polar') if not npy else None
    th = np.linspace(0, 2 * np.pi, 361)
    if npy:
        pass
    else:
        _polar_key(w, th, cmap)
    for ax, (cm, lo, hi, lab) in zip([key.inset_axes([.62, .62, .36, .06]), key.inset_axes([.62, .3, .36, .06])],
                                     [('inferno', 0, .6, 'R²'), ('nipy_spectral', 0, 4, 'Eccentricity (°)')]):
        ax.imshow(np.linspace(0, 1, 256)[None], aspect='auto', cmap=cm, extent=[lo, hi, 0, 1])
        ax.set_yticks([])
        ax.tick_params(labelsize=5.5, length=2)
        ax.set_title(lab, fontsize=6)
    _finish(fig, s, npy, r2_clean)


def _polar_key(w, th, cmap):
    rr = np.linspace(.55, 1, 2)
    T, R = np.meshgrid(th, rr)
    w.pcolormesh(T, R, angle_unit(T), cmap=cmap, shading='auto', vmin=0, vmax=1)
    w.set_ylim(0, 1)
    w.set_yticks([])
    w.set_xticks(np.deg2rad([0, 90, 180, 270]))
    w.set_xticklabels(['Right', 'Upper', 'Left', 'Lower'], fontsize=6)
    w.spines['polar'].set_visible(False)
    w.set_title('Polar-angle key (cyclic map)', fontsize=6.5, pad=10)


def _finish(fig, s, npy, r2_clean):
    import matplotlib.pyplot as plt  # noqa: F401
    fig.suptitle(f'Sub-{s:02d}: pRF maps on the flattened occipital cortex', fontsize=8.5)
    fig.tight_layout()
    name = f'figS_prf_maps_sub-{s:02d}_2026-12-09' + ('_neuropythy_r215' if npy else '')
    fig.savefig(FIG_DIR / f'{name}.pdf', dpi=300)
    fig.savefig(FIG_DIR / f'{name}.png', dpi=200)
    t = pd.read_csv(SCORES, sep='\t').set_index('subject')
    r = t.loc[s]
    (FIG_DIR / f'{name}.md').write_text(
        f"**Supplementary Figure S. pRF maps of one participant (sub-{s:02d}).** The difference-of-Gaussians pRF with a "
        f"flexible HRF per voxel, fitted to the mean over all runs with the mapping bar and the eight search items as "
        f"stimulus (the fit shown in Fig. 2a), sampled onto the participant's cortical surface and shown on the "
        f"flattened occipital cortex (left hemisphere on the left; white lines, the borders of the visual areas from the "
        f"neuropythy atlas). Visual areas: V1-V3 blues, dorsal greens, occipitotemporal warm hues. R²: variance "
        + (f"explained (0 to .6). Eccentricity and polar angle as in Fig. 2a: neuropythy's symmetric polar-angle colours "
           f"(dark blue, upper vertical meridian; dark green, horizontal meridian; dark red, lower vertical meridian; key), "
           f"colour fading in from R² = .15 to .20, shown up to 5° eccentricity. Bottom middle: the same polar angle "
           f"without the fade, shown only where R² ≥ .15. " if npy else
           (f"explained (0 to .6). Eccentricity and polar angle as in Fig. 2a: colour fades in from R² = .05 to .20 and is "
            f"shown up to 5° eccentricity. Bottom middle: the same polar angle without the fade, shown only where R² ≥ "
            f"{R2_CLEAN:.2f}, on a cyclic map of constant CIELAB lightness (L = 66; chroma 62, clipped to the screen gamut, so hue steps are close to but not exactly uniform) that covers the whole visual field, so "
            f"the two hemispheres take different halves of the wheel (key). "))
        + f"This participant was chosen as the best of "
        f"{len(t)} by a combined rank over V1-V3 inside the bar aperture: {100 * r.coverage:.0f}% of vertices with R² ≥ "
        f".10, median R² {r.median_r2:.2f}, median deviation of the pRF polar angle from the atlas angle "
        f"{r.angle_err:.0f}°, {100 * r.contra:.0f}% of pRF centres in the contralateral hemifield "
        f"(notes/data/polar_angle_candidates_2026-12-09.tsv).\n")
    print('wrote', FIG_DIR / f'{name}.pdf')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('score')
    p = sp.add_parser('pdf')
    p.add_argument('--subjects', type=int, nargs='+', required=True)
    p = sp.add_parser('participant')
    p.add_argument('subject', type=int)
    p.add_argument('--neuropythy', action='store_true', help='eccentricity and polar angle as Fig. 2a in neuropythy '
                   'colours with colour from R² = .15 (update 22)')
    a = ap.parse_args()
    {'score': cmd_score, 'pdf': cmd_pdf, 'participant': cmd_participant}[a.cmd](a)
