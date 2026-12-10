"""Polar-angle flat map with a mirror-symmetric colour wheel and a key disk.

The Fig. 2a map uses matplotlib's ``hsv`` over two thirds of the hue circle per hemifield: upper vertical meridian
yellow, horizontal cyan, lower magenta. hsv is perceptually uneven, and its green plateau covers the whole upper
quadrant from about 10° to 60° above the horizontal, so upper-field V1 looks uniformly green. Here each hemifield is
coloured by its angle from the upper to the lower vertical meridian (mirror-symmetric: the same colour for a point and
its mirror image across the vertical meridian) on seven anchors 30° apart: red (upper vertical meridian), orange, gold,
green (horizontal meridian), teal, blue, purple (lower vertical meridian). The R² fade and the eccentricity limit are as
in Fig. 2a. Output: the flat map of both hemispheres, a zoom on V1-V3, and a figure with the key disk.

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python retsupp/visualize/pycortex/polar_angle_wheel.py 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ANCHORS = ['#D7191C', '#F07A1A', '#E3B505', '#3BA33B', '#17A2A0', '#2C6FD1', '#7B3FB0']
WHEEL = LinearSegmentedColormap.from_list('mirror_wheel', ANCHORS, N=256)


def _oklab(rgb):
    lin = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566],
                   [.0883024619, .2817188376, .6299787005]])
    M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099],
                   [.0259040371, .7827717662, -.8086757660]])
    return np.cbrt(lin @ M1.T) @ M2.T


def hsv_even(n=256, lo=1 / 6, hi=5 / 6, sat=.85, val=.95):
    """Fig. 2a's hsv stretch (yellow, upper vertical meridian; cyan, horizontal; magenta, lower), re-spaced within each
    quadrant so that equal steps in angle are equal steps in perceived colour (cumulative Oklab distance), slightly desaturated.

    hsv runs through its hues at uneven perceptual speed: the stretch from yellow-green to green-cyan barely changes
    colour, so the upper quadrant looks uniformly green. Re-spacing keeps the hues and the meridian colours."""
    from matplotlib.colors import ListedColormap, hsv_to_rgb
    cols = []
    for a, b in ((lo, .5), (.5, hi)):          # each quadrant on its own, so the meridians keep their colours
        h = np.linspace(a, b, 2001)
        rgb = hsv_to_rgb(np.stack([h, np.full_like(h, sat), np.full_like(h, val)], 1))
        lab = _oklab(rgb)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lab, axis=0), axis=1))])
        pos = np.interp(np.linspace(0, d[-1], n // 2), d, np.arange(len(h)))
        cols.append(rgb[np.round(pos).astype(int)])
    return ListedColormap(np.concatenate(cols), name='hsv_even')


# neuropythy.graphics.cmap_polar_angle_sym (Benson et al.), its half from the upper to the lower vertical meridian:
# dark blue (upper), cyan, dark green (horizontal), yellow, dark red (lower); equally spaced linear anchors.
NEUROPYTHY_SYM = LinearSegmentedColormap.from_list(
    'neuropythy_sym', [(0, 0, .5), (0, 1, 1), (0, .5, 0), (1, 1, 0), (.5, 0, 0)], N=256)

KEY_TEXT = {'wheel': 'red, upper vertical meridian; green, horizontal meridian; purple, lower vertical meridian',
            'hsv_even': 'the colours of Fig. 2a, yellow at the upper vertical meridian, cyan at the horizontal meridian, '
                        'magenta at the lower vertical meridian, re-spaced so that equal angles are equal colour steps'}
KEY_TEXT['neuropythy'] = ('neuropythy\'s symmetric polar-angle map: dark blue, upper vertical meridian; dark green, '
                          'horizontal meridian; dark red, lower vertical meridian')
PALETTES = {'wheel': WHEEL, 'hsv_even': hsv_even(), 'neuropythy': NEUROPYTHY_SYM}
MAP_DIR = Path('notes/figures/polar_angle_candidates_2026-12-09')
FIG_DIR = Path('notes/figures/paper_2026-11')


def mirror_unit(theta):
    """atan2(y, x) -> [0, 1]: 0 upper vertical meridian, .5 horizontal meridian (either side), 1 lower vertical."""
    return (np.pi / 2 - np.arctan2(np.sin(theta), np.abs(np.cos(theta)))) / np.pi


def angle_rgb(s, cx, border, cmap=WHEEL):
    import cortex
    from retsupp.visualize.pycortex import render_fig1_prf as r1
    vals, r2s, eccs = [], [], []
    for H in 'LR':
        vals.append(mirror_unit(np.nan_to_num(r1.gii(s, 'theta', H))))
        r2s.append(np.nan_to_num(r1.gii(s, 'r2', H)))
        eccs.append(np.nan_to_num(r1.gii(s, 'ecc', H), nan=99))
    v, r2, ecc = (np.concatenate(x) for x in (vals, r2s, eccs))
    alpha = np.clip((r2 - r1.R2_RAMP[0]) / (r1.R2_RAMP[1] - r1.R2_RAMP[0]), 0, 1) * (ecc <= r1.ECC_MAX_SHOWN)
    curv = cortex.db.get_surfinfo(cx, smooth=r1.CURV['smooth']).data
    grey = (curv > 0) * r1.CURV['contrast'] + r1.CURV['brightness']
    out = alpha[:, None] * cmap(v)[:, :3] + (1 - alpha[:, None]) * grey[:, None]
    out[border] = 1.
    return (out * 255).astype(np.uint8)


def zoom_box(s, cx, pad=6.):
    """Window around V1-V3 vertices inside the mapped field (eccentricity < 5°), both hemispheres."""
    import cortex
    from retsupp.visualize.pycortex import render_fig1_prf as r1
    va = r1.read_varea(s)
    ecc = np.concatenate([np.nan_to_num(r1.gii(s, 'ecc', H), nan=99) for H in 'LR'])
    r2 = np.concatenate([np.nan_to_num(r1.gii(s, 'r2', H)) for H in 'LR'])
    pts, _ = cortex.db.get_surf(cx, 'flat', merge=True, nudge=True)
    keep = np.isin(va, [1, 2, 3]) & (ecc < r1.ECC_MAX_SHOWN) & (r2 > .1)
    x, y = pts[keep, 0], pts[keep, 1]
    return ((np.percentile(x, 1) - pad, np.percentile(x, 99) + pad),
            (np.percentile(y, 1) - pad, np.percentile(y, 99) + pad))


def key_disk(ax, cmap=WHEEL):
    n = 401
    g = np.linspace(-1, 1, n)
    x, y = np.meshgrid(g, g)
    rgba = cmap(mirror_unit(np.arctan2(y, x)))
    rgba[..., 3] = (np.hypot(x, y) <= 1).astype(float)
    ax.imshow(rgba, extent=(-1, 1, -1, 1), origin='lower', interpolation='bilinear')
    ax.plot([-1, 1], [0, 0], color='w', lw=.6)
    ax.plot([0, 0], [-1, 1], color='w', lw=.6)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=.6, color='.3'))
    kw = dict(fontsize=7.5, color='#1F2933', ha='center')
    ax.text(0, 1.12, 'Upper', va='bottom', **kw)
    ax.text(0, -1.12, 'Lower', va='top', **kw)
    ax.text(-1.12, 0, 'Left', va='center', **{**kw, 'ha': 'right'})
    ax.text(1.12, 0, 'Right', va='center', **{**kw, 'ha': 'left'})
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.set_axis_off()


def main(s, palette='wheel'):
    cmap = PALETTES[palette]
    tag = '' if palette == 'wheel' else f'_{palette}'
    from PIL import Image
    from retsupp.visualize.pycortex.polar_angle_candidates import flat_png
    from retsupp.visualize.pycortex.render_fig3_flat import crop_box, flat_border
    cx = f'retsupp.sub-{s:02d}'
    border = flat_border(s, cx)
    rgb = angle_rgb(s, cx, border, cmap)
    full_fn, zoom_fn = MAP_DIR / f'sub-{s:02d}_angle_wheel{tag}_flat.png', MAP_DIR / f'sub-{s:02d}_angle_wheel{tag}_zoom.png'
    flat_png(rgb, cx, full_fn, *crop_box(s, cx, 12.))
    flat_png(rgb, cx, zoom_fn, *zoom_box(s, cx))
    fig = plt.figure(figsize=(7.09, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.35, .62], wspace=.04)
    for j, (fn, lab) in enumerate([(full_fn, 'Occipital cortex'), (zoom_fn, 'V1–V3, enlarged')]):
        ax = fig.add_subplot(gs[j])
        ax.imshow(Image.open(fn))
        ax.set_title(lab, fontsize=7.5, color='#1F2933')
        ax.set_axis_off()
    key_disk(fig.add_subplot(gs[2]), cmap)
    fig.text(.01, .97, f'Sub-{s:02d}: polar angle', fontsize=8, color='#1F2933', va='top')
    out = FIG_DIR / f'figS_polar_angle_wheel{tag}_sub-{s:02d}_2026-12-10'
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
    Path(f'{out}.md').write_text(
        f'**Polar angle of the pRF fit, sub-{s:02d}.** Flattened occipital cortex (left hemisphere on the left); white '
        'lines, neuropythy area borders. Colour: the pRF centre\'s polar angle, mirror-symmetric about the vertical '
        'meridian (key: ' + KEY_TEXT[palette] + '; a '
        'point and its mirror image share a colour, so the key reads the same for both hemispheres). Colour fades in '
        'from R² = .05 to .20 and is shown up to 5° eccentricity, as in Fig. 2a. DoG pRF with a flexible HRF per '
        'voxel, all runs (as Fig. 2a). Right panel, V1–V3 enlarged.\n')
    print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subject', type=int)
    ap.add_argument('--palette', choices=list(PALETTES), default='wheel')
    a = ap.parse_args()
    main(a.subject, a.palette)
