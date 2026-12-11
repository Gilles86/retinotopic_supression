"""Render a side-by-side movie of (true bar paradigm | decoded stimulus).

Reads the .npz produced by ``smoke_test.py --out-npz ...``.

Usage::

    ~/mambaforge/envs/retsupp_cpu/bin/python -m retsupp.decode.make_decode_movie \
        notes/data/decoded_smoke_sub-02_V1.npz \
        --out notes/figures/decoded_smoke_sub-02_V1.gif \
        --fps 8

Outputs an .mp4 (if ffmpeg available) or .gif (extension-driven).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as manim


def main(npz_path: Path, out_path: Path, fps: int = 8,
         vmax_quantile: float = 0.99,
         cmap_decode: str = 'magma', ring_ecc: float = 4.0,
         max_frames: int | None = None,
         skip_frames: int = 0):
    z = np.load(npz_path)
    decoded = z['decoded']           # (T, R, R)
    paradigm = z['paradigm']         # (T, R, R)
    extent = z['extent'].tolist()
    subject = int(z['subject'])
    roi = str(z['roi'])
    session = int(z['session'])
    run = int(z['run'])
    if skip_frames or max_frames is not None:
        end = (skip_frames + max_frames) if max_frames is not None else None
        decoded = decoded[skip_frames:end]
        paradigm = paradigm[skip_frames:end]
    T = decoded.shape[0]

    vmax_dec = float(np.quantile(decoded, vmax_quantile))
    vmax_par = float(paradigm.max()) if paradigm.max() > 0 else 1.0

    ring_xy = [
        (+ring_ecc / np.sqrt(2), +ring_ecc / np.sqrt(2)),  # UR
        (-ring_ecc / np.sqrt(2), +ring_ecc / np.sqrt(2)),  # UL
        (+ring_ecc / np.sqrt(2), -ring_ecc / np.sqrt(2)),  # LR
        (-ring_ecc / np.sqrt(2), -ring_ecc / np.sqrt(2)),  # LL
    ]

    fig, (ax_par, ax_dec) = plt.subplots(1, 2, figsize=(8.5, 4.6))
    im_par = ax_par.imshow(paradigm[0], extent=extent, origin='lower',
                            cmap='gray_r', vmin=0, vmax=vmax_par)
    im_dec = ax_dec.imshow(decoded[0], extent=extent, origin='lower',
                            cmap=cmap_decode, vmin=0, vmax=vmax_dec)

    for ax, title in [(ax_par, 'True bar paradigm'),
                      (ax_dec, 'Decoded stimulus')]:
        ax.set_title(title, fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
        for cx, cy in ring_xy:
            ax.plot(cx, cy, 'o', mfc='none', mec='cyan',
                    ms=10, mew=1.2)

    sup = fig.suptitle(
        f'sub-{subject:02d}  {roi}  ses-{session} run-{run}   TR 0',
        fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    def update(t: int):
        im_par.set_data(paradigm[t])
        im_dec.set_data(decoded[t])
        sup.set_text(
            f'sub-{subject:02d}  {roi}  ses-{session} run-{run}   TR {t}')
        return im_par, im_dec, sup

    anim = manim.FuncAnimation(fig, update, frames=T,
                                interval=1000 / fps, blit=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix == '.mp4':
        anim.save(out_path, writer='ffmpeg', fps=fps, dpi=100)
    elif suffix == '.gif':
        anim.save(out_path, writer='pillow', fps=fps, dpi=80)
    else:
        raise ValueError(f'Unsupported extension {suffix} (use .mp4 or .gif)')
    plt.close(fig)
    print(f'Wrote: {out_path}  ({T} frames, fps={fps})')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('npz', type=Path,
                   help='Path to .npz from smoke_test.py')
    p.add_argument('--out', type=Path,
                   default=None,
                   help='Output movie path (.mp4 or .gif). '
                        'Default: alongside the .npz with .gif suffix.')
    p.add_argument('--fps', type=int, default=8)
    p.add_argument('--vmax-quantile', type=float, default=0.99)
    p.add_argument('--max-frames', type=int, default=None,
                   help='Render only the first N frames (after --skip-frames).')
    p.add_argument('--skip-frames', type=int, default=0,
                   help='Skip the first N frames before rendering.')
    args = p.parse_args()

    out = args.out
    if out is None:
        out = args.npz.with_suffix('.gif')
        out = Path(str(out).replace('notes/data/',
                                     'notes/figures/'))
    main(args.npz, out, fps=args.fps, vmax_quantile=args.vmax_quantile,
         max_frames=args.max_frames, skip_frames=args.skip_frames)
