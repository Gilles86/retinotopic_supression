"""Visualise the AF model's predicted PRF center shifts as a vector field.

Given hypothetical shared parameters ``(sigma_AF, g_HP, g_LP, mode)`` and
an HP condition, place a grid of small Gaussian PRFs (with chosen sd)
across visual space, compute each one's AD-pRF center under the model,
and draw the resulting shift vector field.

This is purely a model-illustration script — no fit is loaded. Useful
for sanity-checking what the AF model "looks like" at given parameters
and for the meeting figure ("here's what the model predicts").

Usage
-----
    python -m retsupp.visualize.visualize_af_prediction \\
        --sigma-af 1.0 --g-hp 0.5 --g-lp 0.2 --mode suppression \\
        --out notes/af_prediction_vector_field.pdf

By default it produces one panel per HP condition.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle

from retsupp.utils.data import distractor_locations


CONDITIONS = ['upper_right', 'upper_left', 'lower_left', 'lower_right']
RING_KEYS = ['upper right', 'upper left', 'lower left', 'lower right']


def get_ring_positions():
    return np.array([list(distractor_locations[k]) for k in RING_KEYS],
                    dtype=np.float32)


def predict_shift_field(sigma_AF: float, g_HP: float, g_LP: float,
                          mode: str = 'suppression',
                          prf_sd: float = 1.0,
                          spacing: float = 0.6,
                          fov: float = 4.5,
                          integration_resolution: int = 81,
                          integration_radius: float = 5.0):
    """Compute predicted shift vectors at a grid of seed PRF positions.

    Returns
    -------
    seeds : ndarray (V, 2) of seed PRF centers (where the original PRF lives)
    pred  : ndarray (V, C, 2) predicted observed-PRF center per condition
    """
    sign = +1.0 if mode == 'attraction' else -1.0
    sigma_AF = float(sigma_AF)

    # 2D grid for integration of rho_v_C(g) on a finer space.
    g1d = np.linspace(-integration_radius, integration_radius,
                       integration_resolution).astype(np.float32)
    GX, GY = np.meshgrid(g1d, g1d)
    G = np.stack([GX.ravel(), GY.ravel()], axis=1)             # (R^2, 2)

    ring = get_ring_positions()
    A = np.exp(
        -np.sum((G[:, None, :] - ring[None, :, :]) ** 2, axis=-1)
        / (2.0 * sigma_AF ** 2)
    )                                                           # (R^2, 4)

    M = np.empty((G.shape[0], len(CONDITIONS)), dtype=np.float32)
    for ci in range(len(CONDITIONS)):
        a_hp = A[:, ci]
        a_lp = A.sum(axis=1) - a_hp
        M[:, ci] = 1.0 + sign * (g_HP * a_hp + g_LP * a_lp)

    # Seed PRFs on a coarser grid covering the visual field.
    s1d = np.arange(-fov, fov + spacing / 2, spacing, dtype=np.float32)
    SX, SY = np.meshgrid(s1d, s1d)
    seeds = np.stack([SX.ravel(), SY.ravel()], axis=1)         # (V, 2)
    V = seeds.shape[0]

    pred = np.empty((V, len(CONDITIONS), 2), dtype=np.float32)
    for ci in range(len(CONDITIONS)):
        # Vectorised over seeds.  d2 shape: (R^2, V).
        d2 = (
            (G[:, 0:1] - seeds[:, 0][None, :]) ** 2
            + (G[:, 1:2] - seeds[:, 1][None, :]) ** 2
        )
        S = np.exp(-d2 / (2.0 * prf_sd ** 2))                  # (R^2, V)
        rho = S * M[:, ci:ci + 1]
        rho = np.clip(rho, 0.0, None)
        Z = rho.sum(axis=0) + 1e-12
        pred[:, ci, 0] = (G[:, 0:1] * rho).sum(axis=0) / Z
        pred[:, ci, 1] = (G[:, 1:2] * rho).sum(axis=0) / Z

    return seeds, pred


def plot_vector_field(seeds, pred, sigma_AF, g_HP, g_LP, mode, prf_sd,
                       out_pdf: Path, scale: float = 1.0):
    """Multi-panel vector-field PDF: one panel per HP condition + one summary."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    ring = get_ring_positions()
    aperture_radius = 3.17  # canonical bar aperture radius

    with PdfPages(out_pdf) as pdf:
        # ---- Cover.
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        ax.text(0.5, 0.92, 'AF model: predicted PRF shift vector field',
                ha='center', va='top', fontsize=18, weight='bold',
                transform=ax.transAxes)
        body = (
            f'mode        = {mode}\n'
            f'sigma_AF    = {sigma_AF:.3f}°\n'
            f'g_HP        = {g_HP:.3f}\n'
            f'g_LP        = {g_LP:.3f}\n'
            f'PRF sd      = {prf_sd:.2f}°\n'
            f'arrow scale = {scale:.2f}\n'
            f'\n'
            f'Each arrow goes from a seed PRF center to the predicted\n'
            f'AD-pRF center under the joint AF + Gaussian-PRF model:\n'
            f'\n'
            f'    rho_v_C(g) = M_C(g) · S_v(g)\n'
            f'    M_C(g)     = 1 ± ( g_HP · A_HPC(g) + g_LP · sum_LP A_l(g) )\n'
            f'\n'
            f'Star marks the HP-distractor location for that panel.\n'
            f'Dashed circle is the bar aperture radius (~3.17°).\n'
        )
        ax.text(0.04, 0.82, body, ha='left', va='top',
                family='monospace', fontsize=10, transform=ax.transAxes)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        # ---- 4-panel vector field.
        fig, axes = plt.subplots(2, 2, figsize=(11, 11))
        for ci, (ax, cond) in enumerate(zip(axes.ravel(), CONDITIONS)):
            sx, sy = seeds[:, 0], seeds[:, 1]
            dx = pred[:, ci, 0] - sx
            dy = pred[:, ci, 1] - sy

            # Draw aperture circle.
            ax.add_patch(Circle((0, 0), aperture_radius, fill=False,
                                  ec='0.5', ls='--', lw=0.8))
            # Mark HP star.
            hp = ring[ci]
            ax.plot(hp[0], hp[1], marker='*', markersize=22,
                    color='C3', mec='k', zorder=5,
                    label=f'HP = {cond}')
            # Mark LP positions.
            for cj in range(len(CONDITIONS)):
                if cj == ci:
                    continue
                lp = ring[cj]
                ax.plot(lp[0], lp[1], marker='o', markersize=10,
                        color='0.5', mec='k', zorder=5)
            # Draw quiver of predicted shifts.
            ax.quiver(sx, sy, dx, dy,
                      angles='xy', scale_units='xy',
                      scale=1.0 / scale,
                      color='C0', width=0.003, alpha=0.85)
            # Draw seed dots.
            ax.scatter(sx, sy, s=1, color='k', alpha=0.4)

            ax.axhline(0, color='gray', lw=0.3)
            ax.axvline(0, color='gray', lw=0.3)
            ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)
            ax.set_aspect('equal')
            ax.set_title(f'HP = {cond}  '
                         f'(σ_AF={sigma_AF:.2f}, g_HP={g_HP:.2f}, '
                         f'g_LP={g_LP:.2f})', fontsize=10)
            ax.set_xlabel('x (°)'); ax.set_ylabel('y (°)')
        fig.suptitle(f'Predicted PRF shift field — mode={mode} '
                     f'(arrows scaled ×{scale})', fontsize=12)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        # ---- Heatmap of shift magnitude (mean across conditions, in rotated frame).
        # Project each condition's shift onto the away-from-HP direction, then
        # plot the average projection at each seed location.
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        proj = np.empty((seeds.shape[0], len(CONDITIONS)))
        for ci in range(len(CONDITIONS)):
            shift = pred[:, ci, :] - seeds
            hp = ring[ci]; u = -hp / (np.linalg.norm(hp) + 1e-12)
            proj[:, ci] = shift @ u
        # Mean projection across conditions per seed.
        mean_proj = proj.mean(axis=1)
        sc = ax.scatter(seeds[:, 0], seeds[:, 1], c=mean_proj,
                          cmap='RdBu_r', vmin=-np.abs(mean_proj).max(),
                          vmax=np.abs(mean_proj).max(),
                          s=80, edgecolor='k', linewidth=0.3)
        ax.add_patch(Circle((0, 0), aperture_radius, fill=False,
                              ec='0.5', ls='--', lw=0.8))
        for ring_xy in ring:
            ax.plot(ring_xy[0], ring_xy[1], marker='o', markersize=8,
                    color='gray', mec='k', alpha=0.4)
        ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_aspect('equal')
        ax.axhline(0, color='gray', lw=0.3); ax.axvline(0, color='gray', lw=0.3)
        ax.set_title(f'Mean projection along away-from-HP axis '
                     f'(across all 4 HP conditions)\n'
                     f'σ_AF={sigma_AF:.2f}, g_HP={g_HP:.2f}, g_LP={g_LP:.2f}, '
                     f'mode={mode}',
                     fontsize=10)
        ax.set_xlabel('x (°)'); ax.set_ylabel('y (°)')
        plt.colorbar(sc, ax=ax, label='predicted projection (°)')
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

    print(f'Wrote {out_pdf}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sigma-af', type=float, default=1.0,
                        help='AF Gaussian sigma in deg.')
    parser.add_argument('--g-hp', type=float, default=0.5)
    parser.add_argument('--g-lp', type=float, default=0.2)
    parser.add_argument('--mode', choices=['suppression', 'attraction'],
                        default='suppression')
    parser.add_argument('--prf-sd', type=float, default=1.0,
                        help='Seed PRF sd in deg (default 1°).')
    parser.add_argument('--spacing', type=float, default=0.6,
                        help='Spacing between seed PRFs in deg.')
    parser.add_argument('--fov', type=float, default=4.5,
                        help='Half-extent of seed grid in deg.')
    parser.add_argument('--scale', type=float, default=5.0,
                        help='Arrow length scale factor for visibility.')
    parser.add_argument('--out', type=Path,
                        default=Path('notes/af_prediction_vector_field.pdf'))
    args = parser.parse_args()

    seeds, pred = predict_shift_field(
        sigma_AF=args.sigma_af, g_HP=args.g_hp, g_LP=args.g_lp,
        mode=args.mode, prf_sd=args.prf_sd,
        spacing=args.spacing, fov=args.fov,
    )
    plot_vector_field(seeds, pred,
                       sigma_AF=args.sigma_af, g_HP=args.g_hp,
                       g_LP=args.g_lp, mode=args.mode, prf_sd=args.prf_sd,
                       out_pdf=args.out, scale=args.scale)


if __name__ == '__main__':
    main()
