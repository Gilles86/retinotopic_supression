"""Orchestration script: per-voxel BOLD traces (AF vs no-AF) at scale.

Loops over (subject, ROI), reuses the heavy compute in
``plot_voxel_traces_af_vs_no_af.py`` to gather per-voxel time-locked
traces, and produces:

  * one PDF per ROI (``notes/figures/voxel_traces_<ROI>.pdf``) — each
    file contains one page per subject (top-N voxels arranged in a
    3-column grid).

  * a cross-ROI "best-of" PDF (``notes/figures/voxel_traces_BEST.pdf``)
    that picks the top-K voxels across all (subject × ROI) by a
    convincing-ness score:

        score = ΔR²_HP_close × |peak_BOLD_HP_close − peak_BOLD_HP_far|

The score is computed inside ``compute_voxel_traces`` (so it lives on
each voxel-trace dict). Each best-of page renders ONE voxel panel with
subject + ROI + score in the title.

By-direction overlay is ALWAYS ON — the per-cat aggregate is shown as a
thick line, and TOWARDS / AWAY are overlaid as thinner solid / dashed
lines respectively (lower alpha).

Usage examples::

    # Smoke test: a couple of subjects, the canonical ROI list.
    python -m retsupp.visualize.plot_voxel_traces_all \
        --subjects 3 15 --rois V3 V3AB hV4 LO

    # Full run.
    python -m retsupp.visualize.plot_voxel_traces_all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Inject the local braincoder fork ahead of any system install.
_SUB_BC = Path(__file__).resolve().parents[2] / 'libs' / 'braincoder'
if str(_SUB_BC) not in sys.path:
    sys.path.insert(0, str(_SUB_BC))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from retsupp.utils.data import Subject
from retsupp.visualize.vss2026.plot_voxel_traces_af_vs_no_af import (
    compute_voxel_traces,
    find_af_pkl,
    render_voxel_panel,
)


# Default canonical ROI list for the 7-ROI value_capture-style sweep.
DEFAULT_ROIS = ['V3', 'V3AB', 'hV4', 'LO']


def load_mean_prf(sub: Subject, args):
    """Reproduce the mean-PRF loader from the standalone script."""
    if args.prf_folder == 'prf':
        prf_full = sub.get_prf_parameters_volume(
            model=args.prf_model, type='mean', return_images=False,
        )
    else:
        print(f'Loading custom PRF folder {args.prf_folder} ...')
        par_labels = sub.get_prf_parameter_labels(model=args.prf_model)
        base = (args.bids_folder / 'derivatives' / args.prf_folder
                / f'model{args.prf_model}'
                / f'sub-{sub.subject_id:02d}')
        masker_full = sub.get_bold_mask(return_masker=True)
        masker_full.fit()
        cols = {}
        for par in par_labels:
            fn = base / f'sub-{sub.subject_id:02d}_desc-{par}.nii.gz'
            cols[par] = masker_full.transform(
                str(fn)).flatten().astype(np.float32)
        prf_full = pd.DataFrame(cols)
    if not isinstance(prf_full, pd.DataFrame):
        prf_full = pd.DataFrame(prf_full)
    return prf_full


def cleaned_bold_exists(sub: Subject) -> bool:
    """Quick check: at least one cleaned-BOLD nii.gz under derivatives/cleaned."""
    base = (sub.bids_folder / 'derivatives' / 'cleaned'
            / f'sub-{sub.subject_id:02d}')
    if not base.exists():
        return False
    # Look for any task-search cleaned file.
    return any(base.rglob(
        f'sub-{sub.subject_id:02d}_*task-search_desc-cleaned_run-*_bold.nii.gz'
    ))


def render_per_subject_page(pdf, sub: Subject, roi: str, result, args):
    """Multi-voxel page (one row per top-N voxel)."""
    voxel_traces = result['voxel_traces']
    if not voxel_traces:
        return 0
    AFCls = result['AFCls']
    radius = result['radius']
    win = result['win']

    n = len(voxel_traces)
    ncols = 3 if n >= 3 else max(1, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(6.0 * ncols, 4.0 * nrows),
                              sharex=True, sharey=False, squeeze=False)
    axes = axes.flatten()

    for ax_i, v in enumerate(voxel_traces):
        ax = axes[ax_i]
        render_voxel_panel(
            ax, v, args, radius=radius,
            is_first=(ax_i == 0), win=win,
        )
        if ax_i % ncols == 0:
            ax.set_ylabel('BOLD (z)', fontsize=8)
        if ax_i // ncols == nrows - 1:
            ax.set_xlabel('TR (relative to bar-pass)', fontsize=8)

    for ax_i in range(len(voxel_traces), len(axes)):
        axes[ax_i].axis('off')

    fig.suptitle(
        f'sub-{sub.subject_id:02d}  ROI={roi}  '
        f'AF model: {AFCls.__name__}  '
        f'(bar-pass-locked, all 4 sweeps + by-direction overlay)',
        fontsize=12, weight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig)
    plt.close(fig)
    return n


def render_best_of_page(pdf, panel_info, args, panels_per_page: int = 6):
    """Multi-panel pages of cross-ROI top-K voxels.

    panel_info: list of dicts with keys 'sub', 'roi', 'voxel', 'radius',
        'win', 'score'.
    """
    if not panel_info:
        return 0
    n_pages = 0
    ncols = 2
    nrows = int(np.ceil(panels_per_page / ncols))
    for chunk_start in range(0, len(panel_info), panels_per_page):
        chunk = panel_info[chunk_start:chunk_start + panels_per_page]
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(6.0 * ncols, 4.0 * nrows),
                                  sharex=True, sharey=False, squeeze=False)
        axes = axes.flatten()
        for ax_i, info in enumerate(chunk):
            ax = axes[ax_i]
            v = info['voxel']
            title_extra = (f"sub-{info['sub']:02d}  ROI={info['roi']}  "
                           f"score={info['score']:+.3f}")
            render_voxel_panel(
                ax, v, args,
                radius=info['radius'],
                is_first=(chunk_start == 0 and ax_i == 0),
                win=info['win'], title_extra=title_extra,
            )
            if ax_i % ncols == 0:
                ax.set_ylabel('BOLD (z)', fontsize=8)
            if ax_i // ncols == nrows - 1:
                ax.set_xlabel('TR (relative to bar-pass)', fontsize=8)
        for ax_i in range(len(chunk), len(axes)):
            axes[ax_i].axis('off')
        rank_lo = chunk_start + 1
        rank_hi = chunk_start + len(chunk)
        fig.suptitle(
            f'BEST-OF voxel traces  (rank #{rank_lo}–#{rank_hi})  '
            f'score = ΔR²_HP_close × |peak_close − peak_far|',
            fontsize=12, weight='bold',
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        pdf.savefig(fig)
        plt.close(fig)
        n_pages += 1
    return n_pages


def write_cover_page(pdf, args, n_subjects, rois):
    fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis('off')
    body = (
        'Per-voxel BOLD time courses, time-locked to bar-pass-near-RF.\n\n'
        f'Subjects requested: {n_subjects}\n'
        f'ROIs: {rois}\n'
        f'AF folders (search order): {args.af_folders}\n'
        f'AF tags (search order): {args.af_tags}\n'
        f'PRF mean-fit folder: {args.prf_folder} model{args.prf_model}\n'
        f'\nFilters:\n'
        f'  mean R² > {args.r2_threshold}\n'
        f'  PRF center > {args.min_dist_from_ring}° from each ring '
        'position\n'
        f'  PRF center inside bar aperture\n'
        f'  PRF eccentricity > {args.min_eccentricity}°\n'
        f'\nVoxel selection: top {args.n_voxels_per_page} per (sub, ROI) '
        'by ΔR²(AF − no-AF) on HP-close runs.\n'
        f'\nLayered overlay (--by-direction ON):\n'
        f'  thick obs = aggregate over towards+away\n'
        f'  thin solid (lower alpha) = TOWARDS HP\n'
        f'  thin dashed (lower alpha) = AWAY from HP\n'
        f'\nLine semantics per category (HP-close/orth/far):\n'
        f'  thick coloured = observed BOLD (aggregate), shaded = ± SEM\n'
        f'  thin solid coloured = AF model prediction\n'
        f'  thin dashed coloured = no-AF model (DoG + flexible HRF)\n'
    )
    ax.text(0.05, 0.97, 'Voxel traces — all subjects',
             ha='left', va='top', fontsize=18, weight='bold',
             transform=ax.transAxes)
    ax.text(0.05, 0.90, body,
             ha='left', va='top', family='monospace', fontsize=9,
             transform=ax.transAxes)
    pdf.savefig(fig); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bids-folder', type=Path,
                          default=Path('/data/ds-retsupp'))
    parser.add_argument('--subjects', type=int, nargs='+',
                          default=list(range(1, 31)),
                          help='Subjects (default: 1..30).')
    parser.add_argument('--rois', type=str, nargs='+',
                          default=DEFAULT_ROIS,
                          help=f'ROIs (default: {DEFAULT_ROIS}).')
    parser.add_argument('--af-folders', type=str, nargs='+',
                          default=[
                              'af_prf_joint_dynamic_v3_dog_with_target_sharedSigma',
                              'af_prf_joint_dynamic_v3_dog_with_target',
                              'af_prf_joint_dynamic_v3_dog',
                              '.old_paradigm.bak/af_prf_joint_dynamic_v3_dog_with_target_sharedSigma',
                              '.old_paradigm.bak/af_prf_joint_dynamic_v3_dog',
                          ])
    parser.add_argument('--af-tags', type=str, nargs='+',
                          default=[
                              'dog-dyn-v3-target-sharedSigma',
                              'dog-dyn-v3-target',
                              'dog-dyn-v3',
                          ])
    parser.add_argument('--prf-folder', type=str, default='prf')
    parser.add_argument('--prf-model', type=int, default=4)
    parser.add_argument('--mode', default='signed')
    parser.add_argument('--resolution', type=int, default=50)
    parser.add_argument('--grid-radius', type=float, default=5.0)
    parser.add_argument('--r2-threshold', type=float, default=0.6)
    parser.add_argument('--min-dist-from-ring', type=float, default=0.8)
    parser.add_argument('--min-eccentricity', type=float, default=1.5,
                          help='Min PRF eccentricity (deg) — drops foveal '
                               'voxels (default 1.5°).')
    parser.add_argument('--n-voxels-per-page', '--n-voxels',
                          dest='n_voxels_per_page', type=int, default=8)
    parser.add_argument('--window-TRs', type=int, default=21)
    parser.add_argument('--max-bar-dist', type=float, default=0.5)
    parser.add_argument('--n-best', type=int, default=30,
                          help='Number of voxels to include in best-of PDF.')
    parser.add_argument('--out-dir', type=Path,
                          default=Path('notes/figures'))
    parser.add_argument('--out-prefix', type=str, default='voxel_traces')
    parser.add_argument('--plot-upsample-dt', type=float, default=0.1,
                          help='Cubic-upsample dt for smoother plots '
                               '(default 0.1s).')
    args = parser.parse_args()

    # by_direction overlay is ALWAYS ON for this orchestrator.
    args.by_direction = True

    out_dir = args.out_dir
    if not out_dir.is_absolute():
        out_dir = Path('/Users/gdehol/git/retsupp') / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Output dir: {out_dir}')

    # Per-ROI PDF writers (lazy-open in the loop).
    per_roi_results = {roi: [] for roi in args.rois}
    # Cross-ROI flat list of panel info dicts for the best-of.
    all_panel_info = []
    # Per-ROI counters for stats.
    roi_stats = {roi: {'pages': 0, 'voxels': 0,
                         'delta_r2_min': float('inf'),
                         'delta_r2_max': float('-inf'),
                         'subjects_done': set(),
                         'subjects_skipped': []}
                  for roi in args.rois}

    mean_prf_cache = {}

    n_subj_skipped = 0

    # ------------------------------------------------------------------
    # 1) compute pass — collect all voxel-trace results, keyed by ROI.
    # ------------------------------------------------------------------
    for subject in args.subjects:
        sub = Subject(subject, args.bids_folder)
        if not cleaned_bold_exists(sub):
            print(f'\n[SKIP] sub-{subject:02d}: no local cleaned BOLD.')
            n_subj_skipped += 1
            for roi in args.rois:
                roi_stats[roi]['subjects_skipped'].append(subject)
            continue

        if subject not in mean_prf_cache:
            try:
                mean_prf_cache[subject] = load_mean_prf(sub, args)
            except Exception as e:
                print(f'\n[SKIP] sub-{subject:02d}: mean PRF load failed: {e}')
                n_subj_skipped += 1
                continue

        # Per-subject paradigm+BOLD cache so the first ROI loads it and
        # later ROIs reuse it (same paradigm, same BOLD).
        paradigm_cache = {}

        for roi in args.rois:
            af_pkl_path = find_af_pkl(
                args.bids_folder, subject, roi,
                args.af_folders, args.af_tags, mode=args.mode,
            )
            if af_pkl_path is None:
                print(f'\n[SKIP] sub-{subject:02d} {roi}: no AF pkl matched.')
                continue
            try:
                result = compute_voxel_traces(
                    sub, roi, af_pkl_path,
                    mean_prf_cache[subject], args,
                    paradigm_cache=paradigm_cache,
                )
            except Exception as e:
                print(f'\n[ERROR] sub-{subject:02d} {roi}: '
                      f'compute_voxel_traces raised {type(e).__name__}: {e}')
                import traceback
                traceback.print_exc()
                continue
            if result is None:
                continue
            voxel_traces = result['voxel_traces']
            if not voxel_traces:
                continue
            per_roi_results[roi].append({
                'subject': subject, 'sub': sub, 'result': result,
            })
            roi_stats[roi]['voxels'] += len(voxel_traces)
            roi_stats[roi]['subjects_done'].add(subject)
            for v in voxel_traces:
                d = v['delta_r2_close']
                if np.isfinite(d):
                    roi_stats[roi]['delta_r2_min'] = min(
                        roi_stats[roi]['delta_r2_min'], d)
                    roi_stats[roi]['delta_r2_max'] = max(
                        roi_stats[roi]['delta_r2_max'], d)
                conv = v['convincing_score']
                if np.isfinite(conv):
                    all_panel_info.append({
                        'sub': subject, 'roi': roi,
                        'voxel': v,
                        'radius': result['radius'],
                        'win': result['win'],
                        'score': conv,
                    })

    # ------------------------------------------------------------------
    # 2) per-ROI PDFs.
    # ------------------------------------------------------------------
    for roi in args.rois:
        out = out_dir / f'{args.out_prefix}_{roi}.pdf'
        print(f'\n--- writing {out} ---')
        if not per_roi_results[roi]:
            print(f'[WARN] no panels for ROI {roi}; skipping PDF.')
            continue
        with PdfPages(out) as pdf:
            write_cover_page(pdf, args,
                              n_subjects=len(args.subjects),
                              rois=[roi])
            for entry in per_roi_results[roi]:
                n = render_per_subject_page(
                    pdf, entry['sub'], roi, entry['result'], args,
                )
                if n > 0:
                    roi_stats[roi]['pages'] += 1
        print(f'  -> {out}  ({roi_stats[roi]["pages"]} subject pages, '
              f'{roi_stats[roi]["voxels"]} voxels total)')

    # ------------------------------------------------------------------
    # 3) best-of PDF.
    # ------------------------------------------------------------------
    all_panel_info.sort(key=lambda d: d['score'], reverse=True)
    top = all_panel_info[:args.n_best]
    out_best = out_dir / f'{args.out_prefix}_BEST.pdf'
    print(f'\n--- writing best-of {out_best} ---')
    with PdfPages(out_best) as pdf:
        # Cover page tailored for the best-of.
        fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis('off')
        ax.text(0.05, 0.97,
                 f'BEST-OF voxel traces  (top {args.n_best})',
                 ha='left', va='top', fontsize=18, weight='bold',
                 transform=ax.transAxes)
        rank_table_rows = '\n'.join(
            f"  #{i+1:>3}  sub-{p['sub']:02d}  {p['roi']:<6}  "
            f"v={p['voxel']['vi']:>5}  score={p['score']:+.3f}"
            for i, p in enumerate(top)
        )
        ax.text(0.05, 0.90,
                 'Score = ΔR²_HP_close × |peak_close − peak_far|.\n\n'
                 + rank_table_rows,
                 ha='left', va='top', family='monospace', fontsize=8,
                 transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)

        n_pages = render_best_of_page(pdf, top, args, panels_per_page=6)
    print(f'  -> {out_best}  ({n_pages} pages, top {len(top)} voxels)')

    # ------------------------------------------------------------------
    # Summary stats.
    # ------------------------------------------------------------------
    print('\n=========== SUMMARY ===========')
    print(f'Subjects requested:  {len(args.subjects)}')
    print(f'Subjects skipped (no cleaned BOLD): {n_subj_skipped}')
    for roi in args.rois:
        s = roi_stats[roi]
        d_min = s['delta_r2_min'] if np.isfinite(s['delta_r2_min']) else None
        d_max = s['delta_r2_max'] if np.isfinite(s['delta_r2_max']) else None
        print(f'\nROI {roi}:')
        print(f'  subjects with panels: {len(s["subjects_done"])}')
        print(f'  panels (subject pages): {s["pages"]}')
        print(f'  total voxels rendered: {s["voxels"]}')
        if d_min is not None and d_max is not None:
            print(f'  ΔR²(close) range: [{d_min:+.3f}, {d_max:+.3f}]')
        else:
            print(f'  ΔR²(close) range: n/a')

    # Top-5 best-of subjects breakdown.
    if top:
        from collections import Counter
        sub_counts = Counter(p['sub'] for p in top)
        roi_counts = Counter(p['roi'] for p in top)
        print('\nBest-of: subjects by frequency in top-{}:'.format(len(top)))
        for sub_id, c in sub_counts.most_common(5):
            print(f'  sub-{sub_id:02d}: {c} panels')
        print('Best-of: ROIs by frequency:')
        for r, c in roi_counts.most_common():
            print(f'  {r}: {c} panels')
        print('\nTop-5 best-of panels (subject, ROI, voxel, score):')
        for p in top[:5]:
            print(f'  sub-{p["sub"]:02d}  {p["roi"]:<6}  '
                  f'v={p["voxel"]["vi"]:>5}  score={p["score"]:+.3f}')

    print('\nDone.')


if __name__ == '__main__':
    main()
