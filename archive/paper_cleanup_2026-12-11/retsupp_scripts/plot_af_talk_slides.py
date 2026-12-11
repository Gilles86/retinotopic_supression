"""Talk-grade slide figures from an AF fit derivative.

One single-panel PDF per scientific question, with the visual vocabulary
of ``notes/figures/talk/talk_buildup_*.pdf`` (4° dashed ring, orange
target halo, red HP halo, teal PRFs). Big fonts, single bold answer in
the title.

Outputs (per --tag run):
    notes/figures/talk/{tag}_q1_target.pdf
    notes/figures/talk/{tag}_q2a_static.pdf
    notes/figures/talk/{tag}_q2b_dynamic.pdf
    notes/figures/talk/{tag}_q3_sigma.pdf
    notes/figures/talk/{tag}_q4_repeat.pdf   (if _repeat variant)

Usage::

    python -m retsupp.visualize.paper.plot_af_talk_slides \\
        --fits-dir /data/ds-retsupp/derivatives/af_prf_joint_dynamic_v3_gaussian_with_target_sharedSigma \\
        --tag talk_gauss
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.stats import wilcoxon

# Reuse the loader from the lab plot module.
from retsupp.visualize.paper.plot_af_results import (
    collect_records, ROI_VISUAL, ROI_ORDER, _ci95,
)

# Presentation-grade font baseline.
plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 24,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 16,
    "figure.titlesize": 26,
})

# Colour palette matching talk_buildup_06_equation.pdf:
#   sustained HP gain (g_HP, σ_HP)  → RED
#   dynamic distractor (g_D, σ_D)   → BLUE
#   target capture (g_T)            → ORANGE
#   PRF / voxel-level params         → GREEN
TARGET_COLOR = "#e67e22"   # ORANGE — target capture
HP_COLOR     = "#c0392b"   # RED — sustained HP gain field
DYN_COLOR    = "#2e86c1"   # BLUE — dynamic distractor gain
LP_COLOR     = "#7f8c8d"   # neutral grey — LP (non-special) location
PRF_COLOR    = "#16a085"   # green — PRFs (per-voxel)
# Static = HP color (sustained HP component); dynamic = BLUE distractor color.
STATIC_COLOR = HP_COLOR
# σ_static (HP-AF width) is the sustained-HP width → red.
# σ_dyn (distractor-onset AF width) → blue.
SIG_S_COLOR  = HP_COLOR
SIG_D_COLOR  = DYN_COLOR


# ---------------------------------------------------------------------------
# Inset icons (slide style)
# ---------------------------------------------------------------------------

def _icon_base(ax, ring_r=4.0):
    """4° dashed search-array ring + fixation cross. Despined."""
    ax.set_aspect("equal")
    ax.set_xlim(-5.4, 5.4)
    ax.set_ylim(-5.4, 5.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.add_patch(Circle((0, 0), ring_r, fill=False, lw=1.2,
                         ls=(0, (3, 3)), color="0.55", zorder=1))
    ax.plot(0, 0, "+", color="0.4", ms=12, mew=1.5, zorder=2)


def _radial_halo(ax, cx, cy, color, n_rings=18, sigma=1.4, alpha_max=0.18):
    """Soft radial halo (like the target/HP halos in talk_buildup)."""
    for k, r in enumerate(np.linspace(0.2, sigma * 2.8, n_rings)):
        a = alpha_max * (1.0 - k / n_rings) ** 1.8
        ax.add_patch(Circle((cx, cy), r, fill=True, color=color,
                             alpha=a, zorder=2, lw=0))


def icon_q1_target(ax):
    """Q1 icon — orange target halo on the upper-left; PRFs on the ring."""
    _icon_base(ax)
    tx, ty = -4 / np.sqrt(2), 4 / np.sqrt(2)
    _radial_halo(ax, tx, ty, TARGET_COLOR)
    ax.add_patch(Circle((tx, ty), 0.32, fill=False, lw=1.4,
                         ls=(0, (4, 3)), color=TARGET_COLOR, zorder=4))
    ax.plot(tx, ty, marker="o", ms=12, mfc="none",
            mec="black", mew=1.6, zorder=5)
    # A small PRF or two on the ring for context.
    for px, py in [(4 / np.sqrt(2), -4 / np.sqrt(2)),
                    (-4 / np.sqrt(2), -4 / np.sqrt(2))]:
        ax.add_patch(Circle((px, py), 0.45, fill=False, lw=1.4,
                             color=PRF_COLOR, zorder=4))


def icon_q2_static(ax):
    """Q2a icon — red HP halo (static suppression) at the HPD location."""
    _icon_base(ax)
    hx, hy = 4 / np.sqrt(2), 4 / np.sqrt(2)
    _radial_halo(ax, hx, hy, HP_COLOR, alpha_max=0.18)
    # Outline the HP location.
    ax.add_patch(Circle((hx, hy), 0.32, fill=False, lw=1.4,
                         ls=(0, (4, 3)), color=HP_COLOR, zorder=4))
    ax.plot(hx, hy, marker="o", ms=12, mfc="none",
            mec="black", mew=1.6, zorder=5)
    # Three LP locations as plain outlines (no halo).
    for px, py in [(-4 / np.sqrt(2), 4 / np.sqrt(2)),
                    (4 / np.sqrt(2), -4 / np.sqrt(2)),
                    (-4 / np.sqrt(2), -4 / np.sqrt(2))]:
        ax.plot(px, py, marker="o", ms=12, mfc="none",
                mec="0.4", mew=1.4, zorder=5)


def icon_q2_dynamic(ax):
    """Q2b icon — blue transient halo at HPD location (dynamic distractor)."""
    _icon_base(ax)
    # Dynamic distractor effect is shown at a random LP location to
    # emphasise that the distractor can be at ANY of the ring locations,
    # not specifically HPD. Use lower-left for the example.
    dx, dy = -4 / np.sqrt(2), -4 / np.sqrt(2)
    _radial_halo(ax, dx, dy, DYN_COLOR, alpha_max=0.22)
    ax.add_patch(Circle((dx, dy), 0.32, fill=False, lw=1.4,
                         ls=(0, (4, 3)), color=DYN_COLOR, zorder=4))
    ax.plot(dx, dy, marker="o", ms=12, mfc="none",
            mec="black", mew=1.6, zorder=5)
    # Other three locations (one of them HP — empty grey).
    for px, py in [(4 / np.sqrt(2), 4 / np.sqrt(2)),
                    (-4 / np.sqrt(2), 4 / np.sqrt(2)),
                    (4 / np.sqrt(2), -4 / np.sqrt(2))]:
        ax.plot(px, py, marker="o", ms=12, mfc="none",
                mec="0.4", mew=1.4, zorder=5)


def icon_q3_sigmas(ax):
    """Q3 icon — red (σ_static = HP AF width) + blue (σ_dyn) halos overlaid."""
    _icon_base(ax)
    hx, hy = 4 / np.sqrt(2), 4 / np.sqrt(2)
    # Sustained HP AF (red, can be wide).
    _radial_halo(ax, hx, hy, SIG_S_COLOR, sigma=1.6, alpha_max=0.18)
    # Dynamic distractor AF (blue, possibly wider — that's the empirical
    # finding we visualise).
    _radial_halo(ax, hx, hy, SIG_D_COLOR, sigma=2.3, alpha_max=0.20)
    ax.add_patch(Circle((hx, hy), 0.32, fill=False, lw=1.4, color="0.2",
                         zorder=5))


def icon_q4_repeat(ax):
    """Q4 icon — repeat trial: previous HP same as current, deeper halo."""
    _icon_base(ax)
    hx, hy = 4 / np.sqrt(2), 4 / np.sqrt(2)
    _radial_halo(ax, hx, hy, HP_COLOR, alpha_max=0.30)
    # An arrow indicating "repeated from previous trial".
    ax.annotate("", xy=(hx, hy), xytext=(hx + 1.6, hy + 1.6),
                 arrowprops=dict(arrowstyle="->", color="0.3", lw=1.8),
                 zorder=6)
    ax.text(hx + 1.6, hy + 1.6, "= prev. trial",
            color="0.3", fontsize=12, ha="left", va="bottom")
    ax.add_patch(Circle((hx, hy), 0.32, fill=False, lw=1.4, color=HP_COLOR,
                         zorder=5))


# ---------------------------------------------------------------------------
# Single-panel slide figure
# ---------------------------------------------------------------------------

def _wilcoxon_stars(values, paired_other=None):
    """Return ('***'/'**'/'*'/'·'/'') from a Wilcoxon test."""
    if paired_other is None:
        if len(values) < 5:
            return ''
        try:
            p = float(wilcoxon(values).pvalue)
        except Exception:
            return ''
    else:
        if len(values) < 5 or len(values) != len(paired_other):
            return ''
        try:
            p = float(wilcoxon(values - paired_other).pvalue)
        except Exception:
            return ''
    return ('***' if p < .001 else '**' if p < .01
            else '*' if p < .05 else '·' if p < .1 else '')


def _setup_slide_axes(ax, rois, title, ylabel, ylim=None):
    ax.set_xticks(np.arange(len(rois)))
    ax.set_xticklabels(rois)
    ax.set_xlim(-0.5, len(rois) - 0.5)
    ax.set_title(title, loc="left", pad=14, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="0.5", lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ylim:
        ax.set_ylim(*ylim)


def _per_roi_dots_with_sem(ax, df, value_col, rois, color,
                            jitter=0.18, point_alpha=0.30):
    rng = np.random.default_rng(0)
    ci_los, ci_his = [], []
    for i, roi in enumerate(rois):
        v = df.loc[df["roi"] == roi, value_col].dropna().to_numpy()
        if len(v) == 0:
            continue
        ax.scatter(
            np.full_like(v, i, dtype=float) + rng.uniform(-jitter, jitter, v.size),
            v, color=color, alpha=point_alpha, s=36, zorder=2, edgecolor="none")
        if len(v) >= 3:
            m, lo, hi = _ci95(v)
            if np.isfinite(m):
                ax.errorbar(i, m, yerr=[[m - lo], [hi - m]],
                             fmt="o", color=color, ms=14, lw=3.0,
                             capsize=6, capthick=2.5, zorder=3)
                ci_los.append(lo); ci_his.append(hi)
        # Wilcoxon vs zero.
        stars = _wilcoxon_stars(v)
        if stars:
            top = max(np.nanmean(v), hi if 'hi' in dir() else np.nanmean(v))
            ax.annotate(stars, xy=(i, hi), xytext=(0, 8),
                         textcoords="offset points",
                         ha="center", va="bottom",
                         fontsize=22, fontweight="bold", color=color)
    return ci_los, ci_his


def _ylim_from_ci(df, cols, rois, pad_frac=0.20):
    los, his = [], []
    for col in cols:
        for roi in rois:
            v = df.loc[df["roi"] == roi, col].dropna().to_numpy()
            if len(v) < 3:
                continue
            m, lo, hi = _ci95(v)
            if np.isfinite(m):
                los.append(lo); his.append(hi)
    if not los:
        return None
    ylo, yhi = min(los), max(his)
    pad = pad_frac * max(yhi - ylo, 0.5)
    return ylo - pad, yhi + pad


def _add_icon_inset(fig, icon_fn, rect=(0.78, 0.55, 0.20, 0.36)):
    inset = fig.add_axes(rect)
    icon_fn(inset)


def make_q1_target(df, out, rois):
    fig, ax = plt.subplots(figsize=(14, 6.5))
    _per_roi_dots_with_sem(ax, df, "g_T_dyn", rois, TARGET_COLOR)
    ylim = _ylim_from_ci(df, ["g_T_dyn"], rois)
    _setup_slide_axes(
        ax, rois,
        title="Targets drive transient gain — increasing toward VO / IT",
        ylabel="g_T,dyn   (gain at target)", ylim=ylim)
    n = df["subject"].nunique()
    fig.text(0.99, 0.02, f"n = {n} subjects",
              ha="right", va="bottom", fontsize=14, color="0.4")
    _add_icon_inset(fig, icon_q1_target,
                     rect=(0.78, 0.45, 0.16, 0.42))
    fig.tight_layout(rect=[0.0, 0.0, 0.77, 1.0])
    fig.savefig(out, bbox_inches="tight")
    print(f"Wrote {out}")
    plt.close(fig)


def _paired_strip_slide(df, rois, left_col, right_col,
                         left_color, right_color,
                         left_label, right_label,
                         title, ylabel, out, icon_fn,
                         icon_rect=(0.78, 0.45, 0.16, 0.42)):
    fig, ax = plt.subplots(figsize=(14, 6.5))
    width = 0.34
    rng = np.random.default_rng(2)
    ylim = _ylim_from_ci(df, [left_col, right_col], rois, pad_frac=0.22)
    if ylim:
        ax.set_ylim(*ylim)
    # Δ annotations live on a fixed row at the top of the panel so adjacent
    # ROIs with similar data ranges don't overlap each other.
    delta_y = ylim[1] - 0.05 * (ylim[1] - ylim[0]) if ylim else None
    for i, roi in enumerate(rois):
        paired = df.loc[df["roi"] == roi, [left_col, right_col]].dropna()
        top_for_diff = -np.inf
        for ofs, col, color in [(-width / 2, left_col, left_color),
                                  (+width / 2, right_col, right_color)]:
            v = df.loc[df["roi"] == roi, col].dropna().to_numpy()
            if len(v) == 0:
                continue
            ax.scatter(
                np.full_like(v, i + ofs, dtype=float) +
                rng.uniform(-width * 0.4, width * 0.4, v.size),
                v, color=color, alpha=0.30, s=32, zorder=2, edgecolor="none")
            if len(v) >= 3:
                m, lo, hi = _ci95(v)
                if np.isfinite(m):
                    ax.errorbar(i + ofs, m, yerr=[[m - lo], [hi - m]],
                                 fmt="o", color=color, ms=12, lw=3.0,
                                 capsize=5, capthick=2.5, zorder=3,
                                 label=(left_label if ofs < 0 else right_label)
                                       if i == 0 else None)
                    top_for_diff = max(top_for_diff, hi)
        # Within-subject paired Wilcoxon — the central HP-vs-LP test.
        if len(paired) >= 5:
            diff = (paired[left_col] - paired[right_col]).to_numpy()
            try:
                p = float(wilcoxon(diff).pvalue)
            except Exception:
                p = float("nan")
            stars = ('***' if p < .001 else '**' if p < .01
                     else '*' if p < .05 else '·' if p < .1 else '')
            if stars and delta_y is not None:
                ax.annotate(f"Δ {float(np.nanmean(diff)):+.2f}{stars}",
                             xy=(i, delta_y),
                             ha="center", va="top",
                             fontsize=13, fontweight="bold",
                             color="#2c3e50",
                             bbox=dict(facecolor="white", edgecolor="none",
                                        alpha=0.85, pad=3))
    _setup_slide_axes(ax, rois, title=title, ylabel=ylabel, ylim=ylim)
    # Legend on the figure (not the data axes), below the icon inset.
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels,
                    loc="upper center",
                    bbox_to_anchor=(0.87, 0.30),
                    frameon=False, fontsize=16,
                    handletextpad=0.4, columnspacing=0.6)
    n = df["subject"].nunique()
    fig.text(0.99, 0.02, f"n = {n} subjects",
              ha="right", va="bottom", fontsize=14, color="0.4")
    _add_icon_inset(fig, icon_fn, rect=icon_rect)
    fig.tight_layout(rect=[0.0, 0.0, 0.77, 1.0])
    fig.savefig(out, bbox_inches="tight")
    print(f"Wrote {out}")
    plt.close(fig)


def make_q2a_static(df, out, rois):
    _paired_strip_slide(
        df, rois, "g_HP", "g_LP",
        STATIC_COLOR, LP_COLOR, "g_HP", "g_LP",
        title="Static gain at HP vs LP locations",
        ylabel="g   (static gain)",
        out=out, icon_fn=icon_q2_static)


def make_q2b_dynamic(df, out, rois):
    _paired_strip_slide(
        df, rois, "g_HP_dyn_avg", "g_LP_dyn_avg",
        DYN_COLOR, LP_COLOR, "g_HP_dyn", "g_LP_dyn",
        title="Dynamic gain at HP vs LP — distractor-onset modulation",
        ylabel="g   (dynamic gain)",
        out=out, icon_fn=icon_q2_dynamic)


def make_q3_sigma(df, out, rois):
    _paired_strip_slide(
        df, rois, "sigma_AF", "sigma_dyn",
        SIG_S_COLOR, SIG_D_COLOR, "σ_static", "σ_dyn",
        title="Width of the static vs dynamic AF (Gaussian σ)",
        ylabel="σ   (deg)",
        out=out, icon_fn=icon_q3_sigmas)


# Per-ROI palette (rainbow-ish, distinct hues), matched to a presentation
# style: V1 → cool, VO/FEF → warm. Indexed by ROI name.
ROI_PALETTE = {
    'V1':   '#26a69a',  # teal
    'V2':   '#ef9a9a',  # peach
    'V3':   '#9fa8da',  # lavender
    'V3AB': '#f48fb1',  # pink
    'hV4':  '#aed581',  # light green
    'LO':   '#fff176',  # yellow
    'TO':   '#ffb74d',  # tan/orange
    'VO':   '#90a4ae',  # grey-blue
    'IPS':  '#ce93d8',  # purple
    'SPL1': '#80deea',  # light cyan
    'FEF':  '#bcaaa4',  # warm grey
}


def _styled_per_roi_diff(ax, df, value_col, rois, *,
                         direction_label="HP − LP",
                         title="", ylabel="",
                         ylim=None, point_alpha=0.40,
                         dot_size=44, jitter=0.18,
                         dot_color="0.55",
                         mean_color="0.35"):
    """One-measure-per-ROI panel in the talk reference style:
       per-ROI rainbow dots + black square mean + 95% CI bars + p-value
       header per ROI. Off-axis points are clipped + counted via ↑/↓ tags."""
    rng = np.random.default_rng(0)
    ax.axhline(0, color="0.5", lw=1.0, ls=(0, (4, 3)), zorder=1)

    # Establish ylim from per-ROI CI envelope (visible group means + bars).
    if ylim is None:
        ci_los, ci_his = [], []
        for roi in rois:
            v = df.loc[df['roi'] == roi, value_col].dropna().to_numpy()
            if len(v) < 3: continue
            m, lo, hi = _ci95(v)
            if np.isfinite(m):
                ci_los.append(lo); ci_his.append(hi)
        if ci_los:
            ylo, yhi = min(ci_los), max(ci_his)
            pad = 0.3 * max(yhi - ylo, 0.3)
            ylim = (ylo - pad, yhi + pad)
    if ylim is not None:
        ax.set_ylim(*ylim)
        ylo, yhi = ylim
    else:
        ylo, yhi = ax.get_ylim()

    for i, roi in enumerate(rois):
        v = df.loc[df['roi'] == roi, value_col].dropna().to_numpy()
        if len(v) == 0:
            continue
        x = np.full_like(v, i, dtype=float) + rng.uniform(
            -jitter, jitter, v.size)
        below = v < ylo
        above = v > yhi
        inside = ~below & ~above
        # Inside-panel dots — single muted grey.
        ax.scatter(x[inside], v[inside], color=dot_color,
                    alpha=point_alpha, s=dot_size, zorder=2,
                    edgecolor="none")
        # ↓N / ↑N markers for clipped points.
        if below.any():
            ax.annotate(f"↓{below.sum()}", xy=(i, ylo),
                         xytext=(0, 4), textcoords="offset points",
                         ha="center", va="bottom",
                         fontsize=12, color="0.45")
        if above.any():
            ax.annotate(f"↑{above.sum()}", xy=(i, yhi),
                         xytext=(0, -4), textcoords="offset points",
                         ha="center", va="top",
                         fontsize=12, color="0.45")
        # Black square mean + 95% CI.
        if len(v) >= 3:
            m, lo, hi = _ci95(v)
            if np.isfinite(m):
                ax.errorbar(i, m,
                             yerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]],
                             fmt='s', color=mean_color, ms=10, lw=3.0,
                             capsize=6, capthick=2.5, zorder=4,
                             markerfacecolor=mean_color,
                             markeredgecolor=mean_color)
        # p-value header above the ROI.
        if len(v) >= 5:
            try:
                p = float(wilcoxon(v).pvalue)
            except Exception:
                p = float('nan')
            stars = ('***' if p < .001 else '**' if p < .01
                     else '*' if p < .05 else '·' if p < .1 else '')
            sig = (p < 0.10)
            ptxt = "n.s." if p >= 0.10 else f"p = {p:.3f}"
            head_color = "#c0392b" if sig else "0.55"
            # Stack stars BELOW p-value (or omit if n.s.) — both above ROI.
            ax.annotate(ptxt, xy=(i, yhi),
                         xytext=(0, 32), textcoords="offset points",
                         ha="center", va="bottom",
                         fontsize=13,
                         fontweight=("bold" if sig else "normal"),
                         color=head_color)
            if stars:
                ax.annotate(stars, xy=(i, yhi),
                             xytext=(0, 14), textcoords="offset points",
                             ha="center", va="bottom",
                             fontsize=15, fontweight="bold",
                             color=head_color)

    ax.set_xticks(np.arange(len(rois)))
    ax.set_xticklabels(rois)
    ax.set_xlim(-0.5, len(rois) - 0.5)
    # Title needs room above the p-value headers.
    ax.set_title(title, fontweight="bold", pad=58, fontsize=22)
    ax.set_ylabel(ylabel)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', alpha=0.20)


def make_q2_diff_styled(df, out, rois, value_col, direction_subtitle,
                         title, icon_fn=None):
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    _styled_per_roi_diff(
        ax, df, value_col, rois,
        title=title,
        ylabel=f"Δ gain   (HP − LP)\n{direction_subtitle}")
    n = df['subject'].nunique()
    fig.text(0.99, 0.02, f"n = {n} subjects · Wilcoxon (paired)",
              ha="right", va="bottom", fontsize=12, color="0.4")
    fig.subplots_adjust(left=0.10, right=0.83, top=0.85, bottom=0.10)
    if icon_fn is not None:
        inset = fig.add_axes((0.84, 0.55, 0.15, 0.36))
        icon_fn(inset)
    fig.savefig(out, bbox_inches="tight")
    print(f"Wrote {out}")
    plt.close(fig)


def icon_q2_difference(ax):
    """Icon for the HP−LP differential panel: red (static) + blue (dyn)
    halos at the HP location, suggesting both kinds of HP-specific
    modulation. The other three ring positions are plain outlines."""
    _icon_base(ax)
    hx, hy = 4 / np.sqrt(2), 4 / np.sqrt(2)
    _radial_halo(ax, hx, hy, HP_COLOR, sigma=1.4, alpha_max=0.18)
    _radial_halo(ax, hx, hy, DYN_COLOR, sigma=1.0, alpha_max=0.22)
    ax.add_patch(Circle((hx, hy), 0.32, fill=False, lw=1.4, color="0.2",
                         zorder=6))
    for px, py in [(-4 / np.sqrt(2), 4 / np.sqrt(2)),
                    (4 / np.sqrt(2), -4 / np.sqrt(2)),
                    (-4 / np.sqrt(2), -4 / np.sqrt(2))]:
        ax.plot(px, py, marker="o", ms=12, mfc="none",
                mec="0.4", mew=1.4, zorder=5)


def make_q2_difference(df, out, rois):
    """Direct HP−LP differential panel: paired Wilcoxon on (g_HP − g_LP)
    for both static and dynamic, side-by-side per ROI."""
    fig, ax = plt.subplots(figsize=(14, 6.5))
    width = 0.34
    rng = np.random.default_rng(3)
    # Compute Δ columns on the fly (in case the loader didn't add them).
    df = df.copy()
    df["d_static"] = df["g_HP"] - df["g_LP"]
    df["d_dyn"] = df["g_HP_dyn_avg"] - df["g_LP_dyn_avg"]
    # Y-limit from per-ROI CI envelope of both Δs.
    ci_los, ci_his = [], []
    for col in ("d_static", "d_dyn"):
        for roi in rois:
            v = df.loc[df["roi"] == roi, col].dropna().to_numpy()
            if len(v) < 3:
                continue
            m, lo, hi = _ci95(v)
            if np.isfinite(m):
                ci_los.append(lo); ci_his.append(hi)
    if ci_los:
        ylo, yhi = min(ci_los), max(ci_his)
        pad = 0.3 * max(yhi - ylo, 0.3)
        ax.set_ylim(ylo - pad, yhi + pad)
        ylim = ax.get_ylim()
    else:
        ylim = ax.get_ylim()
    ax.axhline(0, color="0.5", lw=1.0, ls=(0, (4, 3)), zorder=1)
    for i, roi in enumerate(rois):
        for ofs, col, color, name in [
            (-width / 2, "d_static", HP_COLOR, "Static (g_HP − g_LP)"),
            (+width / 2, "d_dyn", DYN_COLOR, "Dynamic (g_HP_dyn − g_LP_dyn)"),
        ]:
            v = df.loc[df["roi"] == roi, col].dropna().to_numpy()
            if len(v) == 0:
                continue
            ax.scatter(
                np.full_like(v, i + ofs, dtype=float) +
                rng.uniform(-width * 0.4, width * 0.4, v.size),
                v, color=color, alpha=0.30, s=32, zorder=2, edgecolor="none")
            if len(v) >= 3:
                m, lo, hi = _ci95(v)
                if np.isfinite(m):
                    ax.errorbar(i + ofs, m, yerr=[[m - lo], [hi - m]],
                                 fmt="o", color=color, ms=12, lw=3.0,
                                 capsize=5, capthick=2.5, zorder=3,
                                 label=name if i == 0 else None)
            if len(v) >= 5:
                try:
                    p = float(wilcoxon(v).pvalue)
                except Exception:
                    continue
                s = ('***' if p < .001 else '**' if p < .01
                     else '*' if p < .05 else '·' if p < .1 else '')
                if s:
                    ax.annotate(s, xy=(i + ofs, hi),
                                 xytext=(0, 6),
                                 textcoords="offset points",
                                 ha="center", va="bottom",
                                 fontsize=20, fontweight="bold",
                                 color=color)
    _setup_slide_axes(
        ax, rois,
        title="HP vs LP gain difference (within-subject paired)",
        ylabel="Δ gain (HP − LP)",
        ylim=ylim)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels,
                    loc="upper center",
                    bbox_to_anchor=(0.87, 0.30),
                    frameon=False, fontsize=14,
                    handletextpad=0.4)
    n = df["subject"].nunique()
    fig.text(0.99, 0.02, f"n = {n} subjects",
              ha="right", va="bottom", fontsize=14, color="0.4")
    _add_icon_inset(fig, icon_q2_difference,
                     rect=(0.78, 0.45, 0.16, 0.42))
    fig.tight_layout(rect=[0.0, 0.0, 0.77, 1.0])
    fig.savefig(out, bbox_inches="tight")
    print(f"Wrote {out}")
    plt.close(fig)


def make_q4_repeat(df, out, rois):
    _paired_strip_slide(
        df, rois, "g_HP_dyn_repeat", "g_LP_dyn_repeat",
        HP_COLOR, LP_COLOR, "g_HP_dyn_repeat", "g_LP_dyn_repeat",
        title="Repetition modulator on dynamic gain (additive Δ)",
        ylabel="Δ gain   (repeat additive)",
        out=out, icon_fn=icon_q4_repeat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--tag", default="talk_af",
                   help="Prefix for output PDF filenames.")
    p.add_argument("--out-dir", default="notes/figures/talk")
    p.add_argument("--rois", default="visual")
    a = p.parse_args()
    rois_arg = (None if a.rois == "visual"
                 else "all" if a.rois == "all"
                 else [r.strip() for r in a.rois.split(",") if r.strip()])
    df = collect_records(Path(a.fits_dir), rois=rois_arg)
    if df.empty:
        raise SystemExit(f"No valid AF fits found under {a.fits_dir}")
    rois = [r for r in (ROI_ORDER if rois_arg == "all" else ROI_VISUAL)
            if r in df["roi"].unique()]
    out_dir = Path(a.out_dir)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parents[3] / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    make_q1_target(df, out_dir / f"{a.tag}_q1_target.pdf", rois)
    make_q2a_static(df, out_dir / f"{a.tag}_q2a_static.pdf", rois)
    make_q2b_dynamic(df, out_dir / f"{a.tag}_q2b_dynamic.pdf", rois)
    make_q3_sigma(df, out_dir / f"{a.tag}_q3_sigma.pdf", rois)
    make_q2_difference(df, out_dir / f"{a.tag}_q2diff_HPminusLP.pdf", rois)

    # New styled per-ROI differential panels (static / dynamic separately),
    # matching the talk reference style.
    df2 = df.copy()
    df2["d_static"] = df2["g_HP"] - df2["g_LP"]
    df2["d_dyn"] = df2["g_HP_dyn_avg"] - df2["g_LP_dyn_avg"]
    make_q2_diff_styled(
        df2, out_dir / f"{a.tag}_q2a_diff_styled.pdf", rois,
        value_col="d_static",
        direction_subtitle="negative ⇒ HP suppressed more than LP",
        title="Static gain difference: HP − LP",
        icon_fn=icon_q2_static)
    make_q2_diff_styled(
        df2, out_dir / f"{a.tag}_q2b_diff_styled.pdf", rois,
        value_col="d_dyn",
        direction_subtitle="negative ⇒ HP suppressed more than LP "
                            "during distractor onset",
        title="Dynamic gain difference: HP − LP",
        icon_fn=icon_q2_dynamic)
    if df["g_HP_dyn_repeat"].notna().any():
        make_q4_repeat(df, out_dir / f"{a.tag}_q4_repeat.pdf", rois)


if __name__ == "__main__":
    main()
