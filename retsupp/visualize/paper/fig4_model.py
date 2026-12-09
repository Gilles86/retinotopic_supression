"""Figure 4: the gain-field model and what it predicts at three pRF locations. No fitted values.

Usage::

    python -m retsupp.visualize.paper.fig4_model
"""
from __future__ import annotations

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from retsupp.visualize.paper.paper_style import (DIV_CMAP, DISTRACTOR, DISTRACTOR_CMAP, DOUBLE, FG, HP, IMAGE_CMAP, LP, MUTED, NEUTRAL,
                                                 PRF, STIM, SUSTAINED_CMAP, TARGET, TARGET_CMAP, letter, save)
from retsupp.visualize.paper.plot_fig1 import APERTURE, display

COMMON = ("A search display on screen is reduced to the model input: the bar and the eight items as patches of the "
          "same size and orientation (their colour, and so which items are the target and the distractor, are not in the input). The weight of the "
          "items relative to the bar is fitted per ROI. Each voxel's pRF, fixed from the mapping fit, reads this input "
          "multiplied by a gain field: 1 plus a sustained field at the four ring locations, which differs between the HP "
          "location (g_HP) and the three LP locations (g_LP), plus transient fields at the target (g_T) and at the distractor, "
          "whose gain can also differ between HP and LP. Shown here is less sustained gain at HP than at LP, relative to LP. "
          "HP is at the lower right (purple dashed ring). All gains are illustrative and exaggerated for clarity.")
COMMON_ZS = ("A search display on screen is reduced to the model input: the bar and the eight items as patches of the "
             "same size and orientation (their colour, and so which items are the target and the distractor, are not in "
             "the input). The weight of the items relative to the bar is fitted per area. Each voxel's pRF reads this "
             "input multiplied by a gain field: 1 plus a sustained field at the four possible target and distractor "
             "locations, plus transient fields at the target (g_T) and at the distractor (g_D), present while a search "
             "display is on. The sustained field sums to zero over the four locations (g_HP + 3 g_LP = 0): it captures "
             "only how the HP location differs from the other three, so less gain at HP (purple) comes with slightly "
             "more at each LP location (gold). The pRFs, the HRF and the gains are fitted together. HP is at the lower "
             "right (purple dashed ring). All gains are illustrative and exaggerated for clarity.")
ZERO_SUM = False
U19 = False   # update 19 (Tomas): colour bar under the sustained map, coloured markers in the mini displays
NEUTRAL_DOT = '#C9CED4'
LEGEND = f"""
**Figure 4. Gain-field model.** a, {COMMON} b, A schematic stretch of a run with illustrative trials: one bar sweep from left to right and four trials, with symbols above their onsets (target: diamond; distractor: dot; HP: purple ring; pRF: charcoal circle). For three pRFs, the rows show the stimulus reaching the pRF (bar and items), the gain it sees, and the predicted BOLD response after the HRF, with and without gain. Rows share their scale across columns.
"""
LEGEND_HP = f"""
**Figure 4. Gain-field model.** a, {COMMON} b, A schematic stretch of a run for one pRF (charcoal) near a ring location, in a block with HP near it and in a block with HP at the opposite location. One bar sweep from left to right and four illustrative trials, the same in both blocks, so that only the sustained gain differs (in the experiment the distractor is also more frequent at HP). Symbols above the onsets show the screen (target: diamond; distractor: dot; HP: purple ring). Rows show the stimulus reaching the pRF (bar and items), the gain it sees (purple shading: the sustained loss of gain with HP near, present for the whole block), and the predicted BOLD response after the HRF, with and without gain; coloured arrows mark where each gain changes the prediction. The dotted line marks the peak response in the block with HP not near, in both blocks; with HP near, the response peaks lower (purple arrow). With HP near, the item responses are lowered too: each item's own gain lifts its response (orange, green arrows from below) and the sustained loss at HP pushes it down (red arrows from above); they meet on the predicted response. The size of the HP reduction is exaggerated for clarity. Rows share their scale across columns.
"""
LIM = 5.2
RING = 4.
POS = RING / np.sqrt(2) * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])   # order of the event indicators
HP_IX, T_IX = 3, 1                                                         # as in Figure 1a
GAINS = dict(hp=-.75, lp=0., t=1.6, d=1.4)                                 # illustrative, relative to LP
SIGMA = dict(sus=1.3, dyn=1.6)
PRFS = {'pRF near HP': (2.1, -2.1, .9), 'pRF near LP': (-2.1, 2.1, .9), 'pRF near fixation': (.9, .3, .6)}
DURATION = 58.   # long enough for the last response, undershoot included, to return to baseline
ITEM_SCALE = 8.
BAR_W = 2 * APERTURE / 8
# Onset, target location, distractor location (order of POS; None: no distractor).
TRIALS = [(5, 1, 3), (14, 0, 3), (23, 3, 1), (31, 2, 3)]
RING_PRF = (1.75, -1.75, .9)
PRF_TEAL = PRF
PRF_COL = {'pRF near HP': HP, 'pRF near LP': LP, 'pRF near fixation': NEUTRAL}
g = np.linspace(-LIM, LIM, 261)
X, Y = np.meshgrid(g, g)


def gauss(cx, cy, sd):
    return np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sd ** 2))


def stimulus():
    s = np.zeros_like(X)
    s[(np.abs(X + .9) < .4) & (np.hypot(X, Y) < 3.17)] = 1
    for a in np.deg2rad(np.arange(8) * 45):
        cx, cy = RING * np.cos(a), RING * np.sin(a)
        vertical = np.isclose(a, np.deg2rad(135))                            # the target, as in Figure 1a
        w, h = (.19, .75) if vertical else (.75, .19)
        s[(np.abs(X - cx) < w) & (np.abs(Y - cy) < h)] = 1
    return s


def show(ax, im, cmap='RdBu_r', lim=None, title=None, color=FG, signed=True):
    lim = lim if lim is not None else np.abs(im).max()
    ax.imshow(im, origin='lower', extent=(-LIM, LIM, -LIM, LIM), cmap=cmap, vmin=-lim if signed else 0, vmax=lim, interpolation='bilinear')
    ax.add_patch(Circle((0, 0), 3.17, fill=False, ec=MUTED, lw=.4))
    ax.plot(0, 0, '+', color=FG, ms=3, mew=.5)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=7, color=color, pad=2)


BAR_START = 12.   # s of the sweep already done at t = 0, so the bar crosses the ring pRF mid-window


def bar_left(t):
    return -APERTURE + .168 * (t + BAR_START) - BAR_W


def simulate(dt=.4, trials=None, hp_ix=None, prfs=None):
    """Each term as one pRF sees it, for one left-to-right sweep and the given trials."""
    trials = TRIALS if trials is None else trials
    hp_ix = HP_IX if hp_ix is None else hp_ix
    prfs = PRFS if prfs is None else prfs
    from scipy.stats import gamma
    t = np.arange(0, DURATION, dt)
    in_ap = np.hypot(X, Y) < APERTURE
    items = np.zeros_like(X, bool)
    for a in np.deg2rad(np.arange(8) * 45):
        cx, cy = RING * np.cos(a), RING * np.sin(a)
        items |= (np.abs(X - cx) < .75) & (np.abs(Y - cy) < .19)
    tgt, dis = np.zeros((len(t), 4)), np.zeros((len(t), 4))
    for onset, ti, di in trials:
        on = (t >= onset) & (t < onset + 1.5)
        tgt[on, ti] = 1
        if di is not None:
            dis[on, di] = 1
    A_s = np.stack([gauss(*p, SIGMA['sus']) for p in POS])
    A_d = np.stack([gauss(*p, SIGMA['dyn']) for p in POS])
    gains = np.array([GAINS['hp'] if i == hp_ix else GAINS['lp'] for i in range(4)])
    field_s = (gains[:, None, None] * A_s).sum(0)
    h = gamma.pdf(np.arange(0, 30, dt), 6) - gamma.pdf(np.arange(0, 30, dt), 16) / 6
    out = {}
    for name, (x, y, sd) in prfs.items():
        w = gauss(x, y, sd)
        w = w / w.sum()
        at = (A_d * w).sum((1, 2))
        stim, stim_items, drive = np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)
        for i, ti in enumerate(t):
            st = ((X >= bar_left(ti)) & (X < bar_left(ti) + BAR_W) & in_ap).astype(float)
            if tgt[i].any():
                stim_items[i] = (ITEM_SCALE * items * w).sum()
                st = st + ITEM_SCALE * items
            field = 1 + field_s + GAINS['t'] * (tgt[i, :, None, None] * A_d).sum(0) + GAINS['d'] * (dis[i, :, None, None] * A_d).sum(0)
            stim[i] = (st * w).sum()
            drive[i] = (st * field * w).sum()
        base = (field_s * w).sum()
        out[name] = dict(t=t, stimulus=stim, items=stim_items, base=base, target=GAINS['t'] * tgt @ at, distractor=GAINS['d'] * dis @ at,
                         without=np.convolve(stim, h)[:len(t)], predicted=np.convolve(drive, h)[:len(t)])
    return out


def icon(ax, t, ti, di, contour, hp_ix=None):
    """Symbol of the screen at one onset: bar, the four locations, target (diamond), distractor (dot), this pRF."""
    ax.add_patch(Circle((0, 0), APERTURE, fill=False, ec=MUTED, lw=.5))
    r = plt.Rectangle((bar_left(t), -APERTURE), BAR_W, 2 * APERTURE, facecolor=FG, lw=0, zorder=2)
    ax.add_patch(r)
    r.set_clip_path(Circle((0, 0), APERTURE, transform=ax.transData))
    for a in np.deg2rad(np.arange(8) * 45):
        cx, cy = RING * np.cos(a), RING * np.sin(a)
        if not any(np.hypot(cx - p[0], cy - p[1]) < .1 for p in POS):
            ax.add_patch(plt.Rectangle((cx - .45, cy - .12), .9, .24, facecolor='.25', lw=0, zorder=3))
    if U19:
        # Target and distractor in their colours, 1.5 times larger; the other ring locations as small grey dots.
        for i, p in enumerate(POS):
            if i != ti and i != di:
                ax.scatter(*p, marker='o', s=6, color=NEUTRAL_DOT, lw=0, zorder=4)
        if hp_ix is not None:
            ax.add_patch(Circle(POS[hp_ix], 1.15, fill=False, ec=HP, lw=.7, ls=(0, (2, 1.2)), zorder=6))
        ax.scatter(*POS[ti], marker='D', s=20, color=TARGET, lw=0, zorder=7)
        if di is not None:
            ax.scatter(*POS[di], marker='o', s=27, color=DISTRACTOR, lw=0, zorder=7)
    else:
        for i, p in enumerate(POS):
            ax.add_patch(Circle(p, .55, facecolor='w', ec=MUTED, lw=.5, zorder=3))
        if hp_ix is not None:
            ax.add_patch(Circle(POS[hp_ix], 1.05, fill=False, ec=HP, lw=.9, ls=(0, (2, 1.2)), zorder=6))
        ax.scatter(*POS[ti], marker='D', s=9, color=FG, lw=0, zorder=4)
        if di is not None:
            ax.scatter(*POS[di], marker='o', s=12, color=FG, lw=0, zorder=4)
    x, y, sd = contour
    ax.add_patch(Circle((x, y), 1.18 * sd, fill=False, ec=PRF_TEAL, lw=.9, zorder=5))
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect('equal')
    ax.set_axis_off()


def main(name='fig4_model'):
    sim = simulate()
    fig = plt.figure(figsize=(DOUBLE, 5.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.75, 2.1], hspace=.16, left=.012, right=.995, top=.95, bottom=.03)
    top_row(fig, outer[0], [v for v in PRFS.values()])
    low = outer[1].subgridspec(1, 4, width_ratios=[.55, 1, 1, 1], wspace=.07)
    ratios = [1.25, .8, .8, 1.15]
    lab = low[0].subgridspec(4, 1, height_ratios=ratios, hspace=.12)
    row_labels(fig, lab)
    s_hi = max(d['stimulus'].max() for d in sim.values())
    g_hi = max((d['target'].max(), d['distractor'].max()) for d in sim.values())
    g_hi = max(max(d['target'].max(), d['distractor'].max()) for d in sim.values())
    g_lo = min(d['base'] for d in sim.values())
    p_hi = max(max(d['predicted'].max(), d['without'].max()) for d in sim.values())
    p_lo = min(min(d['predicted'].min(), d['without'].min()) for d in sim.values())
    for k, (nm, p) in enumerate(PRFS.items()):
        col = low[k + 1].subgridspec(4, 1, height_ratios=ratios, hspace=.12)
        d, t = sim[nm], sim[nm]['t']
        top = fig.add_subplot(col[0])
        top.set_xlim(0, DURATION)
        top.set_ylim(0, 1)
        top.set_axis_off()
        top.text(.5, 1.02, nm, transform=top.transAxes, ha='center', va='bottom', fontsize=7, color=FG)
        bb = top.get_position()
        w_ax = .22
        h_ax = w_ax * bb.width * fig.get_figwidth() / (bb.height * fig.get_figheight())
        for onset, ti, di in TRIALS:
            inset = top.inset_axes([(onset + .75) / DURATION - w_ax / 2, (1 - h_ax) / 2, w_ax, h_ax])
            icon(inset, onset, ti, di, p, HP_IX)
        rows = [fig.add_subplot(col[r]) for r in (1, 2, 3)]
        for onset in [o for o, _, _ in (tr if 'tr' in dir() else TRIALS)]:
            top.plot([onset + .75] * 2, [0, (1 - h_ax) / 2], color='#C9CED4', lw=.5, zorder=0)
        for ax in rows:
            ax.set_axis_off()
            ax.set_xlim(0, DURATION)
            for onset, _, _ in TRIALS:
                ax.axvspan(onset, onset + 1.5, color='#F1F3F5', lw=0, zorder=0)
        rows[0].fill_between(t, 0, d['stimulus'] - d['items'], color='.72', lw=0)
        rows[0].fill_between(t, d['stimulus'] - d['items'], d['stimulus'], color='.25', lw=0)
        rows[0].set_ylim(0, s_hi * 1.05)
        g = rows[1]
        g.axhline(0, color='#B8C0C8', lw=.5, ls=(0, (2, 2)))
        if k == 0:
            g.text(7.2, 0, 'No change', fontsize=6.5, color='.6', ha='left', va='bottom')
        g.plot(t, np.full_like(t, d['base']), color=HP, lw=1.2)
        g.fill_between(t, d['base'], d['base'] + d['target'], color=TARGET, lw=0)
        g.fill_between(t, d['base'], d['base'] + d['distractor'], color=DISTRACTOR, lw=0)
        g.set_ylim(g_lo * 1.2, g_hi * 1.05)
        r3 = rows[2]
        r3.plot(t, d['without'], color='.65', lw=1.1)
        r3.plot(t, d['predicted'], color=FG, lw=1.2)
        r3.set_ylim(p_lo - .05 * (p_hi - p_lo), p_hi * 1.05)
        if k == 0:
            r3.plot([0, 10], [p_lo - .05 * (p_hi - p_lo)] * 2, color=FG, lw=1.1, clip_on=False, solid_capstyle='butt')
            r3.text(5, p_lo - .12 * (p_hi - p_lo), '10 s', ha='center', va='top', fontsize=6.5, color=FG)
    save(fig, name, LEGEND)


def top_row(fig, gs, prfs=None):
    prfs = prfs or [RING_PRF]
    a = gs.subgridspec(1, 6, wspace=.42)
    ax = fig.add_subplot(a[0, 0])
    display(ax)
    ax.add_patch(Circle(POS[HP_IX], 1.12, fill=False, ec=HP, lw=1., ls=(0, (2.5, 1.5)), zorder=8))
    ax.set_title('On screen', fontsize=7, color=FG, pad=2)
    letter(ax, 'a', x=-.02, y=1.08)
    sus = sum((GAINS['hp'] if i == HP_IX else GAINS['lp']) * gauss(*p, SIGMA['sus']) for i, p in enumerate(POS))
    tgt = GAINS['t'] * gauss(*POS[T_IX], SIGMA['dyn'])
    dis = GAINS['d'] * gauss(*POS[HP_IX], SIGMA['dyn'])
    sus_map = (('Sustained', sus, DIV_CMAP, .75, HP, True, 'Whole block' if U19 else 'Whole block: less at HP, more at LP') if ZERO_SUM else
               ('Sustained', -sus, SUSTAINED_CMAP, .9, HP, False, 'Whole block, less at HP'))
    maps = [('Model input', stimulus(), IMAGE_CMAP, 2.6, FG, False, 'pRF' if ZERO_SUM else 'Fixed pRF'),
            sus_map,
            ('Target', tgt, TARGET_CMAP, 1.8, TARGET, False, 'During search'),
            ('Distractor', dis, DISTRACTOR_CMAP, 1.55, DISTRACTOR, False, 'During search')]   # its own scale, so the smaller distractor gain is still visible
    for j, (title, im, cmap, lim, col, signed, sub) in enumerate(maps, start=1):
        ax = fig.add_subplot(a[0, j])
        show(ax, im, cmap, lim, title, col, signed)
        if j == 1:
            # Draw the pRF glyph next to its name rather than naming its colour.
            ax.add_patch(Circle((.27, -.085), .045, transform=ax.transAxes, fill=False, ec=PRF_TEAL, lw=.9, clip_on=False))
            ax.text(.35, -.085, sub, transform=ax.transAxes, ha='left', va='center', fontsize=6.5, color=FG)
        else:
            ax.text(.5, -.03, sub, transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color=col)
        if j == 1:
            for x, y, sd in prfs:
                ax.contour(X, Y, gauss(x, y, sd), levels=[.5], colors=[PRF_TEAL], linewidths=.9)
        if j == 2:
            ax.add_patch(Circle(POS[HP_IX], 1.12, fill=False, ec=HP, lw=.9, ls=(0, (2.5, 1.5))))
            if U19:
                # Short colour bar of the map's own colormap under it (the Target and Distractor maps get none).
                cax = ax.inset_axes([.3, -.205, .4, .045])
                cax.imshow(np.linspace(-lim, lim, 256)[None], aspect='auto', cmap=cmap, vmin=-lim, vmax=lim,
                           extent=(0, 1, 0, 1))
                cax.set_yticks([])
                cax.set_xticks([.5])
                cax.set_xticklabels(['0'], fontsize=6.5, color=FG)
                cax.tick_params(axis='x', length=2, width=.5, pad=1)
                cax.text(-.07, .5, 'Less gain', transform=cax.transAxes, ha='right', va='center', fontsize=6.5, color=FG)
                cax.text(1.07, .5, 'More gain', transform=cax.transAxes, ha='left', va='center', fontsize=6.5, color=FG)
                for sp in cax.spines.values():
                    sp.set_visible(False)
    ax = fig.add_subplot(a[0, 5])
    ax.imshow(stimulus() * (1 + sus + tgt + dis), origin='lower', extent=(-LIM, LIM, -LIM, LIM), cmap=IMAGE_CMAP, vmin=0, vmax=2.6)
    ax.set_axis_off()
    ax.set_title('Effective drive', fontsize=7, color=FG, pad=2)
    # Where the two transient gains land: the target and the distractor item, ringed in their colours.
    for ix, c in ((T_IX, TARGET), (HP_IX, DISTRACTOR)):
        ax.add_patch(Circle(POS[ix], 1.12, fill=False, ec=c, lw=1.1, zorder=8))
    for i, sign in ((1, None), (2, '× (1 +'), (3, '+'), (4, '+'), (5, ') =')):
        pos = fig.add_subplot(a[0, i]).get_position()
        fig.axes[-1].remove()
        prev = fig.add_subplot(a[0, i - 1]).get_position()
        fig.axes[-1].remove()
        # Centre each operator in the gap between its two panels, so none touches a panel edge.
        x, y = (prev.x1 + pos.x0) / 2, pos.y0 + pos.height / 2
        if sign is None:
            fig.add_artist(mpl.patches.FancyArrowPatch((x - .012, y), (x + .012, y), arrowstyle='-|>', mutation_scale=7, lw=.9, color=FG, transform=fig.transFigure))
        else:
            fig.text(x, y, sign, fontsize=8, color=FG, ha='center', va='center')


def row_labels(fig, lab, key_hp=False):
    """Row names in the left column, each with its own key, so the data area stays clean."""
    keys = {1: [('Items', '.25'), ('Bar', '.6')], 2: [('Target', TARGET), ('Distractor', DISTRACTOR), ('Sustained', HP)],
            3: [('With gain', FG), ('Without', '.55')]}
    names = {1: 'Stimulus in pRF', 2: 'Gain', 3: 'Predicted BOLD'}
    for r in (1, 2, 3):
        ax = fig.add_subplot(lab[r])
        ax.set_axis_off()
        ax.text(1., .62, names[r], transform=ax.transAxes, ha='right', va='center', fontsize=7, color=FG)
        x = 1.
        for txt, c in reversed(keys[r]):
            t = ax.text(x, .12, txt, transform=ax.transAxes, ha='right', va='center', fontsize=6.5, color=c)
            fig.canvas.draw()
            bb = t.get_window_extent().transformed(ax.transAxes.inverted())
            x = bb.x0 - .05
    key = fig.add_subplot(lab[0])
    key.set_axis_off()
    if U19:
        items = [('D', 'Target', TARGET, 20), ('o', 'Distractor', DISTRACTOR, 27), ('o', 'Neutral', NEUTRAL_DOT, 6)]
    else:
        items = [('D', 'Target', FG, 10), ('o', 'Distractor', FG, 10)]
    items += [('ring', 'HP location', HP, 0)] if key_hp else []
    step = .24 if U19 else .3
    for k, (m, txt, mc, ms) in enumerate(items):
        y = .85 - k * step
        if m == 'ring':
            key.add_patch(Circle((.42, y), .05, transform=key.transAxes, fill=False, ec=HP, lw=.7 if U19 else .9,
                                 ls=(0, (2, 1.2))))
        else:
            key.scatter([.42], [y], marker=m, s=ms, color=mc, lw=0, transform=key.transAxes)
        key.text(.5, y, txt, transform=key.transAxes, fontsize=6.5, va='center', color=FG)
    letter(key, 'b', x=.1, y=1.0)


def main_hp(name='fig4_model_hp_blocks'):
    """One pRF in two blocks: HP at this pRF, or at the opposite location."""
    prf = {'pRF': RING_PRF}
    # The same trials in both blocks, so that only the sustained gain differs.
    trials = [(5, 1, 3), (16, 0, 2), (27, 2, 1), (37, 3, 0)]
    blocks = {'HP near this pRF': (3, trials), 'HP not near this pRF': (1, trials)}
    sim = {k: simulate(trials=tr, hp_ix=hp, prfs=prf)['pRF'] for k, (hp, tr) in blocks.items()}
    # Update 19: a little more room between a and b for the colour bar under the sustained map.
    fig = plt.figure(figsize=(DOUBLE, 4.55 if U19 else 4.45))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 2.2], hspace=.17 if U19 else .12, left=.012, right=.995, top=.95, bottom=.055)
    top_row(fig, outer[0])
    low = outer[1].subgridspec(1, 3, width_ratios=[.55, 1, 1], wspace=.08)
    ratios = [1.25, .8, .95, 1.15]
    lab = low[0].subgridspec(4, 1, height_ratios=ratios, hspace=.12)
    row_labels(fig, lab, key_hp=True)
    s_hi = max(d['stimulus'].max() for d in sim.values())
    g_hi = max(max(d['target'].max(), d['distractor'].max()) for d in sim.values())
    g_lo = min(d['base'] for d in sim.values())
    p_hi = max(max(d['predicted'].max(), d['without'].max()) for d in sim.values())
    p_lo = min(min(d['predicted'].min(), d['without'].min()) for d in sim.values())
    anchor = sim['HP not near this pRF']['predicted'].max()
    for k, (nm, (hp, tr)) in enumerate(blocks.items()):
        col = low[k + 1].subgridspec(4, 1, height_ratios=ratios, hspace=.12)
        d, t = sim[nm], sim[nm]['t']
        top = fig.add_subplot(col[0])
        top.set_xlim(0, DURATION)
        top.set_ylim(0, 1)
        top.set_axis_off()
        top.text(.5, 1.02, nm, transform=top.transAxes, ha='center', va='bottom', fontsize=7, color=FG)
        bb = top.get_position()
        w_ax = .19
        h_ax = w_ax * bb.width * fig.get_figwidth() / (bb.height * fig.get_figheight())
        for onset, ti, di in tr:
            inset = top.inset_axes([(onset + .75) / DURATION - w_ax / 2, (1 - h_ax) / 2, w_ax, h_ax])
            icon(inset, onset, ti, di, RING_PRF, hp)
        rows = [fig.add_subplot(col[r]) for r in (1, 2, 3)]
        for onset in [o for o, _, _ in (tr if 'tr' in dir() else TRIALS)]:
            top.plot([onset + .75] * 2, [0, (1 - h_ax) / 2], color='#C9CED4', lw=.5, zorder=0)
        for ax in rows:
            ax.set_axis_off()
            ax.set_xlim(0, DURATION)
            for onset, _, _ in tr:
                ax.axvspan(onset, onset + 1.5, color='#F1F3F5', lw=0, zorder=0)
        rows[0].fill_between(t, 0, d['stimulus'] - d['items'], color='.72', lw=0)
        rows[0].fill_between(t, d['stimulus'] - d['items'], d['stimulus'], color='.25', lw=0)
        rows[0].set_ylim(0, s_hi * 1.05)
        g = rows[1]
        g.axhline(0, color='#B8C0C8', lw=.5, ls=(0, (2, 2)))
        if k == 0:
            g.text(7.2, 0, 'No change', fontsize=6.5, color='.6', ha='left', va='bottom')
        # The sustained loss of gain, shaded over the whole block so that it reads as lasting.
        g.fill_between(t, d['base'], 0, color=HP, alpha=.18, lw=0)
        g.plot(t, np.full_like(t, d['base']), color=HP, lw=1.2)
        g.fill_between(t, d['base'], d['base'] + d['target'], color=TARGET, lw=0)
        g.fill_between(t, d['base'], d['base'] + d['distractor'], color=DISTRACTOR, lw=0)
        g.set_ylim(g_lo * 2.0, g_hi * 1.05)
        if k == 0:
            g.text(7.6, d['base'] - .1 * (g_hi - g_lo), 'Less gain, whole block', fontsize=6.5, color=HP, ha='left', va='top')
        elif ZERO_SUM and d['base'] > 0:
            g.text(7.6, d['base'] + .04 * (g_hi - g_lo), 'Slightly more gain, whole block', fontsize=6.5, color=HP,
                   ha='left', va='bottom')
        r3 = rows[2]
        r3.plot(t, d['without'], color='.65', lw=1.1)
        r3.plot(t, d['predicted'], color=FG, lw=1.3)
        r3.set_ylim(p_lo - .05 * (p_hi - p_lo), p_hi * 1.05)
        # Anchor: the peak response without HP near, drawn in both blocks.
        r3.axhline(anchor, color=FG, lw=.6, ls=(0, (1.5, 1.5)), zorder=0)
        # Arrows from the response without gain to the one with it, where the target or the distractor lands on the pRF.
        here = 3
        diff = d['predicted'] - d['without']
        for onset, ti, di in tr:
            c = TARGET if ti == here else DISTRACTOR if di == here else None
            if c is None:
                continue
            w = (t >= onset + 2) & (t <= onset + 9)
            i = np.flatnonzero(w)[np.argmax(np.abs(diff[w]))]
            if abs(diff[i]) <= .02 * (p_hi - p_lo):
                continue
            if k == 0:
                # HP near: the item's own gain lifts the response from below, the sustained loss at HP pushes it down
                # from above; the two arrows meet head to head on the predicted response.
                far = sim['HP not near this pRF']['predicted']
                gap = .012 * (p_hi - p_lo)
                r3.annotate('', xy=(t[i], d['predicted'][i] - gap), xytext=(t[i], d['without'][i]),
                            arrowprops=dict(arrowstyle='-|>', color=c, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=5)
                top_y = d['predicted'][i] + max(far[i] - d['predicted'][i], 0) + .16 * (p_hi - p_lo)
                r3.annotate('', xy=(t[i], d['predicted'][i] + gap), xytext=(t[i], top_y),
                            arrowprops=dict(arrowstyle='-|>', color=HP, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6)
            else:
                r3.annotate('', xy=(t[i], d['predicted'][i]), xytext=(t[i], d['without'][i]),
                            arrowprops=dict(arrowstyle='-|>', color=c, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=5)
        if k == 0:
            yb = p_lo - .14 * (p_hi - p_lo)
            r3.plot([0, 10], [yb] * 2, color=FG, lw=1.1, clip_on=False, solid_capstyle='butt')
            r3.text(5, yb - .04 * (p_hi - p_lo), '10 s', ha='center', va='top', fontsize=6.5, color=FG)
            ipk = np.argmax(d['predicted'])
            r3.annotate('', xy=(t[ipk], d['predicted'].max()), xytext=(t[ipk], anchor),
                        arrowprops=dict(arrowstyle='-|>', color=HP, lw=1.3, mutation_scale=8, shrinkA=0, shrinkB=0))
            r3.text(DURATION - .4, anchor - .03 * (p_hi - p_lo), 'Peak with HP not near', fontsize=6.5, color=FG, ha='right', va='top')
    legend = LEGEND_HP
    if ZERO_SUM:
        legend = legend.replace(COMMON, COMMON_ZS).replace(
            '(purple shading: the sustained loss of gain with HP near, present for the whole block)',
            '(purple: the sustained field, present for the whole block; less gain with HP near, slightly more with HP '
            'at another location)').replace('(red arrows from above)', '(purple arrows from above)')
    if U19:
        legend = legend.replace('(target: diamond; distractor: dot; HP: purple ring)',
                                '(target: orange diamond; distractor: green dot; other locations: grey dots; HP: purple ring)')
        legend = legend.replace('HP is at the lower right (purple dashed ring).',
                                'HP is at the lower right (purple dashed ring); the colour bar gives the sign of the '
                                'sustained field (purple: less gain, gold: more gain).')
    save(fig, name, legend)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', choices=['locations', 'blocks'], default='blocks')
    ap.add_argument('--name', default=None)
    ap.add_argument('--u19', action='store_true', help='update 19: colour bar under the sustained map, "Whole block", '
                    'target and distractor in their colours in the mini displays, neutral locations as grey dots')
    ap.add_argument('--zero-sum', action='store_true', help='final model: zero-sum sustained field (LP slightly above 0, '
                    'drawn on a signed scale), one distractor gain, pRFs fitted with the gains (legend)')
    a = ap.parse_args()
    U19 = a.u19
    if a.zero_sum:
        ZERO_SUM = True
        GAINS.update(hp=-.6, lp=.2)
    if a.version == 'blocks':
        main_hp(a.name or 'fig4_model_hp_blocks')
    else:
        main(a.name or 'fig4_model')
