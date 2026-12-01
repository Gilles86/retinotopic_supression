"""Fig. 6: decoded HP effect observed vs predicted by the gain fields, on the same definition, with jackknife SEs and the
hierarchical model (2026-12-01).

Observed: the main decodes (free decoder, joint-HRF pRFs, main voxel selection, all frames), V1–V3. Predicted: the
simulation of every run from the joint zero-sum fit, decoded as the data (``decode_simfit_zs``; ``model`` variant)
minus the paired simulation with the gains at 0 (``control``). Per subject x area and contrast (``decode_meta.effect``:
% of the mean of the four quadrants; HP − other three, the measure of Fig. 6c, d; HP − next to HP, of Fig. 6f):
observed, predicted (model − control) and observed − predicted, each with a leave-one-run-out jackknife SE (the same
run left out of all). ``collect`` writes estimates.tsv and the per-subject correlation check; ``bayes`` (cluster)
the Student-t hierarchical model (V1–V3: the early pathway).

    python -m retsupp.visualize.paper.decode_pred_meta collect --out-dir notes/data/decode_pred_meta_2026-12-01
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import retsupp.visualize.paper.decode_meta as dm
from retsupp.visualize.paper.fig6_decoding import QUAD_ANGLE

EARLY = ['V1', 'V2', 'V3']


def prep(d):
    d = d[(d.decoder == 'free') & d.roi.isin(EARLY) & ~d.subject.isin([1, 2])].copy()
    rel = (d.quadrant.map(QUAD_ANGLE) - d.hp_location.map(QUAD_ANGLE)) % 360
    d['pos'] = rel.map({0: 'hp', 90: 'left', 180: 'opposite', 270: 'right'})
    d['runkey'] = d.session.astype(str) + '_' + d.run.astype(str)
    return d


def eff(g, contrast):
    dm.CONTRAST = contrast
    return dm.effect(g)


def collect(obs_path, sim_path, out_dir):
    obs = prep(pd.read_csv(obs_path, sep='\t'))
    sim = prep(pd.read_csv(sim_path, sep='\t'))
    rows = []
    for (s, roi), go in obs.groupby(['subject', 'roi']):
        gm = sim[(sim.subject == s) & (sim.roi == roi) & (sim.variant == 'model')]
        gc = sim[(sim.subject == s) & (sim.roi == roi) & (sim.variant == 'control')]
        keys = sorted(set(go.runkey) & set(gm.runkey) & set(gc.runkey))
        R = len(keys)
        if R < 4:
            continue
        for contrast in ('hp_vs_others', 'hp_vs_next'):
            def vals(k):
                o = eff(go[go.runkey.isin(k)], contrast)
                p = eff(gm[gm.runkey.isin(k)], contrast) - eff(gc[gc.runkey.isin(k)], contrast)
                return np.array([o, p, o - p])
            full = vals(keys)
            loo = np.array([vals([k for k in keys if k != x]) for x in keys])
            se = np.sqrt((R - 1) / R * ((loo - loo.mean(0)) ** 2).sum(0))
            for i, what in enumerate(('observed', 'predicted', 'observed_minus_predicted')):
                rows.append(dict(subject=s, roi=roi, term=f'{contrast} {what}', y=full[i], se=se[i], n_runs=R))
    t = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / 'estimates.tsv', sep='\t', index=False)
    # The text's per-subject correlation: V1–V3 mean per subject, observed vs predicted HP − next.
    lines = []
    for contrast in ('hp_vs_next', 'hp_vs_others'):
        o = t[t.term == f'{contrast} observed'].groupby('subject').y.mean()
        p = t[t.term == f'{contrast} predicted'].groupby('subject').y.mean()
        both = o.index.intersection(p.index)
        r, pr = stats.pearsonr(o[both], p[both])
        lines.append(f'{contrast}: n = {len(both)}, r({len(both) - 2}) = {r:.3f}, p = {pr:.4f}; observed '
                     f'{o.mean():+.2f} ± {o.sem():.2f}, predicted {p.mean():+.2f} ± {p.sem():.2f}')
    (out / 'correlation.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def bayes(out_dir):
    from retsupp.visualize.paper.gain_meta_zs import bayes as hb
    out = Path(out_dir)
    t = pd.read_csv(out / 'estimates.tsv', sep='\t')
    res = []
    for term in t.term.unique():
        s, dg = hb(t[t.term == term].copy())
        res.append(s.assign(term=term))
        print(term, dg, flush=True)
    pd.concat(res).to_csv(out / 'bayes.tsv', sep='\t', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('collect')
    c.add_argument('--obs', default='notes/data/decoding_readout_jointhrf_2026-11.tsv')
    c.add_argument('--sim', default='notes/data/decode_simfit_zs_readout_2026-11.tsv')
    c.add_argument('--out-dir', required=True)
    b = sp.add_parser('bayes')
    b.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    collect(a.obs, a.sim, a.out_dir) if a.cmd == 'collect' else bayes(a.out_dir)
