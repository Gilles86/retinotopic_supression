"""Update 21 package: Fig. 5 in two versions, the supplementary figure of the gain relations, the check tables."""
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, 'notes/writing_agent_update20_2026-12-10')
import build_package as u20  # noqa: E402

U = Path('notes/writing_agent_update22_2026-12-10')
COR = Path('notes/data/gain_correlations_2026-12-10')
for src, dst in [
                 ('fig5_gain_fields_v11_abc_u21_version2_bayes', 'Fig5_version2_panels_a-d'),
                 ('figS_gain_relations_u21_n28', 'FigS_relations_between_the_gains'),
                 ('figS_prf_maps_sub-03_2026-12-09_neuropythy_r215', 'FigS16a_prf_maps_sub-03_neuropythy_R2-15')]:
    u20.export(src, U / 'figures' / dst)

f2 = lambda v: (f'{v:+.3f}' if abs(v) < .005 else f'{v:+.2f}').replace('-', '−').replace('+0.', '+.').replace('−0.', '−.')
iv = lambda m, lo, hi: f'{f2(m)} [{f2(lo)}, {f2(hi)}]'
pv = lambda p: '< .001' if p < .001 else f'{p:.3f}'.lstrip('0')

c = pd.read_csv(COR / 'gain_correlations_checks_u21.tsv', sep='\t')
dn = pd.read_csv(COR / 'gain_correlations_dn_controlled.tsv', sep='\t')
dn = dn[(dn.gains_from == 'DoG') & (dn.dn_params_from == 'nogain')]
dn = dn.rename(columns={'k_areas_negative': 'k'}).assign(cells='all')
dn['controlled_for'] = 'DN pRF parameters: ' + dn.controlled_for
dn = dn[dn.controlled_for != 'DN pRF parameters: none']
dn['wp_residual_df'] = 9 - 2 - dn.controlled_for.map({'DN pRF parameters: b/d': 1, 'DN pRF parameters: b and d': 2,
                                                       'DN pRF parameters: b, d, b/a, d/a, size': 5})
cells = pd.read_csv(COR / 'cells_u21.tsv', sep='\t')
dnc = pd.read_csv('notes/data/dn_params_vs_gains_2026-12-03/cells_nogain.tsv', sep='\t')
dn['n_participants_wp'] = int((cells.merge(dnc, on=['subject', 'roi']).groupby('subject').size() >= 7).sum())
NAMES = {'item_scale': 'item weight', 'amplitude': 'pRF amplitude', 'item_drive': 'item response (weight × amplitude)',
         'r2': 'R² of the fit', 'four measures': 'item weight, pRF amplitude, their product, R²'}
for pair, stem in [('dS vs target', 'Table_u21_dS_vs_target'), ('dS vs distractor', 'Table_u21_dS_vs_distractor'),
                   ('target vs distractor', 'Table_u21_target_vs_distractor')]:
    t = c[c.pair == pair].copy()
    t['k'] = t.k_areas_same_sign
    if pair.startswith('dS'):
        t = pd.concat([t, dn[dn.pair == pair]])
    rows = []
    for _, r in t.iterrows():
        ok = r.wp_residual_df >= 4 and r.n_participants_wp >= 15
        cf = r.controlled_for
        for k, v in NAMES.items():
            cf = cf.replace(k, v) if not k.startswith('four') else cf.replace(k, v)
        rows.append({'Cells': f'{r.cells} ({int(r.n_cells)})', 'Controlled for': cf,
                     'Within areas, across participants: mean ρ [95% CI]': iv(r.within_areas, r.wa_lo, r.wa_hi),
                     'Areas with that sign': f'{int(r.k)} of 9',
                     'Within participants, across areas: median ρ [95% CI]':
                         iv(r.within_participants, r.wp_lo, r.wp_hi) if ok else '— (too few areas or participants)',
                     'Wilcoxon p': pv(r.wp_p) if ok else '—',
                     'Participants (within)': int(r.n_participants_wp)})
    df = pd.DataFrame(rows)
    df.to_csv(U / 'tables' / f'{stem}.tsv', sep='\t', index=False)
    (U / 'tables' / f'{stem}.md').write_text(f'**{pair}, DoG pRFs, split halves.**\n\n' + u20.md_table(df) + '\n')
a = pd.read_csv(COR / 'across_areas_u21.tsv', sep='\t')
a = pd.DataFrame({'pRFs': a.pRF, 'Pair': a.pair, 'Areas': a.areas,
                  'Pearson r [Fisher-z 95% CI]': [iv(*v) for v in zip(a.pearson_r, a.lo, a.hi)],
                  'Spearman ρ (p)': [f'{f2(r)} ({pv(p)})' for r, p in zip(a.spearman_rho, a.spearman_p)]})
a.to_csv(U / 'tables' / 'Table_u21_across_areas.tsv', sep='\t', index=False)
(U / 'tables' / 'Table_u21_across_areas.md').write_text('**Across the area-level posterior means.**\n\n'
                                                        + u20.md_table(a) + '\n')
for f in ['gain_correlations.tsv', 'gain_correlations_controlled.tsv', 'gain_correlations_dn_controlled.tsv',
          'gain_correlations_checks_u21.tsv', 'across_areas_u21.tsv', 'cells_u21.tsv', 'cell_scale.tsv']:
    shutil.copy(COR / f, U / 'data' / f)
for f in Path(U).glob('gain_correlations*.tsv'):
    f.unlink()
print('ok')
