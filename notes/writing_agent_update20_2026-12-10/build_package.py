"""Build writing_agent_update20: final main figures, supplementary figures and tables (TSV + markdown with legend).

Run from the repo root:  ~/mambaforge/envs/retsupp/bin/python notes/writing_agent_update20_2026-12-10/build_package.py
"""
import shutil
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path('notes/writing_agent_update20_2026-12-10')
FIG = Path('notes/figures/paper_2026-11')
D = Path('notes/data')
W180 = 510.24          # 180 mm in points
PX180 = 2126           # 180 mm at 300 dpi

FIGURES = {
    'main': [
        ('Fig2_sub-03_neuropythy', 'fig2_prf_fits_n28_palA_neuropythy_sub-03'),
        ('Fig2_sub-03_neuropythy_R2-15', 'fig2_prf_fits_n28_palA_neuropythy_sub-03_r215'),
        ('Fig2_sub-03_neuropythy_R2-20', 'fig2_prf_fits_n28_palA_neuropythy_sub-03_r220'),
        ('Fig4', 'fig4_model_hp_blocks_zs_palA_u19'),
        ('Fig5_versionB_posterior_widths', 'fig5_gain_fields_v11_abc_u19_dog_panel_d_postwidth_bayes'),
        ('Fig5_versionA_reliable_fit_widths', 'fig5_gain_fields_v11_abc_u19_dog_panel_d_bayes'),
    ],
    'supplement': [
        ('FigS_new1_field_widths_by_area', 'figS_field_widths_by_area_u18_n28'),
        ('FigS_new2_prf_maps_sub-03', 'figS_prf_maps_sub-03_2026-12-09'),
        ('FigS_new3_example_voxel_timecourse_sub-03', 'figS_example_voxel_timecourse_sub-03_2026-12-09'),
        ('FigS_new4_target_vs_distractor', 'figS_target_vs_distractor_u18_n28'),
    ],
}


def pdf_width(fn):
    out = subprocess.run(['pdfinfo', str(fn)], capture_output=True, text=True).stdout
    w, h = [float(x) for x in out.split('Page size:')[1].split('pts')[0].split('x')]
    return w, h


def export(src, dst):
    """PDF scaled to 180 mm wide (vector), PNG rasterised from it at 300 dpi; legend copied."""
    w, h = pdf_width(FIG / f'{src}.pdf')
    if abs(w - W180) > 2:
        H = h * W180 / w
        subprocess.run(['gs', '-q', '-o', f'{dst}.pdf', '-sDEVICE=pdfwrite', f'-dDEVICEWIDTHPOINTS={W180}',
                        f'-dDEVICEHEIGHTPOINTS={H:.2f}', '-dPDFFitPage', '-dFIXEDMEDIA', str(FIG / f'{src}.pdf')],
                       check=True)
    else:
        shutil.copy(FIG / f'{src}.pdf', f'{dst}.pdf')
    subprocess.run(['pdftoppm', '-png', '-singlefile', '-r', '300', f'{dst}.pdf', str(dst)], check=True)
    subprocess.run(['magick', f'{dst}.png', '-units', 'PixelsPerInch', '-density', '300', f'{dst}.png'], check=True)
    shutil.copy(FIG / f'{src}.md', f'{dst}.md')


def md_table(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines)


def hdi(m, lo, hi, nd=1, sign=True):
    f = f'{{:{"+" if sign else ""}.{nd}f}}'
    return f'{f.format(m)} [{f.format(lo)}, {f.format(hi)}]'.replace('-', '−')


def P(r):
    v = max(r['p_gt0'], r['p_lt0'])
    return '> .999' if v > .9995 else f'{v:.3f}'.lstrip('0')


def save_table(name, df, legend, sources):
    out = ROOT / 'supplement' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f'{name}.tsv', sep='\t', index=False)
    src = '\n'.join(f'- `{s}`' for s in sources)
    (out / f'{name}.md').write_text(f'{legend}\n\n{md_table(df)}\n\nSources:\n{src}\n')


def tables():
    # 1 in-sample vs held-out R²
    t = pd.read_csv(D / 'prf_cv_insample_vs_heldout_r2_2026-12-09_summary.tsv', sep='\t')
    t = t[t.roi.isin(['V1', 'all'])]
    t = t.assign(**{'Area': t.roi.replace({'all': 'All areas'}), 'pRF model': t.label,
                    'In sample, median': t.train_median.round(3), 'In sample, 90th pct': t.train_p90.round(3),
                    'Held out, median': t.test_median.round(3), 'Held out, 90th pct': t.test_p90.round(3),
                    'n': t.n})[['Area', 'pRF model', 'n', 'In sample, median', 'In sample, 90th pct',
                                'Held out, median', 'Held out, 90th pct']]
    save_table('TableS_new1_insample_vs_heldout_R2', t,
               '**Supplementary Table. In-sample and held-out R² of the pRF models.** For each participant, fold of '
               'the three-fold cross-validation over runs and area, the median (and 90th percentile) over the voxels '
               'whose cross-run reliability in the training runs was positive, of the R² in the training runs (in '
               'sample) and in the held-out runs, averaged over the folds; table entries are the median over '
               'participants (n = 28). "All areas" pools the visual areas of the gain fits with SPL1 and FEF. In-sample '
               'and held-out R² differ by about .01 for every model.',
               [D / 'prf_cv_insample_vs_heldout_r2_2026-12-09_summary.tsv',
                'per participant x fold x area: ' + str(D / 'prf_cv_insample_vs_heldout_r2_2026-12-09.tsv'),
                'code: retsupp/modeling/cv/insample_vs_heldout_r2.py'])
    # 2 widths per area and pathway
    w = pd.read_csv(D / 'field_width_stats_u18_2026-12-09/table_widths_u18.tsv', sep='\t')
    w = pd.DataFrame({'Field': w.field.str.capitalize(), 'Area or pathway': w.unit.replace({'all': 'All fits'}),
                      'Fits': w.n, 'Median σ (°)': w.median_sigma.round(2),
                      'Median FWHM (°) [95% CI]': [f'{a:.1f} [{b:.1f}, {c:.1f}]' for a, b, c in
                                                   zip(w.median_fwhm, w.ci_lo_fwhm, w.ci_hi_fwhm)],
                      'At bound 0.5° / 8° σ': [f'{a} / {b}' for a, b in zip(w.n_at_0p5, w.n_at_8)],
                      'FWHM, hierarchical model (°) [95% HDI]': [f'{a:.1f} [{b:.1f}, {c:.1f}]' for a, b, c in
                                                                 zip(w.post_fwhm, w.post_lo, w.post_hi)]})
    save_table('TableS_new2_field_widths', w,
               '**Supplementary Table. Widths of the gain fields.** Fitted widths of the sustained field and of the '
               'transient fields (shared by target and distractor) in the joint gain-field fits (DoG pRFs, zero-sum '
               'sustained field, pRFs and gain fields fitted together; n = 28). Median over participants with a '
               'bootstrap 95% CI (5,000 resamples over participants); number of fits whose σ ended at the lower '
               '(0.5°) or upper (8°) bound of the fit; and the area- or pathway-level posterior mean of the '
               'hierarchical model of log2 FWHM (pathways fixed, areas and participants random, Student-t, each fit '
               'weighted by a leave-one-run-out jackknife SE of its log width), back-transformed, with its 95% HDI. '
               'FWHM = 2.355 σ.',
               [D / 'field_width_stats_u18_2026-12-09/table_widths_u18.tsv',
                D / 'field_width_stats_u18_2026-12-09/cells.tsv', 'code: retsupp/visualize/paper/field_width_stats.py'])
    # 3 bound treatments
    b = pd.read_csv(D / 'field_width_stats_u18_2026-12-09/sustained_fwhm_bound_treatments.tsv', sep='\t')
    c = pd.read_csv(D / 'field_width_stats_u18_2026-12-09/sustained_contrasts_bound_treatments.tsv', sep='\t')
    c = c[c.level == 'contrast']
    rows = []
    for v, g in b.groupby('variant', sort=False):
        r = {'Treatment of the fits on a bound': v, 'Fits': int(g.n_fits.iloc[0])}
        for _, x in g.iterrows():
            r[f'FWHM (°), {x.unit}'] = hdi(x.fwhm_mean, x.fwhm_hdi_lo, x.fwhm_hdi_hi, 1, False)
        a = g[g.unit == 'all areas'].iloc[0]
        r['Share of peak at 5.7°, all areas (%)'] = hdi(100 * a.share_of_peak_at_5p7_mean, 100 * a.share_of_peak_at_5p7_hdi_lo,
                                                        100 * a.share_of_peak_at_5p7_hdi_hi, 1, False)
        for _, x in c[c.variant == v].iterrows():
            r[f'Contrast {x.unit} (log2 FWHM), P'] = hdi(x['mean'], x.hdi_lo, x.hdi_hi, 2) + f', {P(x)}'
        rows.append(r)
    save_table('TableS_new3_sustained_width_bound_treatments', pd.DataFrame(rows),
               '**Supplementary Table. Width of the sustained field under three treatments of the fits that ended on '
               'a bound.** Hierarchical model of the sustained field\'s log2 FWHM (as in the field-width table): (a) all '
               '241 fits, each weighted by its jackknife SE; (b) the 76 fits with σ at 0.5° or 8° left out; (c) all '
               'fits, with the SE of the fits on a bound set to the whole width range of the fit (4 doublings), so '
               'that they carry almost no weight. Posterior mean FWHM [95% HDI] for all areas and per pathway; the '
               'field\'s height at 5.7° from its centre (the distance between neighbouring possible HP locations) as a '
               'percentage of its peak, exp(−d²/2σ²), per posterior draw; and the pathway contrasts on log2 FWHM '
               '(+1 = twice as wide) with the posterior probability of their sign. No contrast is credible under any '
               'treatment.',
               [D / 'field_width_stats_u18_2026-12-09/sustained_fwhm_bound_treatments.tsv',
                D / 'field_width_stats_u18_2026-12-09/sustained_contrasts_bound_treatments.tsv',
                'code: retsupp/visualize/paper/field_width_stats.py (peak, contrasts)'])
    # 4 fixed widths
    f = pd.read_csv(D / 'field_width_stats_u18_2026-12-09/bayes_fixed_sustained_width.tsv', sep='\t')
    f = f[f.level.isin(['overall', 'group'])]
    rows = []
    for term, lab in [('dS', 'HP − LP (dS)'), ('target', 'Target gain'), ('distractor', 'Distractor gain')]:
        for u, ul in [('all', 'All areas'), ('early', 'Early'), ('dorsal', 'Dorsal'), ('occipitotemporal', 'Occipitotemporal')]:
            r = {'Gain': lab, 'Unit': ul}
            for fw in (2.0, 3.0, 4.7, 6.0):
                x = f[(f.term == term) & (f.unit == u) & (f.fwhm == fw)].iloc[0]
                r[f'FWHM {fw:g}°'] = hdi(x['mean'], x.hdi_lo, x.hdi_hi) + f', P = {P(x)}'
            rows.append(r)
    save_table('TableS_new4_gains_at_fixed_sustained_width', pd.DataFrame(rows),
               '**Supplementary Table. Gains with the width of the sustained field fixed.** Per participant and area, '
               'the sustained field\'s FWHM was fixed at 2, 3, 4.7 or 6°, and the HP-specific gain (dS, percentage '
               'points), the target gain and the distractor gain (%) were re-estimated together by least squares, with '
               'the pRFs, HRF, transient width and item weight held at the joint fit. Posterior mean [95% HDI] of the '
               'hierarchical model and the posterior probability of its sign; n = 28.',
               [D / 'field_width_stats_u18_2026-12-09/bayes_fixed_sustained_width.tsv',
                D / 'field_width_stats_u18_2026-12-09/fixed_sustained_width_cells.tsv',
                'code: retsupp/modeling/fit_width_profiles.py --fixed-sus-fwhm; field_width_stats.py fixedsus'])
    # 5 DN constants vs gains
    rows = []
    for src, gains, sl in [('nogain', 'dog', 'DN fit without gain fields; gains from the main (DoG) fit'),
                           ('nogain', 'dn', 'DN fit without gain fields; gains from the DN gain-field fit'),
                           ('joint', 'dog', 'DN gain-field fit; gains from the main (DoG) fit'),
                           ('joint', 'dn', 'DN gain-field fit; gains from the same DN fit')]:
        x = pd.read_csv(D / f'dn_bd_mixed_u18_2026-12-09/bayes_{src}_{gains}.tsv', sep='\t')
        for (term, par), g in x.groupby(['term', 'par'], sort=False):
            r = {'Parameters and gains': sl, 'Gain': term, 'DN parameter (log10)': par}
            for af, lab in [(False, 'Without area'), (True, 'With area (within areas)')]:
                y = g[g.area_fixed_effect == af].iloc[0]
                r[lab] = hdi(y.beta, y.hdi_lo, y.hdi_hi) + f', P = {max(y.p_gt0, 1 - y.p_gt0):.3f}'.replace('0.', '.')
            rows.append(r)
    save_table('TableS_new5_DN_constants_vs_gains', pd.DataFrame(rows),
               '**Supplementary Table. Normalization constants of the DN pRF and the gains.** Per participant and area, '
               'the median over voxels of log10 b, d and the scale-free ratios b/d, b/a and d/a of the DN pRF (raw b '
               'and d are identified only up to a common scale with a). Mixed model: gain ~ Student-t(α + β·x + '
               '[area fixed effect] + participant random intercept, √(SE² + τ²)), x z-scored over the 241 cells; β in '
               'percentage points (dS) or % (target, distractor) per SD of the parameter, posterior mean [95% HDI] and '
               'the posterior probability of its sign. Without area, β mixes differences between and within areas; '
               'with area as a fixed effect, β is the relation within areas. Exploratory; many slopes are tested.',
               [D / 'dn_bd_mixed_u18_2026-12-09/bayes_{nogain,joint}_{dog,dn}.tsv',
                D / 'dn_params_vs_gains_2026-12-03/cells_{nogain,joint}.tsv',
                'code: retsupp/visualize/paper/dn_bd_mixed.py'])
    # 6 eccentricity bins
    e = pd.read_csv(D / 'aperture_checks_u19_2026-12-09/eccentricity_bins.tsv', sep='\t')
    e = pd.DataFrame({'Area': e.roi, 'pRF centre': e['bin'], 'Participants': e.n_participants, 'Voxels': e.n_voxels,
                      'Share, pooled (%)': (100 * e.share_pooled).round(1),
                      'Share, median over participants (%)': (100 * e.share_median_participants).round(1),
                      'Median R²': e.median_r2.round(3), 'Median FWHM (°)': e.median_fwhm.round(2)})
    save_table('TableS_new6_voxels_by_eccentricity', e,
               '**Supplementary Table. Voxels of the gain fits by pRF eccentricity.** Voxels of the joint gain-field '
               'fits (n = 28), binned by the eccentricity of their pRF centre in the joint fit: inside the 3.17° '
               'aperture of the mapping bar, between the aperture and the outer edge of the item ring (3.17–5°), and '
               'beyond. Share of the area\'s voxels (pooled over participants, and the median of the participants\' '
               'shares), median in-sample R² of the joint fit and median FWHM of the pRF centre.',
               [D / 'aperture_checks_u19_2026-12-09/eccentricity_bins.tsv',
                'code: retsupp/modeling/per_voxel_gain_stats.py; retsupp/visualize/paper/aperture_checks.py'])
    # 7 gains by subset
    g = pd.read_csv(D / 'aperture_checks_u19_2026-12-09/bayes_gains_by_subset.tsv', sep='\t')
    n = pd.read_csv(D / 'aperture_checks_u19_2026-12-09/gains_by_subset.tsv', sep='\t')
    nv = n[n.term == 'dS'].groupby('subset').agg(cells=('n_voxels', 'size'), voxels=('n_voxels', 'sum'))
    g = g[(g.level == 'group') & (g.unit == 'early')]
    order = ['all voxels', '(i) centre inside the aperture', '(ii) centre outside the aperture',
             '(iii) without small pRFs outside (FWHM < 1°)', '(iv) without outside voxels near an item (joint fit)',
             '(v) without outside voxels near an item (whole-brain fit)',
             '(vi) without outside voxels near an item only with items in the stimulus']
    rows = []
    for s in order:
        q = g[g.subset == s].set_index('question')
        r = {'Voxels (V1–V3)': s, 'Cells': int(nv.loc[s, 'cells']), 'Voxels (sum)': int(nv.loc[s, 'voxels'])}
        for t, lab in [('dS', 'HP − LP (dS)'), ('target', 'Target gain'), ('distractor', 'Distractor gain')]:
            x = q.loc[t]
            r[lab] = hdi(x['mean'], x.hdi_lo, x.hdi_hi) + f', P = {P(x)}'
        rows.append(r)
    save_table('TableS_new7_gains_by_voxel_subset_V1-V3', pd.DataFrame(rows),
               '**Supplementary Table. Gains of V1–V3 re-estimated on subsets of voxels.** Per participant and area '
               '(V1, V2, V3), the gains were re-estimated by least squares on a subset of the voxels of the joint fit, '
               'with the pRFs, HRF, field widths and item weight held at the joint fit, and pooled in a hierarchical '
               'model over the three areas (areas and participants random, Student-t). "Outside": pRF centre at or '
               'beyond the 3.17° aperture in the joint fit; "near an item": within 1° of one of the eight item '
               'locations. The row "all voxels" is the reference within this three-area model (it differs from the '
               'early-pathway values of Fig. 5, which come from the nine-area model). Cells need ≥ 5 voxels.',
               [D / 'aperture_checks_u19_2026-12-09/bayes_gains_by_subset.tsv',
                D / 'aperture_checks_u19_2026-12-09/gains_by_subset.tsv',
                'code: retsupp/visualize/paper/aperture_checks.py'])
    # 8 near item vs chance
    c = pd.read_csv(D / 'aperture_checks_u19_2026-12-09/outside_aperture_near_item_vs_chance.tsv', sep='\t')
    stages = [('m4', 'Initial pRF fit (bar + items at bar contrast)'), ('m00', 'Refit on the bar alone'),
              ('m0', 'Bar + items, free item weight'), ('joint', 'Joint gain-field fit')]
    rows = []
    for _, x in c.iterrows():
        r = {'Area': x.roi.replace('all areas', 'All areas'), 'Voxels': int(x.n)}
        for k, lab in stages:
            r[lab] = f'{100 * x[k + "_obs"]:.0f}% (chance {100 * x[k + "_chance"]:.0f}%)'
        rows.append(r)
    save_table('TableS_new8_pRF_centres_near_items', pd.DataFrame(rows),
               '**Supplementary Table. pRF centres outside the aperture that lie on an item, per fitting stage.** '
               'Voxels whose pRF centre in the joint fit lay outside the 3.17° aperture; share whose centre was within '
               '1° of one of the eight item locations at each stage, and the share expected by chance (each centre '
               'rotated to a random polar angle at its own eccentricity; mean of 200 rotations). Only the initial fit, '
               'in which the items were modelled at the contrast of the bar, places centres on items more often than '
               'chance.',
               [D / 'aperture_checks_u19_2026-12-09/outside_aperture_near_item_vs_chance.tsv',
                D / 'aperture_checks_u19_2026-12-09/outside_aperture_stages.tsv (displacements between stages)',
                'code: retsupp/visualize/paper/aperture_checks.py'])


def main():
    for part, items in FIGURES.items():
        out = ROOT / part / 'figures' if part == 'supplement' else ROOT / part
        out.mkdir(parents=True, exist_ok=True)
        for dst, src in items:
            export(src, out / dst)
    tables()


if __name__ == '__main__':
    main()
