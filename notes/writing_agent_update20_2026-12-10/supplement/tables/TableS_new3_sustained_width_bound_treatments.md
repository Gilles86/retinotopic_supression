**Supplementary Table. Width of the sustained field under three treatments of the fits that ended on a bound.** Hierarchical model of the sustained field's log2 FWHM (as in the field-width table): (a) all 241 fits, each weighted by its jackknife SE; (b) the 76 fits with σ at 0.5° or 8° left out; (c) all fits, with the SE of the fits on a bound set to the whole width range of the fit (4 doublings), so that they carry almost no weight. Posterior mean FWHM [95% HDI] for all areas and per pathway; the field's height at 5.7° from its centre (the distance between neighbouring possible HP locations) as a percentage of its peak, exp(−d²/2σ²), per posterior draw; and the pathway contrasts on log2 FWHM (+1 = twice as wide) with the posterior probability of their sign. No contrast is credible under any treatment.

| Treatment of the fits on a bound | Fits | FWHM (°), all areas | FWHM (°), early | FWHM (°), dorsal | FWHM (°), occipitotemporal | Share of peak at 5.7°, all areas (%) | Contrast early - dorsal (log2 FWHM), P | Contrast early - occipitotemporal (log2 FWHM), P | Contrast dorsal - occipitotemporal (log2 FWHM), P |
|---|---|---|---|---|---|---|---|---|---|
| (a) all fits, jackknife SE (update 18) | 241 | 4.7 [4.1, 5.4] | 5.4 [4.3, 6.6] | 4.4 [3.3, 5.7] | 4.5 [3.6, 5.4] | 2.1 [0.3, 4.3] | +0.32 [−0.20, +0.82], .888 | +0.27 [−0.14, +0.67], .903 | −0.05 [−0.53, +0.45], .575 |
| (b) without the fits on a bound | 165 | 4.3 [3.9, 4.7] | 4.2 [3.7, 4.8] | 4.7 [3.7, 5.5] | 4.2 [3.6, 4.7] | 0.9 [0.2, 1.6] | −0.13 [−0.44, +0.20], .785 | +0.02 [−0.24, +0.30], .567 | +0.15 [−0.17, +0.49], .820 |
| (c) fits on a bound with SE = whole grid (4 log2 units) | 241 | 4.3 [4.0, 4.7] | 4.3 [3.8, 4.9] | 4.7 [3.8, 5.6] | 4.2 [3.6, 4.8] | 1.0 [0.3, 1.8] | −0.12 [−0.44, +0.19], .766 | +0.05 [−0.20, +0.32], .645 | +0.17 [−0.17, +0.49], .844 |

Sources:
- `notes/data/field_width_stats_u18_2026-12-09/sustained_fwhm_bound_treatments.tsv`
- `notes/data/field_width_stats_u18_2026-12-09/sustained_contrasts_bound_treatments.tsv`
- `code: retsupp/visualize/paper/field_width_stats.py (peak, contrasts)`
