# Update 20 for the writing agent (10 Dec 2026): packaging of updates 18 and 19, three checks

Everything is in this zip. Nothing new was analysed except item 3a (one new hierarchical-model run, SLURM 9693783; three models, no divergences, r-hat ≤ 1.01). n = 28 throughout. All PNGs are 180 mm wide at 300 dpi (2124–2126 px); all PDFs are 180 mm wide (vector). Each figure has its legend as `.md` next to it. Paths below starting with `notes/` are in the repository (branch `paper-plan-2026-11`); the files themselves are in this zip.

Layout:
- `main/`: final main figures (item 1)
- `supplement/figures/`, `supplement/tables/`: new supplementary items (item 2)
- `numbers_for_main_text.txt`: every number of updates 18 and 19 meant for the main text, with file and column (item 4)
- `build_package.py`: the script that made the tables and exported the figures

---

## 1. Main figures

| File | What |
|---|---|
| `main/Fig2_sub-03_neuropythy` | Fig. 2 with sub-03 and neuropythy's symmetric polar-angle colours (dark blue, upper vertical meridian; dark green, horizontal; dark red, lower). Maps fade in from R² = .05 to .20, as before. |
| `main/Fig2_sub-03_neuropythy_R2-15` | Same, polar angle and eccentricity shown only above R² = .15 (fade from .15 to .20). |
| `main/Fig2_sub-03_neuropythy_R2-20` | Same, only above R² = .20 (fade from .20 to .25). Least speckle in the right hemisphere, but the maps shrink to the best-fitted part of V1–V3. |
| `main/Fig4` | The u19 version (`fig4_model_hp_blocks_zs_palA_u19`). |
| `main/Fig5_versionB_posterior_widths` | Panel d added; sustained maps at the area-level posterior FWHM (V3 5.1°, V3AB 4.0°, hV4 4.9°). Recommended. |
| `main/Fig5_versionA_reliable_fit_widths` | Panel d added; sustained maps at the median over the reliable fits (V3 4.2°, V3AB 3.7°, hV4 3.9°), for the swap. |

The Fig. 2 legends name sub-03 and the colour map, and the two thresholded variants give their R² cut. Panels b–e of Fig. 2 are unchanged.

---

## 2. Supplementary material

### Figures (`supplement/figures/`)

| File | Content (source figure) |
|---|---|
| `FigS_new1_field_widths_by_area` | Field widths per area, both fields (`figS_field_widths_by_area_u18_n28`) |
| `FigS_new2_prf_maps_sub-03` | sub-03: visual areas, R², eccentricity, polar angle (`figS_prf_maps_sub-03_2026-12-09`). Its polar-angle panels use the earlier hsv colours and a constant-lightness wheel, not neuropythy's. If Fig. 2 goes to sub-03 with neuropythy colours, this figure mainly adds the R² map; I can re-render it in the neuropythy colours. |
| `FigS_new3_example_voxel_timecourse_sub-03` | One V1 voxel over a full run with the pRF prediction; in-sample R² .72, held-out .66 (`figS_example_voxel_timecourse_sub-03_2026-12-09`) |
| `FigS_new4_target_vs_distractor` | Target against distractor gain, DoG and DN (`figS_target_vs_distractor_u18_n28`). The DoG half is now Fig. 5d, so this figure is only needed for the DN comparison. |

Three figures were drawn narrower than 180 mm and are scaled up to 180 mm in this package: S_new4 from 142 mm, the others from 178–183 mm. Their fonts scale with them, by up to 1.27×.

### Tables (`supplement/tables/`, each `.tsv` + `.md` with legend and sources)

| File | Content |
|---|---|
| `TableS_new1_insample_vs_heldout_R2` | In-sample vs held-out R² per pRF model, V1 and all areas (update 18, 0c) |
| `TableS_new2_field_widths` | Field widths per area and pathway, both fields (update 18, step 1) |
| `TableS_new3_sustained_width_bound_treatments` | Sustained FWHM under three treatments of the bound fits, share of the peak at 5.7°, pathway contrasts (update 19 item 5, plus item 3a here) |
| `TableS_new4_gains_at_fixed_sustained_width` | dS, target and distractor gain with the sustained FWHM fixed at 2, 3, 4.7, 6° (update 19, A2) |
| `TableS_new5_DN_constants_vs_gains` | DN constants against the gains, with and without area (update 18, step 3); all four combinations of parameter source and gain source |
| `TableS_new6_voxels_by_eccentricity` | Voxels by eccentricity, per area (update 19, 5b) |
| `TableS_new7_gains_by_voxel_subset_V1-V3` | Gains by voxel subset in V1–V3 (update 19, 5c; rows iv–vi are the 5d exclusions) |
| `TableS_new8_pRF_centres_near_items` | pRF centres near an item vs chance, per fitting stage (update 19, 5d) |

### Proposed numbering

I only have partial knowledge of the current list S1–S15. From earlier updates:
- Fig. S3, Gaussian gain fields; S4, DN gain fields; S5, decoding by pRF model; S6, item locations with more voxels; S8, summed width profile; S9, gain or baseline; S11, decoding voxel selection; S14, decoding per area.
- Table S1, pRF model comparison; Table S3, all gain-field estimates; Table S4, fits on a bound.

Fit these to the actual order. Proposed by where the main text would cite them:

1. **pRF section (with Fig. 2).**
   - **In-sample vs held-out R²: merge into Table S1** as two extra columns (in-sample median, in-sample 90th percentile) next to the held-out values. It is the same models, voxels and folds, so a separate table is not needed.
   - **pRF maps of sub-03 and the example voxel:** one new supplementary figure with two parts (maps, time course), cited from the Fig. 2 text. It goes before the current gain-field supplements, so it becomes the first new figure after the existing pRF supplements.
2. **Voxel selection / aperture (Methods, or Results before the gain fields):** **merge Tables S_new6, S_new7 and S_new8 into one table with three parts** (a, voxels by eccentricity; b, pRF centres near items per stage; c, gains by voxel subset). They answer one question, whether pRFs near and beyond the aperture matter.
3. **Gain-field widths (with Fig. 5 / the 4.7°):**
   - **Width figure: put it next to S8, do not replace S8.** S8 is where the 4.7° comes from (the summed training-error profile). The new figure shows the individual widths per area, the fits on a bound, and the per-area posterior. Best as one figure with two panels: S8a, the summed profile; S8b, the widths per area. If the layout does not allow that, make it the figure right after S8.
   - **Tables S_new2, S_new3 and S_new4: one width table with three parts** (per area and pathway; three treatments of the bound fits; gains at fixed widths), cited with S8. It can sit next to Table S4 (fits on a bound), which it complements.
4. **Target vs distractor:** the DoG panel is now Fig. 5d. Keep `FigS_new4` only if the DN comparison is cited; otherwise drop it and quote the DN numbers in the Fig. 5d legend or the text.
5. **DN constants vs gains (Table S_new5):** after the DN gain-field figure (S4), as the last DN item. It is exploratory, so a supplementary table with a short note is enough.

If nothing is merged, append in that order: Figs. S16 (pRF maps and voxel), S17 (widths; or S8b), S18 (target vs distractor, DN); Tables S5 (aperture a–c), S6 (widths a–c), S7 (DN constants); Table S1 gets the in-sample columns.

---

## 3. Checks on sentences in the manuscript

**a. "The sustained width did not differ credibly between the pathways."** Confirmed under all three treatments: every 95% HDI includes 0. Source: `notes/data/field_width_stats_u18_2026-12-09/sustained_contrasts_bound_treatments.tsv` (rows `level = contrast`; columns `mean`, `hdi_lo`, `hdi_hi`, `p_gt0`, `p_lt0`; `variant`). Log2 FWHM, +1 = twice as wide; P = posterior probability of the sign.

| Contrast | (a) all fits, jackknife SE | (b) without the fits on a bound | (c) bound fits with SE = whole grid |
|---|---|---|---|
| Early − dorsal | +0.32 [−0.20, +0.82], P = .89 | −0.13 [−0.44, +0.20], P = .79 | −0.12 [−0.44, +0.19], P = .77 |
| Early − occipitotemporal | +0.27 [−0.14, +0.67], P = .90 | +0.02 [−0.24, +0.30], P = .57 | +0.05 [−0.20, +0.32], P = .65 |
| Dorsal − occipitotemporal | −0.05 [−0.53, +0.45], P = .58 | +0.15 [−0.17, +0.49], P = .82 | +0.17 [−0.17, +0.49], P = .84 |

Under (b) and (c) the early pathway is no longer the widest (4.2–4.3° against 4.7° dorsal). Under (a) it is, but not credibly. The (a) column reproduces update 18 exactly (same model, same seed).

**b. "1 to 2% of its peak" at 5.7°.** The all-areas rows are 2.1% [0.3, 4.3] (a), 0.9% [0.2, 1.6] (b) and 1.0% [0.3, 1.8] (c). Source: `notes/data/field_width_stats_u18_2026-12-09/sustained_fwhm_bound_treatments.tsv`, rows `unit = all areas`, columns `share_of_peak_at_5p7_mean`, `_hdi_lo`, `_hdi_hi`. Strictly the range of the means is 0.9–2.1%, so "about 1–2%" is accurate. Exact alternative: "between 0.9% and 2.1% of its peak (upper 95% HDI at most 4.3%)". Note that the early pathway under (a) is higher, 5.3% [0.3, 11.8]. The sentence holds for all areas, not for every pathway under (a).

**c. Near-item shares in the joint fit, V1–V3.** Confirmed. Source: `notes/data/aperture_checks_u19_2026-12-09/outside_aperture_near_item_vs_chance.tsv`, columns `joint_obs`, `joint_chance` (and `m00_obs`, `m00_chance` for the bar-only refit).

| Area | Joint fit, observed | Joint fit, chance | Bar-only refit, observed | Bar-only refit, chance |
|---|---|---|---|---|
| V1 | 50.1% | 50.1% | 40.2% | 41.8% |
| V2 | 51.3% | 47.3% | 47.3% | 44.4% |
| V3 | 43.9% | 46.3% | 34.9% | 38.7% |

"44 to 51% against 46 to 50%" is right for the joint fit. "35 to 47% against 39 to 44%" is the bar-only refit; it is correct for that stage if it is used anywhere.

A correction to the reading in update 19: compared with the 95% range of the rotation null (columns `*_chance_hi95`), V2 sits slightly above chance at every later stage, not only in the initial fit.

| V2 | Observed | Chance, upper end of 95% range |
|---|---|---|
| Bar-only refit | 47.3% | 46.5% |
| Bar + items, free weight | 56.1% | 53.6% |
| Joint fit | 51.3% | 49.8% |

The same holds, by about one point, for all areas pooled in the joint fit (43.2% vs 42.6%). V1 and V3 are within the chance range after the initial fit. So the large excess of the initial fit (V2 +11, V1 +7, V3 +5 points above chance) is gone after the refit, but a small excess of 3–4 points remains in V2. Wording that matches: "near chance after the refit (V1–V3, 44–51% against 46–50% in the joint fit)", not "at chance in every area". Removing these voxels does not change dS (update 19, 5c, rows iv–vi).

---

## 4. Numbers for the main text

See `numbers_for_main_text.txt`.

A note on Monte Carlo variation: the same model sampled in different runs can differ in the last digit. For example, the dorsal sustained FWHM under (a) is 4.37° in `sustained_fwhm_bound_treatments.tsv`, which rounds to 4.4°, and 4.3° in `table_widths_u18.tsv`. Use one file per sentence; the list says which.

## Data

`data/` holds a copy of every source TSV named in this README, the table legends and `numbers_for_main_text.txt`, at the same relative path as under `notes/data/` in the repository. So `notes/data/X/Y.tsv` is `data/X/Y.tsv` in this zip.
