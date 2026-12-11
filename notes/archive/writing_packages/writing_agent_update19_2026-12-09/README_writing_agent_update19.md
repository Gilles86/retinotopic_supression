# Update 19 for the writing agent (9 Dec 2026): finishing update 18, pRFs near the aperture, Figs. 4 and 5

Same layout and rules as update 18: n = 28; every number with its source; "hierarchical model" = the precision-weighted model of the gain fields (pathways fixed, areas and participants random, Student-t, `retsupp/visualize/paper/trialwise_meta_bayes.py`). Paths are relative to the repo root (`/Users/gdehol/git/retsupp`). Copies of the data are in `data/`, of the figures in `figures/`.

Contents: A (update 18 finished: sensitivity, pRF reliability figure, Fig. 2d n), item 5 (sustained width under three treatments of the bound fits), B (pRFs near and beyond the aperture, 5b–5d), C (Fig. 4), D (Fig. 5), then the list of things that contradict the current manuscript.

---

## A. Update 18 finished

**A1.** The placeholders in `notes/writing_agent_update18_2026-12-09/README_writing_agent_update18.md` are filled (sensitivity section) or point here (step 5a). Its data and figure copies are now in that folder.

**A2. Sensitivity: sustained width fixed, all gains re-solved.** Per participant × area the sustained FWHM was fixed at 2, 3, 4.7 and 6°; dS, the target gain and the distractor gain were re-solved together by least squares, with the pRFs, HRF, transient width and item weight held at the joint fit (`retsupp/modeling/fit_width_profiles.py --fixed-sus-fwhm 2 3 4.7 6`, SLURM 9631959; derivatives `field_widths_fixedsus_zs_lm_2026-12-09`). Group level: hierarchical model per width × gain (SLURM 9632056; 12 models, no divergences, r-hat ≤ 1.01). Source: `notes/data/field_width_stats_u18_2026-12-09/bayes_fixed_sustained_width.tsv` (per cell: `fixed_sustained_width_cells.tsv`).

Mean [95% HDI], % (dS in percentage points), P = posterior probability of the sign:

| Gain | Unit | 2° | 3° | 4.7° | 6° |
|---|---|---|---|---|---|
| dS | All areas | −1.8 [−2.9, −0.7], .999 | −2.2 [−3.4, −1.1], >.999 | −1.4 [−2.4, −0.5], .999 | −1.1 [−1.9, −0.3], .996 |
| dS | Early | −3.1 [−5.0, −1.2], .999 | −4.2 [−6.0, −2.4], >.999 | −2.4 [−3.9, −0.9], .998 | −1.7 [−3.0, −0.3], .993 |
| dS | Dorsal | −1.0 [−2.5, +0.4], .92 | −1.2 [−2.6, +0.2], .96 | −1.0 [−2.2, +0.1], .96 | −0.9 [−1.8, +0.2], .96 |
| dS | Occipitotemporal | −1.1 [−2.3, +0.0], .97 | −1.2 [−2.3, −0.1], .985 | −0.9 [−1.8, +0.0], .98 | −0.7 [−1.5, +0.1], .97 |
| Target | All areas | +23.1 [+14.7, +31.5] | +23.2 [+14.6, +31.4] | +23.1 [+15.0, +31.3] | +23.1 [+14.9, +32.0] |
| Target | Early | +9.3 [−1.2, +18.5], .97 | +9.3 [−0.8, +18.8], .97 | +9.3 [−0.2, +19.2], .97 | +9.1 [−0.7, +18.8], .97 |
| Target | Dorsal | +30.6 [+18.5, +43.1] | +30.3 [+18.8, +42.4] | +30.2 [+18.2, +42.3] | +30.3 [+17.7, +42.0] |
| Target | Occipitotemporal | +29.9 [+19.9, +40.1] | +30.0 [+20.4, +40.4] | +29.9 [+20.3, +40.0] | +30.0 [+20.1, +40.2] |
| Distractor | All areas | +4.1 [+0.4, +8.0], .99 | +4.1 [+0.4, +8.0], .985 | +4.0 [+0.3, +7.9], .985 | +4.0 [+0.5, +8.0], .985 |
| Distractor | Early | +0.5 [−4.5, +5.4], .57 | +0.4 [−4.7, +5.3], .55 | +0.2 [−4.6, +5.3], .53 | +0.1 [−4.6, +5.3], .52 |
| Distractor | Dorsal | +5.6 [−0.0, +10.9], .98 | +5.6 [+0.2, +10.9], .98 | +5.6 [+0.4, +11.0], .98 | +5.7 [+0.2, +10.9], .98 |
| Distractor | Occipitotemporal | +6.2 [+2.2, +10.5], .999 | +6.2 [+2.1, +10.5], .999 | +6.1 [+1.9, +10.2], .999 | +6.0 [+1.9, +10.1], .998 |

(Target P > .999 wherever not given.) These are the re-solved values with every other parameter held, so at 4.7° they are close to, not identical with, the values of Fig. 5.

Suggested wording: "The results did not depend on the width assumed for the sustained field. With its FWHM fixed at 2, 3, 4.7 or 6° and all gains re-estimated, the HP-specific gain was negative at every width (all areas −1.8, −2.2, −1.4 and −1.1 percentage points, 95% HDIs excluding zero), and the target (+23%) and distractor gains (+4%) did not change. The size of dS did depend on the width, as expected for a peak value: a wider field spreads a similar loss over more of the display."

**A3. Step 5a, pRF reliability figure (Ningkai).** Participants ranked on V1–V3 vertices inside the 3.17° aperture (Fig. 2a pRF fit). The scores are coverage (share with R² ≥ .10), median R², median angle error against the neuropythy atlas, and share of contralateral centres; the rank is the mean of the four ranks. Source: `notes/data/polar_angle_candidates_2026-12-09.tsv` (27 participants: sub-16 has mismatched vertex counts, and sub-10 and sub-12 have no surface pRFs). Code: `retsupp/visualize/pycortex/polar_angle_candidates.py`.

| Rank | Participant | Coverage | Median R² | Angle error | Contralateral |
|---|---|---|---|---|---|
| 1 | sub-03 | .86 | .257 | 19.6° | .90 |
| 2 | sub-09 | .86 | .267 | 20.8° | .90 |
| 3 | sub-17 | .82 | .250 | 18.7° | .90 |
| 6 | sub-23 (current Fig. 2a) | .88 | .250 | 24.0° | .84 |
| 8 | sub-21 | .85 | .258 | 28.8° | .88 |

**sub-21 is not among the best.** Its coverage and R² are good, but its angle error is the second worst of the 27, so its maps follow the atlas reversals less well. **The figure uses sub-03**, the top-ranked participant that has a flattened surface. sub-09 has none, and sub-17's flattening had not finished.
- Maps: `figures/figS_prf_maps_sub-03_2026-12-09.{pdf,png,md}`: R², polar angle and eccentricity on the flattened cortex, plus a cleaner polar-angle map (only R² ≥ .10, no fade, cyclic colour wheel of constant lightness).
- Example voxel: `figures/figS_example_voxel_timecourse_sub-03_2026-12-09.{pdf,png,md}`, a V1 voxel over one full run (session 1, run 1), with the prediction of the DoG pRF with one HRF per area. R²: in sample .72 (training runs of fold 0), held out .66 (that fold), .69 on the run shown, .68 held out averaged over the three folds. It is a selected voxel (the highest held-out R² among the reliable V1/V2 voxels), and the legend says so.
- Candidate comparison: `figures/polar_angle_candidates_2026-12-09.pdf` (sub-23, sub-03, sub-04, sub-01, rendered as in Fig. 2a).
- **Inconclusive as a replacement for Fig. 2a.** sub-03 scores best and looks about as clean as sub-23, with a slightly fuller V1–V3 map; it is not a large visual improvement. In the cleaner rendering the speckle is gone, but the hues vary less within a hemisphere, so the meridian reversals are harder to see. Compare both before choosing.

**A4. Fig. 2d: n = 28.** The panel in the manuscript figure (`notes/figures/paper_2026-11/fig2_prf_fits_n28_palA.{pdf,md}`) was rendered through the subject filter (`notes/figures/palette_proposal_2026-11-13/render_palA.sh`, line 25: `run_excluding --exclude 1 2 -- ... fig2_prf_fits --final-prfs --name fig2_prf_fits_n28_palA`), which drops sub-01 and sub-02 from both input tables (`notes/data/prf_cv_roi_summary.tsv`, `notes/data/hrf_comparison_jointhrf_final2_2026-11.tsv`; 30 subjects each). Its legend already says n = 28 for d and e. The "n = 30" I flagged in update 18 is only the default legend string inside `retsupp/visualize/paper/fig2_prf_fits.py`, used when the script runs without the filter. **Nothing to regenerate; my update-18 note was wrong.**

---

## Item 5. Overall sustained FWHM under three treatments of the fits on a bound, and the peak left at the neighbouring possible HP location

Hierarchical model on log2 FWHM of the sustained field (all 241 participant × area fits of the main model). (a) as in update 18: each fit weighted by its leave-one-run-out jackknife SE (floored at one grid step); (b) the 76 fits with σ at 0.5° or 8° left out; (c) all fits, but the SE of the bound fits set to the whole width range of the fit (log2(8/0.5) = 4 doublings), so that they carry almost no weight. "Share of the peak": the field's Gaussian at 5.7° (= 4·√2, the distance between neighbouring possible HP locations) as a fraction of its peak, exp(−d²/2σ²), computed per posterior draw. Code: `retsupp/visualize/paper/field_width_stats.py peak` (SLURM 9632573; 3 models, no divergences, r-hat ≤ 1.00). Source: `notes/data/field_width_stats_u18_2026-12-09/sustained_fwhm_bound_treatments.tsv`.

| Treatment of the fits on a bound | Fits | Unit | FWHM (°), posterior mean [95% HDI] | Share of the peak at 5.7° [95% HDI] |
|---|---|---|---|---|
| (a) all fits, jackknife SE (update 18) | 241 | all areas | 4.74 [4.13, 5.41] | 2.1% [0.3, 4.3] |
| (a) all fits, jackknife SE (update 18) | 241 | early | 5.42 [4.31, 6.56] | 5.3% [0.3, 11.8] |
| (a) all fits, jackknife SE (update 18) | 241 | dorsal | 4.37 [3.26, 5.74] | 1.5% [0.0, 5.4] |
| (a) all fits, jackknife SE (update 18) | 241 | occipitotemporal | 4.50 [3.62, 5.40] | 1.6% [0.0, 4.2] |
| (b) without the fits on a bound | 165 | all areas | 4.29 [3.89, 4.69] | 0.9% [0.2, 1.6] |
| (b) without the fits on a bound | 165 | early | 4.24 [3.73, 4.81] | 0.8% [0.1, 1.9] |
| (b) without the fits on a bound | 165 | dorsal | 4.65 [3.75, 5.51] | 2.0% [0.1, 4.9] |
| (b) without the fits on a bound | 165 | occipitotemporal | 4.18 [3.56, 4.75] | 0.7% [0.1, 1.8] |
| (c) fits on a bound with SE = whole grid (4 log2 units) | 241 | all areas | 4.35 [3.96, 4.74] | 1.0% [0.3, 1.8] |
| (c) fits on a bound with SE = whole grid (4 log2 units) | 241 | early | 4.34 [3.81, 4.89] | 1.0% [0.1, 2.2] |
| (c) fits on a bound with SE = whole grid (4 log2 units) | 241 | dorsal | 4.72 [3.84, 5.64] | 2.2% [0.1, 5.4] |
| (c) fits on a bound with SE = whole grid (4 log2 units) | 241 | occipitotemporal | 4.19 [3.63, 4.77] | 0.8% [0.1, 1.8] |

**Reading.** Down-weighting or dropping the bound fits moves the overall width from 4.7° to 4.3° FWHM and narrows its interval (4.1–5.4° → 3.9–4.7°). The early areas move most (5.4° → 4.2–4.3°): their upper-bound fits (21 of 84 at 8° σ) pulled them wide. Under every treatment the sustained field has fallen to 1–2% of its peak at the neighbouring possible HP location (upper end of the HDI 1.6–4.3%; early areas under (a) 5.3%, upper end 11.8%). So the sustained loss is confined to the HP location and does not reach the next possible HP location.

Suggested wording: "The sustained field had a full width at half maximum of 4.7° (95% HDI 4.1–5.4°); with the fits that ended on a bound of the width left out, or given almost no weight, it was 4.3° (3.9–4.7°). At the neighbouring possible HP location, 5.7° away, the field had fallen to about 1–2% of its peak (upper 95% HDI at most 4%)."

---

## B. pRFs near and beyond the aperture (Ningkai)

**Data.** For every participant × area of the main joint fit, the per-voxel least-squares statistics of the five gains, with the pRFs, HRF, field widths and item weight held at the joint fit, and each voxel's pRF at four stages: the initial whole-brain pRF fit (DoG with a flexible HRF per voxel; stimulus: bar plus the eight items at the contrast of the bar; this fit ranks the voxels), the joint fit's refit on the bar alone, its refit on the bar plus the items with a free item weight, and the final joint fit. Code: `retsupp/modeling/per_voxel_gain_stats.py` (SLURM 9632516 canary, 9632688 for subjects 3–30; derivatives `per_voxel_gain_stats_zs_lm_2026-12-09`). Check: re-solving the gains from all voxels reproduces the fitted values exactly (sub-03 V1: dS −9.717, target −5.712, distractor +17.517 vs the fit's −9.717, −5.712, +17.517). Statistics: `retsupp/visualize/paper/aperture_checks.py` (collect, bayes; SLURM 9632689). Bins and "inside/outside" use the joint-fit centre unless stated. 241 participant × area cells, 45,405 voxels.

### 5b. Voxels by eccentricity (joint-fit pRF centre)

Share of the area's voxels pooled over participants (in brackets the median of the participants' shares), median in-sample R² of the joint fit, median pRF centre FWHM. Source: `notes/data/aperture_checks_u19_2026-12-09/eccentricity_bins.tsv` (per voxel: `voxels.tsv.gz`).

| Area | Participants | Inside (< 3.17°): share, R², FWHM | Near ring (3.17–5°): share, R², FWHM | Beyond (≥ 5°): share, R², FWHM |
|---|---|---|---|---|
| V1 | 28 | 86% (85%), 0.34, 1.6° | 13% (13%), 0.24, 1.9° | 1% (1%), 0.17, 4.4° |
| V2 | 28 | 84% (84%), 0.31, 1.6° | 14% (14%), 0.21, 2.5° | 2% (1%), 0.17, 5.2° |
| V3 | 28 | 86% (87%), 0.28, 1.7° | 11% (11%), 0.20, 3.4° | 2% (1%), 0.19, 5.4° |
| V3AB | 27 | 71% (83%), 0.19, 2.8° | 21% (17%), 0.19, 4.7° | 8% (1%), 0.18, 13.6° |
| IPS | 25 | 90% (100%), 0.13, 1.9° | 6% (0%), 0.14, 11.5° | 4% (0%), 0.14, 10.7° |
| hV4 | 28 | 77% (80%), 0.20, 1.9° | 15% (13%), 0.19, 4.0° | 8% (3%), 0.21, 7.5° |
| VO | 21 | 56% (62%), 0.15, 2.5° | 19% (12%), 0.19, 7.1° | 25% (17%), 0.22, 11.2° |
| LO | 28 | 91% (95%), 0.25, 1.7° | 5% (3%), 0.17, 4.1° | 4% (3%), 0.16, 12.1° |
| TO | 28 | 74% (84%), 0.15, 2.4° | 13% (8%), 0.13, 12.8° | 13% (8%), 0.13, 17.5° |

**Reading.** In V1–V3, 84–86% of the voxels have their centre inside the bar aperture and 11–14% between the aperture and the outer edge of the item ring; 1–2% lie beyond 5°. R² falls with eccentricity (V1 .34 inside, .24 near the ring), and pRF size grows with it. Higher areas have more voxels outside (VO 44%, TO 26%), and their voxels beyond 5° have large pRFs (FWHM 7–18°) that still overlap the aperture.

Suggested wording: "Most voxels of the gain fits had their pRF centre inside the 3.17° aperture of the mapping bar (V1–V3, 84–86%); 11–14% lay between the aperture and the item ring (3.17–5°) and 1–2% beyond."

### 5c. Gains re-solved on voxel subsets (V1–V3)

Gains re-solved per participant × area on each subset (main model's constraints, every other parameter held at the joint fit), then the hierarchical model over V1–V3 (one pathway; areas and participants random). The row "all voxels" is the reference **within this three-area model**; it differs from the early-pathway values of Fig. 5, which come from the nine-area model. Subsets (iv)–(vi) are for 5d. Mean [95% HDI], P. Source: `notes/data/aperture_checks_u19_2026-12-09/bayes_gains_by_subset.tsv` (per cell: `gains_by_subset.tsv`; 21 models; r-hat ≤ 1.01; 1–2 divergences in 5 of the 21 models, none in the reference).

| Voxel set (V1–V3) | Voxels (sum) | dS | Target gain | Distractor gain |
|---|---|---|---|---|
| all voxels | 29,256 | −5.3 [−9.8, −1.4], P = 0.992 | +13.1 [+3.0, +22.9], P = 0.995 | +4.7 [−2.4, +11.3], P = 0.913 |
| (i) centre inside the aperture | 24,955 | −6.7 [−12.0, −1.4], P = 0.991 | +1.6 [−6.9, +10.5], P = 0.623 | +1.8 [−4.8, +8.5], P = 0.693 |
| (ii) centre outside the aperture | 4,299 | −2.4 [−4.4, −0.3], P = 0.987 | +12.3 [+1.1, +23.1], P = 0.989 | −1.2 [−7.6, +4.8], P = 0.647 |
| (iii) without small pRFs outside (FWHM < 1°) | 29,172 | −5.3 [−9.6, −1.1], P = 0.992 | +13.1 [+3.3, +23.3], P = 0.995 | +4.8 [−2.3, +11.6], P = 0.914 |
| (iv) without outside voxels near an item (joint fit) | 27,161 | −6.1 [−10.6, −1.3], P = 0.994 | +10.4 [−1.3, +22.4], P = 0.961 | +3.5 [−3.3, +10.9], P = 0.845 |
| (v) without outside voxels near an item (whole-brain fit) | 27,430 | −6.1 [−10.7, −1.6], P = 0.994 | +6.3 [−3.7, +16.3], P = 0.898 | +3.0 [−3.8, +9.9], P = 0.816 |
| (vi) without outside voxels near an item only with items in the stimulus | 28,711 | −5.6 [−9.8, −1.4], P = 0.994 | +13.3 [+3.6, +24.4], P = 0.994 | +4.3 [−2.8, +11.4], P = 0.886 |

Subset (ii) has 82 cells (V3 outside-aperture voxels in 26 participants; a cell needs ≥ 5 voxels), median 54 voxels per cell.

**Reading.**
- **Small pRFs outside the aperture are rare and do not matter.** Only 84 of 29,256 V1–V3 voxels (0.3%) have a centre outside the aperture and an FWHM below 1°; dropping them changes nothing (row iii).
- **dS is negative inside and outside the aperture** (−6.7 and −2.4), so the HP effect does not depend on voxels whose pRF lies beyond the mapped region.
- **The target gain in early areas comes from the voxels outside the aperture**, which cover the item ring (+12.3, against +1.6 inside). This is expected, because the items are at 4° and pRFs inside the aperture barely see them. The distractor gain in early areas is not credible in any subset.

Suggested wording: "Re-estimating the gains of V1–V3 with only the voxels whose pRF centre lay inside the mapping aperture, or only those outside it, gave the same direction of the HP-specific gain (−6.7 and −2.4 percentage points; 95% HDIs excluding zero). Removing the few small pRFs outside the aperture (0.3% of voxels) changed nothing. In these areas the target gain was carried by voxels outside the aperture, at the eccentricity of the items."

### 5d. Do pRF centres sit on the items only when the items are in the stimulus model?

Voxels whose joint-fit centre is outside the aperture (V1–V3: 4,301). Share whose centre lies within 1° of one of the eight item locations at each stage, and chance: the same share after rotating each voxel's centre to a random polar angle at its own eccentricity (200 rotations, mean). Source: `notes/data/aperture_checks_u19_2026-12-09/outside_aperture_near_item_vs_chance.tsv`.

| Area | Voxels | Initial whole-brain fit (bar + items at bar contrast) | Bar alone | Bar + items, free weight | Joint fit |
|---|---|---|---|---|---|
| V1 | 1,404 | 32% (chance 25%) | 40% (chance 42%) | 53% (chance 52%) | 50% (chance 50%) |
| V2 | 1,619 | 47% (chance 36%) | 47% (chance 44%) | 56% (chance 51%) | 51% (chance 47%) |
| V3 | 1,278 | 48% (chance 43%) | 35% (chance 39%) | 48% (chance 51%) | 44% (chance 46%) |
| all areas | 7,411 | 47% (chance 39%) | 34% (chance 33%) | 46% (chance 44%) | 43% (chance 42%) |

Displacement of the centre between stages, median (90th percentile; share > 1°). Source: `outside_aperture_stages.tsv`.

| Area | Initial → bar alone | Bar alone → bar + items | Bar + items → joint | Initial → joint |
|---|---|---|---|---|
| V1 | 0.34° (90th pct 0.75°; > 1°: 6%) | 0.27° (90th pct 1.12°; > 1°: 12%) | 0.09° (90th pct 0.88°; > 1°: 9%) | 0.51° (90th pct 1.69°; > 1°: 22%) |
| V2 | 0.42° (90th pct 0.96°; > 1°: 9%) | 0.35° (90th pct 1.43°; > 1°: 17%) | 0.08° (90th pct 1.26°; > 1°: 13%) | 0.49° (90th pct 2.36°; > 1°: 28%) |
| V3 | 0.46° (90th pct 1.20°; > 1°: 14%) | 0.42° (90th pct 1.30°; > 1°: 17%) | 0.19° (90th pct 1.80°; > 1°: 18%) | 0.56° (90th pct 2.66°; > 1°: 32%) |
| all areas | 0.52° (90th pct 1.87°; > 1°: 26%) | 0.48° (90th pct 1.80°; > 1°: 27%) | 0.21° (90th pct 2.34°; > 1°: 23%) | 0.70° (90th pct 3.98°; > 1°: 39%) |

**Reading.**
- In the **initial whole-brain fit**, where the items were in the stimulus at the contrast of the bar, the outside-aperture centres sit on items more often than chance: V1 32% vs 25%, V2 47% vs 36%, V3 48% vs 43% (all areas 47% vs 39%).
- After the **refit on the bar alone** this excess disappears (V1 40% vs 42%, V2 47% vs 44%, V3 35% vs 39%; all areas 34% vs 33%). With the items back in at a free weight, and after the joint fit, the shares stay at chance (joint fit: V1 50% vs 50%, V2 51% vs 47%, V3 44% vs 46%).
- So yes: **some centres were drawn onto the items when the items were in the stimulus model at full contrast.** The joint fit does not keep this, because it refits the pRFs on the bar first and then weights the items freely.
- Centres move by a median 0.3–0.5° between the initial fit and the bar-only refit, and by 0.5–0.6° from the initial to the joint fit (more than 1° for 22–32% of these voxels).
- **Gains without these voxels:**
  - Dropping the 545 voxels that are near an item in the initial fit but not in the bar-only refit (row vi of 5c) leaves every gain as it was (dS −5.6, target +13.3, distractor +4.3).
  - Dropping all outside voxels near an item in the initial fit (row v) or in the joint fit (row iv) leaves dS unchanged (−6.1). The target gain falls (+6.3 and +10.4, HDIs including 0), because these are the voxels that see the target.

Suggested wording: "In the initial pRF fits, which modelled the search items at the contrast of the bar, pRF centres outside the mapping aperture lay within 1° of an item more often than expected from their eccentricity (V1–V3, 32–48% against 25–43% by chance). This was absent once the pRFs were refitted on the bar alone (35–47% against 39–44%) and in the final joint fits (44–51% against 46–50%). Excluding the voxels concerned did not change the HP-specific gain."

---

## C. Figure 4 (Tomas)

Old: `notes/figures/paper_2026-11/fig4_model_hp_blocks_zs_palA.{pdf,png,md}`. New: `notes/figures/paper_2026-11/fig4_model_hp_blocks_zs_palA_u19.{pdf,png,md}`. Copies of both are in `figures/`. Script: `retsupp/visualize/paper/fig4_model.py --zero-sum --u19 --name fig4_model_hp_blocks_zs_palA_u19`. The changes apply only with `--u19`, so the old version still renders as before. The figure is 180 mm wide; its height went from 4.45 to 4.55 in, to fit the colour bar.

| Item | Done |
|---|---|
| 1. Colour bar under Sustained | Yes. A short bar in the map's own colormap, purple, then white at 0, then gold. "0" is the tick under the middle; "Less gain" and "More gain" sit at the two ends of the bar rather than under it, because three labels under a bar this short overlapped. |
| 2. "Whole block" | Yes |
| 3. No colour bars for Target, Distractor | Yes |
| 4. Target orange, distractor green in the mini displays | Yes (#F77F00 diamond, #009E73 dot) |
| 5. Neutral positions as small light-grey dots | Yes |
| 6. Markers about 1.5× | Yes, in diameter (marker area 9 → 20 and 12 → 27). The time axis is unchanged. **The mini displays were not enlarged**: the third and fourth already nearly touch. |
| 7. Key | Yes: orange diamond Target, green dot Distractor, grey dot Neutral, dashed ring HP location |
| 8. Distractor inside the HP ring | Yes: the ring is slightly wider and thinner (0.9 → 0.7 pt), and the markers are drawn on top of it |

The legend changes in two places: "(target: orange diamond; distractor: green dot; other locations: grey dots; HP: purple ring)" and "the colour bar gives the sign of the sustained field (purple: less gain, gold: more gain)". Use `fig4_model_hp_blocks_zs_palA_u19.md` as is.

---

## D. Figure 5

The starting point is the Fig. 5 of update 16 (`notes/figures/paper_2026-11/fig5_gain_fields_v11_abc_u16_dog_bayes`, identical to `writing_agent_update16_2026-12-01/figures/fig5_n28`). The older file `fig5_gain_fields_v11_abc_zs_n28_palA_zsc_V3-V3AB-hV4_bayes` predates the area-own and trend options and should not be used.

**Item 9, new panel d (target against distractor gain, DoG pRFs).** Script `retsupp/visualize/paper/fig5_gain_fields_v6.py --td-scatter notes/data/target_vs_distractor_u18_2026-12-09` (full command in `figures/README_commands.txt`). Panel d sits under c, 180 mm wide, and the figure is now 8.47 in tall. On the left are all participant × area estimates and the area means; on the right the area means enlarged.

Panel d legend (generated from `notes/data/target_vs_distractor_u18_2026-12-09/correlations.tsv` and `bayes_dog.tsv`):
> d, Target gain (x) against distractor gain (y), the gains of panel b. Small dots, participant × area estimates of the joint fit (triangles, beyond the axis); large points and bars, the area-level posterior means and 95% HDIs of the hierarchical model of panels b and c, refitted for this panel separately for the target and the distractor gain (pooled over areas, as the values of panel a, from which they differ by at most 0.2 percentage points); colours, areas. Right, the area means enlarged (dashed box on the left). Across the nine areas the two means go together: Pearson r = +.90 [+.58, +.98] (Fisher-z 95% CI), Spearman ρ = +.73 (p = .025); with each draw of the target model paired with a draw of the distractor model, r = +.69 [+.39, +.94] (95% HDI). Within areas, across participants: the mean over the nine areas of the Spearman correlation, with the target gain from the odd runs paired with the distractor gain from the even runs and vice versa, so that the estimation errors of the two gains are independent, ρ = +.47 [+.37, +.58] (participant bootstrap 95% CI), positive in all 9 areas (V1 +.28; V2 +.23; V3 +.57; V3AB +.48; IPS +.57; hV4 +.50; VO +.43; LO +.65; TO +.44); n = 28.

Note for the text: the area points in d are the pooled hierarchical means, as used in panel a. Panel b plots each area fitted on its own data, so the points of d do not sit exactly on those of b.

Suggested Results sentence: "Areas with a larger target gain also had a larger distractor gain (Fig. 5d; r = .90 across the nine areas), and so did participants within an area (ρ = .47, with the two gains estimated from independent halves of the runs; positive in all nine areas)."

**Item 10, Fig. 5a sustained maps at the posterior widths.** Option `--sustained-width-table notes/data/field_width_stats_u18_2026-12-09/table_widths_u18.tsv` (column `post_fwhm`).
- **Version A** (current widths, the median over the reliable fits: V3 4.2°, V3AB 3.7°, hV4 3.9°): `notes/figures/paper_2026-11/fig5_gain_fields_v11_abc_u19_dog_panel_d_bayes.{pdf,png,md}`.
- **Version B** (area-level posterior FWHM: V3 5.1° [3.8, 6.7], V3AB 4.0° [2.9, 5.8], hV4 4.9° [3.5, 6.7]): `notes/figures/paper_2026-11/fig5_gain_fields_v11_abc_u19_dog_panel_d_postwidth_bayes.{pdf,png,md}`.
- Both have panel d. The HP − LP values and the colour scale are the same in both. B spreads the purple further around HP, most in hV4.
- Changed 5a legend sentence in B: "(width: the area-level posterior mean full width at half maximum of the sustained field in the hierarchical model of the fitted widths, all participants' fits, each weighted by its leave-one-run-out SE (as panels b and c, on log2 FWHM, back-transformed): V3 5.1° [3.8, 6.7], V3AB 4.0° [2.9, 5.8], hV4 4.9° [3.5, 6.7]; Supplementary Fig., field widths)". The opening of the a legend becomes "(posterior means; sustained widths, the area-level posterior full width at half maximum)".
- Recommendation: B. Its widths use all fits and the same model as the gains; A's rest on 4–6 fits per area.

---

## Contradictions with the current manuscript

1. **The 4.7° sustained width.** It holds as the group-profile and hierarchical estimate (4.7° [4.1, 5.4]). But with the bound fits dropped or down-weighted it is 4.3° [3.9, 4.7]. If the text presents 4.7° as "the" width, add the range.
2. **Early areas have a wider sustained field.** Under (a) the early pathway is 5.4°, but under (b)/(c) it is 4.2–4.3°, no wider than the others. Any sentence saying the field widens or narrows along the hierarchy is not supported (update 18, step 1).
3. **Fig. 5a widths.** The current legend's rule, the median over fits with |gain| > 2 SE, rests on 4–6 fits per area. If version B is chosen, the legend sentence must change as above.
4. **Methods, initial pRF stimulus.** If the Methods say the pRFs were mapped with the bar (only), they must say that the initial fits modelled the bar plus the eight items at the bar's contrast, and that the gain-field fits re-estimated the pRFs on the bar alone and then with a free item weight (update 18, 0a). 5d shows that the initial fits drew some peripheral centres onto the items.
5. **Methods, voxel selection.** The joint fit's voxels pass the R² mixture model (p_signal > 0.5) of the initial whole-brain fit before the top 500 by R², the BOLD-SD limit and cross-run reliability (update 18, 0b). No eccentricity or aperture criterion is used.
6. **DN pool tilt and the DoG κ.** If the manuscript says that the DoG centre/surround κ was not identifiable, the recovery runs say the sign was recovered in 72–97% of fits and the size was not (update 18, step 4).
7. **Fig. 2d n.** No contradiction: the manuscript figure is n = 28 (A4).
8. **Early-area target gain.** If the text implies a target gain throughout V1–V3, note that it is carried by voxels outside the aperture (5c), where the items are.
