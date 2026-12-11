# Update 18 for the writing agent (9 Dec 2026): co-author checks (Tomas, Ningkai)

The brief asked for "update 17", but an update 17 already exists (4 Dec: LP split, b/d against the gains, gain reliability, pool-tilt status). This package is therefore update 18. The layout follows update 16: this README, `data/`, `figures/`.

n = 28 throughout (sub-01 and sub-02 excluded). Nothing here changes a number already in the manuscript. "Hierarchical model" means the model of the gain fields: pathways as fixed effects, areas and participants random, Student-t, each estimate weighted by its leave-one-run-out SE (`retsupp/visualize/paper/trialwise_meta_bayes.py`). Every PyMC run had no divergences and r-hat ≤ 1.01 (diagnostics files are listed under each item).

| Step | Status |
|---|---|
| 0 a–d. Facts | done |
| 1. Field widths | done; the sensitivity with all gains re-solved at fixed widths: done (all gains re-solved at 2, 3, 4.7, 6°) |
| 2. Target vs distractor gain | done, new figure panel |
| 3. DN b, d vs gains, mixed models | done |
| 4. Separate fields on the two DN pools | report only, nothing fitted |
| 5a. pRF reliability figure (Ningkai) | moved to update 19 |
| 5b. | The brief was cut off at "Per area, for the"; not done |

---

## Step 0. Four facts

**a. Stimulus of the initial pRF fits: the bar AND the eight search items.**
- The whole-brain pRF fits (Fig. 2a–c maps; the voxel ranking of the joint fit) use `paradigm_kind = "full"`: the bar plus all eight items, drawn as 1.5° × 0.375° rectangles at their orientations, with the same unit contrast as the bar and weighted by the fraction of each TR the display was on. Code: `retsupp/modeling/fit_prf.py` (default `--paradigm-kind full`); stimulus: `Subject.get_stimulus_with_distractors` in `retsupp/utils/data.py` (the "paint ALL 8 items" pass). The stored metadata confirm it, e.g. `/data/ds-retsupp/derivatives/prf/model4/sub-03/chunks/chunk-0000-of-0010.json` (`"paradigm_kind": "full"`).
- The cross-validated pRF fits of Fig. 2d and of the model comparison table use the same design: `retsupp/modeling/cv/fit_prf_cv_roi.py` and `cv/fit_prf_cv_roi_hrf_joint.py` both call `load_runs(..., 'full', ...)` (`retsupp/modeling/cv/fit_prf_cv.py`).
- The joint gain-field fit does not take those pRFs as they are. Per participant × area it first refits the pRFs on the **bar alone** (step m00, started from the whole-brain fit), then on the bar plus the eight items with a **free item weight** (step m0). The gain-field models start from m0, and the final joint fit frees the pRFs again together with the gains. Code: `retsupp/modeling/fit_cv_ladder_nested.py` (docstring, steps 1–3; `bar_paradigm`, `LADDER['m00_bar']`, `LADDER['m0_prf']`).
- Methods wording: "The pRFs were first estimated with a stimulus model that contained the mapping bar and the eight search items (each at the contrast of the bar). Before the gain fields were fitted, each area's pRFs were re-estimated on the bar alone and then on the bar and the items with a free weight of the items relative to the bar; the gain-field fits started from these estimates."

**b. Voxel selection of the joint gain-field fit.** Per participant and area, in this order (`fit_cv_ladder_nested.py`, `fit_one` → `choose_voxel_mask` in `retsupp/modeling/fit_af_prf_cv_v2.py` → `select_roi_voxels_psignal` in `retsupp/modeling/fit_dog_dynamic_af_braincoder.py`):
1. Voxels of the area (neuropythy atlas) with p_signal > 0.5 in the R² mixture model of the whole-brain DoG pRF fit with a flexible HRF per voxel (`prf/model4/sub-XX_desc-p_signal.nii.gz`).
2. Of those, the 500 with the highest R² of that whole-brain fit.
3. Voxels with a BOLD SD above 20% removed (`--max-bold-sd 20`, the "maxsd20" of the fit's folder name).
4. Voxels with model-free cross-run reliability ≤ 0 removed (`--reliable-only`; mean over the three folds of `derivatives/prf_cv_roi_reliability`).

Each fit records this: e.g. `/shares/zne.uzh/gdehol/ds-retsupp/derivatives/af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm/m5_TDS_dS_zs/sub-03/sub-03_roi-hV4_meta.json` (`"selector": "psignal", "p_signal_thr": 0.5`).
**Eccentricity and the aperture are not used.** The selector has an aperture-mass option (`aperture_mass_thr`), but the joint fit leaves it at its default of 0 (off). Note: the R² mixture is still part of the main fit's selection. The Methods must say so (as flagged in update 4, item 3); it is not called an FDR.

**c. Table S1 (pRF model comparison).** Confirmed: held-out R², median over the voxels whose cross-run reliability **in the training runs of that fold** is > 0, then the mean over the three folds (`retsupp/modeling/cv/aggregate_prf_cv_roi.py`, selection `reliable`; fold mean in `retsupp/visualize/paper/fig2_prf_fits.py`, `gain_r2`). In-sample R² of the same voxels in the same fits: new script `retsupp/modeling/cv/insample_vs_heldout_r2.py` (run on the cluster, SLURM 9631483).

V1, median over 28 participants of (fold mean of the voxel median / 90th percentile):

| pRF model | In-sample median | In-sample 90th pct | Held-out median | Held-out 90th pct |
|---|---|---|---|---|
| Gaussian, canonical HRF | .284 | .485 | .276 | .481 |
| DoG, canonical HRF | .301 | .498 | .290 | .490 |
| DoG, HRF per voxel | .320 | .529 | .309 | .525 |
| DN, HRF per voxel | .329 | .545 | .318 | .538 |
| Gaussian, one HRF per area | .297 | .500 | .292 | .496 |
| DoG, one HRF per area (pRF of the gain fits) | .313 | .518 | .307 | .513 |
| DN, one HRF per area | .322 | .536 | .311 | .530 |

In-sample and held-out R² differ by only .005–.012 in V1 (and by .006–.011 over all areas): with 8 training runs × 258 volumes per voxel and few parameters, the pRF barely overfits. Suggested legend sentence: "Held-out R² (median over voxels whose cross-run reliability in the training runs was positive; mean over three folds). The in-sample R² of the same voxels was nearly the same (V1, DoG pRF with one HRF per area: median .313 in sample vs .307 held out; 90th percentile .518 vs .513)."
Files: `data/prf_cv_insample_vs_heldout_r2_2026-12-09_summary.tsv` (per model, V1 and all areas), full per participant × fold × area: `data/prf_cv_insample_vs_heldout_r2_2026-12-09.tsv`. Note this table is n = 28; the current Fig. 2d legend says n = 30.

**d. Fig. 5a widths.**
- **Transient fields: a fixed display width**, FWHM 3.2° in every area, not the fitted width (`retsupp/visualize/paper/fig5_gain_fields_v6.py`, `TR_FWHM = 3.2`; the legend says so).
- **Sustained field: a fitted width, but a selected one**: per area, the median FWHM among the fits whose sustained gain is reliably different from zero (|gain| > 2 SE), from `notes/data/field_widths_reliable_zs_lm_2026-11-13_n28_widths_thr2.tsv`: V3 4.2° (6 fits), V3AB 3.7° (4 fits), hV4 3.9° (5 fits). These rest on few fits. The medians over all fits are 5.0°, 3.8° and 3.3° (step 1 table). The legend states the rule correctly; if Tomas prefers, the maps could use the area-level posterior FWHM of step 1 (V3 5.1°, V3AB 4.0°, hV4 4.9°) instead.

---

## Step 1. Widths of the gain fields (main model: DoG pRFs, zero-sum, pRFs and gain fields fitted jointly)

Source: the fitted widths of the joint fits (`sigma_AF` sustained, `sigma_dyn` transient, shared by target and distractor), read from `/data/ds-retsupp/derivatives/field_widths_zs_lm_2026-11-14/sub-XX/*_widthprof.npz`, which store the main fit's parameters (the same fits as Fig. 5; the "all fits" medians below equal those of `notes/data/field_widths_reliable_zs_lm_2026-11-13_n28_widths_thr2.tsv`). Bounds of the fit: σ = 0.5° and 8° (FWHM 1.18° and 18.8°; `SHARED_BOUNDS` in `fit_cv_ladder_nested.py`). Code: `retsupp/visualize/paper/field_width_stats.py`.

### Table (Supplementary Table, field widths)

Median over participants, bootstrap 95% CI (5,000 resamples); "at bound": fits with σ at 0.5° / at 8°; last column, the area-level posterior mean of the hierarchical model on log2 FWHM (each fit weighted by a leave-one-run-out jackknife SE of its log width, floored at one grid step), back-transformed, with 95% HDI.

**Sustained field**

| Area | n | σ (°) | FWHM (°), median [95% CI] | At bound 0.5° / 8° | FWHM, hierarchical model |
|---|---|---|---|---|---|
| V1 | 28 | 2.16 | 5.1 [3.8, 18.8] | 0 / 10 | 5.8 [4.3, 8.1] |
| V2 | 28 | 2.11 | 5.0 [4.0, 9.1] | 1 / 6 | 5.3 [4.0, 7.0] |
| V3 | 28 | 2.13 | 5.0 [3.9, 6.8] | 2 / 5 | 5.1 [3.8, 6.7] |
| V3AB | 27 | 1.61 | 3.8 [2.5, 5.4] | 5 / 4 | 4.0 [2.9, 5.8] |
| IPS | 25 | 2.37 | 5.6 [4.8, 7.4] | 2 / 5 | 4.7 [3.3, 6.8] |
| hV4 | 28 | 1.42 | 3.3 [2.4, 5.7] | 5 / 5 | 4.9 [3.5, 6.7] |
| VO | 21 | 1.26 | 3.0 [1.2, 4.8] | 8 / 3 | 4.2 [2.9, 5.8] |
| LO | 28 | 2.18 | 5.1 [2.9, 6.6] | 3 / 5 | 5.3 [3.9, 7.5] |
| TO | 28 | 1.32 | 3.1 [2.4, 4.9] | 5 / 2 | 3.7 [2.6, 5.3] |
| Early | 84 | 2.13 | 5.0 [4.1, 6.5] | 3 / 21 | 5.4 [4.4, 6.6] |
| Dorsal | 52 | 2.05 | 4.8 [3.8, 5.9] | 7 / 9 | 4.3 [3.3, 5.8] |
| Occipitotemporal | 105 | 1.47 | 3.5 [2.8, 4.8] | 21 / 15 | 4.5 [3.7, 5.5] |
| All fits | 241 | 1.91 | 4.5 [4.0, 4.9] | 31 / 45 (32%) | 4.7 [4.1, 5.4] |

**Transient field (target and distractor)**

| Area | n | σ (°) | FWHM (°), median [95% CI] | At bound 0.5° / 8° | FWHM, hierarchical model |
|---|---|---|---|---|---|
| V1 | 28 | 3.47 | 8.2 [4.3, 18.8] | 0 / 11 | 8.1 [5.3, 12.3] |
| V2 | 28 | 3.24 | 7.6 [4.3, 16.3] | 5 / 8 | 6.1 [3.9, 9.7] |
| V3 | 28 | 1.46 | 3.4 [1.2, 10.2] | 13 / 7 | 4.3 [2.8, 6.7] |
| V3AB | 27 | 1.99 | 4.7 [1.2, 7.5] | 12 / 5 | 3.6 [2.4, 5.3] |
| IPS | 25 | 3.39 | 8.0 [5.5, 14.7] | 2 / 7 | 6.4 [4.1, 9.8] |
| hV4 | 28 | 0.50 | 1.2 [1.2, 3.4] | 17 / 2 | 2.2 [1.5, 3.2] |
| VO | 21 | 0.50 | 1.2 [1.2, 2.7] | 11 / 1 | 2.3 [1.5, 3.6] |
| LO | 28 | 1.97 | 4.6 [2.5, 7.0] | 7 / 7 | 4.2 [2.7, 6.4] |
| TO | 28 | 0.63 | 1.5 [1.2, 4.8] | 13 / 2 | 2.3 [1.5, 3.5] |
| Early | 84 | 2.66 | 6.3 [4.3, 10.5] | 18 / 26 | 6.0 [4.5, 7.9] |
| Dorsal | 52 | 2.87 | 6.8 [3.3, 8.0] | 14 / 12 | 4.8 [3.5, 6.5] |
| Occipitotemporal | 105 | 0.74 | 1.8 [1.2, 3.2] | 48 / 12 | 2.7 [2.1, 3.4] |
| All fits | 241 | 1.84 | 4.3 [3.2, 5.3] | 80 / 50 (54%) | 4.0 [3.2, 4.8] |

Files: `data/field_widths/table_widths_u18.tsv`, `widths_by_area.tsv`, per fit `cells.tsv` (with the jackknife SE).

### Do the widths differ between areas and pathways?

| | Sustained | Transient |
|---|---|---|
| Friedman over nine areas (21 participants with all nine) | χ²(8) = 21.0, p = .007, Kendall's W = .13 | χ²(8) = 48.8, p < 10⁻⁷, W = .29 |
| Friedman over three pathways (participant medians, 27) | χ²(2) = 9.1, p = .010 | χ²(2) = 12.9, p = .0016 |
| Hierarchical model, pathway contrasts (log2 FWHM, mean [95% HDI], P) | early − dorsal +0.32 [−0.20, +0.82], P = .89; early − occipitotemporal +0.27 [−0.14, +0.67], P = .90; dorsal − occipitotemporal −0.05, P = .58 | early − dorsal +0.33 [−0.22, +0.87], P = .88; **early − occipitotemporal +1.18 [+0.70, +1.67], P > .999**; **dorsal − occipitotemporal +0.85 [+0.34, +1.35], P > .999** |
| Same, without the fits on a bound (165 / 111 fits) | all contrasts include 0 (largest: dorsal − occipitotemporal +0.15, P = .82) | early − occipitotemporal +0.42 [−0.06, +0.93], P = .95; others include 0 |

(+1 in log2 = twice as wide.) Files: `friedman.tsv`, `bayes_log2_fwhm.tsv` (variants with SE, without SE, without fits on a bound; also SD of areas and the range of the nine area means), `bayes_diagnostics.tsv`.

**Reading.**
- **Sustained:** the medians differ between areas (Friedman), but in the precision-weighted model no pathway differs from another credibly, and once the fits on a bound are left out the area means lie within 3.8–5.0° FWHM. **No reliable difference in sustained width along the hierarchy.** This agrees with the earlier finding (`notes/field_widths_reliable_2026-11-12.md`) that the wider early field came from fits without a reliable gain.
- **Transient:** wider in early (6.0°) and dorsal (4.8°) than occipitotemporal areas (2.7°), credibly so in the model. But half the transient fits sit on a bound, mostly at the lower bound in hV4, VO and TO (11–17 per area) and at the upper bound in V1–V2. Without those fits the difference shrinks to a trend (P = .95). As before, the transient width is not well determined and should not be interpreted beyond "narrower in occipitotemporal areas, where it often ran to the lower bound".

### Width against the area's mean pRF size

Slope of the width on log2 mean pRF size of the area (`notes/data/hierarchy_gain_terms_zs_lm_2026-11-13_n28_prf_size_axis.tsv`), inside the hierarchical model (`gain_meta_zs.slope_model`, the same model as the dS slope), per doubling of pRF size:

| Field | Width scale | All fits | Without fits on a bound |
|---|---|---|---|
| Sustained | log2 FWHM (doublings) | −0.40 [−0.85, +0.04], P(<0) = .97 | +0.13 [−0.18, +0.47], P(>0) = .81 |
| Sustained | FWHM (°) | −0.79 [−1.84, +0.29] | +0.13 [−0.71, +1.03] |
| Transient | log2 FWHM | −0.66 [−1.73, +0.35], P(<0) = .91 | −0.27 [−0.70, +0.16], P(<0) = .90 |
| Transient | FWHM (°) | −0.01 [−0.13, +0.11] | −0.54 [−1.88, +0.74] |

**No relation of either width to pRF size** (all HDIs include 0). In particular the gain fields do not get wider in areas with larger pRFs. File: `slope_on_prf_size.tsv`.

### The 4.7° in the Results

**How it was obtained (update 4, item 1; update 13, part C):** for each participant × area the sustained width was set to 17 values (FWHM 1.2–18.8°, log-spaced) with every other parameter held at the fit, and dS re-solved at each width (target and distractor gains held). The resulting loss in fit (training SSE above its minimum) was **summed over participants and the nine areas**, and the width with the smallest summed loss is 4.7° FWHM. 95% range from resampling participants (500 bootstraps): 4.0–5.6°. Reproduced here exactly: `data/field_widths/group_profile_width.tsv` (from `notes/data/width_profiles_zero_sum_2026-11-14_profiles.tsv`). It is a group-level width, the width that best fits all participants at once, and it weights participants by how much their fit depends on the width.

**Alternative (median of the per-participant widths):** each participant's median fitted width over areas, then the median over participants: **4.5° [3.5, 5.2]** (bootstrap 95% CI; 28 participants). Over all 241 fits: 4.5° [4.0, 4.9]. Hierarchical model: 4.7° [4.1, 5.4]. Early areas alone (participant medians): 5.2° [4.1, 7.2]; occipitotemporal 3.7° [2.8, 4.6].

Suggested sentence: "Summed over participants, the training error was lowest for a sustained field with a full width at half maximum of 4.7° (95% bootstrap range 4.0–5.6°); the median of the participants' own fitted widths was similar, 4.5° [3.5, 5.2], although a third of the individual fits ended on a bound of the fit (0.5° or 8° σ)."

### Sensitivity: sustained width fixed

Per participant × area the sustained width was fixed at FWHM 2, 3, 4.7 and 6°, and all three gains (dS, target, distractor; the main model's zero-sum sustained field and single distractor gain) were re-solved by least squares with the pRFs, HRF, transient width and item weight held at the joint fit (`retsupp/modeling/fit_width_profiles.py --fixed-sus-fwhm 2 3 4.7 6`, SLURM 9631959, `derivatives/field_widths_fixedsus_zs_lm_2026-12-09`; group level: hierarchical model per width × gain, SLURM 9632056, 12 models, no divergences, r-hat ≤ 1.01). Note the fitted transient width is kept, so this varies only the sustained field.

**dS (HP − LP)** (% of the drive; mean [95% HDI], P of the sign)

| Unit | 2° | 3° | 4.7° | 6° |
|---|---|---|---|---|
| All areas | -1.8 [-2.9, -0.7], 0.999 | -2.2 [-3.4, -1.1], 1.000 | -1.4 [-2.4, -0.5], 0.999 | -1.1 [-1.9, -0.3], 0.996 |
| Early | -3.1 [-5.0, -1.2], 0.999 | -4.2 [-6.0, -2.4], 1.000 | -2.4 [-3.9, -0.9], 0.998 | -1.7 [-3.0, -0.3], 0.993 |
| Dorsal | -1.0 [-2.5, +0.4], 0.922 | -1.2 [-2.6, +0.2], 0.959 | -1.0 [-2.2, +0.1], 0.964 | -0.9 [-1.8, +0.2], 0.963 |
| Occipitotemporal | -1.1 [-2.3, +0.0], 0.973 | -1.2 [-2.3, -0.1], 0.985 | -0.9 [-1.8, +0.0], 0.978 | -0.7 [-1.5, +0.1], 0.966 |

**Target gain** (% of the drive; mean [95% HDI], P of the sign)

| Unit | 2° | 3° | 4.7° | 6° |
|---|---|---|---|---|
| All areas | +23.1 [+14.7, +31.5], 1.000 | +23.2 [+14.6, +31.4], 1.000 | +23.1 [+15.0, +31.3], 1.000 | +23.1 [+14.9, +32.0], 1.000 |
| Early | +9.3 [-1.2, +18.5], 0.970 | +9.3 [-0.8, +18.8], 0.970 | +9.3 [-0.2, +19.2], 0.972 | +9.1 [-0.7, +18.8], 0.966 |
| Dorsal | +30.6 [+18.5, +43.1], 1.000 | +30.3 [+18.8, +42.4], 1.000 | +30.2 [+18.2, +42.3], 1.000 | +30.3 [+17.7, +42.0], 1.000 |
| Occipitotemporal | +29.9 [+19.9, +40.1], 1.000 | +30.0 [+20.4, +40.4], 1.000 | +29.9 [+20.3, +40.0], 1.000 | +30.0 [+20.1, +40.2], 1.000 |

**Distractor gain** (% of the drive; mean [95% HDI], P of the sign)

| Unit | 2° | 3° | 4.7° | 6° |
|---|---|---|---|---|
| All areas | +4.1 [+0.4, +8.0], 0.987 | +4.1 [+0.4, +8.0], 0.985 | +4.0 [+0.3, +7.9], 0.985 | +4.0 [+0.5, +8.0], 0.985 |
| Early | +0.5 [-4.5, +5.4], 0.572 | +0.4 [-4.7, +5.3], 0.554 | +0.2 [-4.6, +5.3], 0.527 | +0.1 [-4.6, +5.3], 0.519 |
| Dorsal | +5.6 [-0.0, +10.9], 0.977 | +5.6 [+0.2, +10.9], 0.979 | +5.6 [+0.4, +11.0], 0.983 | +5.7 [+0.2, +10.9], 0.983 |
| Occipitotemporal | +6.2 [+2.2, +10.5], 0.999 | +6.2 [+2.1, +10.5], 0.999 | +6.1 [+1.9, +10.2], 0.999 | +6.0 [+1.9, +10.1], 0.998 |

**Reading.** The target and distractor gains do not depend on the assumed sustained width at all (target +23% at every width, distractor +4%). dS is negative at every width, credibly so overall and in early areas (P ≥ .993), and with P = .92–.99 in dorsal and occipitotemporal areas. Its size depends on the width (overall −2.2 at 3°, −1.1 at 6°) because dS is the peak gain difference: a wider field spreads the same suppression over more of the visual field with a lower peak. So the sign and the pathway pattern of the HP effect, and both transient gains, do not depend on the 4.7° choice.

Suggested text: "The result did not depend on the width assumed for the sustained field: with its FWHM fixed at 2, 3, 4.7 or 6°, and all gains re-estimated, the HP-specific gain was negative at every width (all areas: −1.8, −2.2, −1.4 and −1.1 percentage points; 95% HDIs excluding 0), and the target (+23%) and distractor gains (+4%) were unchanged."

Files: `data/field_widths/fixed_sustained_width_cells.tsv` (per participant × area × width × gain, with jackknife SE), `bayes_fixed_sustained_width.tsv`, `bayes_fixed_sustained_width_diagnostics.tsv`. The earlier variant with target and distractor held at the fit (dS only, at the grid widths 2.0–6.7°): `bayes_dS_by_sustained_width.tsv`; same picture.

### Supplementary figure

`figures/figS_field_widths_by_area_u18_n28.{pdf,png}`, legend `figures/figS_field_widths_by_area_u18_n28.md` (use as is). Per area, both fields: each participant's fitted width (open circles: on a bound), the median over participants, and the area-level posterior mean with 95% HDI; the 5.7° between neighbouring possible HP locations marked.

---

## Step 2. Target against distractor gain

Gains: per participant × area from the joint zero-sum fits (`notes/data/gain_meta_zs_dog_2026-11-25/estimates.tsv`, DoG; `notes/data/gain_meta_zs_dn_2026-11-26/estimates.tsv`, DN). Area level: the hierarchical model fitted separately to the target and the distractor gain (SLURM 9631767; area means equal those of Fig. 5b). Code: `retsupp/visualize/paper/target_vs_distractor.py`.

| | DoG pRFs (main) | DN pRFs |
|---|---|---|
| **Across areas**, Pearson r of the nine area-level posterior means [Fisher-z 95% CI] | **+.90 [+.58, +.98]** | +.67 [+.01, +.92] |
| Spearman ρ of the same | +.73 (p = .025) | +.63 (p = .067) |
| Posterior of r, target and distractor draws paired (propagates the uncertainty of the area means) | +.69 [+.39, +.94] (95% HDI) | +.39 [−.17, +.87] |
| **Within areas, across participants**: mean Spearman ρ over the nine areas (Fisher z), same fit | +.62 [+.49, +.73] | +.44 [+.31, +.59] |
| Same, split half: target from odd runs vs distractor from even runs and vice versa (independent errors) | **+.47 [+.37, +.58]**, positive in 9 of 9 areas | **+.34 [+.20, +.47]**, 9 of 9 |

CIs within areas: participant bootstrap (2,000). Per area (DoG, split half): V1 +.28, V2 +.23, V3 +.57, V3AB +.48, IPS +.57, hV4 +.50, VO +.43, LO +.65, TO +.44.

**Reading.** Areas with a larger target gain have a larger distractor gain (DoG r = .90; driven by V1/V2 near zero on both and hV4 highest on both), and so do participants within an area (split-half ρ = .47, every area positive). The within-area relation does not come from correlated estimation errors, because the split-half version uses independent runs for the two gains. Both gains thus behave like one transient boost for any item that appears, scaled per area and per participant, with the distractor's share smaller. With DN pRFs the pattern is the same but weaker across areas.

Suggested text: "The target and distractor gains went together, across areas (Pearson r of the nine area means .90, 95% CI [.58, .98]) and across participants within areas (Spearman ρ .47 [.37, .58], target and distractor gain estimated from independent halves of the runs; positive in all nine areas), as expected if both reflect a transient gain on any item that appears, smaller for the distractor than for the target."

Figure panel (could go into Fig. 5): `figures/figS_target_vs_distractor_u18_n28.{pdf,png}` (left DoG, right DN; for Fig. 5 use the left panel), legend `figures/figS_target_vs_distractor_u18_n28.md`. Files: `data/target_vs_distractor/correlations.tsv`, `area_means.tsv`, `bayes_dog.tsv`, `bayes_dn.tsv`, diagnostics.

---

## Step 3. DN parameters and the gains, mixed models with and without area

**Parameters.** Per participant × area, the median over the fit's voxels of log10 b, d and the identified ratios b/d, b/a, d/a of the DN pRF (Aqil et al., 2021: N = (a·C + b)/(c·|a|·S + d) − b/d). Two sources, as in update 17: DN pRFs fitted **without** gain fields (per-area HRF, mean over three folds; the main source, because gains cannot leak into them) and the DN joint gain-field fit. Both from `notes/data/dn_params_vs_gains_2026-12-03/cells_{nogain,joint}.tsv`. **Raw b and d are not identified on their own** (a, b and d can be multiplied by one constant without changing the prediction), so they carry an arbitrary per-voxel scale; b/a and d/a are the scale-free versions of b and d.

**Model** (`retsupp/visualize/paper/dn_bd_mixed.py`, SLURM 9631767, 120 models, no divergences, r-hat ≤ 1.01): gain[s, a] ~ Student-t(α + β·x[s, a] + [area fixed effect] + participant random intercept, √(SE² + τ²)), x the log10 parameter z-scored over the 241 cells. β is in % of gain per SD of the parameter. Without area, β mixes differences between areas and within them; with area as a fixed effect, β is the relation within areas.

**Main result: parameters from the DN fit without gain fields, gains from the main (DoG) fit**, β [95% HDI], P = posterior probability of the sign:

| Gain | Parameter | Without area | With area (within areas) |
|---|---|---|---|
| dS | b/d | −0.93 [−1.77, −0.15], P = .99 | −0.68 [−1.83, +0.51], P = .87 |
| dS | b | −0.62 [−1.34, +0.15] | −0.22 [−1.11, +0.60] |
| dS | d | +0.64 [−0.18, +1.43] | +0.25 [−0.52, +1.03] |
| dS | d/a | +0.98 [+0.15, +1.85], P = .99 | +0.29 [−0.62, +1.24] |
| Target | b/d | −3.4 [−10.9, +3.6] | **+9.4 [+0.9, +17.4], P = .99** |
| Target | b | −0.0 [−7.4, +6.9] | +5.3 [−1.8, +12.3] |
| Target | d | +6.5 [+0.1, +13.1], P = .97 | −2.0 [−8.3, +5.0] |
| Target | d/a | +7.9 [+1.3, +13.5], P > .99 | −3.3 [−11.2, +4.8] |
| Distractor | b/d | +1.4 [−0.7, +3.8] | +3.7 [−0.1, +7.7], P = .97 |
| Distractor | b | +1.5 [−0.7, +3.7] | +2.8 [+0.1, +5.6], P = .98 |
| Distractor | d | +0.2 [−1.8, +2.3] | +1.0 [−1.6, +3.8] |

(b/a: every HDI includes 0, with and without area; full table in the file.)

**Gains from the DN fit** (parameters without gain fields): within areas, target gain falls with b (−17.7 [−33.1, −2.0]), d (−17.0 [−28.8, −5.6]), b/a (−19.1) and d/a (−22.0 [−34.1, −10.3]); distractor gain falls with d/a (−6.9 [−13.5, −0.2]); dS has no within-area relation (all HDIs include 0). With b and d from the joint DN fit, the same pattern is stronger (target vs d/a −25.3 [−35.7, −14.8]).

**Reading.**
- With the main model's gains, **dS has no relation to b, d or b/d within areas.** The b/d and d/a slopes over all cells (−0.9 and +1.0 points per SD) disappear once area is in the model, so they only reflect that areas differ in both. This is the answer to "within areas or only between areas": between areas.
- The target gain shows one within-area relation with b/d (+9.4% per SD, P = .99) and the distractor gain a weak one with b (+2.8, P = .98). Without area these turn to 0 or the opposite sign. Out of 30 within-area slopes in this table set (5 parameters × 3 gains × 2 sources, DoG gains), a few at P ≈ .98–.99 are expected by chance; the unweighted REML version (statsmodels MixedLM, `mixedlm_unweighted.tsv`) does not reproduce the target–b/d slope (+3.9 [−12.6, +20.5] with the joint b/d; −3.5 [−25.4, +18.4] without gains). **Treat as not robust.**
- With the gains of the DN fit, the target gain falls with the DN constants within areas. This is expected without any biological link: in the DN model the same input gain produces a different BOLD change depending on b and d, so a fit trades the gain against them. The relation is strongest when gain and constants come from the same fit. It should not be read as normalization explaining attention.
- Consistent with update 17 (no robust within-area relation; Spearman ρ between −.06 and .09).

Suggested text (supplement, exploratory): "In mixed models with participant as a random effect, the normalization constants of the DN pRF (b, d and their ratio, per participant and area) were related to the HP-specific gain only across areas (b/d: −0.9 percentage points per SD, 95% HDI [−1.8, −0.2]), not within areas once area was included as a fixed effect (−0.7 [−1.8, +0.5]). The target and distractor gains showed no consistent relation within areas."

Files: `data/dn_bd_mixed/bayes_{nogain,joint}_{dog,dn}.tsv` (β, HDI, P, diagnostics per model), `mixedlm_unweighted.tsv`.

---

## Step 4. Separate gain on the activation and normalization pools (nothing fitted)

**(a) Current code.** One gain field, on the stimulus, before both pools. `retsupp/modeling/dn_attention_field.py`: S_eff(t, g) = S(t, g) · β(g) · max(M(t, g), 0), with M the sum of the sustained field and the transient distractor and target fields; then N(t) = (a⟨S_eff, G_c⟩ + b) / (c|a|⟨S_eff, G_s⟩ + d) − b/d. So the same field multiplies the input to the activation pool (numerator) and to the normalization pool (denominator), as in Reynolds & Heeger (2009). The DoG main model likewise has one field on the input to centre and surround.

**(b) The variant with separate fields.** Already coded (not fitted to data): `retsupp/modeling/dn_pool_field.py`. Per field one tilt κ: field (1 + κ)·F on the activation pool and (1 − κ)·F on the normalization pool; κ = 0 is the current model, +1 activation pool only, −1 normalization pool only. This is equivalent to a separate gain on each pool with the field's width shared. Parameters added per participant × area: **+1 per field split** (κ for the sustained field, κ_T for the target field; a distractor tilt would be a third). Separate widths for the two pools would add one more per field; that is not proposed.

**Identifiability.**
- *DN tilt recovery (SLURM 9247595, `notes/data/recover_dn_pool_field_2026-12-04/recovery_summary.tsv`; data simulated from the zero-sum DN fit with a known tilt, then refitted from three starts):* 17 of 36 cells finished, 21 hit the 5-h limit (mostly hV4 and sub-23).
  - Target tilt κ_T: recovered in every finished cell (true −1 → −0.99, 0 → 0.00, +1 → +0.90 and +0.98).
  - Sustained tilt κ in V3AB: right sign and order (true −1 → −0.74, 0 → −0.09, +1 → +0.53 at the fitted effect size; −0.97 / −0.02 / +0.64 at 4×).
  - Sustained tilt κ in hV4 (sub-03): **not recovered** at the fitted effect size (true −1, 0, +1 → −2.0, −0.98, +2.0, i.e. bounds); at 4× the effect, −1 → −1.32 and 0 → −0.01.
  - So: the target tilt looks identifiable; the sustained tilt only where dS is large, which is where it matters least for a null result.
- *The premise "κ (centre vs surround, DoG) was not identifiable":* I find no note that concludes this. The DoG κ recovery (`derivatives/dog_cs_field_recovery_2026-11`, copied to `notes/data/dog_cs_field_recovery_2026-11/`; 4 participants × 4 areas × 2 noise draws, on the earlier non-zero-sum fits) recovered the sign of κ in 97% (centre, κ = +1) and 72% (surround, κ = −1) of fits at the fitted effect size, 94% / 88% at 4×, with wide magnitudes (centre at 1×: interquartile range +0.60 to +1.92). κ = 0 was returned as |κ| < .5 in 78–97%. That is "sign recoverable, size not", the same as the DN sustained tilt in V3AB. If the manuscript says the DoG κ was not identifiable, it should be checked against these numbers.

**(c) Run time.** From the recovery job (4 CPUs per task, `sacct -j 9247595`): one tilt fit per participant × area (three starts plus the model without tilt) took 0.2–4.4 h in V3AB/hV4 and exceeded 5 h in 21 of 36 tasks. Real-data fits are one such fit per cell.
- **V1–V3 (84 cells):** these areas have the most voxels, so assume the upper end, about 5–10 h × 4 CPUs per cell: **about 1,700–3,400 CPU-h**, roughly 1–2 days wall time on the lowprio/standard CPU partition.
- **All nine areas (241 cells):** about **2,500–7,000 CPU-h**, 2–4 days wall time.
- Per tilt (κ or κ_T). Plus a held-out comparison against the current model, about the same again if done in the run-wise CV scheme.
- First step if you decide to go ahead: resubmit the 21 recovery tasks that timed out with 12 h, about 21 × 12 h × 4 = 1,000 CPU-h at most.

---

## Step 5. pRF reliability during search (Ningkai)

Delivered in update 19 (`notes/writing_agent_update19_2026-12-09/`), together with 5b–5d.

---

## Files

`data/` (copies; originals under `notes/data/`):
- `prf_cv_insample_vs_heldout_r2_2026-12-09{,_summary}.tsv` (step 0c)
- `field_widths/` = `notes/data/field_width_stats_u18_2026-12-09/` (step 1)
- `target_vs_distractor/` = `notes/data/target_vs_distractor_u18_2026-12-09/` (step 2)
- `dn_bd_mixed/` = `notes/data/dn_bd_mixed_u18_2026-12-09/` (step 3)

`figures/`: `figS_field_widths_by_area_u18_n28`, `figS_target_vs_distractor_u18_n28` (pdf, png, md legend).

Code (branch `paper-plan-2026-11`): `retsupp/modeling/cv/insample_vs_heldout_r2.py`, `retsupp/visualize/paper/field_width_stats.py`, `retsupp/visualize/paper/target_vs_distractor.py`, `retsupp/visualize/paper/dn_bd_mixed.py`, `retsupp/modeling/fit_width_profiles.py --fixed-sus-fwhm`, `retsupp/visualize/paper/slurm_jobs/coauthor_checks_u18.sh`.
