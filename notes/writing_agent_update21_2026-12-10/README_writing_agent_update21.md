# Writing-agent update 21 (10 Dec 2026): relations between the gains

Same rules as before: n = 28; every number has its source; nothing is called pre-specified. Paths are relative to the repository root (branch `paper-plan-2026-11`). Copies of every source table are in `data/`, so `notes/data/gain_correlations_2026-12-10/X.tsv` is `data/X.tsv` here. The earlier note `prompt_writing_agent_gain_correlations.md` is superseded where it differs from this README (see "Corrections").

"Split half": one gain from the odd runs, the other from the even runs, and vice versa, averaged. The pRFs, both field widths and the item weight are those of the joint fit on all runs; only the gains are re-solved per half.

## 1. Fig. 5, two versions (`figures/`)

Both have the sustained maps at the area-level posterior widths (version B of update 20), the larger text of u20 (text 1.2×, markers 1.3×), and panel b titled "Gain at the target and at the distractor".

- `Fig5_version1_panels_a-c`: panels a–c, no panel d.
- `Fig5_version2_panels_a-d`: a–c plus one panel d. Target gain (x) against distractor gain (y), DoG pRFs. Small dots: split-half participant × area estimates (two per participant and area), coloured by area. On top, small: the area-level posterior means with 95% HDIs. Printed in the panel: only "Within areas ρ = .47 [+.37, +.58]". Title: "Participants with a larger target gain have a larger distractor gain". The across-area r is in the legend: DoG +.90 [+.58, +.98], DN +.67 [+.002, +.92].

PDF and PNG, 180 mm wide, PNG 300 dpi; legend in the `.md` next to each. Code: `retsupp/visualize/paper/fig5_gain_fields_v6.py` with `--b-title-axes`, and `--td-single` for panel d.

## 2. Supplementary figure, "Relations between the gains" (`figures/FigS_relations_between_the_gains`)

Four panels in one style: a, target against distractor gain (DoG); b, the same (DN); c, target gain against dS (DoG); d, distractor gain against dS (DoG). Split-half dots coloured by area, area-level means with 95% HDIs on top, zero marked on both axes. The y axis of c and d says "< 0: less gain at HP". The legend gives the three levels, the controlled versions and the DN result for c and d. Code: `retsupp/visualize/paper/gain_relations.py`.

## 3. Checks on the correlations

Tables (TSV and markdown), one per pair of gains: `tables/Table_u21_dS_vs_target`, `tables/Table_u21_dS_vs_distractor`, `tables/Table_u21_target_vs_distractor`. Across areas: `tables/Table_u21_across_areas`. Source: `data/gain_correlations_checks_u21.tsv` (columns `pair`, `cells`, `controlled_for`, `within_areas`, `wa_lo`, `wa_hi`, `k_areas_same_sign`, `within_participants`, `wp_lo`, `wp_hi`, `wp_p`, `n_participants_wp`, `wp_residual_df`), `data/gain_correlations_dn_controlled.tsv`, `data/across_areas_u21.tsv`. Per-cell inputs: `data/cells_u21.tsv`. Code: `retsupp/visualize/paper/gain_correlations.py checks`.

The within-participant correlation uses the nine areas of one participant. With three or more covariates it has three or fewer residual degrees of freedom and is not estimable in a useful way, so those cells are shown as "—". The within-area column (28 participants per area) is the one to report for controlled versions.

**a. Widths as covariates.** The fitted sustained and transient widths (log2 FWHM) as partial-correlation covariates, alone and with the four measures.
- dS vs target, within areas: −.23 uncontrolled; −.23 with the sustained width; −.18 [−.27, −.08] with the transient width; −.17 [−.29, −.06] with both; −.21 [−.35, −.08] with the four measures and both widths.
- dS vs distractor: −.22 → −.18 [−.31, −.04] with both widths; −.22 [−.36, −.09] with everything.
- Target vs distractor: +.47 → +.30 [+.18, +.44] with both widths. This one shrinks most because the target and the distractor share one transient width in the model, and a narrower transient field goes with larger peak gains for both (within areas, ρ of transient width with target gain −.55, with distractor gain −.53; from `data/cells_u21.tsv`).

**b. Fits with a width on a bound left out** (bound: σ = 0.5 or 8°). The sustained width is on a bound in 76 of 241 fits, the transient width in 130 (80 at 0.5°, 50 at 8°), either in 160.
- Without sustained-bound fits (165 cells): dS vs target −.23 [−.41, −.09] within areas (within participants −.11 [−.22, +.08], 20 participants with ≥ 5 areas); dS vs distractor −.25 [−.47, −.09] (within participants −.28, p = .014); target vs distractor +.48 [+.32, +.65].
- Without fits with either width on a bound (81 cells, 4–12 participants per area, 6 participants with ≥ 5 areas): dS vs target −.09 [−.57, +.39], dS vs distractor −.09 [−.50, +.37], target vs distractor +.35 [−.10, +.73]. Too few cells to say anything either way; the point estimates are smaller and the intervals span zero.

**c. Fully independent halves (pRFs, widths, item weight and gains refitted on odd and on even runs, V1–V3).** Not run. Cost: 28 participants × 3 areas × 2 halves = 168 fits of the full nested ladder (bar-only pRF fit, pRFs with items, the clamped gain-field models that serve as cold starts, then the zero-sum main model). The main model alone took 9 min to 1.5 h per cell (4 vCPU, 32 GB; SLURM 8342980–8343220); the whole ladder for half the runs is likely 3–6 h per fit. About 500–1000 job-hours, roughly 10–15 CHF of compute, and about a day of wall time once dispatched. It needs a new odd/even fold scheme in `make_folds` (`retsupp/modeling/fit_af_prf_cv_v2.py`) and a canary, because the zero-sum stage has so far only been run on all runs. Cheap in money, not in time. It would need a go-ahead.

**d. Target vs distractor.** Partial correlations within areas:
- item weight +.49, pRF amplitude +.46, item response +.50, R² +.46, all four +.47 [+.35, +.59];
- share of the fit's voxels with a pRF centre outside the aperture (eccentricity > 3.17°, joint-fit pRFs) +.43 [+.32, +.55]; with the four measures +.45.

Across the nine area means without V1 and V2 (7 areas): DoG r = +.93 [+.59, +.99] (Spearman +.46, p = .29); DN r = +.49 [−.41, +.91] (Spearman +.61, p = .15). With all nine: DoG +.90, DN +.67. So with DoG the across-area relation does not depend on V1 and V2 (Pearson); with DN, and on ranks, seven areas are too few to tell.

**What holds (two or three sentences).**
1. Target and distractor gain go together within areas across participants (ρ = +.47, all nine areas), and no measure of how strongly the items drive the voxels, of fit quality or of where the pRFs lie removes this. Part of it, though, comes from the transient width the two gains share: with both widths controlled it is +.30 [+.18, +.44].
2. The negative relation of dS with the target and the distractor gain (≈ −.22 within areas) survives every control and the exclusion of sustained-bound fits, shrinking to about −.18 with the widths controlled. It is not testable on the 81 fits with neither width on a bound. Fully independent halves have not been run.

## Answer on the fixed-width gains

The fixed-width dS is smaller because dS is the peak of the sustained field. The 45 fits whose sustained width ended at the upper bound (FWHM 18.8°, a nearly flat field) carry a large peak dS (median −6.2), which drops to −1.1 when the width is fixed at 4.7°; the re-solve reproduces the main estimate where the fitted width matches (fitted FWHM 4–5.5°: −2.3 vs −2.3; 1.2–3°: −7.8 vs −7.9 at 2°; `data/fixed_width_vs_main_by_fitted_width.tsv`). So the numbers at different widths are on different scales; update 19's "close to" the Fig. 5 values is wrong. Table S6c supports the sign ("less gain at the HP location at every width") and an unchanged target and distractor gain, not the size.

## Corrections to `prompt_writing_agent_gain_correlations.md` (earlier today)

- dS vs target across the nine area means: r = +.16, not +.17 (value .1646).
- The within-participant correlations "controlled for all four measures" (−.30 and −.36) and those with all five DN parameters have only two or three residual degrees of freedom (nine areas). Do not report them; report the within-area partial correlations (−.25 and −.26; DN parameters −.25 and −.23).
- Add to the wording on controls: the relation shrinks a little, to about −.18, when the fitted widths are controlled.
