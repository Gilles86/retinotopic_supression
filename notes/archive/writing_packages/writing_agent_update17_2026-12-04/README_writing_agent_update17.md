# Update 17 for the writing agent (4 Dec 2026)

Four items:

1. **The LP-split numbers change** (update 4, item 7): a fitting bug, now fixed and refitted. The manuscript sentence must be replaced.
2. **New supplementary analysis:** the DN constants b/d against the attentional gains (Tomas's question). Exploratory.
3. **Test-retest reliability of the gains.**
4. **Status only:** separate gain fields on the activation and normalization pools of the DN model. Nothing to write yet.

Nothing else changes. The main model, Figs. 3–6, S3 and S4, and every dS, target and distractor gain quoted so far stay as they are; the bug did not touch the main model.

## 1. LP split (next vs opposite): corrected numbers

**What happened.**
- The zero-sum fitting code treated the one extra shared term of a variant model (here δ = g_next − g_opp) also as a per-voxel parameter.
- The optimizer then spent its steps badly. Fits stopped early, though every accepted step lowered the error, so the old fits were valid but under-converged.
- The main model has no such term and is unaffected.
- **Fix and refit:** the code is fixed, and all 241 participant × area fits of `m6_TDS_dS_adjopp_zs` were refitted (SLURM 9193510, 9196391, 9223695). The per-run gain statistics (9223696) and the hierarchical model (9245954) were rerun on them.
- **Checks:**
  - The refits reach a lower error than the old fits in every cell checked.
  - The hierarchical model has no divergences, r-hat ≤ 1.01, and a predictive coverage of 93–96%.
  - SE calibration is 0.61–0.72 (0.67 expected).

**Numbers** (% of the drive; Student-t hierarchical model, mean [95% HDI], P = posterior probability of the sign; n = 28; old values from update 4 in brackets)

| Contrast | All areas | Early | Dorsal | Occipitotemporal |
|---|---|---|---|---|
| δ = next − opposite | +1.1 [−0.5, +2.8], P(>0) = .91 (old +1.0) | **+3.0 [+0.3, +5.7], P(>0) = .985** (old +2.3 [−0.5, +5.1]) | −1.9 [−5.0, +1.0], P(<0) = .89 | +1.2 [−0.8, +3.2], P(>0) = .88 |
| HP − next | **−3.5 [−5.9, −1.1], P = .997** (old −3.2) | **−6.1 [−9.4, −2.9], P > .999** | −0.3, P = .57 | **−3.1 [−5.9, −0.2], P = .986** |
| HP − opposite | **−1.7 [−2.8, −0.7], P = .998** (unchanged) | **−2.3 [−4.3, −0.5], P = .991** | −1.3 [−2.6, −0.0], P = .975 | **−1.5 [−2.6, −0.4], P = .995** |
| dS (HP − mean LP) | **−2.8 [−4.6, −1.0], P = .998** (old −2.6) | **−4.9 [−7.5, −2.4], P > .999** | −0.6, P = .67 | **−2.3 [−4.5, −0.2], P = .982** |

**Areas in the pooled model** (δ): V1 +4.2 [+0.4, +8.4] and V3 +4.4 [+0.2, +8.4] now exclude 0 (old +3.0 and +3.0, HDIs included 0). No other area does.

**On their own data** (each area without pooling over areas), no area shows a δ: V1 +2.4 [−4.6, +9.5], V3 +4.7 [−2.4, +11.4]. The HP contrasts on own data are as before: V3 HP − next −10.8 (P = .989), HP − opposite in V3, V3AB and hV4 (P ≥ .987), and now also dS in V3AB and hV4 (P ≥ .982).

**The plain medians still disagree with the hierarchical model on δ.**
- Early δ has a median of −1.6 (Wilcoxon p = .90); over all areas it is +0.0 (p = .70).
- The dorsal group is the only significant one, and it is negative: −4.3, p = .012, q = .036.
- In 37 of 241 δ cells the fit's own value differs from a least-squares re-solve (a gain on or near a bound), and some cells have very large and very uncertain values (for example one hV4 cell at −638 ± 143). The medians and the precision-weighted model treat those cells differently.

**Verdict.**
- **Gain at HP:** it is lower than at both kinds of LP location, as before and slightly more clearly (HP − next −3.5%, HP − opposite −1.7%).
- **Next vs opposite:** the hierarchical model now puts the early-visual gain *higher* next to HP than opposite it (+3.0%). This does not hold on each area's own data or in the medians, so it is not a robust finding.
- **What the paper can say:** no reliable gradient across the LP locations, and if anything a higher gain next to HP in early visual cortex. That is the opposite of a suppression gradient that spreads from HP. It agrees with the decoding, where intensity next to HP was if anything higher than opposite it (+0.68 ± 0.32%).

**Manuscript sentence.** Replace the update 4 sentence with:

> "A variant of the model with separate sustained gains next to and opposite the HP location, fitted in the same way, found no reliable difference between them over all areas (next minus opposite +1.1% of the drive, 95% HDI [−0.5, +2.8]); in early visual cortex the gain next to the HP location was if anything higher than opposite it (+3.0% [+0.3, +5.7]), although not in any single area analysed on its own. The gain at the HP location remained below both (HP − next −3.5% [−5.9, −1.1]; HP − opposite −1.7% [−2.8, −0.7])."

**Methods addition** (if the fitting procedure is described): no change in wording needed; the variant is still fitted jointly with every voxel's pRF free.

**Also affected, not yet refitted:** the DoG target-tilt variant (`m6_TDS_dS_dogkT_zs`, V1, "κ_T below 0 in 23 of 28") has the same bug. If that result is in the text, treat it as provisional.

Files: `data/adjopp_bayes.tsv`, `data/adjopp_own_data.tsv`, `data/adjopp_wilcoxon.tsv`, `data/adjopp_bayes_diagnostics.tsv`. Full outputs: `notes/data/adjopp_meta_zs_fix_2026-12-03/`. Old: `notes/data/adjopp_meta_zs_2026-11-25/`.

## 2. DN b/d and the attentional gains (new supplementary figure, exploratory)

**Question (Tomas):** do participants or areas with more "flexible" normalization, a larger ratio of the activation constant to the normalization constant (b/d) in the DN pRF model, show larger attentional gains?

**What was done.**
- **b/d:** the median over voxels of log b/d per participant × area, from the zero-sum joint DN gain-field fit. A second version comes from DN pRFs fitted without gain fields, so the gains cannot leak into b/d. Only the ratio is identified (a, b and d share one free scale).
- **Gains:** target, distractor and HP − LP gains from the zero-sum joint DoG fit (the main model).
- **Tests:**
  - Spearman correlations over all cells, over areas, and across participants within each area.
  - A hierarchical errors-in-variables model of the within-area slope, which uses the standard errors of both variables.
  - A three-level model with separate correlations between areas, between participants and between participant × area cells.

**Results.**
- **No robust relation within areas.**
  - The within-area correlation pooled over areas is target ρ = .05, distractor .09, HP − LP −.06 (all n.s.).
  - No single area survives Benjamini-Hochberg correction (smallest q = .18).
  - The errors-in-variables slopes (in robust SD) all have HDIs that include 0: target +0.14 [−0.05, +0.32], distractor +0.08 [−0.05, +0.23], HP − LP −0.04 [−0.16, +0.08].
  - With b/d from the fit without gain fields, the HP − LP slope is −0.09 [−0.21, +0.01], P(>0) = .04.
- **Between participants, the three-level model gives moderate correlations:**

  | Gain | b/d from the joint fit | b/d from the fit without gain fields |
  |---|---|---|
  | Target | +.21 [−.40, +.76] | **+.53 [+.06, +.95]** |
  | Distractor | +.48 [−.01, +.92] | **+.52 [+.08, +.88]** |
  | HP − LP | **−.58 [−1.00, −.14]** | **−.53 [−.91, −.09]** |

  So participants with a higher b/d have larger target and distractor gains and a more negative HP − LP gain. Without IPS the values are almost the same.
- **These participant-level correlations are fragile:**
  - Simple Spearman correlations of participant means are weak (target .09, distractor .22, HP − LP −.11; all p ≥ .26). So are those with b/d from training runs and gains from held-out runs (.12, .22, −.16; all p ≥ .25).
  - b/d also correlates with the number of voxels per participant (ρ = .43, p = .02).
  - The between-area level cannot be estimated with nine areas: in simulations the model did not recover it.
- **Comparison with Aqil et al. (2021, PNAS):** they found that b and d both decrease along the visual hierarchy. Here b and b/d decrease along the hierarchy, but d increases. The parameters cannot be compared one to one, because only ratios are identified and the stimulus differs.

**Suggested text** (Results or supplement; label as exploratory):

> "We asked whether the attentional gains were related to the normalization constants of the DN pRF model. Within areas, the ratio of the activation to the normalization constant (b/d) was not related to the target, distractor or HP-specific gains (Spearman ρ between −.06 and .09; hierarchical errors-in-variables slopes with 95% HDIs including zero; Fig. SX). A hierarchical model that separated levels suggested that participants with a higher overall b/d had larger target and distractor gains and a more negative HP-specific gain (between-participant correlations about .5 in absolute value), but simple correlations between participants were weak (|ρ| ≤ .22), so we do not interpret this further."

Figure: `figures/figS_dn_bd_vs_gains_n28.{pdf,png}`. Legend: `notes/figures/paper_2026-11/figS_dn_bd_vs_gains_n28.md` (use as is). Three-level table: `data/bd_vs_gains_three_level.tsv`.

## 3. Test-retest reliability of the gains

The gains were estimated on two halves of the data from the same fit (odd vs even runs, and session 1 vs session 2). The table gives the Spearman correlation between the halves, pooled within area (241 cells), with the Spearman-Brown estimate for the full data:

| Gain | Odd vs even runs | Full data (SB) | Session 1 vs 2 | Full data (SB) |
|---|---|---|---|---|
| Target | .74 [.64, .81] | .85 | .51 [.38, .64] | .67 |
| Distractor | .47 [.35, .58] | .64 | .33 [.19, .45] | .49 |
| HP − LP | .48 [.32, .62] | .65 | .38 [.24, .52] | .55 |

- **By area:** the target gain is most reliable from V3 to LO (odd vs even .83–.89), the distractor gain in V3AB, IPS and VO (.61–.81), and HP − LP in V3, hV4, VO and LO (.55–.79).
- **Between sessions** the gains are less stable than between interleaved runs.

**Suggested text:**

> "The gains were reliable across independent halves of the data (Spearman correlation between odd and even runs, pooled within areas: target .74, distractor .47, HP-specific .48), and less so across sessions (.51, .33 and .38)."

File: `data/gain_reliability.tsv`.

## 4. Status: gain fields on the activation and normalization pools (Reynolds & Heeger)

- **The model:** the DN model now has a variant in which a gain field can act differently on the activation pool (numerator) and the normalization pool (denominator). One tilt κ per participant × area: +1 puts the field on the activation pool only, −1 on the normalization pool only, and 0 is the current model.
- **The first recovery check passed.** In one participant × area (sub-03 V1) with a true tilt of 0, fits started at +1 and −1 returned to 0.
- **Running now:** the recovery of tilts of ±1 in four more participant × area cells (SLURM 9247595).
- **What comes next:** fits on the real data, and the held-out comparison against the current model, only if the tilt is recoverable.
- **Do not write anything on this yet.** If Tomas's question needs an answer now, the honest one is: "a model with separate gain fields on the activation and normalization pools is being tested for identifiability".
