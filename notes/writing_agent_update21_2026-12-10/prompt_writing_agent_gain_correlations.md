Follow-up for the writing agent (10 Dec 2026): how the HP-specific gain relates to the target and distractor gains

New analysis, nothing refitted. n = 28. Every number below is in
`notes/data/gain_correlations_2026-12-10/gain_correlations.tsv` (uncontrolled) or
`notes/data/gain_correlations_2026-12-10/gain_correlations_controlled.tsv` (with controls). Both are attached.
Code: `retsupp/visualize/paper/gain_correlations.py`.

What was done
- The three gains of the main joint fits (DoG pRFs, zero-sum sustained field) are dS (HP minus LP), the target gain and
  the distractor gain, per participant × area. Under the zero-sum constraint the HP gain is exactly 3/4 dS, so a
  correlation with dS is the correlation with the HP gain. A negative correlation with dS means "a larger target (or
  distractor) gain goes with less gain at HP".
- "Split half": one gain from the odd runs, the other from the even runs, and vice versa, averaged. The two
  estimates then have independent errors, so the correlation is not built in by the fit.
- Three levels:
  (1) across the nine area-level posterior means;
  (2) within areas, across participants (Spearman per area, mean in Fisher z, participant-bootstrap 95% CI);
  (3) within participants, across areas (Spearman per participant, median, bootstrap 95% CI, Wilcoxon p).
- Control for a participant- or cell-level "modulation size": the same split-half correlations as partial Spearman
  correlations. Per participant × area, each was controlled for the fitted item weight, the median pRF amplitude
  (bar response), their product (item response), and the median R² of the fit, one at a time and all four together.

Results (DoG pRFs, main model; split half unless said otherwise)

| | dS vs target | dS vs distractor |
|---|---|---|
| Across the nine area means (Pearson r, Fisher-z CI) | +.17 [−.56, +.75] | +.22 [−.52, +.77] |
| Within areas, across participants | −.23 [−.33, −.13], negative in 8 of 9 areas | −.22 [−.34, −.11], 8 of 9 |
| Same, controlled for all four measures | −.25 [−.38, −.14], 8 of 9 | −.26 [−.38, −.13], 9 of 9 |
| Within participants, across areas | −.22 [−.38, −.04], 19 of 28 negative, p = .007 | −.22 [−.33, −.07], 21 of 28, p = .002 |
| Same, controlled for all four measures | −.30 [−.55, −.17], 22 of 28, p = .003 | −.36 [−.57, −.21], 21 of 28, p < .001 |

With DN pRFs:
- dS vs distractor: within areas −.28 [−.38, −.17], 9 of 9 areas; −.29 controlled.
- dS vs target: not credible, −.12 [−.26, +.01] within areas and +.02 within participants.

For reference, target vs distractor: +.47 within areas and +.51 within participants (already in Fig. 5d).

How to read it
- **No relation across areas.** Areas with large transient gains (hV4, VO) do not have a more negative dS.
- **A modest negative relation across participants and across areas within a participant.** Where the target or
  distractor gain is larger, the gain at the HP location is lower. Split half rules out shared estimation error.
- **Not explained by a general "modulation size".** The relation does not shrink, and if anything grows, when item
  weight, bar-response amplitude, item response or fit quality are controlled. These measures are themselves nearly
  unrelated to the gains (|ρ| ≤ .16 within areas), and the within-participant correlation by construction cannot come
  from a factor that is constant within a participant.
- **What remains open.**
  - A latent per-participant attention factor that we did not measure could still drive both.
  - The relation is small (ρ ≈ −.2 to −.3) and attenuated by the modest split-half reliability of dS (.48, update 17).
  - With DN pRFs it holds for the distractor but not the target gain.
  - Present as exploratory, not as evidence that capture causes suppression.

Suggested wording (Results, after the target–distractor relation of Fig. 5d, or in the Discussion):
"The HP-specific gain went with the transient gains as well: participants, and areas within a participant, with larger
target or distractor gains had less gain at the HP location (Spearman ρ between −.22 and −.23, target and HP gains
estimated from independent halves of the runs; negative in 8 of 9 areas). This was not explained by how strongly the
items drove the voxels, by the amplitude of the bar response or by the quality of the pRF fits (partial ρ −.25 to −.36),
and there was no such relation across areas (r = .17 and .22). With divisive-normalization pRFs the relation held for the
distractor gain (ρ = −.28) but not for the target gain (−.12, 95% CI including zero)."

Methods sentence:
"Correlations between gains used split halves: one gain estimated from the odd runs and the other from the even runs,
and vice versa, averaged, so that their estimation errors were independent. Correlations within areas were averaged
over areas in Fisher z with participant-bootstrap confidence intervals; correlations within participants (over the nine
areas) were summarised by their median and tested with a Wilcoxon signed-rank test. Partial correlations controlled for
the fitted item weight, the median pRF amplitude, their product, and the median R² of the fit, per participant and area."

Please do not call these tests pre-specified. If a figure is wanted, it would be a supplementary scatter like Fig. 5d
(dS against target and dS against distractor, participants within area); ask and I will make it.

Addendum: control for the DN normalization parameters
File: `notes/data/gain_correlations_2026-12-10/gain_correlations_dn_controlled.tsv` (attached).

The same split-half correlations were repeated as partial correlations controlling, per participant × area, for the DN pRF
parameters (log10 medians over voxels: b, d, b/d, b/a, d/a and pRF size). These come from the DN pRF fit without gain
fields, which is independent of the gain estimates; the DN parameters of the joint DN gain-field fit give the same picture.

| Within areas, across participants | dS vs target (DoG) | dS vs distractor (DoG) | dS vs distractor (DN gains) |
|---|---|---|---|
| No control | −.23 [−.33, −.13] | −.22 [−.33, −.11] | −.28 [−.38, −.17] |
| b/d | −.21 [−.32, −.11] | −.21 [−.33, −.10] | −.27 [−.37, −.17] |
| b and d | −.23 [−.33, −.10] | −.21 [−.32, −.09] | −.26 [−.37, −.16] |
| b, d, b/a, d/a, size | −.25 [−.37, −.12] | −.23 [−.36, −.12] | −.25 [−.38, −.13] |

Within participants (across the nine areas), controlling for b/d gives −.30 (target, p < .001) and −.28 (distractor,
p < .001). With all five DN parameters controlled the within-participant estimates become unstable: nine areas, five
covariates, three degrees of freedom left. Do not report those; report the within-area rows.

The relation therefore does not come from how strongly a participant's or area's voxels are normalized. Suggested
addition to the paragraph above: "…, nor by the normalization parameters of the DN pRF model (partial ρ −.21 to −.25)."
