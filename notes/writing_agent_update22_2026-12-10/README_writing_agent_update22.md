# Writing-agent update 22 (10 Dec 2026): three closing items

**Item 3, one line:** Yes. In Supplementary Fig. S10 the distractor gains at HP and at LP are estimated together with the zero-sum sustained field (dS) and the target gain, by a least-squares re-solve around the main joint fit, with the pRFs, widths and item weight held at that fit. Panel b compares the zero-sum model with dS, with versus without dD. Scripts: `retsupp/visualize/paper/dD_meta_zs.py` (estimates, hierarchical model) and `retsupp/visualize/paper/figS_dD_joint.py` (figure). Outputs: `notes/data/dD_meta_zs_2026-11-25/` (`estimates.tsv`, `bayes.tsv`, `wilcoxon.tsv`), held-out `notes/data/hp_terms_heldout_stats_zs_lm_2026-11-16.tsv`, figure `notes/figures/paper_2026-11/figS_dD_joint_zs_n28_palA.{pdf,png,md}`. One nuance for the wording: this is not a full refit of the main model with dD added and the pRFs free; it is the gains re-solved jointly with the rest held fixed. "On top of the sustained field" is correct.

Rules as before: n = 28, paths relative to the repository root (branch `paper-plan-2026-11`), copies of the source tables in `data/`.

## 1. Fig. S16a, colours

`figures/FigS16a_prf_maps_sub-03_neuropythy_R2-15.{pdf,png,md}`. The sub-03 maps re-rendered in the colours of Fig. 2a:
- eccentricity and polar angle are the same maps as Fig. 2a (neuropythy's symmetric polar-angle colours; colour fades in from R² = .15 to .20; up to 5° eccentricity);
- the bottom-middle polar-angle panel uses the same colours, shown where R² ≥ .15 (it was a constant-lightness wheel at R² ≥ .10);
- the polar-angle key is the neuropythy key.

Visual areas, R², the eccentricity key and the layout are unchanged. Same size as before (180 × 114.8 mm; PNG 2126 × 1356 px, 300 dpi). The legend text was changed only where it described the colours and the threshold. Code: `retsupp/visualize/pycortex/polar_angle_candidates.py participant 3 --neuropythy`; source `notes/figures/paper_2026-11/figS_prf_maps_sub-03_2026-12-09_neuropythy_r215`.

## 2. Bootstrap intervals, one seed

Every bootstrap interval in `retsupp/visualize/paper/gain_correlations.py` now uses a fresh generator with **seed 0** and **2000 resamples**, both for the participant bootstrap of the within-area correlations and for the bootstrap of the within-participant medians. Before, the tables and the legends drew from one shared random stream, with 1000 or 2000 resamples, so their intervals differed.

Re-run: all four tables in `notes/data/gain_correlations_2026-12-10/` (`gain_correlations.tsv`, `gain_correlations_controlled.tsv`, `gain_correlations_dn_controlled.tsv`, `gain_correlations_checks_u21.tsv`). Returned here: `tables/Table_u21_dS_vs_target`, `tables/Table_u21_dS_vs_distractor`, `tables/Table_u21_target_vs_distractor` (and the unchanged `Table_u21_across_areas`). Also `figures/FigS_relations_between_the_gains` and `figures/Fig5_version2_panels_a-d` (panel d prints the interval), re-rendered with the new intervals.

The uncontrolled within-area values now match between tables and legends:

| Pair | Within areas, across participants | Within participants, across areas |
|---|---|---|
| Target vs distractor | +.47 [+.36, +.58] | +.51 [+.26, +.65], p < .001 |
| dS vs target | −.23 [−.33, −.14] | −.23 [−.35, −.07], p = .005 |
| dS vs distractor | −.22 [−.34, −.10] | −.21 [−.33, −.07], p = .003 |

**Point estimates.**
- **Within areas: no point estimate changed** (only intervals).
- **Within participants: some point estimates changed.** This is not because of the seed but because one rule is now used everywhere: a participant enters if at least five of the nine areas have estimates. The check tables had used at least seven (27 participants), the legends at least five (28). With one rule, the check-table values become (old → new):
  - dS vs target, no control −.22 → −.23; with the sustained width −.19 → −.22; both widths −.17 → −.18;
  - dS vs distractor, no control −.22 → −.21; transient width −.27 → −.26; both widths −.37 → −.37 (−.374 → −.365);
  - target vs distractor, no control +.52 → +.51; item weight +.53 → +.52; **pRF amplitude +.55 → +.45**; item response +.56 → +.51; R² +.56 → +.53; outside-aperture share +.44 → +.44; both widths +.32 → +.32 (+.324 → +.315);
  - DN-parameter controls (DoG gains, DN fit without gains): dS vs target with b/d −.30 → −.32, with b and d −.35 → −.37; dS vs distractor with b/d −.28 → −.27, with b and d −.33 → −.30.
  - The values in `gain_correlations.tsv`, used by the legends, did not change.

None of these changes the reading of update 21.

## Not done

Fully independent halves (update 21, item 3c): not run, as asked.
