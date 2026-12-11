# Reproducing the retsupp paper

Paper result → code map for the n = 28 manuscript (sub-01 and sub-02 left out). **Current state: writing-agent
updates 20–22** (`notes/writing_agent_update2{0,1,2}_2026-12-10/`): their READMEs and `numbers_for_main_text.txt` (update
20) name the source table and column of every number; the figures there are the manuscript versions. Earlier packages
are in `notes/archive/writing_packages/`, earlier working notes in `notes/archive/notes_2026-11/`, code the paper does not
need in `archive/paper_cleanup_2026-11-12/` and `archive/paper_cleanup_2026-12-11/`. Data tables that no current script
or figure uses were moved out of the repository to `/data/ds-retsupp/derivatives/notes_data_archive_2026-12-11/` (manifest
there; tracked ones remain in git history).

**Main model:** the zero-sum joint gain-field fit with DoG pRFs, `m5_TDS_dS_zs` (sustained field with g_HP + 3·g_LP = 0,
dS = g_HP − g_LP; target gain; one distractor gain), pRFs, HRF per area, widths, item weight and gains fitted together by
Levenberg–Marquardt (`retsupp/modeling/fit_cv_ladder_nested.py`, notes `notes/archive/notes_2026-11/zero_sum_refit_2026-11-13.md`).
Root `derivatives/af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm` (view root `..._zs_lm_ref`, whose
`m7_full` points at `m5_TDS_dS_zs`); Gaussian and DN versions under `..._gauss_reliable_roihrf_zs_lm` and
`..._dn_reliable_roihrf_zs_lm`. Gain table `notes/data/gain_field_parameters_zs_lm_2026-11-13.tsv`.

| Result | Code | Output |
|---|---|---|
| Per participant × area gains, jackknife SEs, split halves | `retsupp/modeling/fit_width_profiles.py` (per-run statistics) → `retsupp/visualize/paper/gain_meta_zs.py` | `notes/data/gain_meta_zs_{dog,dn}_2026-11-2*/estimates.tsv` |
| Hierarchical model of the gains (Student-t; pathways fixed, areas and participants random) | `gain_meta_zs.py` with `trialwise_meta_bayes.py` | `.../bayes.tsv` |
| Sustained and transient widths, bound treatments, pathway contrasts, fixed-width sensitivity | `retsupp/visualize/paper/field_width_stats.py` (`collect`, `bayes`, `fixedsus`, `peak`, `contrasts`) | `notes/data/field_width_stats_u18_2026-12-09/` |
| Aperture checks | `retsupp/modeling/per_voxel_gain_stats.py`, `retsupp/visualize/paper/aperture_checks.py` | `notes/data/aperture_checks_u19_2026-12-09/` |
| Target vs distractor gain | `retsupp/visualize/paper/target_vs_distractor.py` | `notes/data/target_vs_distractor_u18_2026-12-09/` |
| Relations between the gains, controls (seed 0, 2000 resamples) | `retsupp/visualize/paper/gain_correlations.py` (`main`, `controls`, `dn`, `checks`) | `notes/data/gain_correlations_2026-12-10/` |
| Distractor gain at HP vs LP (Fig. S10) | `retsupp/visualize/paper/dD_meta_zs.py`, `figS_dD_joint.py` | `notes/data/dD_meta_zs_2026-11-25/` |
| Fig. 2 (sub-03, neuropythy colours, R² from .15) | maps: `retsupp/visualize/pycortex/render_fig3_flat.py --angle-palette neuropythy --r2-ramp .15 .20`; figure: `fig2_prf_fits.py --subject 3 --angle-palette neuropythy --r2-ramp .15 .20` | `notes/figures/fig2_maps_neuropythy_r215/`, `notes/figures/paper_2026-11/fig2_prf_fits_n28_palA_neuropythy_sub-03_r215` |
| Fig. 5, versions 1 and 2 | `fig5_gain_fields_v6.py --layout v11 ... --b-title-axes [--td-scatter ... --td-single]` (full command in update 21, §1) | `notes/figures/paper_2026-11/fig5_gain_fields_v11_abc_u21_version{1,2}_bayes` |
| Fig. S relations between the gains | `retsupp/visualize/paper/gain_relations.py` | `figS_gain_relations_u21_n28` |
| Fig. S16a (sub-03 maps) | `retsupp/visualize/pycortex/polar_angle_candidates.py participant 3 --neuropythy` | `figS_prf_maps_sub-03_2026-12-09_neuropythy_r215` |
| Packaging (180 mm, 300 dpi) | `notes/writing_agent_update2{0,1,2}_2026-12-10/build_package.py` | the packages |

The pipeline and figure tables below date from mid-November; rows naming the polished (non-zero-sum) reference fit or
`regenerate_reference.sh` describe earlier versions.

Data: BIDS dataset `ds-retsupp` (cluster `/shares/zne.uzh/gdehol/ds-retsupp`, local `/data/ds-retsupp`). Data access
goes through `retsupp/utils/data.py` (`Subject`). Cluster scripts: account `hare.econ.uzh`, submit as
`VAR=x sbatch ...` (no `--export` lists). Environments: `retsupp_cuda` (cluster), `retsupp` (local),
`bauer` (Bayesian RT models), `pycortex2` (cortical renders).

## Pipeline, in order

| Stage | Code | SLURM |
|---|---|---|
| DICOM → BIDS | `retsupp/prepare/convert_raw_mri_data.py` (+ `fix_sub_01_ses-2_mp2rage.ipynb`, sub-24 T1w fix: `retsupp/notebooks/fix_t1w_sub24.py`) | — |
| NORDIC denoising | `retsupp/nordic/run_nordic.m` | `retsupp/nordic/submit_nordic_job.sh` |
| fMRIPrep 25.2.3 | `retsupp/cluster_preproc/fmriprep.sh` | same |
| Confound cleaning, mean time series | `retsupp/preprocess/clean.py`, `mean_ts.py` | `retsupp/preprocess/preprocess_subject.slurm` |
| Visual areas (neuropythy) | `retsupp/neuropythy/register_retinotopy.py` | `retsupp/neuropythy/slurm_jobs/register_retinotopy.sh` |
| pRF fits (DoG, Gaussian, DN) with a joint HRF per subject × area, CV folds | `retsupp/modeling/cv/fit_prf_cv_roi_hrf_joint.py` | `retsupp/modeling/cv/slurm_jobs/fit_prf_cv_roi_hrf_joint.sh` |
| HRF table per subject × area | `retsupp/modeling/cv/build_roi_hrf_table.py`, `retsupp/modeling/roi_hrf.py` | — |
| Reliable voxels (cross-run reliability) | `retsupp/modeling/cv/prf_cv_reliability.py` | `retsupp/modeling/cv/slurm_jobs/prf_cv_reliability.sh` |
| Gain-field model ladder (m00 … m7, m8 variants; DoG / Gaussian / DN) | `retsupp/modeling/fit_cv_ladder_nested.py` (models in `fit_af_prf_cv_v2.py`, `gauss_attention_field.py`, `dn_attention_field.py`, `dog_centre_surround_field.py`, `dn_baseline_field.py`) | `retsupp/modeling/slurm_jobs/fit_cv_ladder_nested.sh` |
| Gain parameters per fit | `retsupp/visualize/paper/collect_gain_parameters.py` (`--base-table`: replace the refitted models in an earlier table) | — |
| pRFs refitted together with the gain fields (alternating polish) | `retsupp/modeling/fit_cv_ladder_nested.py --polish-method alt`; comparison `collect_polished_fits.py`, `compare_polished_fits.py` | `retsupp/modeling/slurm_jobs/fit_cv_ladder_nested.sh` |
| Field widths among fits with a reliable gain | `retsupp/modeling/fit_width_profiles.py`, `retsupp/visualize/paper/field_widths_reliable.py` | `retsupp/modeling/slurm_jobs/fit_width_profiles.sh` (`OVERLAY_ROOT`, `OUTPUT_SUBDIR`) |
| Key numbers of one reference fit | `retsupp/visualize/paper/reference_numbers.py` (driver `regenerate_reference.sh`) | — |
| Terms estimated alone and leave-one-subject-out | `retsupp/modeling/fit_fixed_group_mechanisms.py`, `loso_fixed_group_exact.py`, `loso_fixed_group_compare.py` | `retsupp/modeling/slurm_jobs/fit_fixed_group_mechanisms.sh` |
| Trial-wise gains (BOLD-level modulators, jackknife SEs) | `retsupp/modeling/fit_trialwise_af_gains.py`, `retsupp/visualize/paper/analyze_trialwise_af_gains.py` | `retsupp/modeling/slurm_jobs/fit_trialwise_af_gains.sh` |
| Hierarchical meta-analysis of the trial-wise effects | `retsupp/visualize/paper/trialwise_meta_bayes.py` | local |
| Decoding (bar stimulus, held-out runs) | `retsupp/decode/decode_final.py`, `retsupp/visualize/paper/fig6_collect.py`, `group_decoded_frames.py` | `retsupp/decode/slurm_jobs/decode_final.sh` |
| Decoder simulation | `retsupp/decode/simulate_decode.py`, `collect_simulate_decode.py` | `retsupp/decode/slurm_jobs/simulate_decode.sh` |
| Fig. 6 prediction of the fitted gain-field model (model − gains at 0, decoded as the data) | `retsupp/decode/simulate_decode.py --mode fitted`, `collect_simulate_decode.py --fitted` (→ `notes/data/decode_simfit_*`), `fig6_decoding.py --prediction decode_simfit` | `retsupp/decode/slurm_jobs/simulate_decode_fitted.sh` |
| Item-location responses (Fig. 3) | `retsupp/visualize/paper/export_location_timeseries.py`, `deconvolve_location_responses.py`, `deconvolve_bar_items.py` | `retsupp/visualize/paper/slurm_jobs/export_location_timeseries.sh`, `deconvolve_location_responses.sh` |
| Model predictions through the Fig. 3 pipeline | `retsupp/visualize/paper/predict_location_timeseries_kappa.py`, `predict_location_timeseries_terms.py` | `retsupp/visualize/paper/slurm_jobs/predict_location_timeseries_*.sh` |
| Leaving out sub-01, sub-02 | `retsupp/visualize/paper/run_excluding.py` (`--exclude 1 2 -- <figure module>`), `sensitivity_excl_subjects.py`, `n28_extra_numbers.py` | — |
| Backup to the department share | `retsupp/prepare/backup_to_gecon.py` | `retsupp/prepare/slurm_jobs_backup_to_gecon.sh` |

## Figures and tables (package `figures/`)

All figure scripts are in `retsupp/visualize/paper/` and use `paper_style.py`. The `_n28` versions were rendered with
`python -m retsupp.visualize.paper.run_excluding --exclude 1 2 -- retsupp.visualize.paper.<script> ...`; scripts with
an `--exclude-subjects` option take `--exclude-subjects 1 2` directly.

| Figure | Script |
|---|---|
| Fig. 1 paradigm and behaviour (`fig1_paradigm_behaviour_v4_n28`), `figS_priming_rt_v4_n28` | `fig1_paradigm_behaviour_v4.py --exclude-subjects 1 2 --suffix _n28` (trials from `retsupp/visualize/vss2026/plot_rt_talk.py`) |
| Fig. 2 pRF fits | `fig2_prf_fits.py` (flat maps rendered by `retsupp/visualize/pycortex/render_fig3_flat.py` into `notes/figures/fig1_r2low/`) |
| Fig. 3 item locations, `tableS_item_locations_n28` | `fig3_item_locations.py` |
| Fig. 4 model | `fig4_model.py` |
| Fig. 5 v11 (`fig5_gain_fields_v11_n28`), `figS_gain_field_map_search_v3_n28` (reference fit, update 8) | `fig5_gain_fields_v6.py --layout v11` via `regenerate_reference.sh local` |
| `table_parameters_2026-11_polished_2026-11-12_n28`, `figS_gain_vs_prf_size_polished_2026-11-12_n28`, `figS_pooled_dS_dD_polished_2026-11-12_n28` (update 8) | `fig5_gain_fields.py --final --percent --outputs hierarchy pooled` via `regenerate_reference.sh local` (hierarchy: `hierarchy_regression.py`) |
| `figS_field_widths_v3_n28` (update 8) | `figS_field_widths_v2.py --legend auto` via `regenerate_reference.sh local` |
| Earlier Fig. 5 versions, `table_parameters_2026-11_n28`, `figS_field_widths`, `figS_gain_fields_dn`, `figS_gain_fields_gauss`, `figS_loso_per_roi`, `tableS_loso` (pRFs held fixed) | `fig5_gain_fields.py`, `fig5_gain_fields_v6.py --layout v10` (LOSO tables: `fig3_collect_loso.py`, `table1_ladder.py`; hierarchy: `hierarchy_regression.py`) |
| Fig. 6 decoding (`fig6_decoding_v10_n28`: `plot --v10 --supp-suffix _v10_n28 --ecc-name figS_decoding_eccentricity_n28`, also writes `figS_decoding_hp_per_area_v10_n28` and `figS_decoding_eccentricity_n28`; v9: `--v3 --sweep --prediction decode_simfit --pathways areas --sweep-opposite`), `figS_bar_crossing_response`, `figS_decoding_all_rois(_examples)`, `figS_decoding_canonical`, `figS_decoding_hp_per_area` | `fig6_decoding.py` |
| `figS_decoding_prf_models` | `compare_decoding_prf_models.py` |
| `figS_decoded_bars_per_roi`, `figS_decoded_bars_rotated` | `figS_decoded_bars.py` |
| `figS_decoding_sweep_per_area_n28` (Fig. 6c readouts per area) | `fig6_decoding.py plot_sweep_per_area` (inputs: `figS_decoded_bars.py collect_per_roi --n-bins 7 --exclude-subjects 1 2` → `decoded_bars_segments_jointhrf_outline_b7_2026-11.tsv`; `decoding_maps_jointhrf_2026-11.npz`; model: `collect_simulate_decode.py --fitted --segments`) |
| `figS_decoding_voxel_selection_n28` (Fig. 6 under looser voxel selections r > 0.2 / r > 0.1 with a circular-shift null, per fold on training runs; decoders on pooled area sets; note `notes/archive/notes_2026-11/decoding_voxel_selection_robustness_2026-11-12.md`) | `figS_decoding_voxel_selection.py --exclude-subjects 1 2` (inputs: `retsupp/modeling/cv/voxel_reliability_null.py --folds` → `decode_final.py --selection relnull --min-r R` / `--rois mid high dorsal occtemp --out-suffix _pooled` via `retsupp/decode/slurm_jobs/decode_final_relnull.sh`; `fig6_decoding.py collect` + `fig6_collect.py` + `figS_decoded_bars.py collect_condition --decoder outline` with `--source jointhrf_relnull_r0.2`, `jointhrf_relnull_r0.1`, `jointhrf_pooled`, `jointhrf_relnull_r0.2_pooled`) |
| `figS_decode_simulation` | `figS_decode_simulation.py` |
| Fig. 7 gains and behaviour | `fig7_compact.py --compact` (input: `trialwise_meta_bayes.py` output) |
| `figS_dn_gain_locus`, `figS_dn_params_by_hp` | `figS_dn_gain_locus.py`, `figS_dn_params_by_hp.py` |
| `figS_dog_kappa` | `figS_dog_kappa.py --exclude-subjects 1 2` |
| `tableS_sensitivity_n30` | `sensitivity_excl_subjects.py` |
| Richter et al. comparison, discussion checks | `richter_followup.py`, `discussion_checks.py`, `kappa_neighbour_summary.py` |
