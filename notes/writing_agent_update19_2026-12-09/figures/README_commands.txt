# Run from /Users/gdehol/git/retsupp with PYTHONPATH=. ; D=notes/data
# Fig. 4 (u19)
python -m retsupp.visualize.paper.fig4_model --zero-sum --u19 --name fig4_model_hp_blocks_zs_palA_u19
# Fig. 5 version A (reliable-fit widths) + panel d
~/mambaforge/envs/bauer/bin/python -m retsupp.visualize.paper.run_excluding --exclude 1 2 -- \
  retsupp.visualize.paper.fig5_gain_fields_v6 --layout v11 --split-d --zero-sum --area-own --trend \
  --map-areas V3 V3AB hV4 --fit-label "Gain-field model fits with DoG pRFs, zero-sum sustained field, pRFs and gain fields fitted jointly (Levenberg–Marquardt)" \
  --conditional-table $D/conditional_estimates_zs_lm_2026-11-13.tsv --slope-table $D/hierarchy_regression_zs_lm_2026-11-13_n28.tsv \
  --gain-table $D/gain_field_parameters_zs_lm_2026-11-13.tsv --widths-table $D/field_widths_reliable_zs_lm_2026-11-13_n28_widths_thr2.tsv \
  --bayes-dir $D/gain_meta_zs_dog_2026-11-25 --td-scatter $D/target_vs_distractor_u18_2026-12-09 \
  --suffix _u19_dog_panel_d
# Fig. 5 version B (posterior widths): same, plus
#   --sustained-width-table $D/field_width_stats_u18_2026-12-09/table_widths_u18.tsv --suffix _u19_dog_panel_d_postwidth
