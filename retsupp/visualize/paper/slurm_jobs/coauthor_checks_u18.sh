#!/bin/bash -l
#SBATCH --job-name=u18_bayes
#SBATCH --account=hare.econ.uzh
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/logs/%x_%A_%a.txt
# Update 18 hierarchical models (PyMC/nutpie), one analysis per array task; submit from the repo root with --array=0-5.
#   6 fixed sustained widths (step 1, after fit_width_profiles --fixed-sus-fwhm)
#   0 field widths (step 1)   1 target vs distractor (step 2)   2-5 DN parameters vs gains (step 3)
set -eo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1 MPLBACKEND=Agg
export PYTENSOR_FLAGS=compiledir=/scratch/$USER/pt_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
PY="$HOME/data/conda/envs/bauer/bin/python -u -W ignore -m"
case "$SLURM_ARRAY_TASK_ID" in
0) $PY retsupp.visualize.paper.field_width_stats bayes --out notes/data/field_width_stats_u18_2026-12-09 ;;
1) $PY retsupp.visualize.paper.target_vs_distractor bayes ;;
2) $PY retsupp.visualize.paper.dn_bd_mixed bayes --source nogain --gains dog ;;
3) $PY retsupp.visualize.paper.dn_bd_mixed bayes --source nogain --gains dn ;;
4) $PY retsupp.visualize.paper.dn_bd_mixed bayes --source joint --gains dog ;;
5) $PY retsupp.visualize.paper.dn_bd_mixed bayes --source joint --gains dn ;;
6) $PY retsupp.visualize.paper.field_width_stats fixedsus --out notes/data/field_width_stats_u18_2026-12-09 \
       --root /shares/zne.uzh/gdehol/ds-retsupp/derivatives/field_widths_fixedsus_zs_lm_2026-12-09 ;;
7) $PY retsupp.visualize.paper.field_width_stats peak --out notes/data/field_width_stats_u18_2026-12-09 ;;
8) $PY retsupp.visualize.paper.aperture_checks collect && $PY retsupp.visualize.paper.aperture_checks bayes ;;
9) $PY retsupp.visualize.paper.field_width_stats contrasts --out notes/data/field_width_stats_u18_2026-12-09 ;;
esac
