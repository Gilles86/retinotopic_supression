#!/bin/bash -l
#SBATCH --job-name=dnbd_gain_levels
#SBATCH --account=hare.econ.uzh
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/logs/%x_%j.txt
# Three-level b/d vs gain models (12 fits: joint / no-gain b/d x 3 gains x with / without IPS). Submit from the repo root.
set -eo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1 MPLBACKEND=Agg
$HOME/data/conda/envs/bauer/bin/python -u -W ignore -m retsupp.visualize.paper.dn_params_vs_gains_bayes_levels
