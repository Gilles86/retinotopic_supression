#!/bin/bash -l
#SBATCH --job-name=loc_bar_cv
#SBATCH --account=hare.econ.uzh
#SBATCH --partition=standard
#SBATCH --output=/dev/null
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
# Cross-validated bar prediction for the item-location series (export_location_bar_cv.py), one subject per task.
#   cd ~/retsupp_dogkT && sbatch --array=3-30 retsupp/visualize/paper/slurm_jobs/export_location_bar_cv.sh
set -eo pipefail
subject=${SLURM_ARRAY_TASK_ID:?submit with --array}
CODE_DIR="${CODE_DIR:-$(cd "${SLURM_SUBMIT_DIR}" && git rev-parse --show-toplevel)}"
mkdir -p "$HOME/logs"
exec >"$HOME/logs/loc_bar_cv_sub-${subject}_${SLURM_JOB_ID}.txt" 2>&1
echo "Host $(hostname) sub-${subject} $(date) code $(git -C "$CODE_DIR" rev-parse --short HEAD)"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$CODE_DIR" PYTHONUNBUFFERED=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export TMPDIR="/scratch/$USER/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$TMPDIR"
"$HOME/data/conda/envs/retsupp_cuda/bin/python" -m retsupp.visualize.paper.export_location_bar_cv "$subject" ${EXTRA_ARGS:-}
echo "Finished $(date)"
