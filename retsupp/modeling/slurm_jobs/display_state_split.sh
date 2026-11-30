#!/bin/bash -l
#SBATCH --job-name=display_split
#SBATCH --account=hare.econ.uzh
#SBATCH --partition=standard
#SBATCH --output=/dev/null
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:45:00
# Display-state split of the bar regressors and the sustained gain (retsupp.modeling.display_state_split), one subject
# per task, nine ROIs.
#   cd ~/retsupp_dogkT && sbatch --array=3 retsupp/modeling/slurm_jobs/display_state_split.sh       # canary
set -eo pipefail
subject=${SLURM_ARRAY_TASK_ID:?submit with --array}
CODE_DIR="${CODE_DIR:-$(cd "${SLURM_SUBMIT_DIR}" && git rev-parse --show-toplevel)}"
mkdir -p "$HOME/logs"
exec >"$HOME/logs/display_split_sub-$(printf %02d "$subject")_${SLURM_JOB_ID}.txt" 2>&1
echo "Host $(hostname) sub-${subject} $(date) code $(git -C "$CODE_DIR" rev-parse --short HEAD)"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$CODE_DIR" PYTHONUNBUFFERED=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export TMPDIR="/scratch/$USER/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$TMPDIR"
"$HOME/data/conda/envs/retsupp_cuda/bin/python" -u -m retsupp.modeling.display_state_split "$subject" ${EXTRA_ARGS:-}
echo "Finished $(date)"
