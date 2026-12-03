#!/bin/bash -l
#SBATCH --job-name=recover_dn_pool
#SBATCH --account=hare.econ.uzh
#SBATCH --partition=lowprio
#SBATCH --output=/dev/null
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
# DN pool tilt recovery (retsupp.modeling.recover_dn_pool_field): 4 subjects x 4 ROIs x 9 scenarios = 144 tasks.
# idx 0..143: scenario = idx % 9, ROI = idx / 9 % 4, subject = idx / 36.
#   cd <checkout> && sbatch --array=4,7 retsupp/modeling/slurm_jobs/recover_dn_pool.sh   # canary
set -eo pipefail
SUBS=(3 8 13 23); ROIS=(V1 V3 V3AB hV4)
idx=${SLURM_ARRAY_TASK_ID:?}
scenario=$(( idx % 9 )); roi=${ROIS[$(( idx / 9 % 4 ))]}; subject=${SUBS[$(( idx / 36 ))]}
CODE_DIR="${CODE_DIR:-$(cd "${SLURM_SUBMIT_DIR}" && git rev-parse --show-toplevel)}"
mkdir -p "$HOME/logs"
exec >"$HOME/logs/recover_dn_pool_sub-$(printf %02d "$subject")_${roi}_s${scenario}_${SLURM_JOB_ID}.txt" 2>&1
echo "Host $(hostname) $(date) code $(git -C "$CODE_DIR" rev-parse --short HEAD)"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$CODE_DIR" PYTHONUNBUFFERED=1 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
export TMPDIR="/scratch/$USER/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$TMPDIR"
"$HOME/data/conda/envs/retsupp_cuda/bin/python" -u -m retsupp.modeling.recover_dn_pool_field "$subject" --roi "$roi" --scenario "$scenario"
echo "Finished $(date)"
