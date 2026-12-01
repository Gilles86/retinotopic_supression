#!/bin/bash -l
#SBATCH --job-name=recover_gradients
#SBATCH --account=hare.econ.uzh
#SBATCH --partition=lowprio
#SBATCH --output=/dev/null
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# Recovery of the hierarchy gradients (retsupp.modeling.recover_gradients), one subject x ROI per task:
# task index -> subject = 3 + idx / 9, ROI = ROIS[idx % 9] (idx = 0 .. 251).
#   cd ~/retsupp_dogkT && SCENARIO=linear sbatch --array=0 retsupp/modeling/slurm_jobs/recover_gradients.sh   # canary
set -eo pipefail
ROIS=(V1 V2 V3 V3AB hV4 LO TO VO IPS)
idx=${SLURM_ARRAY_TASK_ID:?}
subject=$(( 3 + idx / 9 ))
roi=${ROIS[$(( idx % 9 ))]}
SCENARIO=${SCENARIO:?set SCENARIO=linear or css}
CODE_DIR="${CODE_DIR:-$(cd "${SLURM_SUBMIT_DIR}" && git rev-parse --show-toplevel)}"
mkdir -p "$HOME/logs"
exec >"$HOME/logs/recover_gradients_${SCENARIO}_sub-$(printf %02d "$subject")_${roi}_${SLURM_JOB_ID}.txt" 2>&1
echo "Host $(hostname) sub-${subject} ${roi} ${SCENARIO} $(date) code $(git -C "$CODE_DIR" rev-parse --short HEAD)"
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$CODE_DIR" PYTHONUNBUFFERED=1 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
export TMPDIR="/scratch/$USER/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$TMPDIR"
"$HOME/data/conda/envs/retsupp_cuda/bin/python" -u -m retsupp.modeling.recover_gradients "$subject" --rois "$roi" --scenario "$SCENARIO"
echo "Finished $(date)"
