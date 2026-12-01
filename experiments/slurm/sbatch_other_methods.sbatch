#!/bin/bash
#SBATCH --job-name=ddetr-samebb-ds
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=36:00:00
#SBATCH --output=%x-%j.out
#
# One other published method on the shared Deformable DETR source (third_party/DDT/run_samebb.sh),
# which picks the dataset paths from DATASET.
#
#   sbatch --export=ALL,DATASET=animaltrack,MODE=mic,RECIPE=native sbatch_other_methods.sbatch
#
# Environment: DATASET (cfc22 | animaltrack | ctc_hela), MODE (cgsa | cgsa_emafix | wsco | mic | at |
#   at_sf | ddt | titan), RECIPE (native | cal), COUNT=1 to add TRACE's count term (with COUNT_WEIGHT,
#   COUNT_WINDOW, COUNT_WARMUP; see experiments/count_loss_other_methods), EVAL_EVERY, OUT_ROOT.
# The deformable-attention op needs an Ampere or newer GPU.
for _p in "${SLURM_SUBMIT_DIR:-.}/paths.sh" "${SLURM_SUBMIT_DIR:-.}/../../paths.sh" "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"; do
    [ -f "$_p" ] && { source "$_p"; break; }   # site paths, set in paths.sh at the repository root
done
set -euo pipefail
BASE="${REMOTE_BASE}"

source ${HPC_HOME}/miniconda3/etc/profile.d/conda.sh
conda activate ${HPC_DDETR_ENV}
module load cuda/12.2.1-gcc-11.3.1-yfdtcdo 2>/dev/null || true

# Keep caches off the cluster home directory.
export HF_HOME="${HPC_GROUP_ROOT}/hf_cache"
export XDG_CACHE_HOME="${HPC_GROUP_ROOT}/cache"
export PIP_CACHE_DIR="${XDG_CACHE_HOME}/pip"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
export YOLO_CONFIG_DIR="${XDG_CACHE_HOME}/ultralytics"
export TORCH_HOME="${XDG_CACHE_HOME}/torch"
export CONDA_PKGS_DIRS="${HPC_GROUP_ROOT}/miniconda3/pkgs"
mkdir -p "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}" "${MPLCONFIGDIR}" "${YOLO_CONFIG_DIR}"
export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export MODE="${MODE:?set MODE (see header)}"
export DATASET="${DATASET:?set DATASET=cfc22|animaltrack|ctc_hela}"
export RECIPE="${RECIPE:-native}"
# COUNT=1 adds TRACE's count term to the method. The output folder becomes <mode>[_cal]_count.
export COUNT="${COUNT:-0}" COUNT_WEIGHT="${COUNT_WEIGHT:-5.0}" COUNT_WINDOW="${COUNT_WINDOW:-100}" COUNT_WARMUP="${COUNT_WARMUP:-10}"
export BASE REPO="${BASE}/TrajectoryOD" PY="python" NUM_WORKERS=8 EVAL_EVERY="${EVAL_EVERY:-1}"
export OUT_ROOT="${OUT_ROOT:-${BASE}/exps/ddetr_samebb_${DATASET}}"
mkdir -p "$OUT_ROOT"

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, MultiScaleDeformableAttention as M; print('MSDA OK', M.__file__, torch.__version__)" \
    || { echo "FATAL: MSDA not importable in ${HPC_DDETR_ENV}"; exit 90; }
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

cd "${REPO}/third_party/DDT"
bash run_samebb.sh
CODE=$?
echo "SAMEBB_${DATASET}_${MODE}_${RECIPE}_EXIT=$CODE (COUNT=$COUNT)"
