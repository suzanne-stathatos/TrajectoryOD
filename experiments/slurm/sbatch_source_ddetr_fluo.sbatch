#!/bin/bash
#SBATCH --job-name=ddt-src-simplus
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#
# Train the Deformable DETR (ResNet-50) source model for the Fluo-N2DL-HeLa target: supervised
# training (main.py --mode single_domain of third_party/DDT) on Fluo-N2DH-SIM+.
#
#   sbatch sbatch_source_ddetr_fluo.sbatch
#
# Environment: DS_NAME, COCO_DIR, OUT, EPOCHS, LR_DROP, BATCH, PORT.
# The dataset 'ctc_simplus' is registered in datasets/coco_style_dataset.py of third_party/DDT.
# COCO_DIR holds annotations/train.json and images/{train,val}/<clip>/<i>.png.
# The deformable-attention op needs an Ampere or newer GPU.
for _p in "${SLURM_SUBMIT_DIR:-.}/paths.sh" "${SLURM_SUBMIT_DIR:-.}/../../paths.sh" "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"; do
    [ -f "$_p" ] && { source "$_p"; break; }   # site paths, set in paths.sh at the repository root
done
set -euo pipefail
BASE="${REMOTE_BASE}"
source ${HPC_HOME}/miniconda3/etc/profile.d/conda.sh
conda activate ${HPC_DDETR_ENV}
module load cuda/12.2.1-gcc-11.3.1-yfdtcdo 2>/dev/null || true
export HF_HOME="${HPC_GROUP_ROOT}/hf_cache"
export XDG_CACHE_HOME="${HPC_GROUP_ROOT}/cache"
export PIP_CACHE_DIR="${XDG_CACHE_HOME}/pip"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
export TORCH_HOME="${XDG_CACHE_HOME}/torch"
export CONDA_PKGS_DIRS="${HPC_GROUP_ROOT}/miniconda3/pkgs"
mkdir -p "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}" "${MPLCONFIGDIR}"
export NCCL_P2P_DISABLE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DS_NAME="${DS_NAME:-ctc_simplus}"
COCO_DIR="${COCO_DIR:-${BASE}/Data/CTC_COCO/Fluo-N2DH-SIM+}"
OUT="${OUT:-${BASE}/exps/ddt_source_ctc_simplus}"
EPOCHS="${EPOCHS:-50}"; LR_DROP="${LR_DROP:-40}"; BATCH="${BATCH:-2}"
PORT="${PORT:-$((26500 + RANDOM % 1000))}"
mkdir -p "$OUT"
cd "${BASE}/TrajectoryOD/third_party/DDT"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, MultiScaleDeformableAttention as M; print('MSDA OK', torch.__version__)" \
    || { echo "FATAL: MSDA not importable in ${HPC_DDETR_ENV}"; exit 90; }
[ -f "${COCO_DIR}/annotations/train.json" ] || { echo "FATAL: missing ${COCO_DIR}/annotations/train.json"; exit 3; }
torchrun --rdzv_endpoint "localhost:${PORT}" --nproc_per_node=1 \
    main.py \
    --backbone resnet50 \
    --num_encoder_layers 6 --num_decoder_layers 6 \
    --num_classes 1 \
    --dropout 0.1 \
    --data_root "$COCO_DIR" \
    --source_dataset "$DS_NAME" \
    --target_dataset "$DS_NAME" \
    --batch_size "$BATCH" --eval_batch_size "$BATCH" \
    --lr 2e-4 --lr_backbone 2e-5 --lr_linear_proj 2e-5 \
    --epoch "$EPOCHS" --epoch_lr_drop "$LR_DROP" \
    --mode single_domain \
    --output_dir "$OUT" \
    2>&1 | tee "${OUT}/train.log"
rc=${PIPESTATUS[0]}
echo "DDT_SOURCE_EXIT=$rc"; ls -la "$OUT" | head -20; exit "$rc"
