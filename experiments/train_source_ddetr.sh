#!/bin/bash
# =============================================================================
# Train a Deformable DETR (ResNet-50) source detector: the supervised stage 1 of
# the DDT code base, with the settings of configs/source_detectors/ddetr_<name>.yaml.
#
#   bash experiments/train_source_ddetr.sh cfc22            # source: kenai-train
#   bash experiments/train_source_ddetr.sh animaltrack      # source: official train split
#   bash experiments/train_source_ddetr.sh fluo_simplus     # source: Fluo-N2DH-SIM+
#   DRY_RUN=1 bash experiments/train_source_ddetr.sh cfc22  # print the command only
#
# Run it in the Deformable DETR environment, after third_party/setup_third_party.sh
# and setup/download_data.sh. OUT is the output folder (default
# ./runs/source_detectors/ddetr_<name>); model_best.pth in it is the source
# checkpoint to pass on as DDETR_CHECKPOINT.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -euo pipefail
NAME="${1:?usage: train_source_ddetr.sh cfc22|animaltrack|fluo_simplus}"
CFG="${REPO_ROOT}/configs/source_detectors/ddetr_${NAME}.yaml"
[ -f "$CFG" ] || { echo "no configuration $CFG"; exit 1; }
OUT="${OUT:-${REPO_ROOT}/runs/source_detectors/ddetr_${NAME}}"

ARGS=()   # every "key: value" line of the configuration becomes "--key value"
while IFS= read -r line; do
    line="${line%%#*}"
    [[ "$line" =~ ^([a-z_]+):[[:space:]]*([^[:space:]]+) ]] || continue
    ARGS+=("--${BASH_REMATCH[1]}" "$(eval echo "${BASH_REMATCH[2]}")")
done < "$CFG"

CMD=(torchrun --rdzv_endpoint "localhost:${PORT:-26500}" --nproc_per_node=1 main.py "${ARGS[@]}" --output_dir "$OUT")
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$OUT"
cd "${REPO_ROOT}/third_party/DDT"
"${CMD[@]}" 2>&1 | tee "${OUT}/train.log"
