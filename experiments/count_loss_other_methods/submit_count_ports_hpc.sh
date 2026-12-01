#!/bin/bash
# =============================================================================
# Submit the other methods with TRACE's count term added (COUNT=1 of third_party/DDT/run_samebb.sh)
# on the cluster: copies the code there, then submits one job per dataset, method and recipe.
# Everything else of each run is the method's own recipe. Output: $OUT_ROOT_REMOTE/<dataset>/<mode>[_cal]_count.
#
#   bash experiments/count_loss_other_methods/submit_count_ports_hpc.sh             # CFC22 + AnimalTrack
#   DRY=1 bash experiments/count_loss_other_methods/submit_count_ports_hpc.sh       # copy the code, print the sbatch lines
#   DATASETS=cfc22 MODES_CAL_CFC22="mic" MODES_NATIVE="" bash experiments/count_loss_other_methods/submit_count_ports_hpc.sh
#   DATASETS=ctc_hela bash experiments/count_loss_other_methods/submit_count_ports_hpc.sh
#
# Environment: DATASETS, MODES_CAL_CFC22, MODES_CAL_AT, MODES_CAL_HELA, MODES_NATIVE, MODES_NATIVE_HELA,
#   GPU_TYPES_CFC22, GPU_TYPES_AT, GPU_TYPES_HELA, CTC_HELA_PL_THR, HELA_EPOCHS, HELA_COUNT_WARMUP,
#   OUT_ROOT_REMOTE, DRY.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -euo pipefail
DATASETS="${DATASETS:-cfc22 animaltrack}"
MODES_CAL_CFC22="${MODES_CAL_CFC22-cgsa cgsa_emafix wsco mic at at_sf ddt titan}"
MODES_CAL_AT="${MODES_CAL_AT-cgsa wsco mic at at_sf ddt titan}"
MODES_NATIVE="${MODES_NATIVE-mic ddt titan}"
MODES_CAL_HELA="${MODES_CAL_HELA-cgsa wsco mic at at_sf ddt titan}"
MODES_NATIVE_HELA="${MODES_NATIVE_HELA-cgsa at}"
GPU_TYPES_CFC22="${GPU_TYPES_CFC22:-nvidia_l40s nvidia_h200}"   # small frames at 800 px: either type, except at/ddt/wsco (see submit_one)
GPU_TYPES_AT="${GPU_TYPES_AT:-nvidia_h200}"                      # 1080p frames need more than 48 GB of GPU memory
GPU_TYPES_HELA="${GPU_TYPES_HELA:-nvidia_l40s nvidia_h200}"      # small tiles at 800 px: either type
# Fluo-N2DL-HeLa: its adapt tiles carry no labels, so the count comes from a table instead: the shared
# source model's own track count per 23-frame window, one entry per frame (COUNT_TABLE). The other
# exports are the HeLa recipe of the other methods (pseudo-label threshold, epochs, evaluation and
# save intervals). The count ramp covers the first half of training, as on the other datasets.
HELA_EXPORT=",CTC_HELA_PL_THR=${CTC_HELA_PL_THR:-0.8121},EPOCHS=${HELA_EPOCHS:-232},EVAL_EVERY=29,SAVE_EVERY=58"
HELA_EXPORT="${HELA_EXPORT},COUNT_TABLE=${REMOTE_BASE}/TrajectoryOD/experiments/count_loss_other_methods/ctc_hela_count_table_source_t3x2.json"
HELA_EXPORT="${HELA_EXPORT},COUNT_WINDOW=23,COUNT_WARMUP=${HELA_COUNT_WARMUP:-116}"
OUT_ROOT_REMOTE="${OUT_ROOT_REMOTE:-${REMOTE_BASE}/exps/count_ports}"
DRY="${DRY:-0}"
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
LAUNCH_LOG="$HERE/launch_record.txt"

echo "== push the DDT port code (count_port.py + patched loops + run_samebb.sh) and the sbatch =="
rsync -az --info=stats1 \
    --exclude '__pycache__' --exclude 'figs' --exclude 'data' --exclude 'outputs' \
    --exclude 'models/ops/build' --exclude '*.pth' --exclude '.git' \
    "$REPO/third_party/DDT/" "${REMOTE}:${REMOTE_BASE}/TrajectoryOD/third_party/DDT/"
rsync -az "$REPO/experiments/slurm/sbatch_other_methods.sbatch" "${REMOTE}:${REMOTE_BASE}/"
ssh "$REMOTE" "mkdir -p ${REMOTE_BASE}/TrajectoryOD/experiments/count_loss_other_methods"
rsync -az "$HERE/" "${REMOTE}:${REMOTE_BASE}/TrajectoryOD/experiments/count_loss_other_methods/"

i=0
submit_one() {  # ds mode recipe
    local ds="$1" m="$2" r="$3" types gpu sfx cmd jid
    local extra=""
    if [ "$ds" = animaltrack ]; then types=($GPU_TYPES_AT)
    elif [ "$ds" = ctc_hela ]; then types=($GPU_TYPES_HELA); extra="$HELA_EXPORT"
    else types=($GPU_TYPES_CFC22); fi
    gpu=${types[$((i % ${#types[@]}))]}; i=$((i+1))
    # at, ddt and wsco run more than one student forward pass per batch and need more than 48 GB of
    # GPU memory at batch 8, so they always go to the larger GPU type.
    case "$m" in at|ddt|wsco) gpu=nvidia_h200 ;; esac
    sfx=""; [ "$r" = cal ] && sfx="-cal"
    cmd="sbatch --parsable --job-name=count-${ds}-${m}${sfx} --gres=gpu:${gpu}:1 --export=ALL,DATASET=${ds},MODE=${m},RECIPE=${r},COUNT=1,OUT_ROOT=${OUT_ROOT_REMOTE}/${ds}${extra} sbatch_other_methods.sbatch"
    if [ "$DRY" = 1 ]; then echo "[dry] $cmd"; return; fi
    jid=$(ssh "$REMOTE" "cd ${REMOTE_BASE} && $cmd")
    echo "submitted ${ds} ${m} ${r} +count  job=${jid} (gpu=${gpu})"
    echo "$(date '+%F %T %Z')  job=${jid}  dataset=${ds}  mode=${m}  recipe=${r}  gpu=${gpu}  out=${OUT_ROOT_REMOTE}/${ds}/${m}$([ "$r" = cal ] && echo _cal)_count${extra:+  export=${extra#,}}" >> "$LAUNCH_LOG"
}
for ds in $DATASETS; do
    native="$MODES_NATIVE"
    if [ "$ds" = animaltrack ]; then cal="$MODES_CAL_AT"
    elif [ "$ds" = ctc_hela ]; then cal="$MODES_CAL_HELA"; native="$MODES_NATIVE_HELA"
    else cal="$MODES_CAL_CFC22"; fi
    for m in $cal; do submit_one "$ds" "$m" cal; done
    for m in $native; do submit_one "$ds" "$m" native; done
done
[ "$DRY" = 1 ] || ssh "$REMOTE" "squeue -u ${HPC_USER} -o '%.10i %.30j %.9T %.11M %R' | grep 'count-'"
