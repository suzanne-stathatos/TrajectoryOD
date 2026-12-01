#!/bin/bash
# =============================================================================
# Submit the main TRACE and TRACE-U runs on CFC22 and AnimalTrack. Run on the cluster from
# experiments/slurm. The other runs of the paper have their own submit scripts.
#
#   DRY_RUN=1 bash submit_main_rows.sh       # print the sbatch lines only
#   ARMS="trace_yolo" bash submit_main_rows.sh
#
# ARMS (default: all three):
#   trace_yolo    TRACE, YOLOv5, CFC22 + AnimalTrack          -> exps/trace_yolo
#   trace_ddetr   TRACE, Deformable DETR, CFC22 + AnimalTrack -> exps/trace
#   traceu_yolo   TRACE-U, YOLOv5, CFC22                      -> exps/traceu_frozen
#                 (the count cache comes from traceu_count_cache.py on the source detector's dump)
# Environment: ARMS, DRY_RUN. The jobs use the GPU type of sbatch_adapt.sbatch.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
cd "$(dirname "$0")"
DRY_RUN="${DRY_RUN:-0}"
BASE="${REMOTE_BASE}"
ARMS="${ARMS:-trace_yolo trace_ddetr traceu_yolo}"

submit() {  # submit <env assignments...>
    local cmd=(env "$@" sbatch --parsable --export=ALL sbatch_adapt.sbatch)
    if [ "$DRY_RUN" = "1" ]; then echo "DRY: ${cmd[*]}"; return; fi
    local jid; jid=$("${cmd[@]}") && echo "submitted $* -> job $jid" || echo "REJECTED: $*"
}

for a in $ARMS; do
    case "$a" in
        trace_yolo)
            for ARM in cfc22_yolo animaltrack_yolo; do
                submit ARM="$ARM" PL_POLICY=frozen COUNT_METHOD=per_frame_track \
                       OUT_ROOT="${BASE}/exps/trace_yolo"
            done ;;
        trace_ddetr)
            for ARM in cfc22_ddetr animaltrack_ddetr; do
                submit ARM="$ARM" PL_POLICY=frozen COUNT_METHOD=soft_sum \
                       OUT_ROOT="${BASE}/exps/trace"
            done ;;
        traceu_yolo)
            CACHE1="${BASE}/exps/traceu/source_cw_byclip_kenai-channel.json"
            submit ARM=cfc22_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track \
                   OUT_ROOT="${BASE}/exps/traceu_frozen" \
                   EXTRA_FLAGS_APPEND="--count-target-source source_model --count-source-cache ${CACHE1} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0" ;;
        *) echo "unknown arm '$a' (trace_yolo|trace_ddetr|traceu_yolo)"; exit 1 ;;
    esac
done
