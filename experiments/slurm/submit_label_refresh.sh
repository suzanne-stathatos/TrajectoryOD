#!/bin/bash
# =============================================================================
# Submit the label-refresh runs: the pseudo-labels are selected again every epoch from a mean
# teacher (PL_POLICY=ema, decay 0.996) instead of once in epoch 1 from the student. Everything else
# is as in the frozen-label runs, and the evaluated model is the student.
# Run on the cluster from experiments/slurm.
#
#   DRY_RUN=1 bash submit_label_refresh.sh                              # print the sbatch lines only
#   SKIP="soft_sum:cfc22_yolo pft:cfc22_ddetr" bash submit_label_refresh.sh
#       # skip runs; tokens are <group>:<arm>, with group soft_sum or pft
#
# Two groups of four arms (CFC22 and AnimalTrack x YOLOv5 and Deformable DETR):
#   exps/label_refresh (COUNT_METHOD=soft_sum) and exps/label_refresh_yolo (per_frame_track).
# Environment: SKIP, DRY_RUN.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail          # not -e: a rejected sbatch is reported and the remaining runs are still submitted
cd "$(dirname "$0")"
SKIP="${SKIP:-}"
n_ok=0; n_fail=0; n_skip=0; failed_arms=""

BASE="${REMOTE_BASE}"
DRY_RUN="${DRY_RUN:-0}"

# arm | gres | walltime
# YOLOv5 arms train in fp32 and run on any GPU type. Deformable DETR arms need an Ampere or newer GPU.
# The walltimes are longer than for frozen labels, because every epoch adds a teacher inference
# pass and a tracker pass, and there is no resume.
SOFT_SUM_ARMS="
cfc22_yolo        gpu:v100:1         96:00:00
animaltrack_yolo  gpu:v100:1         96:00:00
cfc22_ddetr       gpu:nvidia_h200:1  48:00:00
animaltrack_ddetr gpu:nvidia_l40s:1  48:00:00
"
# Same arms, with the GPU types of the Deformable DETR arms swapped to spread the load.
PFT_ARMS="
cfc22_yolo        gpu:v100:1         96:00:00
animaltrack_yolo  gpu:v100:1         96:00:00
cfc22_ddetr       gpu:nvidia_l40s:1  48:00:00
animaltrack_ddetr gpu:nvidia_h200:1  48:00:00
"

submit_campaign () {
    local tag="$1" label="$2" count_method="$3" out_root="$4" arms="$5"
    echo ""
    echo "=== ${label}  (COUNT_METHOD=${count_method})"
    echo "    OUT_ROOT=${out_root}"
    while read -r arm gres wall; do
        [ -z "${arm:-}" ] && continue
        case " $SKIP " in
            *" ${tag}:${arm} "*)
                printf '  %-24s SKIP (already submitted)\n' "$arm"
                n_skip=$((n_skip+1)); continue ;;
        esac
        local cmd=(sbatch --parsable
                   --job-name=trace-label-refresh
                   --gres="$gres" --time="$wall"
                   --export=ALL,ARM="$arm",PL_POLICY=ema,PL_EMA_DECAY=0.996,COUNT_METHOD="$count_method",OUT_ROOT="$out_root"
                   sbatch_adapt.sbatch)
        if [ "$DRY_RUN" = 1 ]; then
            printf '  DRY  %-24s %s\n' "$arm" "${cmd[*]}"
            continue
        fi
        if jid=$("${cmd[@]}" 2>&1); then
            printf '  %-24s %-20s %-10s -> job %s\n' "$arm" "$gres" "$wall" "$jid"
            n_ok=$((n_ok+1))
        else
            printf '  %-24s %-20s %-10s -> SUBMIT FAILED: %s\n' "$arm" "$gres" "$wall" "$jid"
            n_fail=$((n_fail+1)); failed_arms="${failed_arms} ${tag}:${arm}"
        fi
    done <<< "$(echo "$arms" | sed '/^[[:space:]]*$/d')"
}

submit_campaign soft_sum "EMA soft_sum"        soft_sum        "${BASE}/exps/label_refresh"        "$SOFT_SUM_ARMS"
submit_campaign pft      "EMA per_frame_track" per_frame_track "${BASE}/exps/label_refresh_yolo"    "$PFT_ARMS"

echo ""
echo "submitted ${n_ok}, failed ${n_fail}, skipped ${n_skip}"
if [ -n "$failed_arms" ]; then
    echo "re-run just the failures with:"
    echo "  SKIP=\"\$(everything else)\" bash submit_label_refresh.sh   # or fix and:"
    echo "  failed:${failed_arms}"
fi
[ "$DRY_RUN" = 1 ] || squeue -u "$USER" -o "%.10i %.22j %.2t %.11M %.20b %R" | head -30
