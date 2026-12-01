#!/bin/bash
# =============================================================================
# Submit the supervision ablation {trajectory filtering} x {count supervision} on YOLOv5:
# 4 runs per dataset x {cfc22_yolo, animaltrack_yolo} = 8 jobs, all with frozen pseudo-labels and
# COUNT_METHOD=per_frame_track. Run on the cluster from experiments/slurm.
#
#   DRY_RUN=1 bash submit_count_only.sh                 # print the sbatch lines only
#   SKIP="cfc22_yolo:trace" bash submit_count_only.sh   # skip runs; tokens are <arm>:<ablation>
#   GRES=gpu:nvidia_l40s:1 bash submit_count_only.sh    # another GPU type
#
# ABLATIONS: trace (tracker + count), traj_only (tracker, no count), count_window and count_frame
#   (count, no tracker: self-training plus a window-level or frame-level count loss).
#   adapt.sh sets the flags and the output folder suffix of each one, so ARM_SUFFIX is not passed here.
# Environment: ABLATIONS, DATASET_ARMS, SKIP, DRY_RUN, OUT_ROOT, GRES, WALL, MEM, CPUS, EXCLUDE.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail          # not -e: a rejected sbatch is reported and the remaining runs are still submitted
cd "$(dirname "$0")"
SKIP="${SKIP:-}"
DRY_RUN="${DRY_RUN:-0}"
BASE="${REMOTE_BASE}"
OUT_ROOT="${OUT_ROOT:-${BASE}/exps/count_only}"
GRES="${GRES:-gpu:v100:1}"     # YOLOv5 arms train in fp32 and run on any GPU type
WALL="${WALL:-36:00:00}"
MEM="${MEM:-24G}"
CPUS="${CPUS:-7}"
EXCLUDE="${EXCLUDE:-}"         # optional node list for sbatch --exclude
n_ok=0; n_fail=0; n_skip=0; failed_arms=""

ABLATIONS="${ABLATIONS:-trace traj_only count_window count_frame}"

for det_arm in ${DATASET_ARMS:-cfc22_yolo animaltrack_yolo}; do
    echo ""
    echo "=== ${det_arm}  (per_frame_track, frozen labels, OUT_ROOT=${OUT_ROOT})"
    for abl in $ABLATIONS; do
        case " $SKIP " in
            *" ${det_arm}:${abl} "*)
                printf '  %-14s SKIP (already submitted)\n' "$abl"
                n_skip=$((n_skip+1)); continue ;;
        esac
        cmd=(sbatch --parsable
             --job-name="trace-2x2-pft"
             --gres="$GRES" --time="$WALL" --mem="$MEM" --cpus-per-task="$CPUS"
             ${EXCLUDE:+--exclude=$EXCLUDE}
             --export=ALL,ARM="$det_arm",PL_POLICY=frozen,COUNT_METHOD=per_frame_track,OUT_ROOT="$OUT_ROOT",ABLATION="$abl"
             sbatch_adapt.sbatch)
        if [ "$DRY_RUN" = 1 ]; then
            printf '  DRY  %-14s %s\n' "$abl" "${cmd[*]}"
            continue
        fi
        if jid=$("${cmd[@]}" 2>&1); then
            printf '  %-14s -> job %s\n' "$abl" "$jid"
            n_ok=$((n_ok+1))
        else
            printf '  %-14s -> SUBMIT FAILED: %s\n' "$abl" "$jid"
            n_fail=$((n_fail+1)); failed_arms="${failed_arms} ${det_arm}:${abl}"
        fi
    done
done

echo ""
echo "submitted ${n_ok}, failed ${n_fail}, skipped ${n_skip}"
if [ -n "$failed_arms" ]; then
    echo "failed:${failed_arms}"
    echo "fix, then re-run with SKIP set to everything that DID land."
fi
[ "$DRY_RUN" = 1 ] || squeue -u "$USER" -o "%.10i %.22j %.2t %.11M %.20b %R" | head -40
