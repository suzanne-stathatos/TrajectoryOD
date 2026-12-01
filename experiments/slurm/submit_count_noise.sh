#!/bin/bash
# =============================================================================
# Submit the count-noise study on YOLOv5: how TRACE behaves when the per-window counts are wrong.
# 11 runs per dataset x {cfc22_yolo, animaltrack_yolo} = 22 jobs, all with frozen pseudo-labels and
# COUNT_METHOD=per_frame_track. Run on the cluster from experiments/slurm.
#
#   DRY_RUN=1 bash submit_count_noise.sh                                   # print the sbatch lines only
#   SKIP="cfc22_yolo:pm10 animaltrack_yolo:x0" bash submit_count_noise.sh  # skip runs; tokens are <arm>:<tag>
#
# Runs: ctrl (clean counts), pm10/pm20/pm30 (every count changed by exactly 10/20/30 %),
#   x0p5/x2/x10/x0p1 (count scaled and rounded), x0 (every count set to 0),
#   ctrl_nowarm/x10_nowarm (the same without the warmup ramp on the count loss).
#   adapt.sh sets the flags and the output folder suffix of each one, so ARM_SUFFIX is not passed here.
# Environment: DATASET_ARMS, SKIP, DRY_RUN, OUT_ROOT.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail          # not -e: a rejected sbatch is reported and the remaining runs are still submitted
cd "$(dirname "$0")"
SKIP="${SKIP:-}"
DRY_RUN="${DRY_RUN:-0}"
BASE="${REMOTE_BASE}"
OUT_ROOT="${OUT_ROOT:-${BASE}/exps/count_noise}"
GRES="gpu:v100:1"     # YOLOv5 arms train in fp32 and run on any GPU type
WALL="36:00:00"       # there is no resume, so the walltime is generous
# Smaller than the defaults of sbatch_adapt.sbatch, so that one job per GPU fits on a node.
MEM="24G"
CPUS="7"
n_ok=0; n_fail=0; n_skip=0; failed_arms=""

# tag | COUNT_NOISE | COUNT_WARMUP
NOISE_ARMS="
ctrl         ctrl  on
pm10         pm10  on
pm20         pm20  on
pm30         pm30  on
x0p5         x0p5  on
x2           x2    on
x10          x10   on
x0p1         x0p1  on
x0           x0    on
ctrl_nowarm  ctrl  off
x10_nowarm   x10   off
"

for det_arm in ${DATASET_ARMS:-cfc22_yolo animaltrack_yolo}; do
    echo ""
    echo "=== ${det_arm}  (per_frame_track, frozen labels, OUT_ROOT=${OUT_ROOT})"
    while read -r tag noise warm; do
        [ -z "${tag:-}" ] && continue
        case " $SKIP " in
            *" ${det_arm}:${tag} "*)
                printf '  %-14s SKIP (already submitted)\n' "$tag"
                n_skip=$((n_skip+1)); continue ;;
        esac
        cmd=(sbatch --parsable
             --job-name="trace-cr-pft"
             --gres="$GRES" --time="$WALL" --mem="$MEM" --cpus-per-task="$CPUS"
             --export=ALL,ARM="$det_arm",PL_POLICY=frozen,COUNT_METHOD=per_frame_track,OUT_ROOT="$OUT_ROOT",COUNT_NOISE="$noise",COUNT_WARMUP="$warm"
             sbatch_adapt.sbatch)
        if [ "$DRY_RUN" = 1 ]; then
            printf '  DRY  %-14s %s\n' "$tag" "${cmd[*]}"
            continue
        fi
        if jid=$("${cmd[@]}" 2>&1); then
            printf '  %-14s noise=%-5s warmup=%-3s -> job %s\n' "$tag" "$noise" "$warm" "$jid"
            n_ok=$((n_ok+1))
        else
            printf '  %-14s -> SUBMIT FAILED: %s\n' "$tag" "$jid"
            n_fail=$((n_fail+1)); failed_arms="${failed_arms} ${det_arm}:${tag}"
        fi
    done <<< "$(echo "$NOISE_ARMS" | sed '/^[[:space:]]*$/d')"
done

echo ""
echo "submitted ${n_ok}, failed ${n_fail}, skipped ${n_skip}"
if [ -n "$failed_arms" ]; then
    echo "failed:${failed_arms}"
    echo "fix, then re-run with SKIP set to everything that DID land."
fi
[ "$DRY_RUN" = 1 ] || squeue -u "$USER" -o "%.10i %.22j %.2t %.11M %.20b %R" | head -40
