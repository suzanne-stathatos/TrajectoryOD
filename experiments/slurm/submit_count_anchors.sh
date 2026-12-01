#!/bin/bash
# =============================================================================
# Submit the count-target study on CFC22 YOLOv5: does the count label carry information, or is a
# target that anchors the count loss and the top-K selection enough? Frozen pseudo-labels,
# COUNT_METHOD=per_frame_track. Run on the cluster from experiments/slurm.
#
#   DRY_RUN=1 bash submit_count_anchors.sh             # print the sbatch lines only
#   SKIP="yolo:harvest" bash submit_count_anchors.sh   # skip runs; tokens are <wave>:<tag>
#
# Runs (wave "yolo"): harvest (COUNT_SOURCE=harvest: the run's own track count, no count label),
#   const4 (one constant count for every window), promote (COUNT_PROMOTE=on: the count also adds
#   pseudo-labels), calgates (COUNT_GATES=on: per-window tracker gates set from the count).
#   The TRACE and trajectory-only runs to compare with come from submit_count_only.sh.
# Environment: WAVE, SKIP, DRY_RUN, OUT_ROOT, YOLO_GRES, YOLO_WALL, YOLO_MEM, YOLO_CPUS, EXCLUDE.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail          # not -e: a rejected sbatch is reported and the remaining runs are still submitted
cd "$(dirname "$0")"
SKIP="${SKIP:-}"
DRY_RUN="${DRY_RUN:-0}"
BASE="${REMOTE_BASE}"
OUT_ROOT="${OUT_ROOT:-${BASE}/exps/count_anchors}"
WAVE="${WAVE:-yolo}"
YOLO_GRES="${YOLO_GRES:-gpu:p100:1}"
YOLO_WALL="${YOLO_WALL:-36:00:00}"
YOLO_MEM="${YOLO_MEM:-24G}"; YOLO_CPUS="${YOLO_CPUS:-7}"
EXCLUDE="${EXCLUDE:-}"                    # optional node list for sbatch --exclude
n_ok=0; n_fail=0; n_skip=0; failed=""

submit () { # wave tag gres wall mem cpus  env-assignments...
    local wave="$1" tag="$2" gres="$3" wall="$4" mem="$5" cpus="$6"; shift 6
    case " $SKIP " in *" ${wave}:${tag} "*)
        printf '  %-6s %-14s SKIP\n' "$wave" "$tag"; n_skip=$((n_skip+1)); return ;; esac
    # The options travel as environment variables (--export=ALL). Every option is set explicitly
    # (defaults first, the run's own values last) and the pass-through variables are unset, so
    # that nothing left in the submitting shell reaches a run.
    local cmd=(env -u ARM_SUFFIX -u EXTRA_FLAGS_APPEND -u EPOCHS -u EVAL_EPOCHS
               ABLATION=none COUNT_NOISE=none COUNT_WARMUP=on
               COUNT_SOURCE=gt COUNT_CONST=0 COUNT_PROMOTE=off COUNT_GATES=off
               GATE_SET=nominal OUT_ROOT="$OUT_ROOT"
               "$@"
               sbatch --parsable --job-name="trace-decider-${wave}"
               --gres="$gres" --time="$wall" --mem="$mem" --cpus-per-task="$cpus"
               ${EXCLUDE:+--exclude=$EXCLUDE}
               --export=ALL
               sbatch_adapt.sbatch)
    if [ "$DRY_RUN" = 1 ]; then printf '  DRY %-6s %-14s %s\n' "$wave" "$tag" "${cmd[*]}"; return; fi
    local jid
    if jid=$("${cmd[@]}" 2>&1); then
        printf '  %-6s %-14s -> job %s\n' "$wave" "$tag" "$jid"; n_ok=$((n_ok+1))
    else
        printf '  %-6s %-14s -> SUBMIT FAILED: %s\n' "$wave" "$tag" "$jid"; n_fail=$((n_fail+1)); failed="$failed ${wave}:${tag}"
    fi
}

YOLO_ARMS_ENV="ARM=cfc22_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track"

for w in $WAVE; do
  echo ""; echo "=== wave: $w  (OUT_ROOT=$OUT_ROOT)"
  case "$w" in
    yolo)
      submit yolo harvest  "$YOLO_GRES" "$YOLO_WALL" "$YOLO_MEM" "$YOLO_CPUS" $YOLO_ARMS_ENV COUNT_SOURCE=harvest
      submit yolo const4   "$YOLO_GRES" "$YOLO_WALL" "$YOLO_MEM" "$YOLO_CPUS" $YOLO_ARMS_ENV COUNT_SOURCE=const COUNT_CONST=4
      submit yolo promote  "$YOLO_GRES" "$YOLO_WALL" "$YOLO_MEM" "$YOLO_CPUS" $YOLO_ARMS_ENV COUNT_PROMOTE=on
      submit yolo calgates "$YOLO_GRES" "$YOLO_WALL" "$YOLO_MEM" "$YOLO_CPUS" $YOLO_ARMS_ENV COUNT_GATES=on
      ;;
    *) echo "unknown WAVE token '$w' (valid: yolo)"; exit 1 ;;
  esac
done
echo ""; echo "submitted ${n_ok}, failed ${n_fail}, skipped ${n_skip}"
[ -n "$failed" ] && echo "failed:${failed}"
[ "$DRY_RUN" = 1 ] || squeue -u "$USER" -n trace-decider-yolo -o "%.10i %.22j %.2t %.11M %.20b %R"
