#!/bin/bash
# =============================================================================
# The component ablation of the paper for one
# dataset-detector pair. Each step adds one component to the one before it:
#   selftrain   self-training: every source box above the low gate is a label
#   traj_only   + persistence: only trajectories of >= 12 frames are labels
#   traceu      + count loss, count read from the source detector's own trajectories [TRACE-U]
#   trace       the count is the annotated count per window [TRACE] (not on Fluo-N2DL-HeLa,
#               which adapts on unlabeled tiles)
#
#   PAIR=cfc22_yolo bash experiments/run_ablation.sh                  # the steps one after another on this machine
#   PAIR=cfc22_ddetr STEPS="selftrain traj_only" bash experiments/run_ablation.sh
#   PAIR=animaltrack_yolo SUBMIT=1 bash experiments/run_ablation.sh   # one SLURM job per step (experiments/slurm/sbatch_adapt.sbatch)
#   PAIR=ctc_hela_yolo DRY_RUN=1 bash experiments/run_ablation.sh     # print the commands only
#
# PAIR         cfc22_yolo | cfc22_ddetr | animaltrack_yolo | animaltrack_ddetr | ctc_hela_yolo | ctc_hela_ddetr
# OUT_ROOT     where the runs are written (default ./runs/ablation)
# COUNT_CACHE  count per window for the traceu step, from traceu_count_cache.py on a source dump
# Data and checkpoint locations are read from the environment by experiments/adapt.sh.
# =============================================================================
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAIR="${PAIR:?set PAIR=cfc22_yolo|cfc22_ddetr|animaltrack_yolo|animaltrack_ddetr|ctc_hela_yolo|ctc_hela_ddetr}"
OUT_ROOT="${OUT_ROOT:-${REPO}/runs/ablation}"
DRY_RUN="${DRY_RUN:-0}"; SUBMIT="${SUBMIT:-0}"
TRACEU_FLAGS="--count-target-source source_model --count-source-cache ${COUNT_CACHE:-<COUNT_CACHE>} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0"

case "$PAIR" in
    *_yolo)  COUNT_METHOD=per_frame_track ;;   # matched soft count (supplement, "Soft-count")
    *_ddetr) COUNT_METHOD=soft_sum ;;          # default soft count
    *) echo "unknown PAIR '$PAIR'"; exit 1 ;;
esac
case "$PAIR" in
    ctc_hela_*) DEFAULT_STEPS="selftrain traj_only traceu"
                HELA=(TRAIN_DOMAIN=Fluo-N2DL-HeLa_t3x2_adapt EVAL_DOMAIN=Fluo-N2DL-HeLa_t3x2_eval MAX_FRAMES=23) ;;
    *)          DEFAULT_STEPS="selftrain traj_only traceu trace"; HELA=() ;;
esac
STEPS="${STEPS:-$DEFAULT_STEPS}"

launch() {  # launch <env assignments...>
    local common=(ARM="$PAIR" PL_POLICY=frozen COUNT_METHOD="$COUNT_METHOD" OUT_ROOT="$OUT_ROOT" "${HELA[@]}" "$@")
    if [ "$SUBMIT" = 1 ]; then local cmd=(env "${common[@]}" sbatch --parsable --export=ALL "${REPO}/experiments/slurm/sbatch_adapt.sbatch")
    else local cmd=(env "${common[@]}" REPO="$REPO" bash "${REPO}/experiments/adapt.sh"); fi
    if [ "$DRY_RUN" = 1 ]; then printf 'DRY '; printf '%q ' "${cmd[@]}"; echo; return; fi
    "${cmd[@]}" || echo "!! step failed: $*"
}

for step in $STEPS; do
    echo "=== ${PAIR}: ${step} ==="
    extra=""; case "$PAIR" in ctc_hela_*) extra="--all-windows" ;; esac
    case "$step" in
        selftrain) launch ABLATION=selftrain ${extra:+EXTRA_FLAGS_APPEND="$extra"} ;;
        traj_only) launch ABLATION=traj_only ${extra:+EXTRA_FLAGS_APPEND="$extra"} ;;
        traceu)
            if [ "$DRY_RUN" != 1 ] && [ ! -f "${COUNT_CACHE:-}" ]; then
                echo "!! traceu needs COUNT_CACHE=<json from traceu_count_cache.py>; skipped"; continue; fi
            if [ "$PAIR" = ctc_hela_yolo ]; then
                # adapt_yolo_ctc.sh builds the TRACE-U flags itself from COUNT_CACHE
                launch COUNT_CACHE="${COUNT_CACHE:-<COUNT_CACHE>}" EXTRA_FLAGS_APPEND="$extra"
            else
                launch ARM_SUFFIX=_frozen_srcmodel EXTRA_FLAGS_APPEND="${extra:+$extra }${TRACEU_FLAGS}"
            fi ;;
        trace)
            case "$PAIR" in ctc_hela_*) echo "!! no annotated count on Fluo-N2DL-HeLa; skipped"; continue ;; esac
            launch ;;
        *) echo "unknown step '$step' (selftrain|traj_only|traceu|trace)" ;;
    esac
done
