#!/bin/bash
# =============================================================================
# Source-free adaptation of one detector on one dataset (TRACE and its ablations).
#
#   ARM=cfc22_yolo bash experiments/adapt.sh
#   ARM=animaltrack_ddetr ABLATION=traj_only bash experiments/adapt.sh
#
# ARM       cfc22_yolo | animaltrack_yolo | ctc_hela_yolo |
#           cfc22_ddetr | animaltrack_ddetr | ctc_hela_ddetr
# Reads     OUT_ROOT, ARM_SUFFIX, PL_POLICY, PL_EMA_DECAY, COUNT_METHOD, ABLATION,
#           COUNT_NOISE, COUNT_WARMUP, COUNT_SOURCE, COUNT_CONST, COUNT_PROMOTE,
#           COUNT_GATES, EXTRA_FLAGS_APPEND, and the data and checkpoint locations
#           (VIDEO_ROOT, ANNOTATIONS_ROOT, DATA, YOLO_CHECKPOINT, DDETR_CHECKPOINT, PY).
# The reported model is the checkpoint of the last epoch. No target label selects it.
# This script sets what the experiments share (label policy, tracker, gates, ablation)
# and runs adapt_yolo_<dataset>.sh or adapt_ddetr_<dataset>.sh, which hold each
# detector's recipe for that dataset.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -euo pipefail
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_ROOT="${OUT_ROOT:-${ARCHIVE_ROOT}/trace_exps/trace}"
ARM="${ARM:?set ARM=cfc22_yolo|animaltrack_yolo|ctc_hela_yolo|cfc22_ddetr|animaltrack_ddetr|ctc_hela_ddetr}"

# --- Soft-count form of the count loss ---------------------------------------
# soft_sum is the default. The YOLOv5 scripts hard-code per_frame_track and are
# overridden from here. Only these two forms carry a gradient in the trainer.
COUNT_METHOD="${COUNT_METHOD:-soft_sum}"
case "$COUNT_METHOD" in
    soft_sum|per_frame_track) ;;
    *) echo "COUNT_METHOD must be soft_sum or per_frame_track (got '$COUNT_METHOD');"
       echo "the other methods contribute NO count gradient in this trainer."; exit 1 ;;
esac

# --- Pseudo-label refresh policy ----------------------------------------------
# The tracker has no schedule. --warmup-epochs 0 and --tracker-transition-epochs 0
# (set below) remove the lenient phase, and --freeze-tracker-params makes the
# warmup parameters equal to the strict ones, so the same tracker runs in every
# epoch. Every tracker gate is therefore set explicitly below.
#
#   frozen (default)  Pseudo-labels are selected once, in epoch 1, from the
#                     student, cached, and reused in all later epochs.
#   ema               Pseudo-labels are selected again in every epoch from a
#                     mean-teacher copy of the student, updated after every
#                     optimizer step with decay PL_EMA_DECAY. The teacher starts
#                     from the source checkpoint. --no-freeze-pseudo-labels is
#                     required because the YOLOv5 scripts hard-code
#                     --freeze-pseudo-labels.
# Both policies evaluate the student.
PL_POLICY="${PL_POLICY:-frozen}"
PL_EMA_DECAY="${PL_EMA_DECAY:-0.996}"
case "$PL_POLICY" in
    frozen)
        FREEZE_FLAGS="--freeze-pseudo-labels --freeze-pseudo-labels-from-epoch 1 --freeze-tracker-params"
        YOLO_PL_FLAGS="--freeze-pseudo-labels-from-epoch 1 --freeze-tracker-params"
        ARM_SUFFIX="${ARM_SUFFIX:-_frozen}"
        ;;
    ema)
        EMA_PL="--pseudo-label-source ema --pseudo-label-ema-decay ${PL_EMA_DECAY} --ema-decay ${PL_EMA_DECAY}"
        FREEZE_FLAGS="--freeze-tracker-params $EMA_PL"
        YOLO_PL_FLAGS="--no-freeze-pseudo-labels --freeze-tracker-params $EMA_PL"
        ARM_SUFFIX="${ARM_SUFFIX:-_ema}"
        ;;
    *) echo "PL_POLICY must be frozen or ema (got '$PL_POLICY')"; exit 1 ;;
esac

# --- Count-label corruption ---------------------------------------------------
# COUNT_NOISE corrupts the annotated count of every window. The trainer applies
# it where the count target is derived, deterministically per clip, so the count
# loss and the count-guided top-K selection of pseudo-labels see the same value.
#
#   ctrl               clean counts, written to its own run folder
#   pm10 / pm20 / pm30 every count +/- 10 / 20 / 30 %, sign drawn per clip
#   x0p5 / x2 / x10 / x0p1   count -> round(count * factor)
#   x0                 every count -> 0
#
# The top-K selection only truncates when the count is positive and below the
# number of tracks. A count of 0 therefore keeps every track as a label.
#
# COUNT_WARMUP=off disables the ramp of the count-loss weight that the YOLOv5
# scripts set (--count-loss-warmup-epochs 3).
COUNT_NOISE="${COUNT_NOISE:-none}"
case "$COUNT_NOISE" in
    none|ctrl) NOISE_FLAGS="" ;;
    pm10) NOISE_FLAGS="--count-noise-mode fixed_pct --count-noise-sigma 0.10" ;;
    pm20) NOISE_FLAGS="--count-noise-mode fixed_pct --count-noise-sigma 0.20" ;;
    pm30) NOISE_FLAGS="--count-noise-mode fixed_pct --count-noise-sigma 0.30" ;;
    x0p5) NOISE_FLAGS="--count-noise-mode scale --count-noise-sigma 0.5" ;;
    x2)   NOISE_FLAGS="--count-noise-mode scale --count-noise-sigma 2.0" ;;
    x10)  NOISE_FLAGS="--count-noise-mode scale --count-noise-sigma 10.0" ;;
    x0p1) NOISE_FLAGS="--count-noise-mode scale --count-noise-sigma 0.1" ;;
    x0)   NOISE_FLAGS="--count-noise-mode zero --count-noise-sigma 1.0" ;;
    *) echo "unknown COUNT_NOISE '$COUNT_NOISE'"; exit 1 ;;
esac
if [ "$COUNT_NOISE" != "none" ]; then
    ARM_SUFFIX="${ARM_SUFFIX}_${COUNT_NOISE}"
fi
COUNT_WARMUP="${COUNT_WARMUP:-on}"
case "$COUNT_WARMUP" in
    on) ;;
    off) NOISE_FLAGS="$NOISE_FLAGS --count-loss-warmup-epochs 0"
         ARM_SUFFIX="${ARM_SUFFIX}_nowarm" ;;
    *) echo "COUNT_WARMUP must be on or off (got '$COUNT_WARMUP')"; exit 1 ;;
esac

# --- Where the count comes from, and how it is used --------------------------
# All three default to the standard behaviour and add no flag when unset.
#
#   COUNT_SOURCE   gt (default) | harvest | const
#       Source of the count target of each window. 'harvest' is the number of
#       pseudo-label tracks the tracker produced for that window in epoch 1,
#       fixed for the whole run, so no target annotation is used. 'const' is
#       one value for every window, COUNT_CONST. The target reaches the count
#       loss, the top-K selection and the adaptive background weight like the
#       annotated count does. Suffix: _csharvest | _csconst<K>.
#   COUNT_PROMOTE  off (default) | on
#       --count-guided-promote: when a window has fewer tracks than the count,
#       the best rejected tracks are promoted to labels up to the deficit. The
#       default top-K selection only removes tracks. Suffix: _promote.
#   COUNT_GATES    off (default) | on
#       --count-calibrated-gates: the detection gates of each window are chosen
#       from the count, over a ladder of multiples of the gates set below.
#       Suffix: _calgates.
COUNT_SOURCE="${COUNT_SOURCE:-gt}"
COUNT_CONST="${COUNT_CONST:-0}"
case "$COUNT_SOURCE" in
    gt) CS_FLAGS="" ;;
    harvest) CS_FLAGS="--count-target-source harvest"
             ARM_SUFFIX="${ARM_SUFFIX}_csharvest" ;;
    const)
        case "$COUNT_CONST" in
            ''|*[!0-9]*|0) echo "COUNT_SOURCE=const needs COUNT_CONST=<positive integer> (got '$COUNT_CONST')"; exit 1 ;;
        esac
        CS_FLAGS="--count-target-source const --count-target-const ${COUNT_CONST}"
        ARM_SUFFIX="${ARM_SUFFIX}_csconst${COUNT_CONST}" ;;
    *) echo "COUNT_SOURCE must be gt, harvest or const (got '$COUNT_SOURCE')"; exit 1 ;;
esac
COUNT_PROMOTE="${COUNT_PROMOTE:-off}"
case "$COUNT_PROMOTE" in
    off) ;;
    on) CS_FLAGS="$CS_FLAGS --count-guided-promote"
        ARM_SUFFIX="${ARM_SUFFIX}_promote" ;;
    *) echo "COUNT_PROMOTE must be off or on (got '$COUNT_PROMOTE')"; exit 1 ;;
esac
COUNT_GATES="${COUNT_GATES:-off}"
case "$COUNT_GATES" in
    off) ;;
    on) CS_FLAGS="$CS_FLAGS --count-calibrated-gates"
        ARM_SUFFIX="${ARM_SUFFIX}_calgates" ;;
    *) echo "COUNT_GATES must be off or on (got '$COUNT_GATES')"; exit 1 ;;
esac
# GATE_SET is exported by the SLURM job script. Only the gates set below exist.
GATE_SET="${GATE_SET:-nominal}"
case "$GATE_SET" in
    nominal) ;;
    *) echo "GATE_SET must be nominal (got '$GATE_SET')"; exit 1 ;;
esac

# --- Supervision ablation (trajectory x count) --------------------------------
# Each value differs from `trace` only in the flags listed. They are appended
# after EXTRA_FLAGS_APPEND, and the last value of a flag wins.
#
#   trace          the full method, written to its own run folder.
#   traj_only      trajectory filter on, count off. The count reaches no part of
#                  training: the count loss has weight 0, the top-K selection
#                  is off, and the adaptive background weight is 0.
#   nofilter       as `trace` with the minimum track length set to 1, which
#                  disables the trajectory filter. The top-K selection stays on.
#   nosubtract     as `nofilter` with the top-K selection off as well, so
#                  nothing removes tracks from the labels.
#   count_window   count on, trajectory off. --track-weight 0 skips the tracker
#   count_frame    losses. The labels are the student's own per-frame detections
#                  above the low gate, with no association, minimum length or
#                  top-K, frozen after epoch 1 like the tracker labels. The
#                  soft count of each frame is regressed to the count of the
#                  window (count_window) or of that frame (count_frame).
#   selftrain      self-training: the same per-frame labels as the count_*
#                  values, and no use of the count at all. It differs from
#                  count_window only in the count loss and from traj_only only
#                  in the association. SELFTRAIN_CONF is the low gate.
#
# The row of the unadapted detector is the source evaluation that every
# YOLOv5 script runs before training.
ABLATION="${ABLATION:-none}"
case "$ABLATION" in
    none)  ABL_FLAGS="" ;;
    trace) ABL_FLAGS="" ;;
    traj_only)
        ABL_FLAGS="--count-loss-weight 0 --no-count-guided-pseudolabels --adaptive-bg-scale 0.0" ;;
    nofilter)
        ABL_FLAGS="--pseudo-min-track-length 1" ;;
    nosubtract)
        ABL_FLAGS="--pseudo-min-track-length 1 --no-count-guided-pseudolabels" ;;
    count_window|count_frame)
        ABL_FLAGS="--track-weight 0 --self-train-weight 1.0 --self-train-source student \
 --self-train-conf-thresh 0.1 --freeze-self-train-labels \
 --count-only-loss ${ABLATION#count_}" ;;
    selftrain)
        ABL_FLAGS="--track-weight 0 --self-train-weight 1.0 --self-train-source student \
 --self-train-conf-thresh ${SELFTRAIN_CONF:-0.1} --freeze-self-train-labels \
 --count-only-loss none --count-loss-weight 0 --no-count-guided-pseudolabels --adaptive-bg-scale 0.0" ;;
    *) echo "unknown ABLATION '$ABLATION' (none|trace|traj_only|count_window|count_frame|nofilter|nosubtract|selftrain)"; exit 1 ;;
esac
if [ "$ABLATION" != "none" ]; then
    case "$ABLATION:$ARM" in
        traj_only:*_yolo|traj_only:*_ddetr|trace:*_yolo) ;;
        count_window:*_yolo|count_frame:*_yolo|selftrain:*_yolo|selftrain:*_ddetr) ;;
        nofilter:*_yolo|nosubtract:*_yolo) ;;
        *) echo "ABLATION=$ABLATION is not defined for ARM=$ARM (traj_only, selftrain: *_yolo|*_ddetr; trace, count_*, nofilter, nosubtract: *_yolo)"; exit 1 ;;
    esac
    # The per-frame labels of these values are frozen with the tracker labels.
    case "$ABLATION" in
        count_window|count_frame|selftrain)
            if [ "$PL_POLICY" != "frozen" ]; then
                echo "ABLATION=$ABLATION arms are specified on the frozen policy (got PL_POLICY=$PL_POLICY)"; exit 1
            fi ;;
    esac
    # count_frame regresses every frame to its annotated box count, which no
    # other count source can replace. The trainer refuses the pair too.
    if [ "$ABLATION" = "count_frame" ] && [ "$COUNT_SOURCE" != "gt" ]; then
        echo "ABLATION=count_frame consumes per-frame GT box counts and cannot honour COUNT_SOURCE=$COUNT_SOURCE"; exit 1
    fi
    ARM_SUFFIX="${ARM_SUFFIX}_$(echo "$ABLATION" | tr -d '_')"
fi

# --- Tracker for pseudo-label selection ---------------------------------------
# ByteTrack followed by Hungarian stitching of tracklets. Stitching only merges
# tracklets of the same ByteTrack pass and adds no box.
# Identical in every arm: association gates and the soft-count form.
TRK_ALL="--tracklet-stitching --stitch-dist-ratio 2.0 \
 --track-iou-threshold 0.01 \
 --track-min-hits 2 --warmup-track-min-hits 2 \
 --track-angle-gate 180.0 \
 --pseudo-min-track-conf 0.0 \
 --warmup-epochs 0 --tracker-transition-epochs 0 \
 --track-count-method ${COUNT_METHOD}"

# Identical for both detectors: track age, stitching gap and minimum track
# length, set by the window length and the object motion.
TRK_LONG="--tracker-type bytetrack \
 --track-max-age 30 --warmup-track-max-age 30 \
 --stitch-max-gap 30 --stitch-min-component-hits 2 \
 --pseudo-min-track-length 12"

# The YOLOv5 scripts set their own detection gates (0.3 / 0.1) and pass
# --tracklet-stitching through ARMS=offline. EXTRA_TRAIN_FLAGS adds the tracker
# settings and the label policy on top. It is built from $TRK_ALL so that a
# flag added there reaches the YOLOv5 arms too.
YOLO_TRK_LONG="$YOLO_PL_FLAGS $TRK_ALL $TRK_LONG"

# --- Deformable DETR -----------------------------------------------------------
# The recipe is in adapt_ddetr_common.sh and the dataset settings in
# adapt_ddetr_<dataset>.sh. They get the label policy, the tracker settings and
# the gates below through EXTRA_TRAIN_FLAGS, like the YOLOv5 scripts.
# Detection gates of the Deformable DETR arms, the same pair as YOLOv5.
DDETR_CONF_LONG="--track-high-thresh 0.3 --track-low-thresh 0.1 \
 --warmup-track-high-thresh 0.3 --warmup-track-low-thresh 0.1"

# Appended last to the flags of every arm (the last value of a flag wins).
# EXTRA_FLAGS_APPEND carries extra trainer flags from the caller. NOISE_FLAGS,
# ABL_FLAGS and CS_FLAGS come after it so that it cannot undo them.
APPEND="${EXTRA_FLAGS_APPEND:-} ${NOISE_FLAGS} ${ABL_FLAGS} ${CS_FLAGS}"

cd "$REPO"
mkdir -p "$OUT_ROOT"

case "$ARM" in
    cfc22_yolo)
        EXP_ROOT="${OUT_ROOT}/cfc22_yolo${ARM_SUFFIX}" ARMS="offline" \
        EXTRA_TRAIN_FLAGS="$YOLO_TRK_LONG $APPEND" \
        bash experiments/adapt_yolo_cfc22.sh
        ;;
    animaltrack_yolo)
        EXP_ROOT="${OUT_ROOT}/animaltrack_yolo${ARM_SUFFIX}" ARMS="offline" \
        EXTRA_TRAIN_FLAGS="$YOLO_TRK_LONG $APPEND" \
        bash experiments/adapt_yolo_animaltrack.sh
        ;;
    # Fluo-N2DL-HeLa: the detector adapts on TRAIN_DOMAIN (unlabeled sequences)
    # and is evaluated on EVAL_DOMAIN (labeled sequences). Nuclei move a
    # fraction of their width per frame, so the tracker settings are unchanged.
    # The adaptation domain has no annotation, so adapt_yolo_ctc.sh reads the
    # count from the source detector's own trajectories by default. TRAIN_DOMAIN,
    # EVAL_DOMAIN and COUNT_FLAGS pass through the environment.
    ctc_hela_yolo)
        DS=Fluo-N2DL-HeLa
        DS="$DS" EXP_ROOT="${OUT_ROOT}/${ARM}${ARM_SUFFIX}" ARMS="offline" \
        EXTRA_TRAIN_FLAGS="$YOLO_TRK_LONG $APPEND" \
        bash experiments/adapt_yolo_ctc.sh
        ;;
    cfc22_ddetr)
        EXP_ROOT="${OUT_ROOT}/cfc22_ddetr${ARM_SUFFIX}" \
        EXTRA_TRAIN_FLAGS="$FREEZE_FLAGS $TRK_ALL $TRK_LONG $DDETR_CONF_LONG $APPEND" \
        bash experiments/adapt_ddetr_cfc22.sh
        ;;
    animaltrack_ddetr)
        EXP_ROOT="${OUT_ROOT}/animaltrack_ddetr${ARM_SUFFIX}" \
        EXTRA_TRAIN_FLAGS="$FREEZE_FLAGS $TRK_ALL $TRK_LONG $DDETR_CONF_LONG $APPEND" \
        bash experiments/adapt_ddetr_animaltrack.sh
        ;;
    # Fluo-N2DL-HeLa on Deformable DETR: the same split as ctc_hela_yolo.
    # DDETR_CONF_CTC overrides the detection gates.
    ctc_hela_ddetr)
        DS=Fluo-N2DL-HeLa
        DDETR_CONF_CTC="${DDETR_CONF_CTC:-$DDETR_CONF_LONG}"
        DS="$DS" EXP_ROOT="${OUT_ROOT}/${ARM}${ARM_SUFFIX}" \
        EXTRA_TRAIN_FLAGS="$FREEZE_FLAGS $TRK_ALL $TRK_LONG $DDETR_CONF_CTC $APPEND" \
        bash experiments/adapt_ddetr_ctc.sh
        ;;
    *) echo "unknown ARM '$ARM' (cfc22_yolo|animaltrack_yolo|ctc_hela_yolo|cfc22_ddetr|animaltrack_ddetr|ctc_hela_ddetr)"; exit 1 ;;
esac
