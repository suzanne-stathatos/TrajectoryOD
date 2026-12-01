#!/bin/bash
# Sensitivity of TRACE to the tracker used for pseudo-label selection, YOLOv5 on
# CFC22 (all clips of kenai-channel). Each arm changes one setting of the control recipe:
# minimum hits (mh), maximum track age (ma) or minimum track length (L).
#
#   ARM=mh1 bash experiments/tracker_hparam_yolo_cfc22.sh
#
# ARM    control | mh1 | mh4 | ma10 | ma60 | L1 | L24
#        (control: minimum hits 2, maximum age 30, minimum length 12)
# Reads  VIDEO_ROOT, ANNOTATIONS_ROOT, DOMAIN, YOLO_CHECKPOINT, EXP_ROOT, PY, EPOCHS,
#        NUM_CLIPS, SAVE_EVERY, EVAL_EPOCHS, MATCHED_EVAL_ROOT, OUT_SUFFIX, EXTRA_TRAIN_FLAGS.
# A changed setting is passed for the warmup and the strict tracker alike, so the
# labels, selected in epoch 1 and then frozen, use it. Evaluation is the same in all arms.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail

ARM="${ARM:?set ARM=control|mh1|mh4|ma10|ma60|L1|L24}"

# Control values: minimum hits 2 (the warmup flag is the one in effect, because
# the labels are selected in epoch 1), maximum age unset (default 30), minimum length 12.
LMIN=12
MH_FLAGS=(--warmup-track-min-hits 2)
MA_FLAGS=()
case "$ARM" in
    control) ;;
    mh1)  MH_FLAGS=(--warmup-track-min-hits 1 --track-min-hits 1) ;;
    mh4)  MH_FLAGS=(--warmup-track-min-hits 4 --track-min-hits 4) ;;
    ma10) MA_FLAGS=(--warmup-track-max-age 10 --track-max-age 10) ;;
    ma60) MA_FLAGS=(--warmup-track-max-age 60 --track-max-age 60) ;;
    L1)   LMIN=1 ;;
    L24)  LMIN=24 ;;
    *) echo "unknown ARM=$ARM"; exit 1 ;;
esac
ARM_TAG="trkhp_${ARM}"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-${YOLO_ENV}/bin/python}"
VIDEO_ROOT="${VIDEO_ROOT:-${CFC22_ROOT}/frames/cfc++}"
ANNOTATIONS_ROOT="${ANNOTATIONS_ROOT:-${CFC22_ROOT}/annotations_mot}"
EXP_ROOT="${EXP_ROOT:-${ARCHIVE_ROOT}/trace_exps}"
# Optional extra trainer flags and a suffix for the output folders.
EXTRA_TRAIN_FLAGS="${EXTRA_TRAIN_FLAGS:-}"
OUT_SUFFIX="${OUT_SUFFIX:-}"
DOMAIN="${DOMAIN:-kenai-channel}"
YOLO_CHECKPOINT="${YOLO_CHECKPOINT:-${REPO}/yolo_train/cfc++/weights/best.pt}"
EPOCHS="${EPOCHS:-60}"
NUM_CLIPS="${NUM_CLIPS:--1}"
SAVE_EVERY="${SAVE_EVERY:-3}"
EVAL_EPOCHS="${EVAL_EPOCHS:-15 30 60}"
MATCHED_EVAL_ROOT="${MATCHED_EVAL_ROOT:-${EXP_ROOT}/kenai_allclips_matched_trkhp${OUT_SUFFIX}}"

OUT="${EXP_ROOT}/yolo_per_frame_track_head_allclips_${EPOCHS}ep_${ARM_TAG}${OUT_SUFFIX}"
# Evaluation protocol, the same in all arms.
SCORE_THR=0.001
IMAGE_SIZE=896
TRACK_TYPE=bytetrack
TRACK_IOU=0.01
TRACK_MAX_AGE=27
TRACK_MIN_HITS=4
TRACK_HIGH=0.3
TRACK_LOW=0.1
TRACK_ANGLE_GATE=180.0
AUTO_FRAME_OFFSET=10

export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0
cd "$REPO"

FINAL_CKPT="${OUT}/${DOMAIN}/checkpoint_epoch_$(printf '%03d' "${EPOCHS}").pt"
echo "=== tracker-hparam FULL-SET arm: ${ARM_TAG} (L_min=${LMIN} mh='${MH_FLAGS[*]}' ma='${MA_FLAGS[*]:-control}') ==="
echo "    domain: ${DOMAIN} (all clips, transductive)   out: ${OUT}"

if [ -f "${FINAL_CKPT}" ]; then
    echo "[$(date +%H:%M:%S)] -- already trained through epoch ${EPOCHS}"
else
    mkdir -p "${OUT}"
    echo "============================================================"
    echo "[$(date +%H:%M:%S)] TRAIN ${ARM_TAG} full-set (head, lr 3e-6, ${EPOCHS} ep)"
    echo "============================================================"
    "$PY" "${REPO}/detector_adapt_train.py" \
        ${EXTRA_TRAIN_FLAGS} \
        --model-type yolo \
        --yolo-checkpoint "${YOLO_CHECKPOINT}" \
        --video-root "${VIDEO_ROOT}" \
        --domain "${DOMAIN}" \
        --annotations-root "${ANNOTATIONS_ROOT}" \
        --output-dir "${OUT}" \
        --num-clips "${NUM_CLIPS}" \
        --epochs "${EPOCHS}" \
        --count-guided-pseudolabels \
        --freeze-pseudo-labels \
        --pseudo-min-track-length "${LMIN}" \
        --pseudo-min-track-conf 0.0 \
        --yolo-trainable-set head \
        --adaptive-bg-scale 0.0 \
        --warmup-epochs 0 \
        --tracker-transition-epochs 25 \
        --tracker-type bytetrack \
        --warmup-track-high-thresh 0.3 \
        --warmup-track-low-thresh 0.1 \
        --track-high-thresh 0.3 \
        --track-low-thresh 0.1 \
        "${MH_FLAGS[@]}" \
        ${MA_FLAGS[@]+"${MA_FLAGS[@]}"} \
        --lr 3e-6 \
        --lr-warmup-epochs 3 \
        --lr-warmup-start-factor 0.1 \
        --batch-size 4 \
        --grad-accum-steps 1 \
        --image-size "${IMAGE_SIZE}" \
        --max-frames 100 \
        --auto-frame-offset "${AUTO_FRAME_OFFSET}" \
        --track-weight 1.0 \
        --track-ce-weight 5.0 \
        --track-bbox-weight 1.0 \
        --track-giou-weight 0.0 \
        --track-count-method per_frame_track \
        --count-target-type unique \
        --max-zero-target-frac 1.0 \
        --count-loss-weight 5.0 \
        --count-loss-warmup-epochs 3 \
        --count-loss-warmup-start-factor 0.05 \
        --count-penalty-weight 1.0 \
        --overcounting-penalty-weight 0.25 \
        --undercounting-penalty-weight 0.25 \
        --untracked-penalty-weight 0.0 \
        --background-loss-weight 0.3 \
        --no-bg-untracked-rescaling \
        --max-track-queries 100 \
        --drop-loss-prob 0.4 \
        --drop-loss-epochs 10 \
        --save-every "${SAVE_EVERY}" \
        --num-diagnostic-clips 5 \
        --diagnostic-epoch-interval 10 \
        --divergence-abort \
        --divergence-factor 50.0 \
        2>&1 | tee "${OUT}/train.log" || \
        echo "[$(date +%H:%M:%S)] !! training exited nonzero (divergence-abort?) — evaluating whatever checkpoints exist"
fi

# Evaluation at fixed epochs on all clips of the domain.
for E in ${EVAL_EPOCHS}; do
    pad=$(printf '%03d' "${E}")
    CK="${OUT}/${DOMAIN}/checkpoint_epoch_${pad}.pt"
    EV="${MATCHED_EVAL_ROOT}/${ARM_TAG}/epoch${E}"
    if [ ! -f "$CK" ]; then
        echo "[$(date +%H:%M:%S)] !! missing ${CK} — skipping epoch ${E} eval"
        continue
    fi
    if [ -f "${EV}/results_${DOMAIN}.json" ]; then
        echo "[$(date +%H:%M:%S)] -- epoch ${E}: already matched-evaluated"
        continue
    fi
    mkdir -p "$EV"
    echo "[$(date +%H:%M:%S)] MATCHED EVAL ${ARM_TAG} epoch ${E} (all clips)"
    "$PY" "${REPO}/predict.py" \
        --model-type yolo \
        --checkpoint "$CK" \
        --yolo-base-checkpoint "$YOLO_CHECKPOINT" \
        --domain "$DOMAIN" \
        --video-root "$VIDEO_ROOT" \
        --annotations-root "$ANNOTATIONS_ROOT" \
        --output-dir "$EV" \
        --image-size "$IMAGE_SIZE" \
        --score-threshold "$SCORE_THR" \
        --auto-frame-offset "$AUTO_FRAME_OFFSET" \
        --track-type "$TRACK_TYPE" \
        --track-iou-threshold "$TRACK_IOU" \
        --track-max-age "$TRACK_MAX_AGE" \
        --track-min-hits "$TRACK_MIN_HITS" \
        --track-high-thresh "$TRACK_HIGH" \
        --track-low-thresh "$TRACK_LOW" \
        --track-angle-gate "$TRACK_ANGLE_GATE" \
        --compute-metrics \
        > "${EV}/predict.log" 2>&1 || echo "[$(date +%H:%M:%S)] !! epoch ${E} matched eval failed — see ${EV}/predict.log"
done

echo ""
echo "[$(date +%H:%M:%S)] ${ARM_TAG} full-set complete. Matched results: ${MATCHED_EVAL_ROOT}/${ARM_TAG}/epoch*/results_${DOMAIN}.json"
