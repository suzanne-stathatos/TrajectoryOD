#!/bin/bash
# YOLOv5 adaptation on CFC22: the source detector (trained on kenai-train) adapts
# on all clips of kenai-channel and is evaluated on the same clips.
#
#   bash experiments/adapt_yolo_cfc22.sh                # both arms
#   ARMS=offline bash experiments/adapt_yolo_cfc22.sh
#
# ARMS   offline  pseudo-labels from ByteTrack + Hungarian tracklet stitching
#        online   the same settings with causal ByteTrack only
# Reads  VIDEO_ROOT, ANNOTATIONS_ROOT, DOMAIN, YOLO_CHECKPOINT, EXP_ROOT, PY,
#        EPOCHS, EVAL_EPOCHS, STITCH_MAX_GAP, STITCH_DIST_RATIO, EXTRA_TRAIN_FLAGS.
# The source detector is evaluated first. It is the Source row of both arms.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-${YOLO_ENV}/bin/python}"
VIDEO_ROOT="${VIDEO_ROOT:-${CFC22_ROOT}/frames/cfc++}"
ANNOTATIONS_ROOT="${ANNOTATIONS_ROOT:-${CFC22_ROOT}/annotations_mot}"
EXP_ROOT="${EXP_ROOT:-${ARCHIVE_ROOT}/trace_exps}"
EXTRA_TRAIN_FLAGS="${EXTRA_TRAIN_FLAGS:-}"   # appended last to the trainer flags (set by adapt.sh)
DOMAIN="${DOMAIN:-kenai-channel}"
YOLO_CHECKPOINT="${YOLO_CHECKPOINT:-${REPO}/yolo_train/cfc++/weights/best.pt}"
CUDA_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"

ARMS="${ARMS:-offline online}"
EPOCHS="${EPOCHS:-30}"
EVAL_EPOCHS="${EVAL_EPOCHS:-15 30}"
STITCH_MAX_GAP="${STITCH_MAX_GAP:-30}"
STITCH_DIST_RATIO="${STITCH_DIST_RATIO:-2.0}"

# Training recipe, identical in both arms: only the detection head trains.
IMAGE_SIZE=896
LR=3e-6
TRAINABLE_SET=head
PSEUDO_MIN_LEN=12
PSEUDO_MIN_CONF=0.0

# Evaluation protocol. The evaluation tracker is causal ByteTrack in both arms:
# stitching only shapes the training labels, and a fixed evaluation tracker
# keeps the arms comparable.
EVAL_SCORE_THR=0.001
EVAL_TRACK_TYPE=bytetrack
EVAL_TRACK_IOU=0.01
EVAL_TRACK_MAX_AGE=27
EVAL_TRACK_MIN_HITS=4
EVAL_TRACK_HIGH=0.3
EVAL_TRACK_LOW=0.1
EVAL_TRACK_ANGLE_GATE=180.0
EVAL_AUTO_FRAME_OFFSET=10

cd "$REPO"
[ -f "$YOLO_CHECKPOINT" ] || { echo "ERROR: missing source checkpoint $YOLO_CHECKPOINT"; exit 1; }

run_eval () {
    # run_eval <checkpoint> <output-dir> <tag>
    local ckpt="$1" out="$2" tag="$3"
    if [ -f "${out}/results_${DOMAIN}.json" ]; then
        echo "[$(date +%H:%M:%S)] -- ${tag}: already evaluated"
        return 0
    fi
    mkdir -p "$out"
    echo "[$(date +%H:%M:%S)] EVAL ${tag} (whole ${DOMAIN})"
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PY" "${REPO}/predict.py" \
        --model-type yolo \
        --checkpoint "$ckpt" \
        --yolo-base-checkpoint "$YOLO_CHECKPOINT" \
        --domain "$DOMAIN" \
        --video-root "$VIDEO_ROOT" \
        --annotations-root "$ANNOTATIONS_ROOT" \
        --output-dir "$out" \
        --image-size "$IMAGE_SIZE" \
        --score-threshold "$EVAL_SCORE_THR" \
        --auto-frame-offset "$EVAL_AUTO_FRAME_OFFSET" \
        --track-type "$EVAL_TRACK_TYPE" \
        --track-iou-threshold "$EVAL_TRACK_IOU" \
        --track-max-age "$EVAL_TRACK_MAX_AGE" \
        --track-min-hits "$EVAL_TRACK_MIN_HITS" \
        --track-high-thresh "$EVAL_TRACK_HIGH" \
        --track-low-thresh "$EVAL_TRACK_LOW" \
        --track-angle-gate "$EVAL_TRACK_ANGLE_GATE" \
        --compute-metrics \
        > "${out}/predict.log" 2>&1 \
        || echo "[$(date +%H:%M:%S)] !! ${tag} eval failed - see ${out}/predict.log"
}

# Source detector, the reference of both arms.
run_eval "$YOLO_CHECKPOINT" "${EXP_ROOT}/yolo_cfc22_nofolds_source_baseline_eval" "source-only baseline"

for arm in $ARMS; do
    case "$arm" in
        offline)
            OUTPUT_DIR="${EXP_ROOT}/yolo_cfc22_nofolds_offline_bytetrack_hungarian"
            STITCH_FLAGS="--tracklet-stitching --stitch-max-gap ${STITCH_MAX_GAP} --stitch-dist-ratio ${STITCH_DIST_RATIO}"
            ;;
        online)
            OUTPUT_DIR="${EXP_ROOT}/yolo_cfc22_nofolds_online_bytetrack_control"
            STITCH_FLAGS=""
            ;;
        *) echo "unknown arm '$arm'"; exit 1 ;;
    esac
    FINAL_CKPT="${OUTPUT_DIR}/${DOMAIN}/checkpoint_epoch_$(printf '%03d' "$EPOCHS").pt"

    if [ -f "$FINAL_CKPT" ]; then
        echo "[$(date +%H:%M:%S)] -- ${arm}: already trained through epoch ${EPOCHS}"
    else
        mkdir -p "$OUTPUT_DIR"
        echo "============================================================"
        echo "[$(date +%H:%M:%S)] TRAIN ${arm} arm (whole ${DOMAIN}, ${EPOCHS} epochs)"
        [ -n "$STITCH_FLAGS" ] && echo "  offline: ByteTrack + Hungarian stitch gap=${STITCH_MAX_GAP} dist=${STITCH_DIST_RATIO}"
        echo "============================================================"
        CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PY" "${REPO}/detector_adapt_train.py" \
            --model-type yolo \
            --yolo-checkpoint "$YOLO_CHECKPOINT" \
            --video-root "$VIDEO_ROOT" \
            --domain "$DOMAIN" \
            --annotations-root "$ANNOTATIONS_ROOT" \
            --output-dir "$OUTPUT_DIR" \
            --num-clips -1 \
            --epochs "$EPOCHS" \
            --count-guided-pseudolabels \
            --freeze-pseudo-labels \
            --pseudo-min-track-length "$PSEUDO_MIN_LEN" \
            --pseudo-min-track-conf "$PSEUDO_MIN_CONF" \
            ${STITCH_FLAGS} \
            --yolo-trainable-set "$TRAINABLE_SET" \
            --adaptive-bg-scale 0.0 \
            --warmup-epochs 0 \
            --tracker-transition-epochs 25 \
            --tracker-type bytetrack \
            --warmup-track-high-thresh 0.3 \
            --warmup-track-low-thresh 0.1 \
            --track-high-thresh 0.3 \
            --track-low-thresh 0.1 \
            --warmup-track-min-hits 2 \
            --lr "$LR" \
            --lr-warmup-epochs 3 \
            --lr-warmup-start-factor 0.1 \
            --batch-size 4 \
            --grad-accum-steps 1 \
            --image-size "$IMAGE_SIZE" \
            --max-frames 100 \
            --auto-frame-offset 10 \
            --track-weight 1.0 \
            --track-ce-weight 5.0 \
            --track-bbox-weight 1.0 \
            --track-giou-weight 0.0 \
            --track-count-method per_frame_track \
            --count-target-type unique \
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
            --divergence-abort \
            --divergence-factor 50.0 \
            --save-every 3 \
            --num-diagnostic-clips 0 \
            ${EXTRA_TRAIN_FLAGS:-} \
            2>&1 | tee "${OUTPUT_DIR}/train.log"
    fi

    for epoch in $EVAL_EPOCHS; do
        ckpt="${OUTPUT_DIR}/${DOMAIN}/checkpoint_epoch_$(printf '%03d' "$epoch").pt"
        [ -f "$ckpt" ] || { echo "!! ${arm}: missing ${ckpt}"; continue; }
        run_eval "$ckpt" "${OUTPUT_DIR}/inference_epoch${epoch}" "${arm} epoch ${epoch}"
    done
done

echo ""
echo "=== comparison (matched whole-domain eval) ==="
EXP_ROOT="$EXP_ROOT" DOMAIN="$DOMAIN" "$PY" - <<'PYEOF'
import json, glob, os
EXP_ROOT = os.environ["EXP_ROOT"]
DOMAIN = os.environ.get("DOMAIN", "kenai-channel")

def show(tag, path):
    if not os.path.exists(path):
        return
    r = json.load(open(path))
    det, tq = r.get("detection", {}), r.get("tracking_quality", {})
    print(f"{tag}:")
    print(f"   mAP50 {det.get('mAP50', float('nan')):.4f}  HOTA {tq.get('HOTA', float('nan')):.4f}  "
          f"P {det.get('precision', float('nan')):.3f}  R {det.get('recall', float('nan')):.3f}")

show("source-only (kenai-train YOLO, no adaptation)",
     f"{EXP_ROOT}/yolo_cfc22_nofolds_source_baseline_eval/results_{DOMAIN}.json")
for arm, root in [("online ByteTrack (control)", "yolo_cfc22_nofolds_online_bytetrack_control"),
                  ("OFFLINE ByteTrack+Hungarian", "yolo_cfc22_nofolds_offline_bytetrack_hungarian")]:
    for f in sorted(glob.glob(f"{EXP_ROOT}/{root}/inference_epoch*/results_{DOMAIN}.json")):
        ep = os.path.basename(os.path.dirname(f)).replace("inference_epoch", "")
        show(f"{arm}, epoch {ep}", f)
PYEOF
