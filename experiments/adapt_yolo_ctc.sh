#!/bin/bash
# YOLOv5 adaptation on Fluo-N2DL-HeLa: the source detector (trained on
# Fluo-N2DH-SIM+) adapts on TRAIN_DOMAIN, the unlabeled sequences, and is
# evaluated on EVAL_DOMAIN, the labeled sequences. No evaluated frame is seen
# in training. The recipe is that of adapt_yolo_cfc22.sh.
#
#   DATA=<CTC folder> bash experiments/adapt_yolo_ctc.sh
#   TRAIN_DOMAIN=Fluo-N2DL-HeLa_all bash experiments/adapt_yolo_ctc.sh   # adapt on all sequences
#
# Reads  DATA, VIDEO_ROOT, ANNOTATIONS_ROOT, DS, TRAIN_DOMAIN, EVAL_DOMAIN,
#        YOLO_CHECKPOINT, COUNT_CACHE, COUNT_FLAGS, EXP_ROOT, PY, ARMS,
#        SKIP_BASELINE, EPOCHS, EVAL_EPOCHS, MAX_FRAMES, NUM_CLIPS, EXTRA_TRAIN_FLAGS.
# COUNT_CACHE is the count per window read from the source detector's own
# trajectories (traceu_count_cache.py). It replaces the annotated count.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-${YOLO_ENV}/bin/python}"
DATA="${DATA:-${CTC_ROOT}}"
VIDEO_ROOT="${VIDEO_ROOT:-${DATA}/frames}"
ANNOTATIONS_ROOT="${ANNOTATIONS_ROOT:-${DATA}/annotations_mot}"
DS="${DS:-Fluo-N2DL-HeLa}"
TRAIN_DOMAIN="${TRAIN_DOMAIN:-${DS}_adapt}"
EVAL_DOMAIN="${EVAL_DOMAIN:-${DS}_eval}"
EXP_ROOT="${EXP_ROOT:-${DATA}/exps/yolo_${DS}}"
EXTRA_TRAIN_FLAGS="${EXTRA_TRAIN_FLAGS:-}"   # appended last to the trainer flags (set by adapt.sh)
YOLO_CHECKPOINT="${YOLO_CHECKPOINT:-${DATA}/preflight/yolo_src_simplus/weights/best.pt}"
COUNT_CACHE="${COUNT_CACHE:-${DATA}/preflight/source_cw_${TRAIN_DOMAIN}.json}"
CUDA_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"

ARMS="${ARMS:-offline}"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
EPOCHS="${EPOCHS:-30}"
EVAL_EPOCHS="${EVAL_EPOCHS:-15 30}"
STITCH_MAX_GAP="${STITCH_MAX_GAP:-30}"
STITCH_DIST_RATIO="${STITCH_DIST_RATIO:-2.0}"
MAX_FRAMES="${MAX_FRAMES:-100}"
NUM_CLIPS="${NUM_CLIPS:--1}"

IMAGE_SIZE=896
LR=3e-6
TRAINABLE_SET=head
PSEUDO_MIN_LEN=12
PSEUDO_MIN_CONF=0.0

# Default: the count comes from COUNT_CACHE and windows start at frame 0, so no
# annotation is read. COUNT_FLAGS="" uses the annotated count instead, which
# needs a labeled TRAIN_DOMAIN.
if [ -z "${COUNT_FLAGS+x}" ]; then
    [ -f "$COUNT_CACHE" ] || { echo "ERROR: missing source-model count cache $COUNT_CACHE (run traceu_count_cache.py)"; exit 1; }
    COUNT_FLAGS="--frame-offset 0 --auto-frame-offset -1 --count-target-source source_model --count-source-cache ${COUNT_CACHE} --no-count-guided-pseudolabels"
fi

EVAL_SCORE_THR=0.001
EVAL_TRACK_TYPE=bytetrack
EVAL_TRACK_IOU=0.01
EVAL_TRACK_MAX_AGE=27
EVAL_TRACK_MIN_HITS=4
EVAL_TRACK_HIGH=0.3
EVAL_TRACK_LOW=0.1
EVAL_TRACK_ANGLE_GATE=180.0

cd "$REPO"
[ -f "$YOLO_CHECKPOINT" ] || { echo "ERROR: missing source checkpoint $YOLO_CHECKPOINT"; exit 1; }
[ -d "${VIDEO_ROOT}/${TRAIN_DOMAIN}" ] || { echo "ERROR: missing train domain ${VIDEO_ROOT}/${TRAIN_DOMAIN}"; exit 1; }
[ -d "${VIDEO_ROOT}/${EVAL_DOMAIN}" ] || { echo "ERROR: missing eval domain ${VIDEO_ROOT}/${EVAL_DOMAIN}"; exit 1; }

run_eval () {
    # run_eval <checkpoint> <output-dir> <tag>: whole labeled clips, causal ByteTrack
    local ckpt="$1" out="$2" tag="$3"
    if [ -f "${out}/results_${EVAL_DOMAIN}.json" ]; then
        echo "[$(date +%H:%M:%S)] -- ${tag}: already evaluated"
        return 0
    fi
    mkdir -p "$out"
    echo "[$(date +%H:%M:%S)] EVAL ${tag} (whole ${EVAL_DOMAIN})"
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PY" "${REPO}/predict.py" \
        --model-type yolo \
        --checkpoint "$ckpt" \
        --yolo-base-checkpoint "$YOLO_CHECKPOINT" \
        --domain "$EVAL_DOMAIN" \
        --video-root "$VIDEO_ROOT" \
        --annotations-root "$ANNOTATIONS_ROOT" \
        --output-dir "$out" \
        --image-size "$IMAGE_SIZE" \
        --score-threshold "$EVAL_SCORE_THR" \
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

if [ "$SKIP_BASELINE" != "1" ]; then
    run_eval "$YOLO_CHECKPOINT" "${EXP_ROOT}/yolo_${DS}_source_baseline_eval" "source-only baseline"
fi

for arm in $ARMS; do
    case "$arm" in
        offline)
            OUTPUT_DIR="${EXP_ROOT}/yolo_${DS}_${TRAIN_DOMAIN##*_}_offline_bytetrack_hungarian"
            STITCH_FLAGS="--tracklet-stitching --stitch-max-gap ${STITCH_MAX_GAP} --stitch-dist-ratio ${STITCH_DIST_RATIO}"
            ;;
        online)
            OUTPUT_DIR="${EXP_ROOT}/yolo_${DS}_${TRAIN_DOMAIN##*_}_online_bytetrack_control"
            STITCH_FLAGS=""
            ;;
        *) echo "unknown arm '$arm'"; exit 1 ;;
    esac
    FINAL_CKPT="${OUTPUT_DIR}/${TRAIN_DOMAIN}/checkpoint_epoch_$(printf '%03d' "$EPOCHS").pt"

    if [ -f "$FINAL_CKPT" ]; then
        echo "[$(date +%H:%M:%S)] -- ${arm}: already trained through epoch ${EPOCHS}"
    else
        mkdir -p "$OUTPUT_DIR"
        echo "============================================================"
        echo "[$(date +%H:%M:%S)] TRAIN ${arm} arm (adapt on ${TRAIN_DOMAIN}, ${EPOCHS} epochs; eval on ${EVAL_DOMAIN})"
        echo "  count flags: ${COUNT_FLAGS:-<GT count>}"
        echo "============================================================"
        CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$PY" "${REPO}/detector_adapt_train.py" \
            --model-type yolo \
            --yolo-checkpoint "$YOLO_CHECKPOINT" \
            --video-root "$VIDEO_ROOT" \
            --domain "$TRAIN_DOMAIN" \
            --annotations-root "$ANNOTATIONS_ROOT" \
            --output-dir "$OUTPUT_DIR" \
            --num-clips "$NUM_CLIPS" \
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
            --max-frames "$MAX_FRAMES" \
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
            --max-track-queries 512 \
            --drop-loss-prob 0.4 \
            --drop-loss-epochs 10 \
            --divergence-abort \
            --divergence-factor 50.0 \
            --save-every 3 \
            --num-diagnostic-clips 0 \
            ${COUNT_FLAGS} \
            ${EXTRA_TRAIN_FLAGS:-} \
            2>&1 | tee "${OUTPUT_DIR}/train.log"
    fi

    for epoch in $EVAL_EPOCHS; do
        ckpt="${OUTPUT_DIR}/${TRAIN_DOMAIN}/checkpoint_epoch_$(printf '%03d' "$epoch").pt"
        [ -f "$ckpt" ] || { echo "!! ${arm}: missing ${ckpt}"; continue; }
        run_eval "$ckpt" "${OUTPUT_DIR}/inference_epoch${epoch}" "${arm} epoch ${epoch}"
    done
done

echo ""
echo "=== comparison (matched whole-${EVAL_DOMAIN} eval) ==="
EXP_ROOT="$EXP_ROOT" EVAL_DOMAIN="$EVAL_DOMAIN" DS="$DS" "$PY" - <<'PYEOF'
import json, glob, os
EXP_ROOT = os.environ["EXP_ROOT"]; DOM = os.environ["EVAL_DOMAIN"]; DS = os.environ["DS"]
def show(tag, path):
    if not os.path.exists(path):
        return
    r = json.load(open(path)); det, tq = r.get("detection", {}), r.get("tracking_quality", {})
    print(f"{tag}:\n   mAP50 {det.get('mAP50', float('nan')):.4f}  HOTA {tq.get('HOTA', float('nan')):.4f}  "
          f"P {det.get('precision', float('nan')):.3f}  R {det.get('recall', float('nan')):.3f}")
show("source-only (no adaptation)", f"{EXP_ROOT}/yolo_{DS}_source_baseline_eval/results_{DOM}.json")
for f in sorted(glob.glob(f"{EXP_ROOT}/yolo_{DS}_*_bytetrack_*/inference_epoch*/results_{DOM}.json")):
    show(f"{f.split('/')[-3]}, {f.split('/')[-2]}", f)
PYEOF
