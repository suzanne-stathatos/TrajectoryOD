#!/bin/bash
# =============================================================================
# Adaptation of the Deformable DETR source detector on Fluo-N2DL-HeLa.
# experiments/adapt.sh calls this script (ARM=ctc_hela_ddetr) and passes the label policy,
# the tracker settings, the detection gates and the ablation in EXTRA_TRAIN_FLAGS.
# Run it through adapt.sh. On its own it trains the bare recipe without them.
#
# Reads     EXP_ROOT (output folder), EXTRA_TRAIN_FLAGS, PY,
#           DATA, VIDEO_ROOT, ANNOTATIONS_ROOT, DDETR_CHECKPOINT,
#           TRAIN_DOMAIN, EVAL_DOMAIN, MAX_FRAMES, EPOCHS, EVAL_EPOCHS.
# The detector adapts on TRAIN_DOMAIN (unlabeled sequences) and is evaluated on
# EVAL_DOMAIN (labeled sequences). The source is trained on Fluo-N2DH-SIM+ with
# 1 class and 300 queries. After training, predict.py scores the checkpoints on
# EVAL_DOMAIN and writes the raw detections that the test-time steps read.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EXP_ROOT="${EXP_ROOT:?set EXP_ROOT to the output folder}"
source "${REPO}/experiments/adapt_ddetr_common.sh"
cd "$REPO"

DS="${DS:-Fluo-N2DL-HeLa}"
CTC_DATA="${DATA:-${CTC_ROOT}}"
TRAIN_DOMAIN="${TRAIN_DOMAIN:-${DS}_t3x2_adapt}"
EVAL_DOMAIN="${EVAL_DOMAIN:-${DS}_t3x2_eval}"
_out="${EXP_ROOT}/${TRAIN_DOMAIN##*_}"
run_ddetr "$_out" "$TRAIN_DOMAIN" \
    "${VIDEO_ROOT:-${CTC_DATA}/frames}" \
    "${ANNOTATIONS_ROOT:-${CTC_DATA}/annotations_mot}" \
    "${DDETR_CHECKPOINT:-${CTC_DATA}/ddetr_source/model_best.pth}" \
    "--ddetr-num-classes 1 --ddetr-num-queries 300 \
     --epochs ${EPOCHS:-30} --lr-warmup-epochs 10 --count-loss-warmup-epochs 10 \
     --drop-loss-epochs 10 --max-frames ${MAX_FRAMES:-23} --frame-offset 0 --save-every 5"
_rc=$?
[ "$_rc" -eq 0 ] || exit "$_rc"
for ep in ${EVAL_EPOCHS:-15 30}; do
    ckpt="${_out}/${TRAIN_DOMAIN}/checkpoint_epoch_$(printf '%03d' "$ep").pt"
    [ -f "$ckpt" ] || { echo "!! missing ${ckpt}"; continue; }
    evd="${_out}/inference_epoch${ep}"; mkdir -p "$evd/dets"
    echo "[$(date +%H:%M:%S)] EVAL epoch ${ep} on ${EVAL_DOMAIN} (DDETR, matched protocol)"
    "${PY:-python}" predict.py --model-type deformable_detr --checkpoint "$ckpt" \
        --ddetr-num-classes 1 --ddetr-num-queries 300 \
        --domain "$EVAL_DOMAIN" --video-root "${VIDEO_ROOT:-${CTC_DATA}/frames}" \
        --annotations-root "${ANNOTATIONS_ROOT:-${CTC_DATA}/annotations_mot}" \
        --output-dir "$evd" --image-size 800 --score-threshold 0.001 \
        --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
        --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 \
        --dump-detections "$evd/dets" --compute-metrics > "$evd/predict.log" 2>&1 \
        || echo "!! eval failed for epoch ${ep} (see $evd/predict.log)"
    "${PY:-python}" - "$evd/results_${EVAL_DOMAIN}.json" <<'PYEOF'
import json, sys, os
p = sys.argv[1]
if os.path.exists(p):
    r = json.load(open(p)); d = r.get("detection", {}); t = r.get("tracking_quality", {})
    print(f"   mAP50 {d.get('mAP50', float('nan')):.4f}  HOTA {t.get('HOTA', float('nan')):.4f}  P {d.get('precision', float('nan')):.3f}  R {d.get('recall', float('nan')):.3f}")
PYEOF
done
