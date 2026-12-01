#!/bin/bash
# GATER on the AnimalTrack dumps of both detectors: tubelet re-scoring, then the density remap to the
# frozen source's density. CPU only.
#   bash testtime_eval/animaltrack_rescore.sh
# Recipes (chosen on the source domain): YOLOv5 k=5, low gate 0.01, min length 2, no NMS, canvas 640.
# Deformable DETR k=5, low gate 0.1, min length 2, NMS 0.5, canvas 800.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY=${YOLO_ENV}/bin/python
C=${RUNS_ROOT}/calibration
OUTROOT=${RUNS_ROOT}/rescore
run_block () {  # det dumps_dir low nms image
    local det=$1 dumps=$2 low=$3 nms=$4 img=$5
    local out="$OUTROOT/r5_at_$det"
    mkdir -p "$out"
    echo "recipe: k=5 low=$low nms=$nms min_len=2 image=$img (avg, high 0.3, gamma 1, fwd+bwd)" > "$out/recipe.txt"
    for a in source selftrain trajonly trace; do
        d="$out/$a/rescored"; mkdir -p "$out/$a"
        if [ ! -f "$d/.done" ]; then
            "$PY" "$REPO/testtime_rescore.py" rescore --dets-dir "$dumps/$a/dets_test" --out-dir "$d" --mode avg --high 0.3 \
                --low "$low" --min-len 2 --gamma 1.0 --image-size "$img" --nms "$nms" --k 5 > "$out/$a/rescore.log" 2>&1 \
                && touch "$d/.done" || { echo "RESCORE FAILED $det $a"; continue; }
        fi
        r="$out/$a/remap"
        [ -f "$r/_calib.txt" ] || "$PY" "$REPO/testtime_rescore.py" calibrate --dets-dir "$d" --reference "$dumps/source/dets_test" \
            --out-dir "$r" --gates 0.3 0.1 > "$out/$a/remap.log" 2>&1 || echo "REMAP FAILED $det $a"
        echo "[$(date +%H:%M)] done $det $a"
    done
    touch "$out/.done"
}
run_block ddetr "$C/at_ddetr_dumps" 0.1 0.5 800 &
run_block yolo  "$C/at_yolo_dumps"  0.01 0 640 &
wait
echo "[$(date +%H:%M)] AnimalTrack re-scoring + remap complete"
