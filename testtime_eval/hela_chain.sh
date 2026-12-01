#!/bin/bash
# GATER on the Fluo-N2DL-HeLa 3x2-tile dumps of both detectors: tubelet re-scoring, then the density remap to
# the frozen source's density, with local HOTA evaluations (CPU) and the calibration rows (calibration_metrics.py).
#   DETS="ddetr" bash testtime_eval/hela_chain.sh              # Deformable DETR runs
#   DETS="yolo"  bash testtime_eval/hela_chain.sh              # YOLOv5 runs
#   DETS="ddetr" ARMS=ports bash testtime_eval/hela_chain.sh   # the other methods on the shared Deformable DETR
# Recipes (chosen on the source domain): YOLOv5 k=5, low gate 0.01, min length 2, no NMS, canvas 896.
# Deformable DETR k=5, low gate 0.1, min length 2, NMS 0.5, canvas 800.
# Environment: DETS, ARMS, OUTC (output folder of the calibration rows), REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY=${YOLO_ENV}/bin/python
C=${RUNS_ROOT}/calibration
OUTROOT=${RUNS_ROOT}/rescore
DATA=${CTC_ROOT}
DOM=Fluo-N2DL-HeLa_t3x2_eval
P=$DATA/preflight
L=$DATA/exps/hpc/microscopy_hela_t3x2
DETS="${DETS:-ddetr yolo}"
mkdir -p $OUTROOT/_logs

PORTS=$DATA/exps/hpc/ddetr_samebb_ctc_hela   # the other methods (reported model: student for MIC, teacher otherwise)
dump_of () {  # det arm -> raw dets dir
    case "$1:$2" in
        ddetr:port_mic_cal)    echo "$PORTS/mic_cal/eval_stu/dets_$DOM" ;;
        ddetr:port_mic)        echo "$PORTS/mic/eval_stu/dets_$DOM" ;;
        ddetr:port_ddt_cal)    echo "$PORTS/ddt_cal/eval_tch/dets_$DOM" ;;
        ddetr:port_ddt)        echo "$PORTS/ddt/eval_tch/dets_$DOM" ;;
        ddetr:port_titan_cal)  echo "$PORTS/titan_cal/eval_tch/dets_$DOM" ;;
        ddetr:port_titan)      echo "$PORTS/titan/eval_tch/dets_$DOM" ;;
        ddetr:port_at_sf_cal)  echo "$PORTS/at_sf_cal/eval_tch/dets_$DOM" ;;
        ddetr:port_wsco_cal)   echo "$PORTS/wsco_cal/eval_tch/dets_$DOM" ;;
        ddetr:source)    echo "$P/dump_ddetr_$DOM/dets" ;;
        ddetr:selftrain) echo "$L/ctc_hela_ddetr_frozen_selftrain/adapt/inference_epoch30/dets" ;;
        ddetr:trajonly)  echo "$L/ctc_hela_ddetr_frozen_trajonly/adapt/inference_epoch30/dets" ;;
        ddetr:traceu)    echo "$L/ctc_hela_ddetr_frozen_srcmodel/adapt/inference_epoch30/dets" ;;
        yolo:source)     echo "$P/dump_simplus_$DOM/dets" ;;
        yolo:selftrain)  echo "$L/ctc_hela_yolo_frozen_selftrain/yolo_Fluo-N2DL-HeLa_adapt_offline_bytetrack_hungarian/dump_ep30/dets" ;;
        yolo:trajonly)   echo "$L/ctc_hela_yolo_frozen_trajonly/yolo_Fluo-N2DL-HeLa_adapt_offline_bytetrack_hungarian/dump_ep30/dets" ;;
        yolo:traceu)     echo "$L/ctc_hela_yolo_frozen/yolo_Fluo-N2DL-HeLa_adapt_offline_bytetrack_hungarian/dump_ep30/dets" ;;
        yolo:transd)     echo "$L/ctc_hela_yolo_frozen/yolo_Fluo-N2DL-HeLa_all_offline_bytetrack_hungarian/dump_ep30/dets" ;;
    esac
}
evalone () {  # det dets_dir out_dir
    local det=$1 dd=$2 out=$3 img=896; [ "$det" = ddetr ] && img=800
    ls "$out"/results_*.json >/dev/null 2>&1 && return 0
    mkdir -p "$out"
    CUDA_VISIBLE_DEVICES="" $PY $REPO/predict.py --model-type detfile --detections-dir "$dd" --domain $DOM \
        --video-root $DATA/frames --annotations-root $DATA/annotations_mot --output-dir "$out" --image-size $img \
        --score-threshold 0.001 --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
        --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 --compute-metrics > "$out/predict.log" 2>&1 \
        || echo "EVAL FAILED $out"
}
for det in $DETS; do
    if [ "$det" = ddetr ]; then low=0.1; nms=0.5; img=800; arms="source selftrain trajonly traceu"; else low=0.01; nms=0; img=896; arms="source selftrain trajonly traceu transd"; fi
    # ARMS=ports: the other methods on the shared Deformable DETR, scored into the same output folder.
    [ "${ARMS:-}" = ports ] && arms="port_mic_cal port_mic port_ddt_cal port_ddt port_titan_cal port_titan port_at_sf_cal port_wsco_cal"
    out="$OUTROOT/hela_$det"; mkdir -p "$out"
    echo "recipe: k=5 low=$low nms=$nms min_len=2 image=$img (avg, high 0.3, gamma 1, fwd+bwd); remap gates 0.3/0.1 to the frozen source on the same tiles" > "$out/recipe.txt"
    ref=$(dump_of $det source)
    EXTRA=""; ROWS=""
    for a in $arms; do
        raw=$(dump_of $det $a); [ -d "$raw" ] && [ "$(ls $raw/*.json 2>/dev/null | wc -l)" = 12 ] || { echo "missing dump $det $a: $raw"; continue; }
        d="$out/$a/rescored"; mkdir -p "$out/$a"
        if [ ! -f "$d/.done" ]; then
            $PY $REPO/testtime_rescore.py rescore --dets-dir "$raw" --out-dir "$d" --mode avg --high 0.3 --low $low --min-len 2 \
                --gamma 1.0 --image-size $img --nms $nms --k 5 > "$out/$a/rescore.log" 2>&1 && touch "$d/.done" || { echo "RESCORE FAILED $det $a"; continue; }
        fi
        [ -f "$out/$a/raw_remap/_calib.txt" ] || $PY $REPO/testtime_rescore.py calibrate --dets-dir "$raw" --reference "$ref" --out-dir "$out/$a/raw_remap" --gates 0.3 0.1 > "$out/$a/raw_remap.log" 2>&1 || echo "REMAP(raw) FAILED $det $a"
        [ -f "$out/$a/avg_remap/_calib.txt" ] || $PY $REPO/testtime_rescore.py calibrate --dets-dir "$d" --reference "$ref" --out-dir "$out/$a/avg_remap" --gates 0.3 0.1 > "$out/$a/avg_remap.log" 2>&1 || echo "REMAP(avg) FAILED $det $a"
        evalone $det "$raw" "$out/$a/eval_raw"
        evalone $det "$d" "$out/$a/eval_avg"
        evalone $det "$out/$a/raw_remap" "$out/$a/eval_raw_remap"
        evalone $det "$out/$a/avg_remap" "$out/$a/eval_avg_remap"
        EXTRA="$EXTRA --extra hela_${det}_${a}_raw=$det=$raw=$out/$a/eval_raw"
        EXTRA="$EXTRA --extra hela_${det}_${a}_avg=$det=$d=$out/$a/eval_avg"
        EXTRA="$EXTRA --extra hela_${det}_${a}_raw_remap=$det=$out/$a/raw_remap=$out/$a/eval_raw_remap"
        EXTRA="$EXTRA --extra hela_${det}_${a}_avg_remap=$det=$out/$a/avg_remap=$out/$a/eval_avg_remap"
        ROWS="$ROWS,hela_${det}_${a}_raw,hela_${det}_${a}_avg,hela_${det}_${a}_raw_remap,hela_${det}_${a}_avg_remap"
        echo "[$(date +%H:%M)] done $det $a"
    done
    ROWS=${ROWS#,}
    cd $REPO
    $PY evaluation/calibration_metrics.py --out ${OUTC:-$C/hela} --ann $DATA/annotations_mot/$DOM --auto-offset -1 --workers 12 --rows "$ROWS" $EXTRA \
        > $OUTROOT/_logs/hela_${det}_metrics.log 2>&1 || echo "metrics rc=$? (see $OUTROOT/_logs/hela_${det}_metrics.log)"
    grep -E "^\| hela_" $C/hela/calibration_table.md 2>/dev/null | grep "hela_${det}_" | cut -c1-200
    touch "$out/.done"
done
echo "[$(date +%H:%M)] HeLa chain complete for: $DETS"
