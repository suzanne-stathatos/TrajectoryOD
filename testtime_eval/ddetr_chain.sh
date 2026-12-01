#!/bin/bash
# Test-time step and evaluation for every Deformable DETR run listed by ddetr_manifest.py, starting from its
# NMS'd dump (<root>/<key>/nms, written by ddetr_nms.sh). The NMS'd source dump is the reference of the remap.
#   avg        = tubelet re-scoring (k=5, low gate 0.1, min length 2, NMS 0.5, canvas 800)
#   raw_remap  = density remap of the NMS'd dump to the source's density at the tracker gates
#   avg_remap  = re-scoring, then the remap (GATER)
#   eval_*     = predict.py --model-type detfile at the dataset's fixed evaluation tracker
#   calib      = calibration_metrics.py rows (D-ECE, gap, densities, AP50) for every dump -> <root>/calib
#   bash testtime_eval/ddetr_chain.sh <cfc22|animaltrack|hela> [key ...]   # runs in parallel
#   bash testtime_eval/ddetr_chain.sh <cfc22|animaltrack|hela> --calib     # afterwards: the calibration rows
# Environment: P (parallel runs, default 10), CALIB_OUT, CALIB_KEYS, REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
DS=${1:?cfc22|animaltrack|hela}; shift
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; PY=${YOLO_ENV}/bin/python
P=${P:-10}
case $DS in
  cfc22)       DOM=kenai-channel; VR=${CFC22_ROOT}/frames/cfc++; AR=${CFC22_ROOT}/annotations_mot; OFF="--auto-frame-offset 10"
               TRK="--track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4"; GH=0.3; GL=0.1; GLK=ddetr; CAL_ANN=$AR/kenai-channel; CAL_OFF=10 ;;
  animaltrack) DOM=test; VR=${WORK_ROOT}/nms025/fakeframes/animaltrack/frames; AR=${RUNS_ROOT}/animaltrack_annotations_mot; OFF="--frame-offset 0"
               TRK="--track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 3"; GH=0.3; GL=0.1; GLK=ddetr; CAL_ANN=$AR/test; CAL_OFF=0 ;;
  hela)        DOM=Fluo-N2DL-HeLa_t3x2_eval; VR=${CTC_ROOT}/frames; AR=${CTC_ROOT}/annotations_mot; OFF=""
               TRK="--track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4"; GH=0.3; GL=0.1; GLK=ddetr; CAL_ANN=$AR/$DOM; CAL_OFF=-1 ;;
  *) echo "unknown ds $DS (valid: cfc22 animaltrack hela)"; exit 1 ;;
esac
ROOT=$(python3 $REPO/testtime_eval/ddetr_manifest.py $DS | head -1 | awk '{print $5}')
REF=$(PYTHONPATH=$REPO/testtime_eval python3 -c "import ddetr_manifest as m; print(m.REFERENCE['$DS'])")
REFDIR=$ROOT/$REF/nms
LOG=$ROOT/_chain.log; mkdir -p $ROOT

evalone () {  # dets_dir out_dir
    [ -f "$2/results_$DOM.json" ] && return 0
    mkdir -p "$2"
    ( cd $REPO && CUDA_VISIBLE_DEVICES="" $PY predict.py --model-type detfile --detections-dir "$1" --domain $DOM --video-root $VR \
        --annotations-root $AR --output-dir "$2" --image-size 800 $OFF --score-threshold 0.001 $TRK \
        --track-high-thresh $GH --track-low-thresh $GL --track-angle-gate 180.0 --compute-metrics ) > "$2/predict.log" 2>&1 \
        || { echo "EVAL FAILED $2 (rc=$?)"; tail -3 "$2/predict.log"; return 1; }
}
run_arm () {  # key role
    local key=$1 role=$2 d=$ROOT/$1
    for i in $(seq 1 240); do [ -f $d/nms/.done ] && [ -f $REFDIR/.done ] && break; sleep 15; done
    [ -f $d/nms/.done ] && [ -f $REFDIR/.done ] || { echo "[$(date +%H:%M)] $DS $key: NMS dump or reference not ready"; return 1; }
    local t0=$(date +%s)
    evalone $d/nms $d/eval_raw
    if [ "$role" = full ]; then
        [ -f $d/avg/.done ] || { $PY $REPO/testtime_rescore.py rescore --dets-dir $d/nms --out-dir $d/avg --mode avg --high 0.3 --low 0.1 \
            --min-len 2 --gamma 1.0 --image-size 800 --nms 0.5 --k 5 > $d/rescore.log 2>&1 && touch $d/avg/.done || echo "RESCORE FAILED $DS $key"; }
        [ -f $d/avg_remap/_calib.txt ] || $PY $REPO/testtime_rescore.py calibrate --dets-dir $d/avg --reference $REFDIR --out-dir $d/avg_remap --gates $GH $GL > $d/avg_remap.log 2>&1 || echo "REMAP(avg) FAILED $DS $key"
        [ -f $d/raw_remap/_calib.txt ] || $PY $REPO/testtime_rescore.py calibrate --dets-dir $d/nms --reference $REFDIR --out-dir $d/raw_remap --gates $GH $GL > $d/raw_remap.log 2>&1 || echo "REMAP(raw) FAILED $DS $key"
        evalone $d/raw_remap $d/eval_raw_remap
        evalone $d/avg $d/eval_avg; evalone $d/avg_remap $d/eval_avg_remap
    fi
    local line="[$(date +%H:%M)] $DS $key ($role) done in $(( ($(date +%s)-t0)/60 )) min:"
    for e in eval_raw eval_avg eval_raw_remap eval_avg_remap; do
        f=$d/$e/results_$DOM.json; [ -f $f ] || continue
        line="$line $e=$($PY -c "import json; r=json.load(open('$f')); print('%.4f/%.4f/%d'%(r['detection']['mAP50'], r['tracking_quality']['HOTA'], r['counting']['total_pred_tracks']))")"
    done
    echo "$line" | tee -a $LOG
}
export -f evalone run_arm; export DS DOM VR AR OFF TRK GH GL ROOT REFDIR REPO PY LOG
if [ "${1:-}" = "--calib" ]; then
    # CALIB_OUT (default $ROOT/calib) and CALIB_KEYS (default: every run of the manifest) let another set of runs
    # (the count-term runs) write its own calibration_metrics.json without recomputing or changing the main one.
    CALIB_OUT=${CALIB_OUT:-$ROOT/calib}; CALIB_KEYS=${CALIB_KEYS:-}
    EXTRA=""; ROWS=""
    while read ds key raw role root; do
        if [ -n "$CALIB_KEYS" ]; then case " $CALIB_KEYS " in *" $key "*) ;; *) continue ;; esac; fi
        d=$root/$key
        for r in nms:raw avg:avg raw_remap:raw_remap avg_remap:avg_remap; do
            sub=${r%%:*}; tag=${r##*:}; dd=$d/$sub; [ -d $dd ] && [ "$(ls $dd/*.json 2>/dev/null | wc -l)" -gt 0 ] || continue
            ev=$d/eval_${tag/raw/raw}; [ $tag = raw ] && ev=$d/eval_raw
            EXTRA="$EXTRA --extra ${key}_${tag}=$GLK=$dd=$ev"; ROWS="$ROWS,${key}_${tag}"
        done
    done < <(python3 $REPO/testtime_eval/ddetr_manifest.py $DS)
    cd $REPO && $PY evaluation/calibration_metrics.py --out $CALIB_OUT --ann $CAL_ANN --auto-offset $CAL_OFF --workers 24 --rows ${ROWS#,} $EXTRA > $CALIB_OUT.log 2>&1 \
        && echo "calib done: $CALIB_OUT" || { echo "calib FAILED (see $CALIB_OUT.log)"; tail -5 $CALIB_OUT.log; }
    exit
fi
KEYS="$*"
python3 $REPO/testtime_eval/ddetr_manifest.py $DS | while read ds key raw role root; do
    if [ -n "$KEYS" ]; then case " $KEYS " in *" $key "*) ;; *) continue ;; esac; fi
    [ -d "$raw" ] || continue
    echo "$key $role"
done | xargs -P $P -L 1 bash -c 'run_arm "$0" "$1"'
echo "[$(date +%H:%M)] $DS chain pass complete" | tee -a $LOG
