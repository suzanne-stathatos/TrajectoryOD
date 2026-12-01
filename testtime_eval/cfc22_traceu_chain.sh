#!/bin/bash
# GATER on the CFC22 YOLOv5 TRACE-U dump: copy the dump from the cluster, re-score it (k=5, low gate 0.01,
# min length 2, no NMS, canvas 896), remap it to the frozen source's density above the gates 0.3/0.1, compute
# the calibration rows, and evaluate the re-scored and the remapped dumps locally on the CPU.
#   bash testtime_eval/cfc22_traceu_chain.sh
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
S=${RUNS_ROOT}/rescore/_logs; mkdir -p $S
X=${RUNS_ROOT}; OUT=$X/rescore/r7_traceu; C=$X/calibration
PY=${YOLO_ENV}/bin/python; REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
H=${REMOTE}; B=${REMOTE_BASE}
SRC=$X/unsup_trace_u/dets_src_kenai-channel
mkdir -p $OUT/raw
[ "$(ls $OUT/raw | wc -l)" -ge 69 ] || rsync -a $H:$B/exps/traceu_frozen/r7_dump/dets_kenai-channel/ $OUT/raw/ || { echo "rsync failed"; exit 1; }
echo "[$(date +%H:%M)] dump synced: $(ls $OUT/raw | wc -l) clips"
[ -f $OUT/rescored/.done ] || { $PY $REPO/testtime_rescore.py rescore --dets-dir $OUT/raw --out-dir $OUT/rescored --mode avg --high 0.3 --low 0.01 --min-len 2 --gamma 1.0 --image-size 896 --nms 0 --k 5 > $OUT/rescore.log 2>&1 && touch $OUT/rescored/.done || { echo "RESCORE FAILED"; exit 1; }; }
[ -f $OUT/remap/_calib.txt ] || $PY $REPO/testtime_rescore.py calibrate --dets-dir $OUT/rescored --reference $SRC --out-dir $OUT/remap --gates 0.3 0.1 > $OUT/remap.log 2>&1
[ -f $OUT/remap_raw/_calib.txt ] || $PY $REPO/testtime_rescore.py calibrate --dets-dir $OUT/raw --reference $SRC --out-dir $OUT/remap_raw --gates 0.3 0.1 > $OUT/remap_raw.log 2>&1
echo "[$(date +%H:%M)] re-scored + remapped: $(cut -c1-100 $OUT/remap/_calib.txt)"
cd $REPO
$PY evaluation/calibration_metrics.py --out $C/r7_traceu --workers 12 --rows traceu_raw,traceu_avg,traceu_remap,traceu_avg_remap \
    --extra traceu_raw=yolo=$OUT/raw --extra traceu_avg=yolo=$OUT/rescored --extra traceu_remap=yolo=$OUT/remap_raw --extra traceu_avg_remap=yolo=$OUT/remap > $S/r7_metrics.log 2>&1 || echo "metrics rc=$?"
grep -E "^traceu_" $S/r7_metrics.log
evalone () {  # name detdir
    local o=$OUT/eval_$1; compgen -G "$o/results_*.json" >/dev/null 2>&1 && return; mkdir -p $o
    ( cd $REPO && CUDA_VISIBLE_DEVICES="" $PY predict.py --model-type detfile --detections-dir $2 --domain kenai-channel \
        --video-root ${CFC22_ROOT}/frames/cfc++ --annotations-root ${CFC22_ROOT}/annotations_mot \
        --output-dir $o --image-size 896 --score-threshold 0.001 --auto-frame-offset 10 --track-type bytetrack \
        --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 --track-high-thresh 0.3 --track-low-thresh 0.1 \
        --track-angle-gate 180.0 --compute-metrics ) > $o/predict.log 2>&1 && echo "ok $1" || echo "FAILED $1"
}
evalone rescored $OUT/rescored & evalone remap $OUT/remap & evalone remap_raw $OUT/remap_raw & wait
for k in rescored remap remap_raw; do $PY - $OUT/eval_$k/results_kenai-channel.json $k <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1])); d = r["detection"]; t = r["tracking_quality"]; c = r["counting"]
print(f"RESULT {sys.argv[2]}: mAP50 {d['mAP50']:.4f} HOTA {t['HOTA']:.4f} P {d['precision']:.3f} R {d['recall']:.3f} tracks {c['total_pred_tracks']}")
PYEOF
done
echo "[$(date +%H:%M)] chain complete"
