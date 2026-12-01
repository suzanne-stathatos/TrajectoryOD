#!/bin/bash
# Choice of evaluation tracker on the source detectors (supplement).
# Replays the four source-detector dumps (CFC22 / AnimalTrack x YOLOv5 / Deformable DETR)
# through predict.py --model-type detfile with only the tracker changed: bytetrack | kalman | slds.
# Gates, IoU threshold, maximum age and minimum hits are the fixed evaluation settings of
# each dataset. The Deformable DETR dumps are the ones after per-frame NMS at IoU 0.25.
# The bytetrack replays reproduce the Source rows of the main table. CPU only.
#
#   bash experiments/tracker_choice.sh            # all 12 replays in parallel, then the summary
#   bash experiments/tracker_choice.sh --summary  # summary only
#
# Reads  RUNS_ROOT (dumps), WORK_ROOT, CFC22_ROOT, O (output folder), REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; PY=${YOLO_ENV}/bin/python
E=${RUNS_ROOT}
O=${O:-$E/tracker_choice}
CFC="--domain kenai-channel --video-root ${CFC22_ROOT}/frames/cfc++ --annotations-root ${CFC22_ROOT}/annotations_mot --auto-frame-offset 10 --track-min-hits 4"
AT="--domain test --video-root ${WORK_ROOT}/nms025/fakeframes/animaltrack/frames --annotations-root $E/animaltrack_annotations_mot --frame-offset 0 --track-min-hits 3"
# key | dump | image size | dataset flags
ROWS=(
  "cfc22_yolo|$E/unsup_trace_u/dets_src_kenai-channel|896|$CFC"
  "cfc22_ddetr|$E/nms025/cfc22/source/nms|800|$CFC"
  "animaltrack_yolo|$E/calibration/at_yolo_dumps/source/dets_test|640|$AT"
  "animaltrack_ddetr|$E/nms025/animaltrack/source/nms|800|$AT"
)
declare -A TRK=(
  [bytetrack]="--track-type bytetrack"
  [kalman]="--track-type kalman"
  [slds]="--track-type slds --track-slds-modes cruise dart hover current_fast current_slow --track-slds-initial-mode cruise"
)
if [ "${1:-}" != "--summary" ]; then
  mkdir -p "$O"
  for row in "${ROWS[@]}"; do
    IFS='|' read -r key dets img dsflags <<< "$row"
    for t in bytetrack kalman slds; do
      out=$O/$key/$t
      compgen -G "$out/results_*.json" > /dev/null && continue
      mkdir -p "$out"
      ( cd $REPO && CUDA_VISIBLE_DEVICES="" $PY predict.py --model-type detfile --detections-dir "$dets" $dsflags \
          --image-size $img --score-threshold 0.001 ${TRK[$t]} --track-iou-threshold 0.01 --track-max-age 27 \
          --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 --compute-metrics \
          --output-dir "$out" > "$out/predict.log" 2>&1 \
          && echo "[$(date +%H:%M)] done $key $t" || echo "[$(date +%H:%M)] FAILED $key $t (see $out/predict.log)" ) &
    done
  done
  wait
fi
$PY - "$O" <<'EOF'
import glob, json, sys
O = sys.argv[1]
print(f"{'detector':20s} {'tracker':10s} {'mAP50':>7s} {'HOTA':>7s} {'MOTA':>7s} {'IDF1':>7s} {'tracks':>7s} {'GT':>6s}")
for key in ["cfc22_yolo", "cfc22_ddetr", "animaltrack_yolo", "animaltrack_ddetr"]:
    for t in ["bytetrack", "kalman", "slds"]:
        f = glob.glob(f"{O}/{key}/{t}/results_*.json")
        if not f:
            print(f"{key:20s} {t:10s} (missing)"); continue
        r = json.load(open(f[0])); q = r["tracking_quality"]; c = r["counting"]
        print(f"{key:20s} {t:10s} {r['detection']['mAP50']:7.4f} {q['HOTA']:7.4f} {q['MOTA']:7.4f} {q['IDF1']:7.4f} "
              f"{c['total_pred_tracks']:7d} {c['total_gt_tracks']:6d}")
EOF
