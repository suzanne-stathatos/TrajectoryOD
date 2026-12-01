#!/bin/bash
#SBATCH --job-name=ddetr-arm-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A.out
#
# Evaluate one adapted checkpoint on the cluster: dump raw detections at score 0.001, then score the
# dump with the paper's evaluator (predict.py --model-type detfile) at the dataset's fixed evaluation
# tracker. Same recipe as experiments/eval_ddetr.sh. Deformable DETR needs an Ampere or newer GPU.
#
#   sbatch --export=ALL,DS=animaltrack,CKPT=<path/checkpoint_epoch_030.pt>,OUT=<dir> sbatch_ddetr_arm_eval.sbatch
#
# Environment: DS (cfc22 | cfc22val | animaltrack | ctc_hela), OUT, CKPT, PY,
#   DET=ddetr|yolo (default ddetr; yolo takes CKPT = trainer checkpoint plus BASE = base checkpoint,
#   or a source best.pt alone with BASE=none), DETS_DIR, PINS, DDETR_EXTRA, SCORE_THR.
for _p in "${SLURM_SUBMIT_DIR:-.}/paths.sh" "${SLURM_SUBMIT_DIR:-.}/../../paths.sh" "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"; do
    [ -f "$_p" ] && { source "$_p"; break; }   # site paths, set in paths.sh at the repository root
done
set -uo pipefail
B=${REMOTE_BASE}
PY=${PY:-${HPC_YOLO_ENV}/bin/python}
[ -x "$PY" ] || { echo "FATAL: no python at $PY"; exit 127; }
: "${DS:?DS=cfc22|cfc22val|animaltrack|ctc_hela}"; : "${OUT:?OUT=output dir}"
DET=${DET:-ddetr}
CKPT=${CKPT:-}   # may be empty when DETS_DIR is set
# DETS_DIR=<existing detection dump>: skip the dump pass and only score that dump (for example a
# re-scored or remapped dump that was made on another machine).
if [ -z "${DETS_DIR:-}" ]; then : "${CKPT:?CKPT=checkpoint path}"; [ -f "$CKPT" ] || { echo "FATAL: missing $CKPT"; exit 3; }; fi
NQ=300; TT="--track-type bytetrack"; GH=0.3; GL=0.1   # queries, tracker type and tracker gates
# Per dataset: domain, data roots, number of classes, frame offset, evaluation tracker, YOLOv5 image size.
case "$DS" in
    cfc22val)    DOM=kenai-val; VR=$B/Data/CFC22/frames/cfc++; AR=$B/Data/CFC22/annotations_mot; CLS=1; OFF="--auto-frame-offset 10"; TRK="--track-max-age 27 --track-min-hits 4"; YIMG=896 ;;
    cfc22)       DOM=kenai-channel; VR=$B/Data/CFC22/frames/cfc++; AR=$B/Data/CFC22/annotations_mot; CLS=1; OFF="--auto-frame-offset 10"; TRK="--track-max-age 27 --track-min-hits 4"; YIMG=896 ;;
    animaltrack) DOM=test; VR=$B/Data/AnimalTrack/frames; AR=$B/Data/AnimalTrack/annotations_mot; CLS=2; OFF="--frame-offset 0"; TRK="--track-max-age 27 --track-min-hits 3"; YIMG=640 ;;
    ctc_hela)    DOM=Fluo-N2DL-HeLa_t3x2_eval; VR=$B/Data/CTC/frames; AR=$B/Data/CTC/annotations_mot; CLS=1; OFF="--frame-offset 0"; TRK="--track-max-age 27 --track-min-hits 4"; YIMG=896 ;;   # 3x2 tiles
    *) echo "unknown DS $DS (valid: cfc22 cfc22val animaltrack ctc_hela)"; exit 1 ;;
esac
cd $B/TrajectoryOD
if [ "$DET" = ddetr ]; then
    export PYTHONPATH="$B/TrajectoryOD/third_party/DDT${PYTHONPATH:+:$PYTHONPATH}"
    TL=$($PY -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))'); export LD_LIBRARY_PATH="$TL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    $PY -c 'import MultiScaleDeformableAttention' || { echo "FATAL: MSDA not importable"; exit 3; }
    MODEL="--model-type deformable_detr --checkpoint $CKPT --ddetr-num-classes $CLS --ddetr-num-queries $NQ"; IMG=800
    # PINS=0 drops the class and query counts, so predict.py falls back to its defaults for a
    # source checkpoint that carries no saved arguments. Diagnostic only.
    [ "${PINS:-1}" = 0 ] && MODEL="--model-type deformable_detr --checkpoint $CKPT"
    # DDETR_EXTRA: extra predict.py model flags for the dump pass, for example an input resolution
    # (predict.py reads the resize from the command line only).
    MODEL="$MODEL ${DDETR_EXTRA:-}"
else
    MODEL="--model-type yolo --checkpoint $CKPT"; [ "${BASE:-none}" != none ] && MODEL="$MODEL --yolo-base-checkpoint $BASE"; IMG=$YIMG
fi
mkdir -p "$OUT"
COMMON="--domain $DOM --video-root $VR --annotations-root $AR --image-size $IMG $OFF --score-threshold 0.001 $TT --track-iou-threshold 0.01 $TRK --track-high-thresh $GH --track-low-thresh $GL --track-angle-gate 180.0"
if [ -z "${DETS_DIR:-}" ]; then
    echo "[$(date -Is)] dump $CKPT ($DET, image $IMG)"
    $PY predict.py $MODEL $COMMON --dump-detections "$OUT/dets_$DOM" --output-dir "$OUT/_dump" > "$OUT/dump.log" 2>&1 || { echo "dump rc=$?"; tail -5 "$OUT/dump.log"; exit 4; }
    DETS_DIR="$OUT/dets_$DOM"
fi
# SCORE_THR (optional): score at this detection floor with the tracker gates 0.05/0.01 instead.
if [ -n "${SCORE_THR:-}" ]; then COMMON="${COMMON/--score-threshold 0.001/--score-threshold $SCORE_THR}"; COMMON="${COMMON/--track-high-thresh $GH --track-low-thresh $GL/--track-high-thresh 0.05 --track-low-thresh 0.01}"; fi
echo "[$(date -Is)] eval $DETS_DIR"
$PY predict.py --model-type detfile --detections-dir "$DETS_DIR" $COMMON --output-dir "$OUT/eval_raw" --compute-metrics > "$OUT/eval.log" 2>&1 || { echo "eval rc=$?"; tail -5 "$OUT/eval.log"; exit 5; }
$PY - "$OUT/eval_raw/results_${DOM}.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1])); d = r["detection"]; t = r["tracking_quality"]; c = r["counting"]
print(f"RESULT mAP50 {d['mAP50']:.4f} HOTA {t['HOTA']:.4f} P {d['precision']:.3f} R {d['recall']:.3f} tracks {c['total_pred_tracks']} MAE {c['mae']:.2f}")
EOF
echo "[$(date -Is)] done"
