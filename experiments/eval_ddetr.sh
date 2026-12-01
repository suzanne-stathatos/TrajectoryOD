#!/bin/bash
# Evaluation of one Deformable DETR checkpoint on CFC22 (kenai-channel). Dumps the raw
# detections at score 0.001 with the Deformable DETR environment, then scores the dump with
# predict.py --model-type detfile and the evaluation tracker of the dataset. The dump runs on
# one GPU, the scoring on the CPU. A checkpoint that is not a local file is copied from REMOTE.
#
#   bash experiments/eval_ddetr.sh <name> <checkpoint: local .pt or path on the cluster> [--rescore]
#   bash experiments/eval_ddetr.sh ddetr_selftrain \
#        ${REMOTE_BASE}/exps/controls_ddetr/cfc22_ddetr_frozen_selftrain/kenai-channel/checkpoint_epoch_020.pt
#
# --rescore also applies the test-time re-scoring against the source dump and scores the result.
# Reads  GPU (default 0), RUNS_ROOT (output under rescore/<name>), REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
NAME=$1; SRC=$2; RESCORE=${3:-}
O=${RUNS_ROOT}/rescore/$NAME
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY_DDT=${DDETR_ENV}/bin/python
PY=${YOLO_ENV}/bin/python
GPU=${GPU:-0}
mkdir -p $O/ckpt
if [ -f "$SRC" ]; then CKPT=$SRC; else
    CKPT=$O/ckpt/$(basename $SRC)
    [ -f "$CKPT" ] || rsync -q ${REMOTE}:$SRC $CKPT || { echo "rsync failed: $SRC"; exit 2; }
fi
TL=$($PY_DDT -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))')
cd $REPO
if [ ! -f $O/dets_kenai-channel/.done ]; then
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=third_party/DDT LD_LIBRARY_PATH=$TL $PY_DDT predict.py \
        --model-type deformable_detr --checkpoint "$CKPT" --ddetr-num-classes 1 --ddetr-num-queries 300 \
        --domain kenai-channel --video-root ${CFC22_ROOT}/frames/cfc++ \
        --annotations-root ${CFC22_ROOT}/annotations_mot --image-size 800 --auto-frame-offset 10 \
        --score-threshold 0.001 --dump-detections $O/dets_kenai-channel --output-dir $O/_dump \
        --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
        --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 > $O/dump.log 2>&1 \
        && [ "$(ls $O/dets_kenai-channel/*.json | wc -l)" = 69 ] && touch $O/dets_kenai-channel/.done \
        || { echo "dump failed (see $O/dump.log)"; tail -5 $O/dump.log; exit 3; }
fi
evalone () {  # dets_dir out_dir
    mkdir -p "$2"
    CUDA_VISIBLE_DEVICES="" $PY predict.py --model-type detfile --detections-dir "$1" --domain kenai-channel \
        --video-root ${CFC22_ROOT}/frames/cfc++ --annotations-root ${CFC22_ROOT}/annotations_mot \
        --output-dir "$2" --image-size 800 --score-threshold 0.001 --auto-frame-offset 10 \
        --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
        --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 --compute-metrics > "$2/predict.log" 2>&1
    $PY -c "
import json,glob; r=json.load(open(glob.glob('$2/results_*.json')[0])); d=r['detection']; t=r['tracking_quality']; c=r['counting']
print('%-32s mAP50 %.4f HOTA %.4f P %.3f R %.3f tracks %d MAE %.2f'%('$NAME '+'$2'.rsplit('/',1)[-1], d['mAP50'], t['HOTA'], d['precision'], d['recall'], c['total_pred_tracks'], c['mae']))"
}
evalone $O/dets_kenai-channel $O/eval_raw
if [ "$RESCORE" = "--rescore" ]; then
    REF=${RUNS_ROOT}/unsup_trace_u/ddetr/dets_src_kenai-channel_full
    $PY testtime_rescore.py calibrate --dets-dir $O/dets_kenai-channel --reference $REF --out-dir $O/dets_ownpt | tail -1
    evalone $O/dets_ownpt $O/eval_raw_ownpt
fi
