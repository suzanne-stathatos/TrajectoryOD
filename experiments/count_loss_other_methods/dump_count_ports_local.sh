#!/bin/bash
# Dump the detections (score >= 0.001) of the reported model of every count-term run on a local GPU,
# with the settings of the paper's other-method dumps, so that the NMS and re-scoring chain reads
# them like the other rows. The list of runs comes from manifest_count.py (dumps).
#   bash dump_count_ports_local.sh cfc22        # GPU=$GPU (default 0); dumps with a .done marker are skipped
#   bash dump_count_ports_local.sh animaltrack  # GPU=$GPU (default 1)
# Environment: GPU, ORDER (forward | reverse | shuffle), REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
DS=${1:?cfc22|animaltrack}
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; cd $REPO
PY=${DDETR_ENV}/bin/python
TL=$($PY -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))')
export LD_LIBRARY_PATH="$TL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PYTHONPATH="$REPO/third_party/DDT${PYTHONPATH:+:$PYTHONPATH}"
GPU=${GPU:-$([ "$DS" = cfc22 ] && echo 0 || echo 1)}
NCLIPS=$([ "$DS" = cfc22 ] && echo 69 || echo 26)
if [ "$DS" = cfc22 ]; then
    CLS=1
    COMMON="--domain kenai-channel --video-root ${CFC22_ROOT}/frames/cfc++ --annotations-root ${CFC22_ROOT}/annotations_mot \
      --score-threshold 0.001 --frame-offset 0 --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
      --track-high-thresh 0.05 --track-low-thresh 0.01 --track-angle-gate 180"
else
    CLS=2; DATA=${ANIMALTRACK_ROOT}
    COMMON="--domain test --video-root $DATA/frames --annotations-root $DATA/annotations_mot --image-size 800 --frame-offset 0 \
      --score-threshold 0.001 --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 3 \
      --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0"
fi
# Several workers may share the list (run_count_chain.sh starts WORKERS per dataset). Each run is claimed with an
# atomic mkdir lock, and ORDER=reverse|shuffle changes the order so that workers start at different runs. A worker
# that dies leaves a lock without .done, and run_count_chain.sh moves such partial dumps aside before the NMS step.
ORDER=${ORDER:-forward}
python3 experiments/count_loss_other_methods/manifest_count.py dumps | awk -v ds="$DS" '$1 == ds' \
  | { case "$ORDER" in reverse) tac ;; shuffle) shuf ;; *) cat ;; esac; } | while read ds key ck dets head extra; do
    [ "$extra" = "-" ] && extra=""
    [ -f "$ck" ] || { echo "[$(date '+%F %T')] SKIP $key: no checkpoint $ck"; continue; }
    if [ -f "$dets/.done" ]; then echo "[$(date '+%F %T')] DONE $key"; continue; fi
    mkdir -p "$dets"
    mkdir "$dets/.lock" 2>/dev/null || { echo "[$(date '+%F %T')] (locked by another worker) $key"; continue; }
    rm -f "$dets"/*.json   # a partial dump from a killed worker must not be mistaken for a complete one
    out="$(dirname "$ck")/_dump_${head}"; [ "$key" = cleanadapt_count ] && out="$(dirname "$ck")/_dump"
    mkdir -p "$out"; t0=$(date +%s)
    echo "[$(date '+%F %T')] dump $ds $key <- $ck (GPU $GPU)"
    CUDA_VISIBLE_DEVICES=$GPU $PY predict.py --model-type deformable_detr --checkpoint "$ck" --ddetr-num-classes $CLS --ddetr-num-queries 300 $extra \
        $COMMON --output-dir "$out" --dump-detections "$dets" > "$out/predict.log" 2>&1
    n=$(ls "$dets"/*.json 2>/dev/null | wc -l)
    if [ "$n" -eq "$NCLIPS" ]; then touch "$dets/.done"; echo "[$(date '+%F %T')]   ok $key ($n clips, $(( ($(date +%s)-t0)/60 )) min, GPU $GPU)"
    else echo "[$(date '+%F %T')]   FAILED $key ($n/$NCLIPS clips) see $out/predict.log"; tail -3 "$out/predict.log"; fi
    rmdir "$dets/.lock" 2>/dev/null
done
