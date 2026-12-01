#!/bin/bash
# Per-frame NMS (IoU 0.25, the YOLOv5 setting) on every Deformable DETR dump listed by ddetr_manifest.py.
# First step of the Deformable DETR test-time chain (ddetr_chain.sh reads the output).
#   bash testtime_eval/ddetr_nms.sh            # every dataset of the manifest
#   DS=cfc22 bash testtime_eval/ddetr_nms.sh   # one dataset
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG=${RUNS_ROOT}/nms025/_logs/nms.log
python3 testtime_eval/ddetr_manifest.py ${DS:-} | while read ds key raw role root; do
    out=$root/$key/nms
    [ -d "$raw" ] || { echo "SKIP $ds $key (no raw dump)"; continue; }
    [ -f "$out/.done" ] && { echo "DONE $ds $key"; continue; }
    low=0.1; high=0.3
    echo "$ds $key $raw $out $low $high"
done | xargs -P 8 -L 1 bash -c 'ds=$0; key=$1; raw=$2; out=$3; low=$4; high=$5; case $ds in DONE|SKIP) echo "$ds $key"; exit 0;; esac; s=$(python3 nms_dump.py --dets-dir "$raw" --out-dir "$out" --iou 0.25 --workers 4 --low $low --high $high 2>&1 | tail -1); echo "[$(date +%H:%M:%S)] $ds $key: $s"' | tee -a $LOG
echo "[$(date +%H:%M:%S)] NMS step complete" | tee -a $LOG
