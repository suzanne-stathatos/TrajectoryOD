#!/bin/bash
# AnimalTrack test-time chain: wait for animaltrack_rescore.sh (re-scoring + density remap) to finish, compute
# AP50, D-ECE, gap and density locally (calibration_metrics.py), then copy the dumps to the cluster and submit
# the HOTA evaluations (animaltrack_submit_evals.sh).
#   bash testtime_eval/animaltrack_chain.sh
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
S=${RUNS_ROOT}/rescore/_logs; mkdir -p $S
L=${RUNS_ROOT}/rescore
C=${RUNS_ROOT}/calibration
PY=${YOLO_ENV}/bin/python
for i in $(seq 1 120); do [ -f $L/r5_at_ddetr/.done ] && [ -f $L/r5_at_yolo/.done ] && break; sleep 30; done
[ -f $L/r5_at_ddetr/.done ] && [ -f $L/r5_at_yolo/.done ] || { echo "TIMEOUT waiting for the re-scoring"; exit 1; }
echo "[$(date +%H:%M)] re-scoring done; computing local metrics"
EXTRA=""
for det in ddetr yolo; do for a in source selftrain trajonly trace; do
    EXTRA="$EXTRA --extra at_${det}_${a}_raw=$det=$C/at_${det}_dumps/$a/dets_test"
    EXTRA="$EXTRA --extra at_${det}_${a}_avg=$det=$L/r5_at_$det/$a/rescored"
    EXTRA="$EXTRA --extra at_${det}_${a}_avg_remap=$det=$L/r5_at_$det/$a/remap"
done; done
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROWS=$(for det in ddetr yolo; do for a in source selftrain trajonly trace; do for k in raw avg avg_remap; do printf "at_%s_%s_%s," $det $a $k; done; done; done | sed 's/,$//')
$PY evaluation/calibration_metrics.py --out $C/r5_at --ann ${RUNS_ROOT}/animaltrack_annotations_mot/test --auto-offset 0 \
    --workers 12 --rows "$ROWS" $EXTRA > $S/r5_metrics.log 2>&1 || echo "metrics rc=$?"
grep -E "^at_" $S/r5_metrics.log
echo "[$(date +%H:%M)] submitting HPC evals"
bash "$(dirname "${BASH_SOURCE[0]}")/animaltrack_submit_evals.sh"
echo "[$(date +%H:%M)] chain complete"
