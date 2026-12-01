#!/bin/bash
# Evaluate the count-term runs as in the paper: dump (GPU), NMS 0.25, then re-scoring, density remap
# and evaluations (testtime_eval/ddetr_chain.sh), calibration rows and the comparison table. The
# datasets run in parallel. Every step skips work that is already done, so the script can be run again.
#   bash experiments/count_loss_other_methods/run_count_chain.sh [cfc22|animaltrack ...]   (default both)
# Environment: WORKERS, COUNT_CHAIN_LOG (default ${RUNS_ROOT}/count_ports/_chain_count.log), P, REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; cd $REPO
H=$REPO/experiments/count_loss_other_methods
WORKERS=${WORKERS:-3}   # dump workers per dataset (each dataset uses one GPU)
export NMS025_EXTRA=$H/manifest_count.py
LOG=${COUNT_CHAIN_LOG:-${RUNS_ROOT}/count_ports/_chain_count.log}
mkdir -p "$(dirname "$LOG")"
branch () {  # ds
    local ds=$1 t0=$(date +%s)
    local keys
    local root; root=$(python3 testtime_eval/ddetr_manifest.py $ds | head -1 | awk '{print $5}')
    echo "[$(date '+%F %T')] $ds: dumps ($WORKERS workers)" | tee -a $LOG
    local orders=(forward reverse shuffle shuffle shuffle shuffle)
    for w in $(seq 1 $WORKERS); do ORDER=${orders[$((w-1))]} bash $H/dump_count_ports_local.sh $ds 2>&1 | tee -a $LOG & done
    wait
    # a dump without .done (its worker died) must not reach the NMS step as if complete
    python3 $H/manifest_count.py dumps | awk -v d=$ds '$1 == d {print $2, $4}' | while read key dets; do
        [ -d "$dets" ] && [ ! -f "$dets/.done" ] && { mv "$dets" "$dets.incomplete_$(date +%s)"; echo "[$(date '+%F %T')] $ds: $key dump incomplete, moved aside" | tee -a $LOG; }
    done
    keys=$(python3 $H/manifest_count.py dumps | awk -v d=$ds '$1 == d {print $2, $4}' | while read key dets; do [ -f "$dets/.done" ] && echo -n "$key "; done)
    echo "[$(date '+%F %T')] $ds: NMS 0.25" | tee -a $LOG
    DS=$ds bash testtime_eval/ddetr_nms.sh 2>&1 | grep -v "^DONE\|: DONE" | tee -a $LOG
    echo "[$(date '+%F %T')] $ds: chain ($keys)" | tee -a $LOG
    P=${P:-8} bash testtime_eval/ddetr_chain.sh $ds $keys 2>&1 | tee -a $LOG
    echo "[$(date '+%F %T')] $ds: calibration rows -> $root/calib_count" | tee -a $LOG
    CALIB_OUT=$root/calib_count CALIB_KEYS="$keys" bash testtime_eval/ddetr_chain.sh $ds --calib 2>&1 | tee -a $LOG
    echo "[$(date '+%F %T')] $ds: branch done in $(( ($(date +%s)-t0)/60 )) min" | tee -a $LOG
}
for ds in ${*:-cfc22 animaltrack}; do branch $ds & done
wait
python3 $H/report_count_chain.py 2>&1 | tee -a $LOG
echo "[$(date '+%F %T')] COUNT CHAIN COMPLETE" | tee -a $LOG
