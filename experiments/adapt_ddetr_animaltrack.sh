#!/bin/bash
# =============================================================================
# Adaptation of the Deformable DETR source detector on AnimalTrack (test split).
# experiments/adapt.sh calls this script (ARM=animaltrack_ddetr) and passes the label policy,
# the tracker settings, the detection gates and the ablation in EXTRA_TRAIN_FLAGS.
# Run it through adapt.sh. On its own it trains the bare recipe without them.
#
# Reads     EXP_ROOT (output folder), EXTRA_TRAIN_FLAGS, PY,
#           VIDEO_ROOT, ANNOTATIONS_ROOT, DDETR_CHECKPOINT.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EXP_ROOT="${EXP_ROOT:?set EXP_ROOT to the output folder}"
source "${REPO}/experiments/adapt_ddetr_common.sh"
cd "$REPO"

run_ddetr "$EXP_ROOT" test \
    "${VIDEO_ROOT:-${ANIMALTRACK_ROOT}/frames}" \
    "${ANNOTATIONS_ROOT:-${ANIMALTRACK_ROOT}/annotations_mot}" \
    "${DDETR_CHECKPOINT:-${ARCHIVE_ROOT}/ddt_and_DETR_animaltrack/stage1_source_only/model_best.pth}" \
    "--ddetr-num-classes 2 --ddetr-num-queries 300 \
     --epochs 30 --lr-warmup-epochs 10 --count-loss-warmup-epochs 10 \
     --drop-loss-epochs 10 --max-frames 100 --frame-offset 0 --save-every 5"
