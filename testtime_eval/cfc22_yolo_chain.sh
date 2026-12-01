#!/bin/bash
# Apply the YOLOv5 tubelet re-scoring recipe (chosen on kenai-val by analysis/rescore_recipe_search_yolo.sh)
# to the kenai-channel dumps of the source, TRACE and self-training models, and evaluate every dump before
# and after re-scoring with the paper's evaluator. Ends with a summary and per-clip comparisons.
#   bash testtime_eval/cfc22_yolo_chain.sh           # the paper's recipe: K=5 LOW=0.01 ML=2, no NMS, canvas 896
#   K=whole bash testtime_eval/cfc22_yolo_chain.sh   # mean over the whole tubelet instead of a window
# Environment: K (5 | whole), LOW (linking low gate), ML (minimum tubelet length), PY, REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY=${PY:-${YOLO_ENV}/bin/python}
K=${K:-5}; LOW=${LOW:-0.01}; ML=${ML:-2}
O=${RUNS_ROOT}/rescore
declare -A DUMP=( [source]=${RUNS_ROOT}/unsup_trace_u/dets_src_kenai-channel
                  [trace_pft]=$O/trace_pft/dets_kenai-channel
                  [selftrain]=$O/selftrain/dets_kenai-channel )
TAG="avg_k${K}_l${LOW}_m${ML}"
kflag="--k -1"; [ "$K" != whole ] && kflag="--k $K"   # k < 0 = whole tubelet

evalone () {  # outdir detdir
    local o=$1 d=$2
    if compgen -G "$o/results_*.json" >/dev/null 2>&1; then return; fi
    mkdir -p "$o"
    ( cd "$REPO" && CUDA_VISIBLE_DEVICES="" "$PY" predict.py \
        --model-type detfile --detections-dir "$d" --domain kenai-channel \
        --video-root ${CFC22_ROOT}/frames/cfc++ \
        --annotations-root ${CFC22_ROOT}/annotations_mot \
        --output-dir "$o" --image-size 896 --score-threshold 0.001 --auto-frame-offset 10 \
        --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
        --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 --compute-metrics ) \
        > "$o/predict.log" 2>&1 || echo "FAILED eval $o"
}

for arm in source trace_pft selftrain; do
    d=${DUMP[$arm]}; [ -d "$d" ] || { echo "missing dump $arm"; continue; }
    mkdir -p "$O/r1_$arm"
    evalone "$O/r1_$arm/eval_raw" "$d"
    rd="$O/r1_$arm/dump_$TAG"
    if [ ! -f "$rd/.done" ]; then
        "$PY" "$REPO/testtime_rescore.py" rescore --dets-dir "$d" --out-dir "$rd" --mode avg --high 0.3 --low "$LOW" \
            --min-len "$ML" --gamma 1.0 --image-size 896 --nms 0 $kflag > "$rd.log" 2>&1 && touch "$rd/.done" || { echo "RESCORE FAILED $arm"; continue; }
    fi
    evalone "$O/r1_$arm/eval_$TAG" "$rd"
done

"$PY" - "$O" "$TAG" <<'EOF'
import glob, json, sys
import numpy as np
O, TAG = sys.argv[1], sys.argv[2]
try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None
def load(p):
    f = glob.glob(p + "/results_*.json")
    if not f: return None
    r = json.load(open(f[0])); pc = {c["clip_name"]: c for c in r.get("per_clip", [])}
    return r, pc
def hd(r): return r["detection"]["mAP50"], r["tracking_quality"]["HOTA"], r["detection"]["precision"], r["detection"]["recall"], r["counting"]["total_pred_tracks"]
res = {}
for arm in ("source", "trace_pft", "selftrain"):
    for kind in ("raw", TAG):
        x = load(f"{O}/r1_{arm}/eval_{kind}")
        if x: res[(arm, kind)] = x
print(f"recipe {TAG}")
for arm in ("source", "trace_pft", "selftrain"):
    for kind in ("raw", TAG):
        if (arm, kind) in res:
            m, h, p, rc, tr = hd(res[(arm, kind)][0]); print(f"  {arm:10s} {kind:16s} mAP50 {m:.4f} HOTA {h:.4f} P {p:.3f} R {rc:.3f} tracks {tr}")
EOF
