#!/bin/bash
# Choose the Deformable DETR tubelet re-scoring recipe on the source domain (kenai-val dump of the shared
# source model, source labels), so that no target number is used for the choice.
#   bash analysis/rescore_recipe_search_ddetr.sh
# The set-prediction head emits many low-score boxes per frame, so the grid has per-frame NMS on the linking
# pool and higher low gates: aggregator {whole-tubelet mean, k=5 window mean} x low gate {0.05, 0.1} x
# NMS {0, 0.5}, with min length 2, high gate 0.3, gamma 1, forward and backward linking, canvas 800.
# Every variant is evaluated with the paper's evaluator (predict.py --model-type detfile). The summary picks
# the variant with the highest mAP50 among those whose HOTA is at most 0.005 below the unprocessed dump.
# Environment: DETS (the 64-clip kenai-val source dump), PY, REPO.
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY=${PY:-${YOLO_ENV}/bin/python}
DETS=${DETS:-${RUNS_ROOT}/unsup_trace_u/ddetr/dets_src_kenai-val}
OUT=${RUNS_ROOT}/rescore/r0_kval_ddetr
mkdir -p "$OUT"
[ "$(ls $DETS/*.json 2>/dev/null | wc -l)" = 64 ] || { echo "need the 64-clip kenai-val DDETR source dump at $DETS"; exit 2; }

evalone () {  # name detdir
    local name=$1 d=$2 o="$OUT/eval_$1"
    if compgen -G "$o/results_*.json" >/dev/null 2>&1; then echo "DONE $name"; return; fi
    mkdir -p "$o"
    ( cd "$REPO" && CUDA_VISIBLE_DEVICES="" "$PY" predict.py \
        --model-type detfile --detections-dir "$d" --domain kenai-val \
        --video-root ${CFC22_ROOT}/frames/cfc++ \
        --annotations-root ${CFC22_ROOT}/annotations_mot \
        --output-dir "$o" --image-size 800 --score-threshold 0.001 --auto-frame-offset 10 \
        --track-type bytetrack --track-iou-threshold 0.01 --track-max-age 27 --track-min-hits 4 \
        --track-high-thresh 0.3 --track-low-thresh 0.1 --track-angle-gate 180.0 --compute-metrics ) \
        > "$o/predict.log" 2>&1 && echo "ok $name" || echo "FAILED $name"
}

evalone base "$DETS"
for k in whole 5; do for low in 0.05 0.1; do for nms in 0 0.5; do
    name="avg_k${k}_l${low}_nms${nms}"; d="$OUT/dump_$name"
    kflag="--k -1"; [ "$k" != whole ] && kflag="--k $k"
    if [ ! -f "$d/.done" ]; then
        "$PY" "$REPO/testtime_rescore.py" rescore --dets-dir "$DETS" --out-dir "$d" --mode avg --high 0.3 --low "$low" \
            --min-len 2 --gamma 1.0 --image-size 800 --nms "$nms" $kflag > "$d.log" 2>&1 && touch "$d/.done" || { echo "RESCORE FAILED $name"; continue; }
    fi
    evalone "$name" "$d"
done; done; done

"$PY" - "$OUT" <<'EOF'
import glob, json, os, sys
O = sys.argv[1]; rows = []
for d in sorted(glob.glob(f"{O}/eval_*/")):
    f = glob.glob(d + "results_*.json")
    if not f: continue
    r = json.load(open(f[0])); det = r["detection"]; t = r.get("tracking_quality", {})
    rows.append((os.path.basename(d.rstrip("/"))[5:], det["mAP50"], t.get("HOTA", float("nan")), det.get("precision"), det.get("recall"), r["counting"]["total_pred_tracks"]))
base = [x for x in rows if x[0] == "base"][0]
print(f"{'variant':26s} {'mAP50':>7s} {'HOTA':>7s} {'P':>6s} {'R':>6s} tracks   dmAP50  dHOTA  passes")
for n, m, h, p, rc, tr in rows:
    ok = "PASS" if (h >= base[2] - 0.005 and n != "base") else ("" if n == "base" else "no")
    print(f"{n:26s} {m:7.4f} {h:7.4f} {p:6.3f} {rc:6.3f} {tr:6d}  {m-base[1]:+.4f} {h-base[2]:+.4f}  {ok}")
cand = [x for x in rows if x[0] != "base" and x[2] >= base[2] - 0.005]
print("pick:", max(cand, key=lambda x: x[1])[0] if cand else "NONE (mAP50-only operator)")
EOF
