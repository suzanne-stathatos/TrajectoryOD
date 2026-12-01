#!/bin/bash
# =============================================================================
# Submit the Fluo-N2DL-HeLa runs (source: Fluo-N2DH-SIM+). Adaptation uses the unlabelled adapt
# sequences and evaluation the labelled eval sequences. Run on the cluster from experiments/slurm.
#
#   DRY_RUN=1 bash submit_ctc_hela.sh                  # print the sbatch lines only
#   TILE=t3x2 bash submit_ctc_hela.sh                  # 3x2 spatial tiles, 23-frame windows, every window
#   TILE=t3x2 ARMS="ddetr_traceu ddetr_trajonly ddetr_selftrain" bash submit_ctc_hela.sh
#
# ARMS (default "traceu trajonly selftrain transd"; YOLOv5 unless prefixed ddetr_):
#   traceu = TRACE-U, trajonly = trajectory membership only, selftrain = self-training control,
#   transd = TRACE-U adapting on all sequences (labelled and unlabelled), evaluated on the eval sequences.
# Environment: ARMS, TILE, DRY_RUN, PY, OUT_ROOT, GRES, MEM, CPUS, DDETR_GRES.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
cd "$(dirname "$0")"
BASE="${REMOTE_BASE}"
GRES="${GRES:-gpu:v100:1}"     # YOLOv5 arms train in fp32 and run on any GPU type
MEM="${MEM:-24G}"; CPUS="${CPUS:-7}"
DRY_RUN="${DRY_RUN:-0}"
TILE="${TILE:-}"                # "" = whole frames; t3x2 = tiled domains
DS=Fluo-N2DL-HeLa
if [ -n "$TILE" ]; then DOMBASE="${DS}_${TILE}"; TILE_ENV=(MAX_FRAMES=23 EXTRA_FLAGS_APPEND="--all-windows"); NAMEP="hela${TILE#t}"; else DOMBASE="$DS"; TILE_ENV=(); NAMEP="hela"; fi
OUT_ROOT="${OUT_ROOT:-${BASE}/exps/microscopy_hela${TILE:+_$TILE}}"
export PY="${PY:-${HPC_YOLO_ENV}/bin/python}"
[ -x "$PY" ] || { echo "FATAL: no python at $PY"; exit 127; }
# The TRACE-U count target is the source model's own count per window, read from these caches.
for c in ${DOMBASE}_adapt ${DOMBASE}_all; do
    [ -f "${BASE}/Data/CTC/preflight/source_cw_${c}.json" ] || { echo "FATAL: missing count cache for $c"; exit 3; }
done

submit() {  # name, walltime, then env assignments
    local name="$1" wall="$2"; shift 2
    local cmd=(env "$@" sbatch --parsable --job-name="$name" --gres="$GRES" --time="$wall"
               --mem="$MEM" --cpus-per-task="$CPUS" --export=ALL sbatch_adapt.sbatch)
    if [ "$DRY_RUN" = 1 ]; then printf 'DRY %s\n' "${cmd[*]}"; return; fi
    if jid=$("${cmd[@]}" 2>&1); then printf '%-10s -> job %s\n' "$name" "$jid"
    else printf '%-10s -> SUBMIT FAILED: %s\n' "$name" "$jid"; fi
}
# YOLOv5 arms. traceu and transd share one output folder and differ by training domain.
# Only traceu runs the evaluation of the source model.
COMMON=(ARM=ctc_hela_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track OUT_ROOT="$OUT_ROOT"
        TRAIN_DOMAIN="${DOMBASE}_adapt" EVAL_DOMAIN="${DOMBASE}_eval" "${TILE_ENV[@]}")
# Deformable DETR arms: same driver, soft_sum count method, an Ampere or newer GPU.
# TRACE-U reads the Deformable DETR source's own count per window from its own cache.
DDETR_GRES="${DDETR_GRES:-gpu:nvidia_l40s:1}"
DDETR_CACHE="${BASE}/Data/CTC/preflight/source_cw_${DOMBASE}_adapt_ddetr.json"
DDETR_TRACEU_FLAGS="--count-target-source source_model --count-source-cache ${DDETR_CACHE} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0"
DCOMMON=(ARM=ctc_hela_ddetr PL_POLICY=frozen COUNT_METHOD=soft_sum OUT_ROOT="$OUT_ROOT"
         TRAIN_DOMAIN="${DOMBASE}_adapt" EVAL_DOMAIN="${DOMBASE}_eval" MAX_FRAMES=23)
for arm in ${ARMS:-traceu trajonly selftrain transd}; do
    case "$arm" in
        traceu)    submit ${NAMEP}-traceu    12:00:00 "${COMMON[@]}" ;;
        trajonly)  submit ${NAMEP}-trajonly  12:00:00 "${COMMON[@]}" ABLATION=traj_only SKIP_BASELINE=1 ;;
        selftrain) submit ${NAMEP}-selftrain 12:00:00 "${COMMON[@]}" ABLATION=selftrain SKIP_BASELINE=1 ;;
        transd)    submit ${NAMEP}-transd    12:00:00 "${COMMON[@]}" TRAIN_DOMAIN="${DOMBASE}_all" SKIP_BASELINE=1 ;;
        ddetr_traceu)
            [ -f "$DDETR_CACHE" ] || { echo "FATAL: missing DDETR count cache $DDETR_CACHE"; exit 3; }
            GRES="$DDETR_GRES" submit ${NAMEP}-ddetr-traceu 16:00:00 "${DCOMMON[@]}" ARM_SUFFIX=_frozen_srcmodel \
                EXTRA_FLAGS_APPEND="--all-windows ${DDETR_TRACEU_FLAGS}" ;;
        ddetr_trajonly)
            GRES="$DDETR_GRES" submit ${NAMEP}-ddetr-trajonly 16:00:00 "${DCOMMON[@]}" ABLATION=traj_only EXTRA_FLAGS_APPEND="--all-windows" ;;
        ddetr_selftrain)
            GRES="$DDETR_GRES" submit ${NAMEP}-ddetr-selftrain 16:00:00 "${DCOMMON[@]}" ABLATION=selftrain EXTRA_FLAGS_APPEND="--all-windows" ;;
        *) echo "unknown arm $arm (valid: traceu trajonly selftrain transd ddetr_traceu ddetr_trajonly ddetr_selftrain)"; exit 1 ;;
    esac
done
