#!/bin/bash
# =============================================================================
# Submit the control and TRACE-U runs. Run on the cluster from experiments/slurm.
#
#   DRY_RUN=1 bash submit_controls.sh          # print the sbatch lines only
#   ARMS="selftrain ddetr_traceu" bash submit_controls.sh
#
# ARMS (default "selftrain allwin"): selftrain, allwin, fixed0, gaprehits, ddetr_selftrain,
#   ddetr_trajonly, ddetr_traceu, at_yolo_selftrain, at_ddetr_selftrain, at_ddetr_trajonly,
#   at_yolo_traceu, at_ddetr_traceu, seeds. Each one is described at its case below.
# Environment: ARMS, DRY_RUN, PY, GRES, MEM, CPUS, DDETR_GRES, AT_YOLO_GRES, SEED_GRES.
# The TRACE-U arms read a count cache written by traceu_count_cache.py on the source detector's dump.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
cd "$(dirname "$0")"
BASE="${REMOTE_BASE}"
GRES="${GRES:-gpu:v100:1}"
MEM="${MEM:-24G}"; CPUS="${CPUS:-7}"
DRY_RUN="${DRY_RUN:-0}"
CACHE="${BASE}/exps/traceu/source_cw_allwin_kenai-channel.json"
export PY="${PY:-${HPC_YOLO_ENV}/bin/python}"
[ -x "$PY" ] || { echo "FATAL: no python at $PY"; exit 127; }

submit() {  # name, walltime, then env assignments as remaining args
    local name="$1" wall="$2"; shift 2
    local cmd=(env "$@" sbatch --parsable --job-name="$name" --gres="$GRES" --time="$wall"
               --mem="$MEM" --cpus-per-task="$CPUS" --export=ALL sbatch_adapt.sbatch)
    if [ "$DRY_RUN" = 1 ]; then printf 'DRY %s\n' "${cmd[*]}"; return; fi
    if jid=$("${cmd[@]}" 2>&1); then printf '%-10s -> job %s\n' "$name" "$jid"
    else printf '%-10s -> SUBMIT FAILED: %s\n' "$name" "$jid"; fi
}

for arm in ${ARMS:-selftrain allwin}; do
    case "$arm" in
        selftrain)
            # Self-training control, CFC22 YOLOv5: the student's own boxes above the gate, frozen
            # after epoch 1, with no tracker and no count term.
            submit trace-selftrain 36:00:00 \
                ARM=cfc22_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track ABLATION=selftrain \
                OUT_ROOT="${BASE}/exps/selftrain" ;;
        allwin)
            # TRACE-U on every window, CFC22 YOLOv5: each clip is tiled into windows, so no annotation
            # places the window. The count target is the source model's own count per window, top-K
            # selection is off and the adaptive background scale is 0.
            [ -f "$CACHE" ] || { echo "missing cache $CACHE"; continue; }
            submit trace-u-allwin 48:00:00 \
                ARM=cfc22_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track \
                ARM_SUFFIX=_frozen_srcmodel_allwin \
                OUT_ROOT="${BASE}/exps/traceu_allwin" \
                EXTRA_FLAGS_APPEND="--all-windows --count-target-source source_model --count-source-cache ${CACHE} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0" ;;
        fixed0)
            # Window-placement control: one window per clip at fixed offset 0, the first window of the
            # all-windows tiling, so the same cache applies. "--auto-frame-offset -1" switches the
            # annotation-placed window off (of repeated flags, the last one applies).
            [ -f "$CACHE" ] || { echo "missing cache $CACHE"; continue; }
            submit trace-u-fixed0 36:00:00 \
                ARM=cfc22_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track \
                ARM_SUFFIX=_frozen_srcmodel_fixed0 \
                OUT_ROOT="${BASE}/exps/traceu_fixed0" \
                EXTRA_FLAGS_APPEND="--frame-offset 0 --auto-frame-offset -1 --count-target-source source_model --count-source-cache ${CACHE} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0" ;;
        gaprehits)
            # TRACE-U with the first re-detection after a tracking gap kept in the pseudo-labels
            # (--harvest-record-gap-rehits; without it those boxes are trained as background). The
            # flag applies to pseudo-label selection only, so the evaluation tracker is unchanged.
            CACHE1="${BASE}/exps/traceu/source_cw_byclip_kenai-channel.json"
            [ -f "$CACHE1" ] || { echo "missing cache $CACHE1"; continue; }
            submit trace-u-gaprehits 36:00:00 \
                ARM=cfc22_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track \
                ARM_SUFFIX=_frozen_srcmodel_gaprehits \
                OUT_ROOT="${BASE}/exps/traceu_gaprehits" \
                EXTRA_FLAGS_APPEND="--count-target-source source_model --count-source-cache ${CACHE1} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0 --harvest-record-gap-rehits" ;;
        ddetr_selftrain|ddetr_trajonly)
            # Deformable DETR controls on CFC22: self-training, and trajectory membership without the
            # count term. The deformable-attention op needs an Ampere or newer GPU.
            abl=${arm#ddetr_}; [ "$abl" = trajonly ] && abl=traj_only
            GRES="${DDETR_GRES:-gpu:nvidia_h200:1}" \
            submit "trace-ddetr-${abl}" 36:00:00 \
                ARM=cfc22_ddetr PL_POLICY=frozen COUNT_METHOD=soft_sum ABLATION="$abl" \
                OUT_ROOT="${BASE}/exps/controls_ddetr" ;;
        at_yolo_selftrain)
            # Self-training control, AnimalTrack YOLOv5. Same ablation as the CFC22 control.
            GRES="${AT_YOLO_GRES:-gpu:v100:1}" \
            submit trace-at-selftrain 36:00:00 \
                ARM=animaltrack_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track ABLATION=selftrain \
                OUT_ROOT="${BASE}/exps/controls_animaltrack" ;;
        at_ddetr_selftrain|at_ddetr_trajonly)
            # Deformable DETR controls on AnimalTrack.
            abl=${arm#at_ddetr_}; [ "$abl" = trajonly ] && abl=traj_only
            GRES="${DDETR_GRES:-gpu:nvidia_h200:1}" \
            submit "trace-at-ddetr-${abl}" 36:00:00 \
                ARM=animaltrack_ddetr PL_POLICY=frozen COUNT_METHOD=soft_sum ABLATION="$abl" \
                OUT_ROOT="${BASE}/exps/controls_animaltrack" ;;
        ddetr_traceu)
            # TRACE-U on Deformable DETR, CFC22: the count target is the source model's own count per
            # window, read from a cache built on the full-clip source dump at the trainer's settings.
            # Top-K selection is off (the trainer does not allow it with this count target) and the
            # adaptive background scale is 0, so this arm differs from ddetr_trajonly in the count loss only.
            CACHE_D="${BASE}/exps/traceu/source_cw_byclip_kenai-channel_ddetr.json"
            [ -f "$CACHE_D" ] || { echo "missing cache $CACHE_D"; continue; }
            GRES="${DDETR_GRES:-gpu:nvidia_h200:1}" \
            submit trace-ddetr-traceu 36:00:00 \
                ARM=cfc22_ddetr PL_POLICY=frozen COUNT_METHOD=soft_sum \
                ARM_SUFFIX=_frozen_srcmodel \
                OUT_ROOT="${BASE}/exps/controls_ddetr" \
                EXTRA_FLAGS_APPEND="--count-target-source source_model --count-source-cache ${CACHE_D} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0" ;;
        at_yolo_traceu|at_ddetr_traceu)
            # TRACE-U on AnimalTrack, both detectors. Both arms train on one 100-frame window per test
            # clip at fixed offset 0, so no annotation places the window. The count target is the frozen
            # source model's own count on that window (traceu_count_cache.py on the full-clip source
            # dump, at the trainer's tracker settings). Same recipe as the CFC22 TRACE-U arms: frozen
            # labels, the detector's count method, top-K selection off, adaptive background scale 0.
            # Each arm differs from its trajectory-only control in the count loss only.
            det=${arm#at_}; det=${det%_traceu}
            CACHE_AT="${BASE}/exps/traceu/source_cw_byclip_animaltrack_test_${det}.json"
            [ -f "$CACHE_AT" ] || { echo "missing cache $CACHE_AT"; continue; }
            if [ "$det" = yolo ]; then
                GRES="${AT_YOLO_GRES:-gpu:v100:1}" \
                submit trace-at-yolo-traceu 36:00:00 \
                    ARM=animaltrack_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track \
                    ARM_SUFFIX=_frozen_srcmodel \
                    OUT_ROOT="${BASE}/exps/controls_animaltrack" \
                    EXTRA_FLAGS_APPEND="--count-target-source source_model --count-source-cache ${CACHE_AT} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0"
            else
                GRES="${DDETR_GRES:-gpu:nvidia_h200:1}" \
                submit trace-at-ddetr-traceu 36:00:00 \
                    ARM=animaltrack_ddetr PL_POLICY=frozen COUNT_METHOD=soft_sum \
                    ARM_SUFFIX=_frozen_srcmodel \
                    OUT_ROOT="${BASE}/exps/controls_animaltrack" \
                    EXTRA_FLAGS_APPEND="--count-target-source source_model --count-source-cache ${CACHE_AT} --no-count-guided-pseudolabels --adaptive-bg-scale 0.0"
            fi ;;
        seeds)
            # Two more trainings of the CFC22 YOLOv5 self-training, trajectory-only and TRACE runs.
            # The trainer sets no seed, so the repeats differ by run-to-run nondeterminism only.
            for run in run2 run3; do for abl in selftrain traj_only trace; do
                GRES="${SEED_GRES:-gpu:v100:1}" \
                submit "trace-seed-${run}-${abl}" 36:00:00 \
                    ARM=cfc22_yolo PL_POLICY=frozen COUNT_METHOD=per_frame_track ABLATION="$abl" \
                    OUT_ROOT="${BASE}/exps/seeds/${run}"
            done; done ;;
        *) echo "unknown arm $arm (valid: selftrain allwin fixed0 gaprehits ddetr_selftrain ddetr_trajonly ddetr_traceu at_yolo_selftrain at_ddetr_selftrain at_ddetr_trajonly at_yolo_traceu at_ddetr_traceu seeds)"; exit 1 ;;
    esac
done
[ "$DRY_RUN" = 1 ] || squeue -u "$USER" -o "%.10i %.22j %.2t %.11M %.20b %R"
