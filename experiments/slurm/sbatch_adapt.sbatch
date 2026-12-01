#!/bin/bash
#SBATCH --job-name=trace-adapt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=%x-%A-%a.out
#
# One TRACE adaptation run (experiments/adapt.sh) as a SLURM job, with checks on the run log afterwards.
#
#   sbatch --export=ALL,ARM=cfc22_yolo sbatch_adapt.sbatch
#   sbatch --gres=gpu:<type>:1 --export=ALL,ARM=animaltrack_ddetr,ABLATION=traj_only sbatch_adapt.sbatch
#
# ARM: cfc22_yolo | animaltrack_yolo | ctc_<target>_yolo | cfc22_ddetr | animaltrack_ddetr | ctc_<target>_ddetr
# YOLOv5 arms train in fp32 and run on any GPU. Deformable DETR arms need an Ampere or newer GPU
# (the deformable-attention op is compiled for those architectures only).
# Environment: ARM (required), PY, OUT_ROOT, PL_POLICY, PL_EMA_DECAY, COUNT_NOISE, COUNT_WARMUP, ABLATION,
# COUNT_SOURCE, COUNT_CONST, COUNT_PROMOTE, COUNT_GATES. Other exported variables reach adapt.sh unchanged.

for _p in "${SLURM_SUBMIT_DIR:-.}/paths.sh" "${SLURM_SUBMIT_DIR:-.}/../../paths.sh" "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"; do
    [ -f "$_p" ] && { source "$_p"; break; }   # site paths, set in paths.sh at the repository root
done
set -euo pipefail
BASE="${REMOTE_BASE}"

export REPO="${BASE}/TrajectoryOD"
# The environment lives on persistent storage. Refuse to start without a python.
export PY="${PY:-${HPC_YOLO_ENV}/bin/python}"
[ -x "$PY" ] || { echo "FATAL: python not found at PY=$PY"; exit 127; }
export HF_HOME="${HPC_GROUP_ROOT}/hf_cache"
# Keep caches off the cluster home directory.
export XDG_CACHE_HOME="${HPC_GROUP_ROOT}/cache"
export PIP_CACHE_DIR="${XDG_CACHE_HOME}/pip"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
export YOLO_CONFIG_DIR="${XDG_CACHE_HOME}/ultralytics"
export TORCH_HOME="${XDG_CACHE_HOME}/torch"
mkdir -p "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}" "${MPLCONFIGDIR}" "${YOLO_CONFIG_DIR}"
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0

export ARM="${ARM:?set ARM (see header)}"
# Pseudo-label refresh policy, read by adapt.sh:
#   frozen (default) = select pseudo-labels once, in epoch 1, from the student, then cache them
#   ema              = select them again every epoch from a mean teacher (decay PL_EMA_DECAY)
export PL_POLICY="${PL_POLICY:-frozen}"
export PL_EMA_DECAY="${PL_EMA_DECAY:-0.996}"
# Count-label corruption, read by adapt.sh:
#   COUNT_NOISE  in {none, ctrl, pm10, pm20, pm30, x0p5, x2, x10, x0p1, x0}
#   COUNT_WARMUP in {on, off}   off = no warmup ramp on the count loss of the YOLOv5 scripts
export COUNT_NOISE="${COUNT_NOISE:-none}"
export COUNT_WARMUP="${COUNT_WARMUP:-on}"
# Supervision ablation, read by adapt.sh:
#   ABLATION in {none, trace, traj_only, count_window, count_frame, nofilter, nosubtract, selftrain}
export ABLATION="${ABLATION:-none}"
# Count-target options, read by adapt.sh (the defaults leave the command line unchanged):
#   COUNT_SOURCE in {gt, harvest, const}  (+ COUNT_CONST=<K> for const)
#   COUNT_PROMOTE in {off, on}   COUNT_GATES in {off, on}
export COUNT_SOURCE="${COUNT_SOURCE:-gt}"
export COUNT_CONST="${COUNT_CONST:-0}"
export COUNT_PROMOTE="${COUNT_PROMOTE:-off}"
export COUNT_GATES="${COUNT_GATES:-off}"
export GATE_SET="${GATE_SET:-nominal}"   # read by adapt.sh, which accepts nominal only
# Each group of runs sets its own OUT_ROOT so that it does not overwrite another group's results.
export OUT_ROOT="${OUT_ROOT:-${BASE}/exps/trace}"

# Data roots and source checkpoints on the cluster, per arm.
case "$ARM" in
    cfc22_yolo)
        export VIDEO_ROOT="${BASE}/Data/CFC22/frames/cfc++"
        export ANNOTATIONS_ROOT="${BASE}/Data/CFC22/annotations_mot"
        export YOLO_CHECKPOINT="${BASE}/exps/yolo_source/best.pt"
        ;;
    animaltrack_yolo)
        export VIDEO_ROOT="${BASE}/Data/AnimalTrack/frames"
        export ANNOTATIONS_ROOT="${BASE}/Data/AnimalTrack/annotations_mot"
        export YOLO_CHECKPOINT="${BASE}/exps/yolo_source_animaltrack/best.pt"
        ;;
    ctc_*_yolo)
        # Cell Tracking Challenge targets. setup/setup_CTC.py writes the data layout
        # (frames/{DS}_{adapt,eval,all,src}). The source is the YOLOv5s model trained on Fluo-N2DH-SIM+.
        # The TRACE-U count caches are stored next to it (preflight/source_cw_<train-domain>.json).
        export DATA="${BASE}/Data/CTC"
        export VIDEO_ROOT="${DATA}/frames"
        export ANNOTATIONS_ROOT="${DATA}/annotations_mot"
        export YOLO_CHECKPOINT="${DATA}/preflight/yolo_src_simplus/weights/best.pt"
        ;;
    # Deformable DETR arms need an Ampere or newer GPU for the deformable-attention op.
    # adapt.sh checks that the op can be imported before it trains.
    cfc22_ddetr)
        export VIDEO_ROOT="${BASE}/Data/CFC22/frames/cfc++"
        export ANNOTATIONS_ROOT="${BASE}/Data/CFC22/annotations_mot"
        export DDETR_CHECKPOINT="${BASE}/exps/ddt_source/model_best.pth"
        ;;
    animaltrack_ddetr)
        export VIDEO_ROOT="${BASE}/Data/AnimalTrack/frames"
        export ANNOTATIONS_ROOT="${BASE}/Data/AnimalTrack/annotations_mot"
        export DDETR_CHECKPOINT="${BASE}/exps/ddt_source_animaltrack/model_best.pth"
        ;;
    ctc_*_ddetr)
        # Tiled Cell Tracking Challenge domains. The source is the Deformable DETR trained on Fluo-N2DH-SIM+.
        export DATA="${BASE}/Data/CTC"
        export VIDEO_ROOT="${DATA}/frames"
        export ANNOTATIONS_ROOT="${DATA}/annotations_mot"
        export DDETR_CHECKPOINT="${BASE}/exps/ddt_source_ctc_simplus/model_best.pth"
        ;;
    *) echo "unknown ARM '$ARM' (valid: cfc22_yolo animaltrack_yolo ctc_<target>_yolo cfc22_ddetr animaltrack_ddetr ctc_<target>_ddetr)"; exit 1 ;;
esac

# The launch scripts use the exported $PY. PATH is set as well, for any bare `python` call.
export PATH="$(dirname "$PY"):$PATH"

cd "${REPO}"

echo "=== TRACE adaptation arm=${ARM} policy=${PL_POLICY} count=${COUNT_METHOD:-soft_sum} noise=${COUNT_NOISE} count_warmup=${COUNT_WARMUP} ablation=${ABLATION} count_source=${COUNT_SOURCE}$([ "$COUNT_SOURCE" = const ] && echo "/K=$COUNT_CONST") promote=${COUNT_PROMOTE} calgates=${COUNT_GATES} ==="
echo "  python: $($PY -c 'import sys,torch; print(sys.version.split()[0], torch.__version__)')"

# ---------------------------------------------------------------------------
# Pre-flight: check that the frames can be read from this compute node.
# A folder of dangling symlinks lists normally, yet every image open fails, the
# per-clip handler skips the clip, and training completes on no data.
# `[ -r ]` is false for a broken symlink, so this check is immediate.
# ---------------------------------------------------------------------------
probe=$(find "$VIDEO_ROOT" \( -name '*.png' -o -name '*.jpg' \) -print -quit 2>/dev/null)
if [ -z "$probe" ]; then
    echo "FATAL pre-flight: no frames found under VIDEO_ROOT=$VIDEO_ROOT"; exit 3
fi
if [ ! -r "$probe" ]; then
    echo "FATAL pre-flight: frame exists but is NOT READABLE: $probe"
    echo "  (dangling symlink? re-push with 'rsync -aL' to dereference)"
    ls -la "$probe"; exit 3
fi
n_broken=$(find "$VIDEO_ROOT" -xtype l 2>/dev/null | head -1000 | wc -l)
if [ "$n_broken" -gt 0 ]; then
    echo "FATAL pre-flight: $n_broken+ broken symlinks under $VIDEO_ROOT"; exit 3
fi
echo "  pre-flight OK: frames readable (probe: $probe)"

# The run output is copied to one log per run, which the checks below read.
# Several jobs with the same ARM can share one OUT_ROOT, so the log name carries
# the same tokens, in the same order, as the ARM_SUFFIX of adapt.sh:
# noise, nowarm, csharvest/csconst<K>, promote, calgates, ablation.
# It leaves out the _frozen/_ema token because the two policies use separate OUT_ROOTs.
mkdir -p "$OUT_ROOT"
LOG_TAG="${ARM}"
if [ "${COUNT_NOISE}" != "none" ]; then LOG_TAG="${LOG_TAG}_${COUNT_NOISE}"; fi
if [ "${COUNT_WARMUP}" != "on" ]; then LOG_TAG="${LOG_TAG}_nowarm"; fi
case "${COUNT_SOURCE}" in
    harvest) LOG_TAG="${LOG_TAG}_csharvest" ;;
    const)   LOG_TAG="${LOG_TAG}_csconst${COUNT_CONST}" ;;
esac
if [ "${COUNT_PROMOTE}" = "on" ]; then LOG_TAG="${LOG_TAG}_promote"; fi
if [ "${COUNT_GATES}" = "on" ]; then LOG_TAG="${LOG_TAG}_calgates"; fi
if [ "${ABLATION}" != "none" ]; then LOG_TAG="${LOG_TAG}_$(echo "$ABLATION" | tr -d '_')"; fi
RUNLOG="${OUT_ROOT}/${LOG_TAG}_job.log"

# set +e: a failed check must not change the exit status of the job, which is the training's.
set +e
REPO="$REPO" bash experiments/adapt.sh 2>&1 | tee "$RUNLOG"
rc=${PIPESTATUS[0]}

echo "=== post-flight checks on $RUNLOG ==="
grep -qa "Tracker parameters: FROZEN" "$RUNLOG" \
    && echo "  OK   tracker params frozen" \
    || echo "  FAIL tracker params NOT frozen — --freeze-tracker-params did not thread through"

# Label policy: check what the trainer reports it resolved, not the flags that were passed.
pol_line=$(grep -a "Pseudo-label policy:" "$RUNLOG" | head -1)
echo "  ${pol_line:-(no 'Pseudo-label policy:' line — trainer predates the report)}"
case "$PL_POLICY" in
    frozen)
        echo "$pol_line" | grep -qa "source=STUDENT" \
            && echo "  OK   harvest source = student" \
            || echo "  FAIL expected student harvest under PL_POLICY=frozen"
        echo "$pol_line" | grep -qa "labels FROZEN from epoch" \
            && echo "  OK   labels frozen" \
            || echo "  FAIL labels NOT frozen under PL_POLICY=frozen"
        ;;
    ema)
        echo "$pol_line" | grep -qa "source=EMA teacher (decay=${PL_EMA_DECAY}" \
            && echo "  OK   harvest source = EMA teacher @ ${PL_EMA_DECAY}" \
            || echo "  FAIL expected EMA teacher @ ${PL_EMA_DECAY} under PL_POLICY=ema"
        echo "$pol_line" | grep -qa "labels REFRESHED every epoch" \
            && echo "  OK   labels refreshed every epoch" \
            || echo "  FAIL labels still frozen — --no-freeze-pseudo-labels did not thread through"
        # The teacher prints how many parameters it matched, once.
        # 0 matched would mean the teacher never moves off the source model.
        pl_ema=$(grep -a "\[PL-EMA\] teacher update" "$RUNLOG" | head -1)
        [ -n "$pl_ema" ] && echo "  ${pl_ema## }"
        ;;
esac
# Count noise: the trainer prints one "[count-noise] clip winN: X -> Y" line per window
# in epoch 1 if and only if the corruption is active.
case "$COUNT_NOISE" in
    none|ctrl)
        if grep -qa "\[count-noise\]" "$RUNLOG"; then
            echo "  FAIL [count-noise] lines present in a CLEAN arm (COUNT_NOISE=${COUNT_NOISE})"
        else
            echo "  OK   clean count labels (COUNT_NOISE=${COUNT_NOISE})"
        fi ;;
    *)
        n_cn=$(grep -ca "\[count-noise\]" "$RUNLOG")
        if [ "$n_cn" -gt 0 ]; then
            # fields: [count-noise] clip winN: CLEAN -> NOISY (mode=...)
            # sed removes the progress-bar fragment that output buffering can put in front of the tag.
            n_chg=$(grep -a "\[count-noise\]" "$RUNLOG" | sed 's/.*\[count-noise\]/[count-noise]/' | awk '$4 != $6 {c++} END {print c+0}')
            echo "  OK   count-noise active: ${n_cn} windows logged, ${n_chg} labels actually changed (COUNT_NOISE=${COUNT_NOISE})"
        else
            echo "  FAIL no [count-noise] lines — corruption flags did not thread through (COUNT_NOISE=${COUNT_NOISE})"
        fi ;;
esac
if [ "$COUNT_WARMUP" = "off" ]; then
    if grep -qa "Count loss weight:.*warmup" "$RUNLOG"; then
        echo "  FAIL count-loss warmup ramp ran despite COUNT_WARMUP=off"
    else
        echo "  OK   count-loss warmup disabled (COUNT_WARMUP=off)"
    fi
fi
# Supervision ablation: check the trainer's "Supervision channels:" report against the ablation.
if [ "$ABLATION" != "none" ]; then
    sup_line=$(grep -a "Supervision channels:" "$RUNLOG" | head -1)
    echo "  ${sup_line:-(no 'Supervision channels:' line — trainer predates the report)}"
    _want=""
    case "$ABLATION" in
        trace)        _want="track_weight=1.0;.*count_loss_weight=5.0 .*count_only_loss=none.*count_guided_pseudolabels=ON.*self_train=off" ;;
        traj_only)    _want="track_weight=1.0;.*count_loss_weight=0.0 .*count_only_loss=none.*count_guided_pseudolabels=OFF.*adaptive_bg_scale=0.0.*self_train=off" ;;
        count_window) _want="track_weight=0.0;.*count_loss_weight=5.0 .*count_only_loss=window.*self_train=ON (weight=1.0, source=student, conf>=[0-9.]*, labels FROZEN with the tracker labels)" ;;
        count_frame)  _want="track_weight=0.0;.*count_loss_weight=5.0 .*count_only_loss=frame.*self_train=ON (weight=1.0, source=student, conf>=[0-9.]*, labels FROZEN with the tracker labels)" ;;
        selftrain)    _want="track_weight=0.0;.*count_loss_weight=0.0 .*count_only_loss=none.*count_guided_pseudolabels=OFF.*adaptive_bg_scale=0.0.*self_train=ON (weight=1.0, source=student, conf>=[0-9.]*, labels FROZEN with the tracker labels)" ;;
    esac
    echo "$sup_line" | grep -qa -- "$_want"         && echo "  OK   supervision channels match ABLATION=${ABLATION}"         || echo "  FAIL supervision channels do not match ABLATION=${ABLATION} (wanted /${_want}/)"
    case "$ABLATION" in
        traj_only)
            # Top-K selection prints '[Count-Guided]' whenever it truncates. It must not run here.
            if grep -qa "\[Count-Guided\]" "$RUNLOG"; then
                echo "  FAIL [Count-Guided] truncation fired in the trajectory-only arm"
            else
                echo "  OK   no count-guided truncation (traj_only)"
            fi ;;
        count_window|count_frame|selftrain)
            n_fst=$(grep -ca "\[Freeze-SelfTrain\]" "$RUNLOG")
            [ "$n_fst" -gt 0 ]                 && echo "  OK   self-training boxes cached at the freeze epoch (${n_fst} [Freeze-SelfTrain] lines)"                 || echo "  FAIL no [Freeze-SelfTrain] lines — self-training boxes were NOT frozen"
            n_co=$(grep -ca "Count-Only (" "$RUNLOG")
            echo "  count-only epoch-summary lines: ${n_co}" ;;
    esac
fi
# Count target: check the trainer's "Count target source:" report and the per-window
# [count-source] / [count-promote] / [count-gates] lines.
cs_line=$(grep -a "Count target source:" "$RUNLOG" | head -1)
echo "  ${cs_line:-(no 'Count target source:' line — trainer predates the report)}"
case "$COUNT_SOURCE" in
    gt)
        echo "$cs_line" | grep -qa "Count target source: gt (" \
            && echo "  OK   count target = gt" \
            || echo "  FAIL count target source is not gt"
        if grep -qa "\[count-source\]" "$RUNLOG"; then
            echo "  FAIL [count-source] lines present in a COUNT_SOURCE=gt arm"
        fi ;;
    harvest)
        echo "$cs_line" | grep -qa "Count target source: harvest (" \
            && echo "  OK   count target = harvest (self-count)" \
            || echo "  FAIL count target source is not harvest"
        n_cs=$(grep -ca "\[count-source\].*source=harvest" "$RUNLOG")
        [ "$n_cs" -gt 0 ] && echo "  OK   ${n_cs} windows pinned a self-count" \
                          || echo "  FAIL no [count-source] self-count lines"
        n_trunc=$(grep -ca "\[Count-Guided\]" "$RUNLOG")
        if [ "$PL_POLICY" = "frozen" ] && [ "${COUNT_NOISE}" = "none" ]; then
            # Frozen labels: the cached number of tracks equals the epoch-1 target, so top-K cannot truncate.
            [ "$n_trunc" -eq 0 ] \
                && echo "  OK   no count-guided truncation under the self-count (frozen: target == cached n_tracks)" \
                || echo "  FAIL [Count-Guided] truncation fired under the self-count (frozen labels: target must equal the cached epoch-1 n_tracks)"
        else
            # Refreshed labels are selected again every epoch while the target stays at the
            # epoch-1 self-count, so truncation in later epochs is intended.
            echo "  info ${n_trunc} clip-0 epochs truncated to the pinned epoch-1 self-count (PL_POLICY=${PL_POLICY}, noise=${COUNT_NOISE}; expected, not a fault)"
        fi ;;
    const)
        echo "$cs_line" | grep -qa "Count target source: const (K=${COUNT_CONST} " \
            && echo "  OK   count target = const K=${COUNT_CONST}" \
            || echo "  FAIL count target source is not const K=${COUNT_CONST}"
        n_cs=$(grep -ca "\[count-source\].*source=const" "$RUNLOG")
        [ "$n_cs" -gt 0 ] && echo "  OK   ${n_cs} windows use the constant target" \
                          || echo "  FAIL no [count-source] const lines" ;;
esac
if [ "$COUNT_PROMOTE" = "on" ]; then
    echo "$cs_line" | grep -qa "count_guided_promote=ON" \
        && echo "  OK   promotion live" || echo "  FAIL promotion not live (count_guided_pseudolabels off?)"
    echo "  [count-promote] lines: $(grep -ca '\[count-promote\]' "$RUNLOG") (promoted: $(grep -ca '\[count-promote\].*promoted [1-9]' "$RUNLOG"))"
else
    grep -qa "count_guided_promote=ON" <<< "$cs_line" && echo "  FAIL promotion unexpectedly ON"
fi
if [ "$COUNT_GATES" = "on" ]; then
    echo "$cs_line" | grep -qa "count_calibrated_gates=ON" \
        && echo "  OK   calibrated gates live" || echo "  FAIL calibrated gates not live"
    n_cg=$(grep -ca "\[count-gates\]" "$RUNLOG")
    [ "$n_cg" -gt 0 ] && echo "  OK   ${n_cg} [count-gates] decisions (non-nominal: $(grep -a '\[count-gates\].*factor x' "$RUNLOG" | grep -vc 'factor x1 '); target<=0 kept nominal: $(grep -ca '\[count-gates\].*nominal gates kept' "$RUNLOG"))" \
                      || echo "  FAIL no [count-gates] lines"
else
    grep -qa "count_calibrated_gates=ON" <<< "$cs_line" && echo "  FAIL calibrated gates unexpectedly ON"
fi
n_err=$(grep -ca "FileNotFoundError" "$RUNLOG")
[ "$n_err" -gt 0 ] && echo "  FAIL ${n_err} FileNotFoundError — the run trained on missing data"
# The YOLOv5 launch scripts do not return the trainer's exit status, so a crashed run can end
# as COMPLETED. Report tracebacks here.
n_tb=$(grep -ca "Traceback (most recent call last)" "$RUNLOG")
[ "$n_tb" -gt 0 ] && echo "  FAIL ${n_tb} Python traceback(s) in the run log — check before trusting this arm"
grep -qa "Avg Tracks: 0.0, Avg GT: 0.0" "$RUNLOG" \
    && echo "  FAIL zero tracks AND zero GT — this run learned nothing"
echo "  stitch lines: $(grep -ca '\[stitch\]' "$RUNLOG")"
echo "  exit code: $rc"
exit $rc
