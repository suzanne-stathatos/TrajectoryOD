#!/bin/bash
# Shared by adapt_ddetr_<dataset>.sh (sourced, not run): the Deformable DETR
# training recipe and the function that starts the trainer.

# The number of classes and of queries is set per dataset and must match the
# source checkpoint. A mismatch fails or loads the class head wrongly.
DDETR_COMMON="--model-type deformable_detr --ddetr-backbone resnet50 \
 --num-clips -1 --count-guided-pseudolabels --adaptive-bg-scale 0.5 \
 --lr 1e-5 --lr-warmup-start-factor 0.1 --batch-size 4 --grad-accum-steps 1 \
 --image-size 800 \
 --track-weight 1.0 --track-ce-weight 2.0 --track-bbox-weight 1.0 --track-giou-weight 0.5 \
 --count-loss-weight 5.0 --count-loss-warmup-start-factor 0.05 \
 --count-penalty-weight 1.0 --overcounting-penalty-weight 0.25 \
 --undercounting-penalty-weight 0.25 --untracked-penalty-weight 0.5 \
 --background-loss-weight 0.3 --max-track-queries 100 \
 --drop-loss-prob 0.4 --num-diagnostic-clips 0 --amp"

run_ddetr () {
    # $1 output dir, $2 domain, $3 video root, $4 annotations root,
    # $5 source checkpoint, $6 architecture and schedule flags.
    # EXTRA_TRAIN_FLAGS (label policy, tracker, detection gates, ablation) comes last.
    local outdir="$1" domain="$2" vroot="$3" aroot="$4" ckpt="$5" arch="$6"
    # Without this check the trainer would start from a backbone without the
    # source weights and run a different experiment.
    if [ ! -f "$ckpt" ]; then
        echo "FATAL: DDETR source checkpoint missing: $ckpt"; exit 3
    fi
    export PYTHONPATH="${REPO}/third_party/DDT${PYTHONPATH:+:$PYTHONPATH}"
    local pybin="${PY:-python}"
    local torchlib; torchlib="$($pybin -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))' 2>/dev/null)"
    [ -n "$torchlib" ] && export LD_LIBRARY_PATH="${torchlib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # Fail at once if the compiled deformable-attention op is not importable.
    "$pybin" -c 'import MultiScaleDeformableAttention' \
        || { echo "FATAL: MSDA CUDA op not importable in $pybin (wrong env or unbuilt arch)"; exit 3; }
    mkdir -p "$outdir"
    "$pybin" detector_adapt_train.py \
        --video-root "$vroot" --domain "$domain" --annotations-root "$aroot" \
        --output-dir "$outdir" --ddetr-checkpoint "$ckpt" \
        $DDETR_COMMON $arch ${EXTRA_TRAIN_FLAGS:-} \
        2>&1 | tee "$outdir/train.log"
    return ${PIPESTATUS[0]}
}
