#!/bin/bash
# =============================================================================
# Run one other published source-free method on the shared Deformable DETR (ResNet-50) source checkpoint
# of a dataset. Data pipeline, criterion, optimiser recipe and schedule are the same for every method.
# Only MODE differs.
#
#   DATASET=animaltrack MODE=mic bash run_samebb.sh
#   DATASET=cfc22 MODE=wsco RECIPE=cal COUNT=1 bash run_samebb.sh
#
# Environment: MODE (cgsa | cgsa_emafix | wsco | mic | at | at_sf | ddt | titan), DATASET (cfc22 |
#   animaltrack | ctc_hela), RECIPE (native | cal), PL_THR, CTC_HELA_PL_THR, COUNT (0 | 1), COUNT_TABLE,
#   EPOCHS, BATCH, OUT_ROOT, OUT, SOURCE_CKPT, EXTRA, PORT_RESUME_EPOCH. Other defaults are set below.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -eo pipefail
MODE="${MODE:?set MODE to one of cgsa cgsa_emafix wsco mic at at_sf ddt titan}"
DATASET="${DATASET:-cfc22}"
BASE="${BASE:-${REMOTE_BASE}}"
DDT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "${DDT_DIR}/../.." && pwd)}"
PY="${PY:-${DDETR_ENV}/bin/python}"
TORCH_LIB="$($PY -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))' 2>/dev/null)"
[ -n "$TORCH_LIB" ] && export LD_LIBRARY_PATH="${TORCH_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Per dataset: data, source checkpoint, class and query counts of that checkpoint, schedule, and the
# pseudo-label threshold of RECIPE=cal (PL_THR_DEF): the score at which the shared source model emits
# the source-validation density of boxes on the target images.
case "$DATASET" in
    cfc22)
        COCO_DIR="${COCO_DIR:-$BASE/Data/CFC22_COCO}"; DS_NAME=cfc22
        SRC_ANN="${SRC_ANN:-$COCO_DIR/annotations/train_src.json}"; SRC_IMG="${SRC_IMG:-$COCO_DIR/images/train}"
        TGT_ANN="${TGT_ANN:-$COCO_DIR/annotations/test.json}"; TGT_IMG="${TGT_IMG:-$COCO_DIR/images/test}"
        SOURCE_CKPT="${SOURCE_CKPT:-$BASE/exps/ddt_source/model_best.pth}"
        NUM_CLASSES=1; NUM_QUERIES=300; EPOCHS_DEF=20; BATCH_DEF=8; PL_THR_DEF=0.6312 ;;
    animaltrack)
        COCO_DIR="${COCO_DIR:-$BASE/Data/AnimalTrack_COCO}"; DS_NAME=animaltrack_tgt
        SRC_ANN="${SRC_ANN:-$COCO_DIR/annotations/train_flat.json}"; SRC_IMG="${SRC_IMG:-$COCO_DIR/images/train}"   # flat file names match images/train
        TGT_ANN="${TGT_ANN:-$COCO_DIR/annotations/test.json}"; TGT_IMG="${TGT_IMG:-$COCO_DIR/images/test}"
        SOURCE_CKPT="${SOURCE_CKPT:-$BASE/exps/ddt_source_animaltrack/model_best.pth}"
        NUM_CLASSES=2; NUM_QUERIES=300; EPOCHS_DEF=20; BATCH_DEF=8; PL_THR_DEF=0.2017 ;;
    ctc_hela)
        # Fluo-N2DL-HeLa on 3x2 tiles: the methods adapt on the unlabelled adapt tiles (a json with images
        # only) and are evaluated on the labelled eval tiles. The source model is trained on
        # Fluo-N2DH-SIM+, whose train split is also the labelled source json of the joint Adaptive
        # Teacher. PL_THR for RECIPE=cal has no default and is passed in as CTC_HELA_PL_THR.
        COCO_DIR="${COCO_DIR:-$BASE/Data/CTC_COCO/Fluo-N2DL-HeLa_t3x2}"; DS_NAME=ctc_hela
        SRC_ANN="${SRC_ANN:-$BASE/Data/CTC_COCO/Fluo-N2DH-SIM+/annotations/train.json}"; SRC_IMG="${SRC_IMG:-$BASE/Data/CTC_COCO/Fluo-N2DH-SIM+/images/train}"
        TGT_ANN="${TGT_ANN:-$COCO_DIR/annotations/adapt.json}"; TGT_IMG="${TGT_IMG:-$COCO_DIR/images/adapt}"
        TGT_VAL_ANN="${TGT_VAL_ANN:-$COCO_DIR/annotations/eval.json}"; TGT_VAL_IMG="${TGT_VAL_IMG:-$COCO_DIR/images/eval}"
        SOURCE_CKPT="${SOURCE_CKPT:-$BASE/exps/ddt_source_ctc_simplus/model_best.pth}"
        NUM_CLASSES=1; NUM_QUERIES=300; EPOCHS_DEF=30; BATCH_DEF=8; PL_THR_DEF="${CTC_HELA_PL_THR:-}" ;;
    *) echo "DATASET must be cfc22|animaltrack|ctc_hela (got '$DATASET')"; exit 2 ;;
esac
TGT_VAL_ANN="${TGT_VAL_ANN:-$TGT_ANN}"; TGT_VAL_IMG="${TGT_VAL_IMG:-$TGT_IMG}"
HSA_CKPT="${HSA_CKPT:-$BASE/baselines/CGSA/importantpt/hsa.pt}"
DINO_WEIGHTS="${DINO_WEIGHTS:-${HPC_GROUP_ROOT}/cgsa_assets/dino_vitbase16_pretrain.pth}"
OUT_ROOT="${OUT_ROOT:-$BASE/exps/ddetr_samebb_${DATASET}}"
EPOCHS="${EPOCHS:-$EPOCHS_DEF}"
BATCH="${BATCH:-$BATCH_DEF}"
EVAL_BATCH="${EVAL_BATCH:-16}"
LR="${LR:-2e-4}"
LR_BB="${LR_BB:-2e-5}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SAVE_EVERY="${SAVE_EVERY:-5}"
EVAL_EVERY="${EVAL_EVERY:-1}"
EXTRA="${EXTRA:-}"          # appended last, so its flags override the ones above
# RECIPE=native (default): each method's published pseudo-label threshold and the learning rate
#   of DDT and TITAN (2e-4).
# RECIPE=cal: PL_THR replaces every method's fixed threshold, CGSA's cosine schedule is rescaled to
#   start there (t_min keeps its 0.40/0.55 ratio), and every method adapts at the learning rate of
#   TRACE on Deformable DETR (1e-5, backbone 1e-6). The output folder gets the _cal suffix.
RECIPE="${RECIPE:-native}"
PL_THR="${PL_THR:-$PL_THR_DEF}"
if [ "$RECIPE" = "cal" ] && [ -z "$PL_THR" ]; then echo "FATAL: RECIPE=cal needs PL_THR for DATASET=$DATASET"; exit 2; fi
if [ "$RECIPE" = "cal" ]; then
    LR="${LR_CAL:-1e-5}"; LR_BB="${LR_BB_CAL:-1e-6}"
    CGSA_TMAX="$PL_THR"; CGSA_TMIN="$(python3 -c "print(round($PL_THR*0.40/0.55, 4))")"
    WSCO_THR="$PL_THR"; AT_THR="$PL_THR"; MIC_THR="$PL_THR"; FIXED_THR="$PL_THR"
    SUFFIX="_cal"
elif [ "$RECIPE" = "native" ]; then
    CGSA_TMAX=0.55; CGSA_TMIN=0.40; WSCO_THR=0.9; AT_THR=0.8; MIC_THR=0.8; FIXED_THR=0.7; SUFFIX=""
else
    echo "RECIPE must be native or cal (got '$RECIPE')"; exit 2
fi

# COUNT=1 adds TRACE's count term (models/count_port.py) to the student of every mode: per frame, the
#   Huber loss between the sum of the top-K confidences and the count of the window, with TRACE's
#   Deformable DETR weight, warmup ramp, K rule (boxes above the gate, with a floor and a cap) and
#   window (tiled from frame 0 of each sequence). The count of a window is its number of distinct
#   track ids, which main.py reads from the track_id field of the target json. A target json without
#   annotations (ctc_hela's adapt.json) needs COUNT_TABLE, a {image_id: count} json.
#   The output folder gets the _count suffix.
COUNT="${COUNT:-0}"
COUNT_ARGS=""
if [ "$COUNT" = 1 ]; then
    COUNT_ARGS="--count_loss_weight ${COUNT_WEIGHT:-5.0} --count_window ${COUNT_WINDOW:-100} \
 --count_warmup_epochs ${COUNT_WARMUP:-10} --count_warmup_start 0.05 --count_gate 0.1 \
 --count_topk_floor 10 --count_topk_cap 100${COUNT_TABLE:+ --count_table $COUNT_TABLE}"
    SUFFIX="${SUFFIX}_count"
elif [ "$COUNT" != 0 ]; then
    echo "COUNT must be 0 or 1 (got '$COUNT')"; exit 2
fi

OUT="${OUT:-$OUT_ROOT/${MODE}${SUFFIX}}"
mkdir -p "$OUT"
[ -f "$SOURCE_CKPT" ] || { echo "FATAL: missing shared source checkpoint $SOURCE_CKPT"; exit 3; }
"$PY" -c 'import MultiScaleDeformableAttention' || { echo "FATAL: MSDA op not importable by $PY"; exit 3; }

COMMON="--backbone resnet50 --num_encoder_layers 6 --num_decoder_layers 6 --num_classes $NUM_CLASSES --num_queries $NUM_QUERIES --dropout 0.0 \
 --data_root $COCO_DIR --source_dataset $DS_NAME --target_dataset $DS_NAME \
 --target_ann $TGT_ANN --target_img $TGT_IMG --target_val_ann $TGT_VAL_ANN --target_val_img $TGT_VAL_IMG \
 --batch_size $BATCH --eval_batch_size $EVAL_BATCH --lr $LR --lr_backbone $LR_BB --lr_linear_proj $LR_BB \
 --epoch $EPOCHS --epoch_lr_drop 80 --resume $SOURCE_CKPT --output_dir $OUT \
 --print_freq 100 --num_workers $NUM_WORKERS --save_every $SAVE_EVERY --eval_every $EVAL_EVERY"

case "$MODE" in
    cgsa)
        [ -f "$HSA_CKPT" ] && [ -f "$DINO_WEIGHTS" ] || { echo "FATAL: missing HSA assets"; exit 3; }
        ARGS="--mode teaching_cgsa --hsa_ckpt $HSA_CKPT --dino_weights $DINO_WEIGHTS \
 --hsa_lr 1e-5 --cgsa_t_max $CGSA_TMAX --cgsa_t_min $CGSA_TMIN --cgsa_threshold_method cos --cgsa_nms_iou 0.5 \
 --cgsa_ema_decay 0.9993 --cgsa_recon_weight 1.0 --cgsa_contrast_weight 0.05" ;;
    cgsa_emafix)
        [ -f "$HSA_CKPT" ] && [ -f "$DINO_WEIGHTS" ] || { echo "FATAL: missing HSA assets"; exit 3; }
        ARGS="--mode teaching_cgsa --hsa_ckpt $HSA_CKPT --dino_weights $DINO_WEIGHTS \
 --hsa_lr 1e-5 --cgsa_t_max $CGSA_TMAX --cgsa_t_min $CGSA_TMIN --cgsa_threshold_method cos --cgsa_nms_iou 0.5 \
 --cgsa_ema_decay 0.9993 --cgsa_ema_per_iter --cgsa_recon_weight 1.0 --cgsa_contrast_weight 0.05" ;;
    wsco)
        ARGS="--mode teaching_wsco --wsco_pl_threshold $WSCO_THR --wsco_keep_rate 0.9 --wsco_topk 100 \
 --wsco_cmaweight 0.5 --wsco_emaweight 0.4 --wsco_cluster_step 4 --wsco_temp 0.07 \
 --wsco_st_weight 1.0 --wsco_unsup_weight 0.01 --wsco_grad_weight 0.1 --wsco_memory_len 10" ;;
    mic)
        ARGS="--mode teaching_mic --threshold $MIC_THR --alpha_ema 0.9 --fixed_pl_threshold $FIXED_THR \
 --mic_mask_ratio 0.5 --mic_block_size 32 --mic_lambda 1.0 --mic_sup_weight 1.0" ;;
    at)
        [ -f "$SRC_ANN" ] || { echo "FATAL: missing labelled source json $SRC_ANN"; exit 3; }
        ARGS="--mode teaching_at --threshold $AT_THR --alpha_ema 0.9996 --at_sup_weight 1.0 --at_unsup_weight 0.1 \
 --at_dis_weight 0.0 --at_burn_up_iters 0 --at_source_ann $SRC_ANN --at_source_img $SRC_IMG" ;;
    at_sf)
        ARGS="--mode teaching_at --threshold $AT_THR --alpha_ema 0.9996 --at_sup_weight 1.0 --at_unsup_weight 0.1 \
 --at_dis_weight 0.0 --at_burn_up_iters 0 --fixed_pl_threshold $FIXED_THR" ;;
    ddt)
        # hyper-parameters of the DDT paper and its official configs
        ARGS="--mode teaching_mask --alpha_ema 0.9996 --alpha_aema 0.997 --threshold 0.4 --threshold_s 0.5 \
 --fix_update_iter 2 --only_class_loss" ;;
    titan)
        # hyper-parameters of TITAN (arXiv 2506.21484)
        ARGS="--mode teaching_titan --alpha_ema 0.9996 --threshold 0.4 --titan_sigma 0.5 --titan_mc_samples 5 \
 --titan_variance aug --lambda_enc 1.0 --lambda_dec 0.9 --lambda_enc_q 0.1 --lambda_dec_q 0.1" ;;
    *) echo "unknown MODE '$MODE'"; exit 2 ;;
esac

# PORT_RESUME_EPOCH=N: resume an interrupted run from its saved epoch N in the same $OUT (main.py --port_resume_epoch)
[ -n "${PORT_RESUME_EPOCH:-}" ] && ARGS="$ARGS --port_resume_epoch $PORT_RESUME_EPOCH"
echo "============================================================"
echo "same-backbone $DATASET | MODE=$MODE | RECIPE=$RECIPE (PL_THR=$PL_THR) | COUNT=$COUNT | epochs=$EPOCHS batch=$BATCH lr=$LR/$LR_BB${PORT_RESUME_EPOCH:+ | RESUME from epoch $PORT_RESUME_EPOCH}"
[ "$COUNT" = 1 ] && echo "  count term  : $COUNT_ARGS"
echo "  source ckpt : $SOURCE_CKPT  (classes $NUM_CLASSES, queries $NUM_QUERIES, short edge ${DDT_SHORT_EDGE:-800})"
echo "  target      : $TGT_ANN"
echo "  out         : $OUT"
echo "============================================================"
cd "$DDT_DIR"
"$PY" main.py $COMMON $ARGS $COUNT_ARGS $EXTRA 2>&1 | tee "$OUT/train.log"
exit ${PIPESTATUS[0]}
