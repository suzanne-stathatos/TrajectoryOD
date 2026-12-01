#!/bin/bash
# =============================================================================
# Download and prepare the three datasets of the paper.
#
#   bash setup/download_data.sh [cfc22] [ctc] [animaltrack]      (default: all three)
#
# DATA_ROOT (default: <repo>/data) receives
#
#   CFC22/frames/raw/<domain>/<clip>/<i>.jpg           as distributed
#   CFC22/frames/cfc++/<domain>/<clip>/<i>.jpg         3-channel frames the detectors read
#   CFC22/annotations_mot/<domain>/<clip>/gt.txt
#   CFC22/metadata/<domain>.json
#   CFC22/yolo_dataset_cfc++/                          YOLO layout for the YOLOv5 source
#   CFC22_COCO/                                        COCO layout for Def-DETR source training
#   CTC/frames/<domain>/<clip>/<i>.png                 Fluo-N2DH-SIM+_src{train,val}, Fluo-N2DL-HeLa_t3x2_{adapt,eval,all}
#   CTC/annotations_mot/<domain>/<clip>/gt.txt
#   CTC/yolo_datasets/Fluo-N2DH-SIM+/                  YOLO layout for the SIM+ source
#   AnimalTrack/frames/{train,test}/<seq>/<i>.jpg
#   AnimalTrack/annotations_mot/{train,test}/<seq>/gt.txt
#   AnimalTrack/yolo_dataset/                          YOLO layout for the YOLOv5 source
#   AnimalTrack_COCO/
#   CTC_COCO/{Fluo-N2DH-SIM+,Fluo-N2DL-HeLa_t3x2}/      COCO layout of the microscopy pair for Def-DETR
#
# Sources
#   CFC22        Caltech Fish Counting, https://doi.org/10.22002/D1.20198  (frames archive: 131 GB)
#   CTC          Cell Tracking Challenge, https://celltrackingchallenge.net/2d-datasets/
#   AnimalTrack  https://hengfan2010.github.io/projects/AnimalTrack/  (Google Drive; needs `pip install gdown`)
#
# Each dataset has its own terms of use; read them at the pages above.
# Steps are skipped when their output already exists, so the script can be re-run.
# KEEP_ARCHIVES=1 keeps the downloaded CFC22 archives after extraction.
#
# DATA_ROOT is set in paths.sh at the repository root, where every script reads it,
# so the launch scripts find this copy of the data without further settings.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO}/paths.sh"   # site paths: DATA_ROOT (default <repo>/data)
KEEP_ARCHIVES="${KEEP_ARCHIVES:-0}"
PY="${PYTHON:-python}"
[ $# -eq 0 ] && set -- cfc22 ctc animaltrack
mkdir -p "$DATA_ROOT"

fetch() {  # fetch <url> <dest>; resumes a partial download
    if command -v wget >/dev/null; then wget -c -O "$2" "$1"; else curl -L -C - -o "$2" "$1"; fi
}

setup_cfc22() {
    local root="${DATA_ROOT}/CFC22" base="https://data.caltech.edu/records/1y23m-j8r69/files"
    mkdir -p "$root"; cd "$root"
    # archive -> directory it extracts to (the annotations archive extracts to annotations/)
    for pair in fish_counting_metadata:metadata fish_counting_annotations:annotations_mot fish_counting_frames:frames/raw; do
        local name="${pair%%:*}" out="${pair##*:}"
        if [ -d "$out" ]; then echo "[cfc22] $out exists, skipping $name"; continue; fi
        fetch "${base}/${name}.tar.gz" "${name}.tar.gz"
        tar -xzf "${name}.tar.gz"
        [ "$name" = fish_counting_annotations ] && mv annotations annotations_mot
        [ "$KEEP_ARCHIVES" = 1 ] || rm -f "${name}.tar.gz"
    done
    find . -name .ipynb_checkpoints -prune -exec rm -rf {} +
    # 3-channel frames for the source and target domains of the paper
    CFC22_ROOT="$root" bash "${REPO}/setup/make_cfc++_frames_batch.sh"
    if [ ! -d "${DATA_ROOT}/CFC22_COCO" ]; then
        "$PY" "${REPO}/setup/convert_mot_to_coco.py" --dataset cfc22 \
            --frames-root "${root}/frames/cfc++" --annotations-root "${root}/annotations_mot" \
            --output-dir "${DATA_ROOT}/CFC22_COCO" --symlink-images \
            --train-domains kenai-train --val-domains kenai-val --test-domains kenai-channel
    fi
    # YOLO layout for the YOLOv5 source (train = kenai-train, val = kenai-val)
    if [ ! -f "${root}/yolo_dataset_cfc++/data.yaml" ]; then
        "$PY" "${REPO}/setup/convert_mot_to_yolo.py" --mot-dir "${root}/annotations_mot" \
            --frames-dir "${root}/frames/cfc++" --output-dir "${root}/yolo_dataset_cfc++" \
            --train-domain kenai-train --val-domain kenai-val
    fi
}

setup_ctc() {
    local root="${DATA_ROOT}/CTC"
    # Source: synthetic Fluo-N2DH-SIM+, split 80/20 in time, plus a YOLO dataset. It has no use for the test sequences.
    "$PY" "${REPO}/setup/setup_CTC.py" --root "$root" --datasets Fluo-N2DH-SIM+ --download --yolo --src-split 0.2 --no-test
    # Target: Fluo-N2DL-HeLa cut into 3x2 tiles. The unlabeled test sequences are the adaptation set,
    # the labeled training sequences the evaluation set.
    "$PY" "${REPO}/setup/setup_CTC.py" --root "$root" --datasets Fluo-N2DL-HeLa --download --tiles 3x2
    # COCO layout of both for Deformable DETR
    [ -f "${DATA_ROOT}/CTC_COCO/Fluo-N2DH-SIM+/annotations/train.json" ] || \
        "$PY" "${REPO}/setup/build_ctc_coco.py" --root "$root" --out "${DATA_ROOT}/CTC_COCO"
}

setup_animaltrack() {
    local root="${DATA_ROOT}/AnimalTrack"
    "$PY" -c "import gdown" 2>/dev/null || { echo "[animaltrack] install gdown first: pip install gdown"; exit 1; }
    "$PY" "${REPO}/setup/setup_AnimalTrack.py" --output-dir "$root"
    if [ ! -d "${DATA_ROOT}/AnimalTrack_COCO" ]; then
        "$PY" "${REPO}/setup/convert_mot_to_coco.py" --dataset animaltrack \
            --frames-root "${root}/frames" --annotations-root "${root}/annotations_mot" \
            --output-dir "${DATA_ROOT}/AnimalTrack_COCO" --symlink-images \
            --train-domains train --test-domains test
    fi
    # YOLO layout for the YOLOv5 source (train split, 20 % of its clips held out for validation)
    if [ ! -f "${root}/yolo_dataset/data.yaml" ]; then
        "$PY" "${REPO}/setup/convert_mot_to_yolo.py" --mot-dir "${root}/annotations_mot" \
            --frames-dir "${root}/frames" --output-dir "${root}/yolo_dataset" \
            --train-domain train --val-split 0.2 --seed 42
    fi
}

for ds in "$@"; do
    case "$ds" in
        cfc22) setup_cfc22 ;;
        ctc) setup_ctc ;;
        animaltrack) setup_animaltrack ;;
        *) echo "unknown dataset '$ds' (cfc22|ctc|animaltrack)"; exit 1 ;;
    esac
done

cat <<MSG

Done. The data is under DATA_ROOT=${DATA_ROOT}, where paths.sh points the scripts:
  CFC22        CFC22_ROOT=${CFC22_ROOT}
  AnimalTrack  ANIMALTRACK_ROOT=${ANIMALTRACK_ROOT}
  CTC          CTC_ROOT=${CTC_ROOT}
If you set DATA_ROOT for this run only, write the same value to paths.local.sh.
MSG
