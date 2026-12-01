#!/bin/bash
#SBATCH --job-name=trace-trkhp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#
# One run of the tracker-hyperparameter study: one setting of the pseudo-label tracker (min_hits,
# max_age or minimum track length) changed at a time, YOLOv5.
#
#   sbatch --export=ALL,DATASET=cfc22,ARM=mh1 sbatch_tracker_hparam.sbatch
#
# Environment: DATASET (cfc22 | animaltrack), ARM (mh1 | mh4 | ma10 | ma60 | L1 | L24), PY.

for _p in "${SLURM_SUBMIT_DIR:-.}/paths.sh" "${SLURM_SUBMIT_DIR:-.}/../../paths.sh" "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"; do
    [ -f "$_p" ] && { source "$_p"; break; }   # site paths, set in paths.sh at the repository root
done
set -euo pipefail
BASE="${REMOTE_BASE}"

export REPO="${BASE}/TrajectoryOD"
export EXP_ROOT="${BASE}/exps"
export PY="${PY:-${HPC_YOLO_ENV}/bin/python}"
export HF_HOME="${HPC_GROUP_ROOT}/hf_cache"
# Keep caches off the cluster home directory.
export XDG_CACHE_HOME="${HPC_GROUP_ROOT}/cache"
export PIP_CACHE_DIR="${XDG_CACHE_HOME}/pip"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
export YOLO_CONFIG_DIR="${XDG_CACHE_HOME}/ultralytics"
export CONDA_PKGS_DIRS="${HPC_GROUP_ROOT}/miniconda3/pkgs"
export TORCH_HOME="${XDG_CACHE_HOME}/torch"
mkdir -p "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}" "${MPLCONFIGDIR}" "${YOLO_CONFIG_DIR}"

DATASET="${DATASET:?set DATASET=cfc22|animaltrack}"
export ARM="${ARM:?set ARM=mh1|mh4|ma10|ma60|L1|L24}"

case "$DATASET" in
    cfc22)
        export VIDEO_ROOT="${BASE}/Data/CFC22/frames/cfc++"
        export ANNOTATIONS_ROOT="${BASE}/Data/CFC22/annotations_mot"
        export YOLO_CHECKPOINT="${BASE}/exps/yolo_source/best.pt"
        SCRIPT="experiments/tracker_hparam_yolo_cfc22.sh"
        ;;
    animaltrack)
        export VIDEO_ROOT="${BASE}/Data/AnimalTrack/frames"
        export ANNOTATIONS_ROOT="${BASE}/Data/AnimalTrack/annotations_mot"
        export YOLO_CHECKPOINT="${BASE}/exps/yolo_source_animaltrack/best.pt"
        SCRIPT="experiments/tracker_hparam_yolo_animaltrack.sh"
        ;;
    *) echo "unknown DATASET=$DATASET (valid: cfc22 animaltrack)"; exit 1 ;;
esac

cd "${REPO}"
bash "${SCRIPT}"
