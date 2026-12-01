#!/bin/bash
# =============================================================================
# Site paths: the one place where machine-specific locations are set.
#
# Every shell script sources this file and every Python script imports paths.py,
# which reads this file. Edit the stubs below, export the variables before
# calling a script, or write them to paths.local.sh next to this file
# (git-ignored, sourced first). A value that is already set is never overwritten.
# =============================================================================
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "${REPO_ROOT}/paths.local.sh" ] && source "${REPO_ROOT}/paths.local.sh"

# ---- datasets (setup/download_data.sh writes this layout under DATA_ROOT) ----
: "${DATA_ROOT:=${REPO_ROOT}/data}"
: "${CFC22_ROOT:=${DATA_ROOT}/CFC22}"                # frames/cfc++, annotations_mot, metadata
: "${CTC_ROOT:=${DATA_ROOT}/CTC}"                    # frames, annotations_mot, yolo_datasets
: "${ANIMALTRACK_ROOT:=${DATA_ROOT}/AnimalTrack}"    # frames, annotations_mot

# ---- outputs ----
: "${RUNS_ROOT:=/path/to/runs}"            # experiment outputs: dumps, re-scoring chains, calibration tables
: "${ARCHIVE_ROOT:=/path/to/archive}"      # source checkpoints and run folders
: "${WORK_ROOT:=/path/to/work}"            # local working copies of dumps and checkpoints

# ---- python environments (one per detector, see environment/) ----
: "${CONDA_ROOT:=/path/to/miniconda3}"
: "${YOLO_ENV:=${CONDA_ROOT}/envs/trace-yolo}"       # YOLOv5 runs and all evaluation
: "${DDETR_ENV:=${CONDA_ROOT}/envs/trace-ddetr}"     # Deformable DETR runs

# ---- SLURM cluster (experiments/slurm/, experiments/count_loss_other_methods/) ----
: "${REMOTE:=user@cluster.example.edu}"                 # ssh login
: "${HPC_USER:=${REMOTE%%@*}}"
: "${HPC_HOME:=/path/to/cluster/home}"
: "${HPC_GROUP_ROOT:=/path/to/cluster/group}"           # persistent storage: environments, caches
: "${HPC_SCRATCH_ROOT:=/path/to/cluster/scratch}"       # purged storage
: "${REMOTE_BASE:=${HPC_GROUP_ROOT}/trace}"             # project folder on the cluster: code, Data/, exps/
: "${HPC_YOLO_ENV:=${HPC_GROUP_ROOT}/envs/trace-yolo}"   # the two environments on the cluster
: "${HPC_DDETR_ENV:=${HPC_GROUP_ROOT}/envs/trace-ddetr}"

export REPO_ROOT DATA_ROOT CFC22_ROOT CTC_ROOT ANIMALTRACK_ROOT RUNS_ROOT ARCHIVE_ROOT WORK_ROOT \
       CONDA_ROOT YOLO_ENV DDETR_ENV REMOTE HPC_USER HPC_HOME HPC_GROUP_ROOT HPC_SCRATCH_ROOT REMOTE_BASE HPC_YOLO_ENV HPC_DDETR_ENV
