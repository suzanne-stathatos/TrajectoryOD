#!/bin/bash
# Submit the tracker-hyperparameter study to the cluster: 6 settings x {cfc22, animaltrack} = 12 jobs.
# The control rows are the clean-count control runs of submit_count_noise.sh and are not run again here.
# The repository and the YOLOv5 environment must already be on the cluster.
#
#   bash experiments/slurm/submit_tracker_hparam.sh
#   DATASETS=cfc22 ARMS="mh1 mh4" bash experiments/slurm/submit_tracker_hparam.sh
#
# Environment: DATASETS, ARMS, GPU_TYPES (the jobs rotate over these GPU types).
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"   # site paths, set in paths.sh at the repository root
set -euo pipefail
DATASETS="${DATASETS:-cfc22 animaltrack}"
ARMS="${ARMS:-mh1 mh4 ma10 ma60 L1 L24}"
GPU_TYPES="${GPU_TYPES:-nvidia_h200 nvidia_l40s}"

rsync -az "$(dirname "$0")/sbatch_tracker_hparam.sbatch" "${REMOTE}:${REMOTE_BASE}/"

ssh "${REMOTE}" "cd ${REMOTE_BASE} && types=(${GPU_TYPES}); i=0; for DS in ${DATASETS}; do for ARM in ${ARMS}; do TYPE=\${types[\$((i % \${#types[@]}))]}; i=\$((i+1)); sbatch --gres=gpu:\${TYPE}:1 --export=ALL,DATASET=\${DS},ARM=\${ARM} sbatch_tracker_hparam.sbatch; done; done && squeue -u \$USER -n trace-trkhp -o '%.10i %.18j %.8T %.10M %.16b %R'"
