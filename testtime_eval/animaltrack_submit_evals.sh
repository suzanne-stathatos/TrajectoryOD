#!/bin/bash
# Copy the re-scored and the re-scored + remapped AnimalTrack dumps to the cluster and score them with the
# paper's evaluator (sbatch_ddetr_arm_eval.sbatch with DETS_DIR, DS=animaltrack, tracker gates 0.3/0.1):
# one job per model, detector and dump. Run after animaltrack_rescore.sh.
#   bash testtime_eval/animaltrack_submit_evals.sh
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -uo pipefail
L=${RUNS_ROOT}/rescore
H=${REMOTE}
B=${REMOTE_BASE}
R=$B/exps/controls_animaltrack/r5_unnamed
for det in ddetr yolo; do
    [ -f "$L/r5_at_$det/.done" ] || { echo "r5_at_$det not finished"; exit 1; }
    for a in source selftrain trajonly trace; do
        for kind in rescored remap; do
            src="$L/r5_at_$det/$a/$kind"; [ -d "$src" ] || { echo "missing $src"; continue; }
            ssh $H "mkdir -p $R/$det/$a/$kind"
            rsync -a --exclude='.done' "$src/" "$H:$R/$det/$a/$kind/" || { echo "rsync failed $det $a $kind"; continue; }
            jid=$(ssh $H "cd $B/TrajectoryOD/experiments/slurm && sbatch --parsable --job-name=r5-at-$det-$a-$kind --gres=gpu:p100:1 --time=08:00:00 \
                --export=ALL,DS=animaltrack,DET=$det,DETS_DIR=$R/$det/$a/$kind,OUT=$R/$det/$a/eval_$kind sbatch_ddetr_arm_eval.sbatch")
            echo "submitted $det $a $kind job=$jid"
        done
    done
done
