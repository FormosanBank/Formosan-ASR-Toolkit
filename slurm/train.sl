#!/bin/bash
#SBATCH --job-name=asr_train
#SBATCH --partition=medium
#SBATCH --time=2-00:00:00
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=vr40g|vr80g|vr144g
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --signal=B:USR1@900
#SBATCH --export=ALL
# One training segment. Needs CONFIG and RUN_DIR; submit_experiment.sh sets them.
# Fifteen minutes before the time limit the trainer saves and exits; the next segment resumes.
set -euo pipefail
source "$TOOLKIT/slurm/env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m formosan_asr.train --config "$CONFIG" --data "$DATA" --out "$RUN_DIR" &
child=$!
trap 'kill -USR1 "$child"' USR1
# wait returns early when the trap fires; keep waiting while the trainer saves.
set +e
wait "$child"; status=$?
while [ "$status" -gt 128 ] && kill -0 "$child" 2>/dev/null; do
  wait "$child"; status=$?
done
exit "$status"
