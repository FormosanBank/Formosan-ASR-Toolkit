#!/bin/bash
#SBATCH --job-name=asr_evaluate
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=vr40g|vr80g|vr144g
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --export=ALL
# Scores RUN_DIR/best on the test split, greedy and with the n-gram LMs.
set -euo pipefail
source "$TOOLKIT/slurm/env.sh"
if [ ! -f "$RUN_DIR/best/config.json" ]; then
  echo "$RUN_DIR/best is missing; training did not finish" >&2
  exit 1
fi
python -m formosan_asr.evaluate --model "$RUN_DIR/best" --data "$DATA" --out "$RUN_DIR/eval"
