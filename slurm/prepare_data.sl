#!/bin/bash
#SBATCH --job-name=asr_prepare_data
#SBATCH --partition=short
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=%x-%j.out
# Builds $DATA: 16 kHz FLACs and manifest, frozen splits and vocab, then the n-gram LMs.
# Run from the toolkit root: sbatch slurm/prepare_data.sl
set -euo pipefail
TOOLKIT="${TOOLKIT:-$SLURM_SUBMIT_DIR}"
source "$TOOLKIT/slurm/env.sh"
python -m formosan_asr.prepare --formosanbank "$FORMOSANBANK" --out "$DATA" --workers "$SLURM_CPUS_PER_TASK"
python -m formosan_asr.splits --data "$DATA"
python -m formosan_asr.lm --formosanbank "$FORMOSANBANK" --data "$DATA"
(cd "$DATA" && find splits lm -type f -name "*.json*" -o -name "*.arpa" | sort | xargs sha256sum > SHA256SUMS)
