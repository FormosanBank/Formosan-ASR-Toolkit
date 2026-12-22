#!/bin/bash
#SBATCH --job-name=asr_build_data
#SBATCH --partition=short
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=%x-%j.out
# Runs build_data.sh into $ASR_ROOT. Extra options are passed on:
#   sbatch --export=ALL slurm/prepare_data.sl --version v2 --commit main
set -euo pipefail
TOOLKIT="${TOOLKIT:-$SLURM_SUBMIT_DIR}"
source "$TOOLKIT/slurm/env.sh"
"$TOOLKIT/build_data.sh" --root "$ASR_ROOT" --workers "$SLURM_CPUS_PER_TASK" "$@"
