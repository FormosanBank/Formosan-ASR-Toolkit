#!/bin/bash
#SBATCH --job-name=asr_setup_env
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
# Runs scripts/setup_env.sh on a compute node.
# Run from the toolkit root: sbatch slurm/setup_env.sl
set -euo pipefail
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module purge
module load miniconda
TOOLKIT="${TOOLKIT:-$SLURM_SUBMIT_DIR}"
"$TOOLKIT/scripts/setup_env.sh"
