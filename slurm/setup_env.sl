#!/bin/bash
#SBATCH --job-name=asr_setup_env
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
# Creates the conda env `formosan_asr` from requirements.txt, with KenLM's lmplz.
# Run from the toolkit root: sbatch slurm/setup_env.sl
set -euo pipefail
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module purge
module load miniconda
TOOLKIT="${TOOLKIT:-$SLURM_SUBMIT_DIR}"
# KenLM is compiled with conda's C++ compiler: the system g++ is older than the libstdc++ conda's Boost needs.
conda create -y -q -n formosan_asr -c conda-forge python=3.11 "libsndfile>=1.2" cmake make cxx-compiler ffmpeg libboost-devel zlib bzip2 xz eigen
conda activate formosan_asr
pip install -q -r "$TOOLKIT/requirements.txt"
# lmplz: build KenLM's binaries into the env.
BUILD=$(mktemp -d)
curl -sSL https://github.com/kpu/kenlm/archive/master.tar.gz | tar xz -C "$BUILD"
cmake -S "$BUILD"/kenlm-master -B "$BUILD/build" -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD/build" -j "$SLURM_CPUS_PER_TASK" --target lmplz build_binary >/dev/null
cp "$BUILD"/build/bin/lmplz "$BUILD"/build/bin/build_binary "$CONDA_PREFIX/bin/"
rm -rf "$BUILD"
python -c "import torch, transformers, soundfile, soxr, jiwer, pyctcdecode, kenlm; print(torch.__version__, transformers.__version__, soundfile.__libsndfile_version__)"
which lmplz
