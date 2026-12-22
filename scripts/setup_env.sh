#!/bin/bash
# Create the conda env `formosan_asr`: training packages, ffmpeg, git-lfs and KenLM's lmplz.
#
#   scripts/setup_env.sh && conda activate formosan_asr
set -euo pipefail
TOOLKIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV="${ASR_ENV:-formosan_asr}"
eval "$(conda shell.bash hook)"
# KenLM is compiled with conda's C++ compiler: the system g++ is older than the libstdc++ conda's Boost needs.
conda create -y -q -n "$ENV" -c conda-forge python=3.11 "libsndfile>=1.2" cmake make cxx-compiler ffmpeg git-lfs libboost-devel zlib bzip2 xz eigen
conda activate "$ENV"
pip install -q -r "$TOOLKIT/requirements.txt"
# lmplz: build KenLM's binaries into the env.
BUILD=$(mktemp -d)
curl -sSL https://github.com/kpu/kenlm/archive/master.tar.gz | tar xz -C "$BUILD"
cmake -S "$BUILD"/kenlm-master -B "$BUILD/build" -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD/build" -j "${SLURM_CPUS_PER_TASK:-4}" --target lmplz build_binary >/dev/null
cp "$BUILD"/build/bin/lmplz "$BUILD"/build/bin/build_binary "$CONDA_PREFIX/bin/"
rm -rf "$BUILD"
python -c "import torch, transformers, soundfile, soxr, jiwer, pyctcdecode, kenlm; print(torch.__version__, transformers.__version__, soundfile.__libsndfile_version__)"
which lmplz
