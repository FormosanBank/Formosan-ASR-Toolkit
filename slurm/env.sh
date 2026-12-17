# Sourced by every job: paths and the training environment.
# --export=ALL carries the submitting shell's conda state into the job, which
# makes the activation below a no-op after module purge.
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER \
  CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module purge
module load miniconda
conda activate "${ASR_ENV:-formosan_asr}"

export ASR_ROOT="${ASR_ROOT:-/projects/prudlab/formosan_asr}"
export ASR_SCRATCH="${ASR_SCRATCH:-/scratch/$USER/projects/asr}"
export DATA_VERSION="${DATA_VERSION:-v1}"
export DATA="$ASR_ROOT/data/$DATA_VERSION"
export FORMOSANBANK="$ASR_ROOT/sources/formosanbank"
export HF_HOME="$ASR_SCRATCH/.cache/huggingface"
export PYTHONPATH="$TOOLKIT${PYTHONPATH:+:$PYTHONPATH}"
