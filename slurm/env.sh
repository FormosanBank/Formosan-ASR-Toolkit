# Sourced by every job: paths and the training environment.
# Jobs get the submitting shell's environment (submit_experiment.sh passes
# --export=ALL), including its conda state, which would make the activation
# below a no-op after module purge.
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
