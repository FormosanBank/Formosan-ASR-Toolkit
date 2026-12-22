# Sourced by every job: paths and the training environment.
# Jobs get the submitting shell's environment (submit_experiment.sh passes
# --export=ALL), including its conda state, which would make the activation
# below a no-op after module purge.
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER \
  CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module purge
module load miniconda
conda activate "${ASR_ENV:-formosan_asr}"

source "$TOOLKIT/slurm/paths.sh"
export HF_HOME="$ASR_SCRATCH/.cache/huggingface"
export PYTHONPATH="$TOOLKIT${PYTHONPATH:+:$PYTHONPATH}"
