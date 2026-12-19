#!/bin/bash
# Queue one training run: SEGMENTS chained training jobs, then evaluation.
#
#   module load miniconda && conda activate formosan_asr
#   CONFIG=configs/mms-1b-all.json slurm/submit_experiment.sh
#
# Environment overrides: RUN_STAMP, SEGMENTS (default 2), TRAIN_PARTITION,
# TRAIN_CONSTRAINT, TRAIN_TIME, DATA_VERSION, ASR_ROOT, ASR_SCRATCH.
# Each segment resumes from the previous one's last checkpoint.
set -euo pipefail
TOOLKIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$(cd "$TOOLKIT" && realpath "${CONFIG:?set CONFIG to a file in configs/}")"
ASR_ROOT="${ASR_ROOT:-/projects/prudlab/formosan_asr}"
ASR_SCRATCH="${ASR_SCRATCH:-/scratch/$USER/projects/asr}"
DATA_VERSION="${DATA_VERSION:-v1}"
DATA="$ASR_ROOT/data/$DATA_VERSION"
NAME="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$CONFIG")"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d-%H%M%S)}"
RUN_DIR="$ASR_SCRATCH/runs/$DATA_VERSION/${NAME}_$RUN_STAMP"
LOGS="$ASR_SCRATCH/logs/$RUN_STAMP"
SEGMENTS="${SEGMENTS:-2}"

# Fail here, not in a queued job, when the environment or data are missing.
PYTHONPATH="$TOOLKIT" python -c "import formosan_asr.train, formosan_asr.evaluate" || {
  echo "python ($(command -v python)) cannot load the toolkit; activate formosan_asr first" >&2; exit 1; }
for f in splits/train.jsonl splits/dev.jsonl splits/test.jsonl splits/vocab.json; do
  [ -s "$DATA/$f" ] || { echo "missing $DATA/$f; run slurm/prepare_data.sl first" >&2; exit 1; }
done
mkdir -p "$RUN_DIR" "$LOGS" "$ASR_SCRATCH/manifests"
cp "$CONFIG" "$RUN_DIR/config.json"

export TOOLKIT CONFIG="$RUN_DIR/config.json" RUN_DIR ASR_ROOT ASR_SCRATCH DATA_VERSION
# On the command line because Andromeda sets SBATCH_EXPORT=none, which beats #SBATCH --export=ALL.
common_args=(--export=ALL)
train_args=("${common_args[@]}" --partition="${TRAIN_PARTITION:-medium}" --time="${TRAIN_TIME:-2-00:00:00}")
[ -n "${TRAIN_CONSTRAINT:-}" ] && train_args+=(--constraint="$TRAIN_CONSTRAINT")
jobs=()
dependency=()
for segment in $(seq 1 "$SEGMENTS"); do
  job=$(sbatch --parsable "${train_args[@]}" "${dependency[@]}" --job-name="asr_${NAME}_train$segment" \
    --output="$LOGS/%x-%j.out" "$TOOLKIT/slurm/train.sl")
  jobs+=("$job")
  dependency=(--dependency="afterany:$job")
done
eval_job=$(sbatch --parsable "${common_args[@]}" "${dependency[@]}" --job-name="asr_${NAME}_eval" --output="$LOGS/%x-%j.out" \
  "$TOOLKIT/slurm/evaluate.sl")

python - "$ASR_SCRATCH/manifests/submission_${NAME}_${RUN_STAMP}.json" <<PY
import json, subprocess, sys
json.dump({
    "run_dir": "$RUN_DIR", "config": "$CONFIG", "data": "$DATA", "logs": "$LOGS",
    "train_jobs": "${jobs[*]}".split(), "eval_job": "$eval_job",
    "toolkit_commit": subprocess.run(["git", "-C", "$TOOLKIT", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
}, open(sys.argv[1], "w"), indent=1)
PY
echo "queued $NAME: train ${jobs[*]}, eval $eval_job -> $RUN_DIR"
