#!/bin/bash
# Run a config end to end on a tiny copy of the data before queuing the real run:
# the same submit script, two chained training segments (the second must see the
# finished run and exit), then evaluation with the language models.
#
#   module load miniconda && conda activate formosan_asr
#   CONFIG=configs/mms-1b-all.json slurm/smoke_test.sh
#
# Uses a high-priority partition so it starts quickly: SMOKE_PARTITION, default
# interactive (one A100 40 GB, 64 GB RAM per user); interactivegpu is an L40S node
# with a one-hour limit.
# Jobs run one after another; check the logs it prints when they finish.
set -euo pipefail
TOOLKIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$(cd "$TOOLKIT" && realpath "${CONFIG:?set CONFIG to a file in configs/}")"
SOURCE_DATA="${ASR_ROOT:-/projects/prudlab/formosan_asr}/data/${DATA_VERSION:-v1}"
SMOKE_ROOT="${ASR_SCRATCH:-/scratch/$USER/projects/asr}/smoke"
SMOKE_DATA="$SMOKE_ROOT/data/v1"
PARTITION="${SMOKE_PARTITION:-interactive}"
NAME="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$CONFIG")"

mkdir -p "$SMOKE_DATA/splits"
ln -sfn "$SOURCE_DATA/lm" "$SMOKE_DATA/lm"
cp "$SOURCE_DATA/splits/vocab.json" "$SMOKE_DATA/splits/"
python - "$SOURCE_DATA/splits" "$SMOKE_DATA/splits" <<'PY'
import collections, json, sys
from pathlib import Path
source, out = map(Path, sys.argv[1:])
for split, per_language in (("train", 64), ("dev", 8), ("test", 8)):
    kept = collections.defaultdict(list)
    with open(source / f"{split}.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if len(kept[row["language"]]) < per_language:
                kept[row["language"]].append(line)
    (out / f"{split}.jsonl").write_text("".join(l for rows in kept.values() for l in rows))
PY
python - "$CONFIG" "$SMOKE_ROOT/$NAME-smoke.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg.update(name=f"{cfg['name']}-smoke", max_steps=30, eval_steps=15, warmup_steps=5, dev_per_language=4)
json.dump(cfg, open(sys.argv[2], "w"), indent=2)
PY

# Runs and logs go to the usual scratch folders under the name <config>-smoke.
CONFIG="$SMOKE_ROOT/$NAME-smoke.json" ASR_ROOT="$SMOKE_ROOT" DATA_VERSION=v1 \
  TRAIN_PARTITION="$PARTITION" TRAIN_TIME=01:00:00 SBATCH_PARTITION="$PARTITION" \
  SBATCH_TIMELIMIT=01:00:00 SBATCH_MEM_PER_NODE=64G SEGMENTS=2 \
  "$TOOLKIT/slurm/submit_experiment.sh"
