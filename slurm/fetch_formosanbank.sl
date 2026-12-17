#!/bin/bash
#SBATCH --job-name=asr_fetch_formosanbank
#SBATCH --partition=short
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
# Checks out FormosanBank `main` and downloads its public audio with FormosanBank's own
# downloader (pinned Hugging Face revisions from audio_sources.json). Safe to rerun.
set -euo pipefail
D="${ASR_ROOT:-/projects/prudlab/formosan_asr}/sources/formosanbank"
REMOTE=https://github.com/FormosanBank/FormosanBank.git
if [ ! -d "$D/.git" ]; then
  git init -q "$D" && git -C "$D" remote add origin "$REMOTE"
fi
git -C "$D" fetch -q --depth 1 origin "${FORMOSANBANK_COMMIT:-$(git ls-remote "$REMOTE" main | cut -f1)}"
git -C "$D" checkout -q --force FETCH_HEAD
echo "FormosanBank $(git -C "$D" log -1 --format='%H %cd')"
cd "$D"
for corpus in $(python3 -c 'import json; print(" ".join(sorted({d["corpus"] for d in json.load(open("audio_sources.json"))["datasets"]})))'); do
  echo "== $corpus $(date +%T)"
  python3 QC/utilities/download_audio.py --corpus "$corpus" --workers 32
done
