#!/bin/bash
# Build the ASR dataset: fetch FormosanBank and its public audio, cut 16 kHz clips,
# split, and train the language models.
#
#   ./build_data.sh --root /data/formosan_asr
#
# --root DIR       holds sources/formosanbank and data/<version> (required)
# --version NAME   dataset folder name (default v1)
# --commit SHA     FormosanBank commit; "main" takes the newest (default: the v1 release)
# --extra FILE     JSON Lines of private utterances to add (repeatable; see docs/DATA_POLICY.md)
# --workers N      parallel downloads and audio jobs (default 8)
# --skip-fetch     use the FormosanBank checkout and audio already under --root
set -euo pipefail
TOOLKIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE=https://github.com/FormosanBank/FormosanBank.git
ROOT="" VERSION=v1 COMMIT=1ab2bb9d9e881a2c65b6926ab5e4838aaed9d748 WORKERS=8 FETCH=1
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --commit) COMMIT="$2"; shift 2 ;;
    --extra) EXTRA+=(--extra "$(realpath "$2")"); shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --skip-fetch) FETCH=0; shift ;;
    -h|--help) sed -n '2,14s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$ROOT" ] || { echo "--root is required" >&2; exit 2; }
if [ "$VERSION" = v1 ] && [ ${#EXTRA[@]} -gt 0 ]; then
  echo "v1 is the public dataset; give a build with --extra another --version" >&2; exit 2
fi
for tool in git git-lfs ffmpeg lmplz python; do
  command -v "$tool" >/dev/null || { echo "missing $tool; see README.md" >&2; exit 1; }
done
mkdir -p "$ROOT/sources" "$ROOT/data"
ROOT="$(cd "$ROOT" && pwd)"
BANK="$ROOT/sources/formosanbank"
DATA="$ROOT/data/$VERSION"

if [ "$FETCH" = 1 ]; then
  if [ ! -d "$BANK/.git" ]; then
    git init -q "$BANK"
    git -C "$BANK" remote add origin "$REMOTE"
  fi
  git -C "$BANK" fetch -q --depth 1 origin "$COMMIT"
  git -C "$BANK" checkout -q --force FETCH_HEAD
  # FormosanBank's own downloader reads audio_sources.json, which pins each Hugging Face dataset.
  corpora=$(python -c 'import json, sys; print("\n".join(sorted({d["corpus"] for d in json.load(open(sys.argv[1]))["datasets"]})))' "$BANK/audio_sources.json")
  for corpus in $corpora; do
    echo "== audio: $corpus"
    (cd "$BANK" && python QC/utilities/download_audio.py --corpus "$corpus" --workers "$WORKERS")
  done
fi

cd "$TOOLKIT"
python -m formosan_asr.prepare --formosanbank "$BANK" --out "$DATA" --workers "$WORKERS" ${EXTRA[@]+"${EXTRA[@]}"}
python -m formosan_asr.splits --data "$DATA"
python -m formosan_asr.lm --formosanbank "$BANK" --data "$DATA"
(cd "$DATA" && find splits lm -type f \( -name "*.json*" -o -name "*.arpa" \) | sort | xargs sha256sum > SHA256SUMS)
echo "built $DATA"
