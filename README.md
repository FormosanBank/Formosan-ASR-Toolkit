# Formosan ASR Toolkit

Speech recognition for the Formosan languages, built from FormosanBank audio. The data audit, model choice and roadmap are in [docs/asr-plan.md](docs/asr-plan.md).

## Pipeline

| Step | Module | Output |
|---|---|---|
| Read FormosanBank XML and audio | `formosan_asr/sources.py` | utterances with text, offsets, dialect, license, recording group |
| Cut and resample to 16 kHz FLAC | `formosan_asr/prepare.py` | `audio_16k/`, `manifest.jsonl` |
| Filter, split by recording group, build the character set | `formosan_asr/splits.py` | `splits/{train,dev,test,excluded}.jsonl`, `vocab.json`, `report.json` |
| Per-language 4-gram LMs without dev or test text | `formosan_asr/lm.py` | `lm/<lang>.arpa` |
| Fine-tune one CTC model on all languages | `formosan_asr/train.py` | `best/`, checkpoints |
| CER and WER per language and corpus, greedy and with the LM | `formosan_asr/evaluate.py` | `eval/metrics.json`, `predictions.jsonl` |
| Package the model, LMs and model card for Hugging Face | `formosan_asr/publish.py` | a model repo folder; `--push` uploads it |

Test text never appears in dev or train, and dev text never appears in train. Splits group clips by source recording and take about 85/5/10 of every language and corpus.

## Andromeda

Paths are set in `slurm/env.sh`:

- Data: `/projects/prudlab/formosan_asr/`. `sources/formosanbank` is the FormosanBank checkout with its audio; `data/v1` is the built dataset.
- Runs and logs: `/scratch/$USER/projects/asr/`
- Code: `~/workspace/projects/asr/Formosan-ASR-Toolkit`. Andromeda has no GitHub login, so update it with `git push andromeda main` from a machine that has one.

```bash
cd ~/workspace/projects/asr/Formosan-ASR-Toolkit
sbatch slurm/setup_env.sl            # once: conda env formosan_asr, with KenLM and ffmpeg
sbatch slurm/fetch_formosanbank.sl   # FormosanBank main, with its audio
sbatch slurm/prepare_data.sl         # data/v1: audio, manifest, splits, LMs, SHA256SUMS
module load miniconda && conda activate formosan_asr
CONFIG=configs/mms-1b-all.json slurm/smoke_test.sh   # before every real run: tiny end-to-end run
CONFIG=configs/mms-1b-all.json slurm/submit_experiment.sh
```

`submit_experiment.sh` queues chained training segments and an evaluation job. A segment saves and exits 15 minutes before its time limit, and the next one resumes from that checkpoint.

## Development

```bash
uv venv && uv pip install -r requirements.txt ruff pytest
.venv/bin/ruff check . && .venv/bin/pytest -q
```

The Hugging Face Space [FormosanBank/formosan-asr](https://huggingface.co/spaces/FormosanBank/formosan-asr) is built from `space/`. Deploy it with `hf upload FormosanBank/formosan-asr space . --repo-type space` after the model is published.
