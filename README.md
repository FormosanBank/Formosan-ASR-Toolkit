# Formosan ASR Toolkit

Formosan ASR Toolkit builds a speech dataset for 15 Formosan languages from the public
[FormosanBank](https://github.com/FormosanBank/FormosanBank) collection, and trains, scores and publishes speech
recognition models on it. It is the speech counterpart of
[Formosan-MT-Toolkit](https://github.com/FormosanBank/Formosan-MT-Toolkit).

| Model | Test CER | Test WER |
|---|---:|---:|
| [w2v-bert-2.0-formosan-asr](https://huggingface.co/FormosanBank/w2v-bert-2.0-formosan-asr) (recommended) | 4.1% | 16.2% |
| [mms-1b-formosan-asr](https://huggingface.co/FormosanBank/mms-1b-formosan-asr) | 4.2% | 16.7% |

Scores use each language's language model and are averaged over the 15 languages. Try the
[demo](https://huggingface.co/spaces/hunterschep/formosan-asr).

## Quick Start

You need conda, and an NVIDIA GPU for training.

```bash
git clone https://github.com/FormosanBank/Formosan-ASR-Toolkit.git
cd Formosan-ASR-Toolkit
scripts/setup_env.sh
conda activate formosan_asr
```

Build the public dataset. This downloads about 100 GB of public FormosanBank audio from Hugging Face, with no account
needed. Use a disk with 300 GB free:

```bash
./build_data.sh --root /data/formosan_asr
```

The default rebuilds `v1`, the dataset behind the released models. For the newest FormosanBank audio, make a new
version:

```bash
./build_data.sh --root /data/formosan_asr --version v2 --commit main
```

To add private recordings, see [Data Policy](docs/DATA_POLICY.md#private-data).

## Outputs

```text
/data/formosan_asr/
  sources/formosanbank/     FormosanBank with its audio
  data/v1/
    audio_16k/              one 16 kHz mono FLAC per utterance
    manifest.jsonl          every utterance, with its corpus, dialect, license and source
    splits/                 train, dev, test, excluded, vocab.json, report.json
    lm/                     a 4-gram language model per language
    SHA256SUMS
```

`v1` has 548 hours of training audio, 29 hours of dev and 57 hours of test. [Architecture](docs/ARCHITECTURE.md)
explains the text and split rules.

## Training

On one machine:

```bash
python -m formosan_asr.train --config configs/w2v-bert-2.0.json --data /data/formosan_asr/data/v1 --out runs/w2v
python -m formosan_asr.evaluate --model runs/w2v/best --data /data/formosan_asr/data/v1 --out runs/w2v/eval
```

Training resumes from its last checkpoint. The configs fit a 48 GB GPU and take 13 to 15 hours on an H200.

On a Slurm cluster, put your paths in `slurm/site.env` (see `slurm/paths.sh`), then:

```bash
sbatch --export=ALL slurm/prepare_data.sl
CONFIG=configs/w2v-bert-2.0.json slurm/smoke_test.sh
CONFIG=configs/w2v-bert-2.0.json slurm/submit_experiment.sh
```

Run the smoke test before every long run: it takes the same jobs end to end on a tiny dataset.
`submit_experiment.sh` queues chained training segments and an evaluation. A segment saves 15 minutes before its time
limit and the next one resumes.

## Publishing

`python -m formosan_asr.publish` packages a run with its language models, scores and model card. Add `--push` to
upload it. Only models trained on public data can be published.

The demo in `space/` deploys with
`hf upload hunterschep/formosan-asr space . --repo-type space --exclude "**/__pycache__/**"`. It runs under a
maintainer's account because the organization has no paid Hugging Face plan.

## Repository Layout

| Path | Purpose |
|---|---|
| `build_data.sh` | Builds the dataset. |
| `formosan_asr/` | Data, training, evaluation and publishing code. |
| `configs/` | One file per model. |
| `slurm/` | Cluster jobs. |
| `space/` | The Hugging Face demo. |
| `docs/` | Architecture and data policy. |

## Development

```bash
pip install -r requirements-dev.txt
python scripts/check_public_release.py
ruff check .
pytest -q
```

## Data Rights

This toolkit gives no rights to the audio or transcripts. Check each corpus's license and the FormosanBank terms before
using or sharing a dataset or model. See the [license notice](LICENSE.md).
