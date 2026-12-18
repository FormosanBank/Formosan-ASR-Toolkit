"""Package a trained run as a Hugging Face model repo, with its LMs and a model card.

    python -m formosan_asr.publish --run RUN_DIR --data DATA/v1 --out OUT_DIR [--push FormosanBank/formosan-asr]

The repo holds the CTC model, tokenizer and feature extractor from RUN_DIR/best,
each language's KenLM ARPA file under lm/, the tuned LM weights in lm/params.json,
and the test metrics under eval/. Nothing is uploaded without --push.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

LANGUAGES = {
    "ami": "Amis", "bnn": "Bunun", "ckv": "Kavalan", "dru": "Rukai", "pwn": "Paiwan", "pyu": "Puyuma",
    "ssf": "Thao", "sxr": "Saaroa", "szy": "Sakizaya", "tao": "Yami (Tao)", "tay": "Atayal",
    "trv": "Seediq / Truku", "tsu": "Tsou", "xnb": "Kanakanavu", "xsy": "Saisiyat",
}
CORPORA = {
    "ePark": "ePark textbook readings (read speech)",
    "ILRDF_Dicts": "ILRDF dictionary example sentences (read speech)",
    "NTUFormosanCorpus": "NTU Formosan Corpus (spontaneous speech)",
    "NTU_Paiwan_ASR": "NTU Paiwan ASR (read speech)",
    "YeddaPalemeqBlog": "Yedda Palemeq blog (read speech)",
}
LICENSE = "cc-by-nc-sa-4.0"


def score_cells(entry: dict) -> str:
    lm = entry.get("lm", {})
    return (f"{entry['greedy']['cer']:.1f} | {entry['greedy']['wer']:.1f} | "
            f"{lm.get('cer', float('nan')):.1f} | {lm.get('wer', float('nan')):.1f}")


def render_card(repo_id: str, config: dict, metrics: dict, report: dict, lm_summary: dict) -> str:
    cells = metrics["cells"]
    overall = {c["language"]: c for c in cells if c["corpus"] == "ALL"}
    by_language = "\n".join(
        f"| {LANGUAGES[code]} (`{code}`) | {overall[code]['hours']:.1f} | {score_cells(overall[code])} |"
        for code in sorted(overall, key=lambda c: LANGUAGES[c]))
    by_corpus = "\n".join(
        f"| {LANGUAGES[c['language']]} | {c['corpus']} | {c['hours']:.1f} | {score_cells(c)} |"
        for c in sorted(cells, key=lambda c: (LANGUAGES[c["language"]], c["corpus"])) if c["corpus"] != "ALL")
    hours = report["hours_by_language"]
    training = "\n".join(
        f"| {LANGUAGES[code]} | {h.get('train', 0):.1f} | {h.get('dev', 0):.1f} | {h.get('test', 0):.1f} |"
        for code, h in sorted(hours.items(), key=lambda kv: LANGUAGES[kv[0]]))
    corpora = "\n".join(f"- {text}" for text in CORPORA.values())
    lm_words = sum(v["words"] for v in lm_summary["languages"].values())
    language_yaml = "\n".join(f"- {code}" for code in sorted(LANGUAGES))
    scores = (f"{metrics['macro_language_greedy_cer']:.1f}% CER and {metrics['macro_language_greedy_wer']:.1f}% WER"
              " without a language model")
    if "macro_language_lm_cer" in metrics:
        scores = (f"{metrics['macro_language_lm_cer']:.1f}% CER and {metrics['macro_language_lm_wer']:.1f}% WER"
                  f" with the language model ({scores})")
    return f"""---
license: {LICENSE}
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: {config['base_model']}
language:
{language_yaml}
datasets:
- FormosanBank/ePark_jiu_jie_jiao_cai_nine_level_materials
- FormosanBank/ILRDF_Dicts
- FormosanBank/NTUFormosanCorpus_Stories
- FormosanBank/NTU_Paiwan_ASR_1
tags:
- formosan-languages
- low-resource
- ctc
metrics:
- cer
- wer
---

# Formosan ASR

One speech recognition model for 15 Formosan languages, fine-tuned from
[`{config['base_model']}`](https://huggingface.co/{config['base_model']}) on
{report['hours']['train']:.0f} hours of transcribed FormosanBank audio. Each language also has a word 4-gram
language model in `lm/`, which lowers the word error rate. Averaged over languages, the model scores
{scores}.

Try it in the [Formosan ASR Space](https://huggingface.co/spaces/FormosanBank/formosan-asr).

## Usage

Transcripts are lowercase without punctuation, in FormosanBank's standard orthography for each language.

```python
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, AutoModelForCTC, Wav2Vec2CTCTokenizer

repo = "{repo_id}"
model = AutoModelForCTC.from_pretrained(repo).eval()
features = AutoFeatureExtractor.from_pretrained(repo)
tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(repo)

audio, rate = sf.read("clip.wav", dtype="float32")  # 16 kHz mono
inputs = features(audio, sampling_rate=16_000, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits[0]
print(tokenizer.decode(logits.argmax(-1)))  # greedy

# With the language model (pip install pyctcdecode https://github.com/kpu/kenlm/archive/master.zip)
import json
from pyctcdecode import build_ctcdecoder

language = "ami"
params = json.load(open(hf_hub_download(repo, "lm/params.json")))[language]
vocab = sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1])
labels = ["" if t == tokenizer.pad_token else " " if t == "|" else "⁇" if t == tokenizer.unk_token else t
          for t, _ in vocab]
decoder = build_ctcdecoder(labels, kenlm_model_path=hf_hub_download(repo, f"lm/{{language}}.arpa"),
                           alpha=params["alpha"], beta=params["beta"])
print(decoder.decode(torch.log_softmax(logits, -1).numpy(), beam_width=32))
```

## Results

Test set, by language. CER and WER are percentages; lower is better. "LM" decodes with the language's
4-gram model, whose weights were tuned on dev.

| Language | Test hours | CER | WER | CER (LM) | WER (LM) |
|---|---:|---:|---:|---:|---:|
{by_language}

<details>
<summary>By language and corpus</summary>

| Language | Corpus | Test hours | CER | WER | CER (LM) | WER (LM) |
|---|---|---:|---:|---:|---:|---:|
{by_corpus}

</details>

NTU Formosan Corpus clips are spontaneous speech with only minutes of test audio per language, so their
scores are both the hardest and the noisiest here.

## Training data

Corpora, from [FormosanBank](https://huggingface.co/FormosanBank) at a pinned revision:

{corpora}

Every corpus is split about 85/5/10 into train, dev and test within each language, keeping clips from one
source recording together. No test sentence appears in training or dev for the same language, and clips
under 2 seconds or of one word are used only for training. Clips with digits, transcripts that do not fit
their audio, conflicting duplicates, and corpora whose transcripts do not match the audio (YouTube
subtitles, Wilang Yutas videos) were left out.

| Language | Train hours | Dev hours | Test hours |
|---|---:|---:|---:|
{training}

The language models use {lm_words:,} words of FormosanBank text, with every dev and test sentence removed.

## Training

- Base model: `{config['base_model']}`, all layers fine-tuned with a CTC head over one character set
  shared by all languages.
- {config['max_steps']:,} steps, learning rate {config['learning_rate']}, {config['warmup_steps']:,} warmup steps,
  about {config['batch_seconds'] * config['grad_accum']:.0f} seconds of audio per update.
- Languages are sampled with temperature {config['language_temperature']}, so smaller languages are seen
  more often than their share of the hours.
- The checkpoint with the lowest dev CER averaged over languages was kept.

Code: [Formosan-ASR-Toolkit](https://github.com/FormosanBank/Formosan-ASR-Toolkit).

## Limitations

- Trained mostly on read speech; spontaneous and noisy speech is much harder.
- No corpus records speaker identity, so test speakers may also appear in training.
- Dialect coverage follows the corpora and is uneven within languages.
- Check transcripts with a fluent speaker before using them in community or archival work.

## License

CC BY-NC-SA 4.0, following the ePark audio's share-alike, non-commercial terms. ILRDF material is CC BY-NC 4.0.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run folder with best/, eval/ and config.json")
    parser.add_argument("--data", type=Path, required=True, help="dataset folder with splits/ and lm/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-id", default="FormosanBank/formosan-asr")
    parser.add_argument("--push", action="store_true", help="upload to --repo-id")
    args = parser.parse_args()

    config = json.loads((args.run / "config.json").read_text())
    metrics = json.loads((args.run / "eval" / "metrics.json").read_text())
    report = json.loads((args.data / "splits" / "report.json").read_text())
    lm_summary = json.loads((args.data / "lm" / "summary.json").read_text())

    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(args.run / "best", args.out, ignore=shutil.ignore_patterns("training_args.bin"))
    (args.out / "lm").mkdir()
    for language in metrics["lm_params"]:
        shutil.copy2(args.data / "lm" / f"{language}.arpa", args.out / "lm" / f"{language}.arpa")
    (args.out / "lm" / "params.json").write_text(json.dumps(metrics["lm_params"], indent=1) + "\n")
    (args.out / "eval").mkdir()
    for name in ("metrics.json", "metrics.tsv"):
        shutil.copy2(args.run / "eval" / name, args.out / "eval" / name)
    shutil.copy2(args.data / "splits" / "report.json", args.out / "eval" / "data_report.json")
    (args.out / "README.md").write_text(render_card(args.repo_id, config, metrics, report, lm_summary))
    print(f"packaged {args.out}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(repo_id=args.repo_id, folder_path=args.out, commit_message="Publish Formosan ASR model")
        print(f"pushed https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
