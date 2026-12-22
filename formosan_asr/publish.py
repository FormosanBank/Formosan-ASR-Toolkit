"""Package a trained run as a Hugging Face model repo, with its LMs and a model card.

    python -m formosan_asr.publish --run RUN_DIR --data DATA --out OUT_DIR [--push]

The repo holds the CTC model, tokenizer and feature extractor from RUN_DIR/best,
each language's KenLM ARPA file under lm/, the tuned LM weights in lm/params.json,
the test metrics under eval/, and publication.json with the hashes that identify
the release. Nothing is uploaded without --push.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz, process

from formosan_asr.scoring import score

LANGUAGES = {
    "ami": "Amis", "bnn": "Bunun", "ckv": "Kavalan", "dru": "Rukai", "pwn": "Paiwan", "pyu": "Puyuma",
    "ssf": "Thao", "sxr": "Saaroa", "szy": "Sakizaya", "tao": "Tao", "tay": "Atayal",
    "trv": "Seediq", "tsu": "Tsou", "xnb": "Kanakanavu", "xsy": "Saisiyat",
}
CORPORA = {
    "ePark": ("ePark textbook readings", "read"),
    "ILRDF_Dicts": ("ILRDF dictionary example sentences", "read"),
    "NTUFormosanCorpus": ("NTU Formosan Corpus", "spontaneous"),
    "NTU_Paiwan_ASR": ("NTU Paiwan ASR", "read"),
    "YeddaPalemeqBlog": ("Yedda Palemeq blog", "read"),
}
DATASETS = (
    "ILRDF_Dicts",
    "NTUFormosanCorpus_Grammar",
    "NTUFormosanCorpus_Stories",
    "NTU_Paiwan_ASR_1",
    "NTU_Paiwan_ASR_Y2",
    "YeddaPalemeqBlog_Paiwan",
    "ePark_hui_ben_ping_tai_picture_book_platform",
    "ePark_jiu_jie_jiao_cai_nine_level_materials",
    "ePark_ju_xing_pian_gao_zhong_sentence_patterns_senior_high",
    "ePark_ju_xing_pian_guo_zhong_sentence_patterns_junior_high",
    "ePark_qing_jing_zu_yu_contextual_indigenous_language",
    "ePark_sheng_huo_hui_hua_pian_daily_conversation",
    "ePark_tu_hua_gu_shi_pian_picture_story",
    "ePark_wen_hua_pian_cultural_section",
    "ePark_xue_xi_ci_biao_learning_vocabulary",
    "ePark_yue_du_shu_xie_pian_reading_writing",
    "ePark_zu_yu_duan_wen_indigenous_language_essays",
)
# Every released model, best first: config name -> (Hugging Face repo, short description).
MODELS = {
    "w2v-bert-2.0": ("FormosanBank/w2v-bert-2.0-formosan-asr", "w2v-BERT 2.0, 600M parameters. Recommended"),
    "mms-1b-all": ("FormosanBank/mms-1b-formosan-asr", "MMS, 1B parameters"),
}
SPACE_URL = "https://huggingface.co/spaces/hunterschep/formosan-asr"
LICENSE = "cc-by-nc-sa-4.0"
# A test sentence is "new" when no training sentence in its language is this similar (0-100).
SIMILARITY_CUTOFF = 70


def scores(entry: dict) -> str:
    return " | ".join(f"{entry[decoder][metric]:.2f}" for decoder in ("lm", "greedy") for metric in ("cer", "wer"))


def score_rows(rows: list[dict]) -> dict:
    refs = [r["text"] for r in rows]
    return {name: score(refs, [r[name] for r in rows]) for name in ("greedy", "lm")}


def dialect_scores(predictions: list[dict]) -> list[dict]:
    """Scores for each labelled dialect of the languages with more than one."""
    cells: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in predictions:
        if row["dialect"] != "unknown":
            cells[row["language"]][row["dialect"]].append(row)
    return [{"language": language, "dialect": dialect, **score_rows(rows)}
            for language, dialects in cells.items() if len(dialects) > 1 for dialect, rows in dialects.items()]


def new_sentence_scores(predictions: list[dict], train_text: dict[str, set[str]]) -> dict:
    """Scores on test sentences that resemble nothing in training."""
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        by_language[row["language"]].append(row)
    new = []
    for language, rows in by_language.items():
        pool = sorted(train_text[language])
        for start in range(0, len(rows), 256):
            batch = rows[start:start + 256]
            similarity = process.cdist([r["text"] for r in batch], pool, scorer=fuzz.ratio,
                                       score_cutoff=SIMILARITY_CUTOFF, dtype=np.uint8, workers=-1).max(axis=1)
            new += [row for row, value in zip(batch, similarity, strict=True) if value == 0]
    return {"share": round(100 * len(new) / len(predictions), 1), **score_rows(new)}


def render_card(repo_id: str, config: dict, metrics: dict, report: dict, lm_summary: dict, release: dict) -> str:
    name = repo_id.split("/")[1]
    cells = metrics["cells"]
    by_name = sorted(LANGUAGES, key=lambda code: LANGUAGES[code])
    overall = {c["language"]: c for c in cells if c["corpus"] == "ALL"}
    hours = report["hours_by_language"]
    language_yaml = "\n".join(f"- {code}" for code in sorted(LANGUAGES))
    dataset_yaml = "\n".join(f"- FormosanBank/{d}" for d in DATASETS)
    language_list = ", ".join(f"{LANGUAGES[code]} (`{code}`)" for code in by_name)
    companions = "\n".join(
        f"| {'**this model**' if repo == repo_id else f'[`{repo}`](https://huggingface.co/{repo})'} | {text} |"
        for repo, text in MODELS.values())
    by_language = "\n".join(
        f"| {LANGUAGES[code]} (`{code}`) | {overall[code]['lm']['utterances']:,} | {scores(overall[code])} |"
        for code in by_name)
    by_corpus = "\n".join(
        f"| {LANGUAGES[c['language']]} | {CORPORA[c['corpus']][0]} | {c['lm']['utterances']:,} | {scores(c)} |"
        for c in sorted(cells, key=lambda c: (LANGUAGES[c["language"]], c["corpus"])) if c["corpus"] != "ALL")
    by_dialect = "\n".join(
        f"| {LANGUAGES[c['language']]} | {c['dialect']} | {c['lm']['utterances']:,} | {scores(c)} |"
        for c in sorted(metrics["dialects"], key=lambda c: (LANGUAGES[c["language"]], c["dialect"])))
    corpus_hours = "\n".join(
        f"| {text} | {style} | {sum(h.get(f'train_{corpus}', 0) for h in hours.values()):.0f} | "
        f"{sum(h.get(f'dev_{corpus}', 0) for h in hours.values()):.1f} | "
        f"{sum(h.get(f'test_{corpus}', 0) for h in hours.values()):.1f} |"
        for corpus, (text, style) in CORPORA.items())
    language_hours = "\n".join(
        f"| {LANGUAGES[code]} | {hours[code]['train']:.1f} | {hours[code]['dev']:.1f} | {hours[code]['test']:.1f} |"
        for code in by_name)
    new = metrics["new_sentences"]
    macro_lm = (metrics["macro_language_lm_cer"], metrics["macro_language_lm_wer"])
    macro_greedy = (metrics["macro_language_greedy_cer"], metrics["macro_language_greedy_wer"])
    lm_words = sum(v["words"] for v in lm_summary["languages"].values())
    return f"""---
license: {LICENSE}
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: {config['base_model']}
language:
{language_yaml}
datasets:
{dataset_yaml}
tags:
- automatic-speech-recognition
- ctc
- formosan-languages
- low-resource
metrics:
- cer
- wer
model-index:
- name: {name}
  results:
  - task:
      type: automatic-speech-recognition
      name: Speech Recognition
    dataset:
      name: FormosanBank ASR test, average over 15 languages
      type: formosanbank-asr-test
      split: test
    metrics:
    - type: cer
      name: CER with language model
      value: {macro_lm[0]}
    - type: wer
      name: WER with language model
      value: {macro_lm[1]}
---

# {name}

Transcribes speech in **15 Formosan languages** with one model.
Fine-tuned from [`{config['base_model']}`](https://huggingface.co/{config['base_model']}) by
[FormosanBank](https://huggingface.co/FormosanBank) on {report['hours']['train']:.0f} hours of transcribed public
audio. A word 4-gram language model for each language is included in `lm/`.

**Test score:** {macro_lm[0]:.1f}% character error rate (CER) and {macro_lm[1]:.1f}% word error rate (WER), averaged
over the 15 languages.

**Try it:** the [Formosan speech recognition demo]({SPACE_URL}).

| Model | Base |
|---|---|
{companions}

Languages: {language_list}.

## Usage

Input is 16 kHz mono audio. Output is lowercase text without punctuation, in FormosanBank's standard spelling.

```python
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForCTC, Wav2Vec2CTCTokenizer

model_id = "{repo_id}"
model = AutoModelForCTC.from_pretrained(model_id).eval()
features = AutoFeatureExtractor.from_pretrained(model_id)
tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(model_id)

audio, rate = sf.read("clip.wav", dtype="float32")
assert rate == 16_000 and audio.ndim == 1
with torch.no_grad():
    logits = model(**features(audio, sampling_rate=rate, return_tensors="pt")).logits[0]
print(tokenizer.decode(logits.argmax(-1)))
```

With the language model, which makes fewer word errors:

```python
# pip install pyctcdecode https://github.com/kpu/kenlm/archive/master.zip
import json

from huggingface_hub import hf_hub_download
from pyctcdecode import build_ctcdecoder

language = "ami"
params = json.load(open(hf_hub_download(model_id, "lm/params.json")))[language]
special = {{tokenizer.pad_token: "", tokenizer.unk_token: "⁇", "|": " "}}
vocab = sorted(tokenizer.get_vocab().items(), key=lambda item: item[1])
decoder = build_ctcdecoder(
    [special.get(token, token) for token, _ in vocab],
    kenlm_model_path=hf_hub_download(model_id, f"lm/{{language}}.arpa"),
    alpha=params["alpha"], beta=params["beta"],
)
print(decoder.decode(torch.log_softmax(logits, -1).numpy(), beam_width=32))
```

The acoustic model does not need to be told the language. The language model does. Clips over 30 seconds should be
cut into shorter pieces first.

## Evaluation

Lower is better. "LM" columns use the included language model, with weights tuned on dev.

| Scope | CER (LM) | WER (LM) | CER | WER |
|---|---:|---:|---:|---:|
| Test, average over 15 languages | {macro_lm[0]:.2f} | {macro_lm[1]:.2f} | {macro_greedy[0]:.2f} | {macro_greedy[1]:.2f} |
| Test sentences unlike any training sentence ({new['share']:.0f}% of test) | {scores(new)} |

| Language | Test clips | CER (LM) | WER (LM) | CER | WER |
|---|---:|---:|---:|---:|---:|
{by_language}

WER looks high next to CER in languages with long words, such as Saaroa, Rukai and Bunun: one wrong character makes
the whole word count as wrong.

<details>
<summary>Scores by corpus</summary>

| Language | Corpus | Test clips | CER (LM) | WER (LM) | CER | WER |
|---|---|---:|---:|---:|---:|---:|
{by_corpus}

</details>

<details>
<summary>Scores by dialect</summary>

Clips with a dialect label, for languages with more than one.

| Language | Dialect | Test clips | CER (LM) | WER (LM) | CER | WER |
|---|---|---:|---:|---:|---:|---:|
{by_dialect}

</details>

## Training data

All audio is public in [FormosanBank](https://github.com/FormosanBank/FormosanBank) and on
[Hugging Face](https://huggingface.co/FormosanBank).

| Corpus | Speech | Train hours | Dev hours | Test hours |
|---|---|---:|---:|---:|
{corpus_hours}

<details>
<summary>Hours by language</summary>

| Language | Train hours | Dev hours | Test hours |
|---|---:|---:|---:|
{language_hours}

</details>

Each corpus is split about 85/5/10 within each language, and clips from one source recording stay together. No dev or
test sentence appears word for word in training for that language. Clips under 2 seconds or of a single word are used
only for training. Clips with digits, conflicting duplicates, or text that does not fit the audio were left out. The
language models use {lm_words:,} words of FormosanBank text with every dev and test sentence removed.

## Model details

| Item | Value |
|---|---|
| Release | `{release['run']}` |
| FormosanBank commit | `{release['formosanbank_commit']}` |
| Splits SHA-256 | `{release['splits_sha256']}` |
| Training code commit | `{release['toolkit_commit']}` |
| Output | CTC over {report['vocab_size']} symbols shared by all languages |
| Training budget | {config['max_steps']:,} updates, about {config['batch_seconds'] * config['grad_accum']} seconds of audio each |
| Learning rate | {config['learning_rate']}, {config['warmup_steps']:,} warmup steps, then linear decay |
| Language sampling alpha | {config['language_temperature']} |
| Checkpoint selection | Lowest dev CER averaged over languages |

## Intended use

This model supports research, corpus development and assisted transcription for the 15 included languages.

## Limitations

- Transcripts are drafts. Have someone who knows the language check them before community or archival use.
- Most training audio is clear read speech. Conversation is much harder; see the NTU Formosan Corpus rows.
- The corpora do not record who is speaking, so voices in the test set may also be in training. Expect more errors on
  new speakers.
- Accuracy differs between dialects.
- Each NTU Formosan Corpus test set is under 25 minutes of audio, so those scores are rough.

## License

CC BY-NC-SA 4.0, for non-commercial use. ePark audio is CC BY-NC-SA 4.0 and requires the same license.
"""


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def link_or_copy(source: Path, target: Path) -> None:
    """Hard-link large files when the package is on the same filesystem as the run."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run folder with best/, eval/ and config.json")
    parser.add_argument("--data", type=Path, required=True, help="dataset folder with splits/ and lm/")
    parser.add_argument("--out", type=Path, required=True, help="new folder for the package")
    parser.add_argument("--toolkit-commit", required=True, help="commit the run trained with (submission manifest)")
    parser.add_argument("--push", action="store_true", help="upload to the config's repo in MODELS")
    args = parser.parse_args()

    prepared = json.loads((args.data / "prepare_summary.json").read_text())
    if prepared.get("extra_sources"):
        raise SystemExit(f"{args.data} includes private audio; only models trained on public data are published")
    config = json.loads((args.run / "config.json").read_text())
    repo_id = MODELS[config["name"]][0]
    metrics = json.loads((args.run / "eval" / "metrics.json").read_text())
    report = json.loads((args.data / "splits" / "report.json").read_text())
    lm_summary = json.loads((args.data / "lm" / "summary.json").read_text())
    predictions = [json.loads(line) for line in (args.run / "eval" / "predictions.jsonl").open(encoding="utf-8")]
    train_text: dict[str, set[str]] = defaultdict(set)
    with (args.data / "splits" / "train.jsonl").open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            train_text[row["language"]].add(row["text"])
    del metrics["model"]  # a path on the training machine
    metrics["dialects"] = dialect_scores(predictions)
    metrics["new_sentences"] = new_sentence_scores(predictions, train_text)

    args.out.mkdir(parents=True)
    for source in sorted((args.run / "best").iterdir()):
        if source.name != "training_args.bin":
            link_or_copy(source, args.out / source.name)
    (args.out / "lm").mkdir()
    for language in metrics["lm_params"]:
        link_or_copy(args.data / "lm" / f"{language}.arpa", args.out / "lm" / f"{language}.arpa")
    (args.out / "lm" / "params.json").write_text(json.dumps(metrics["lm_params"], indent=1) + "\n")
    (args.out / "eval").mkdir()
    (args.out / "eval" / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    shutil.copy2(args.run / "eval" / "metrics.tsv", args.out / "eval" / "metrics.tsv")
    shutil.copy2(args.data / "splits" / "report.json", args.out / "eval" / "data_report.json")

    split_hashes = "".join(sha256(args.data / "splits" / f"{s}.jsonl") for s in ("train", "dev", "test"))
    release = {
        "repo_id": repo_id,
        "run": args.run.name,
        "formosanbank_commit": prepared["formosanbank_head"],
        "splits_sha256": hashlib.sha256(split_hashes.encode()).hexdigest(),
        "toolkit_commit": args.toolkit_commit,
        "config": config,
    }
    release["files"] = {p.relative_to(args.out).as_posix(): sha256(p) for p in sorted(args.out.rglob("*")) if p.is_file()}
    (args.out / "publication.json").write_text(json.dumps(release, indent=1) + "\n")
    (args.out / "README.md").write_text(render_card(repo_id, config, metrics, report, lm_summary, release),
                                        encoding="utf-8")
    print(f"packaged {args.out}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=args.out, commit_message=f"Publish {args.run.name}")
        print(f"pushed https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
