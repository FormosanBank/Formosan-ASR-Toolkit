"""Word n-gram language models for CTC decoding, one per language.

    python -m formosan_asr.lm --formosanbank SOURCES/formosanbank --data DATA/v1 --order 4

Text comes from every FormosanBank corpus in the language (standard FORM of
each sentence), normalized like the ASR transcripts. Sentences that appear in
the ASR dev or test split are removed so the LM cannot memorize test answers.
Requires KenLM's ``lmplz`` on PATH.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from formosan_asr.data import read_jsonl
from formosan_asr.sources import XML_LANG, transcript
from formosan_asr.text import normalize, rejection_reason


def corpus_sentences(formosanbank: Path, languages: set[str]) -> dict[str, set[str]]:
    sentences: dict[str, set[str]] = defaultdict(set)
    for xml_path in sorted((formosanbank / "Corpora").rglob("*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue
        language = root.get(XML_LANG) or ""
        if language not in languages:
            continue
        for sentence in root.iter("S"):
            raw = transcript(sentence)
            text = normalize(raw, language)
            if raw and not rejection_reason(raw, text):
                sentences[language].add(text)
    return sentences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formosanbank", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="dataset folder with splits/")
    parser.add_argument("--order", type=int, default=4)
    args = parser.parse_args()
    lmplz = shutil.which("lmplz")
    if lmplz is None:
        raise SystemExit("lmplz not found; install KenLM (conda-forge kenlm)")

    splits = args.data / "splits"
    held_out: dict[str, set[str]] = defaultdict(set)
    for split in ("dev", "test"):
        for row in read_jsonl(splits / f"{split}.jsonl"):
            held_out[row["language"]].add(row["text"])
    languages = {row["language"] for row in read_jsonl(splits / "train.jsonl")}

    out = args.data / "lm"
    out.mkdir(exist_ok=True)
    summary = {}
    for language, texts in sorted(corpus_sentences(args.formosanbank, languages).items()):
        kept = sorted(texts - held_out[language])
        text_path = out / f"{language}.txt"
        text_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        arpa = out / f"{language}.arpa"
        with text_path.open("rb") as source, arpa.open("wb") as target:
            subprocess.run([lmplz, "-o", str(args.order), "--discount_fallback", "-S", "10%"],
                           stdin=source, stdout=target, check=True)
        summary[language] = {
            "sentences": len(kept),
            "words": sum(len(t.split()) for t in kept),
            "removed_eval_sentences": len(texts & held_out[language]),
        }
        print(language, summary[language], flush=True)
    (out / "summary.json").write_text(json.dumps({"order": args.order, "languages": summary}, indent=1) + "\n")


if __name__ == "__main__":
    main()
