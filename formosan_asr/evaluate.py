"""Score a trained model per language and corpus, greedy and with each language's n-gram LM.

    python -m formosan_asr.evaluate --model RUN_DIR/best --data DATA/v1 --out RUN_DIR/eval

LM weights (alpha, beta) are tuned per language on a dev sample, by WER, and
then applied to test. Outputs: predictions.jsonl, metrics.json, metrics.tsv.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForCTC, Wav2Vec2CTCTokenizer

from formosan_asr.data import read_jsonl
from formosan_asr.train import dev_subset

ALPHAS = (0.3, 0.5, 0.8, 1.2)
BETAS = (0.0, 1.0, 2.0)
BEAM_WIDTH = 32
DEV_TUNING_PER_LANGUAGE = 150


def log_probs(model, feature_extractor, rows: list[dict], batch_seconds: float) -> list[np.ndarray]:
    """Per-utterance CTC log-probabilities, batched by length."""
    device = next(model.parameters()).device
    order = sorted(range(len(rows)), key=lambda i: rows[i]["duration"])
    result: list[np.ndarray | None] = [None] * len(rows)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and rows[order[end]]["duration"] * (end - start + 1) <= batch_seconds:
            end += 1
        batch = order[start:end]
        audio = [sf.read(rows[i]["audio"], dtype="float32")[0] for i in batch]
        inputs = feature_extractor(audio, sampling_rate=16_000, padding=True, return_attention_mask=True,
                                   return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**inputs).logits.float()
        # Valid output frames per utterance; both wav2vec2 and w2v-BERT models expose this helper.
        lengths = model._get_feat_extract_output_lengths(inputs["attention_mask"].sum(-1)).clamp(max=logits.shape[1])
        lp = torch.log_softmax(logits, dim=-1).cpu().numpy()
        for j, i in enumerate(batch):
            result[i] = lp[j, : int(lengths[j])]
        start = end
    return [r for r in result if r is not None]


def greedy(tokenizer, lp: np.ndarray) -> str:
    return tokenizer.decode(lp.argmax(-1).tolist())


def score(refs: list[str], hyps: list[str]) -> dict:
    hyps = [h or "-" for h in hyps]
    return {"cer": round(100 * jiwer.cer(refs, hyps), 2), "wer": round(100 * jiwer.wer(refs, hyps), 2),
            "utterances": len(refs)}


def lm_decoders(tokenizer, lm_dir: Path, languages: set[str]):
    from pyctcdecode import build_ctcdecoder

    vocab = sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1])
    labels = ["" if tok == tokenizer.pad_token else " " if tok == "|" else "⁇" if tok == tokenizer.unk_token else tok
              for tok, _ in vocab]
    decoders = {}
    for language in sorted(languages):
        arpa = lm_dir / f"{language}.arpa"
        if arpa.exists():
            decoders[language] = build_ctcdecoder(labels, kenlm_model_path=str(arpa))
    return decoders


def lm_decode(decoder, lp: np.ndarray, alpha: float, beta: float) -> str:
    decoder.reset_params(alpha=alpha, beta=beta)
    return decoder.decode(lp, beam_width=BEAM_WIDTH).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-seconds", type=float, default=400.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCTC.from_pretrained(args.model).to(device).eval()
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model)
    tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(args.model)
    rows = read_jsonl(args.data / "splits" / f"{args.split}.jsonl")
    dev_rows = dev_subset(read_jsonl(args.data / "splits" / "dev.jsonl"), DEV_TUNING_PER_LANGUAGE)

    test_lp = log_probs(model, feature_extractor, rows, args.batch_seconds)
    for row, lp in zip(rows, test_lp, strict=True):
        row["greedy"] = greedy(tokenizer, lp)

    decoders = lm_decoders(tokenizer, args.data / "lm", {r["language"] for r in rows})
    lm_params = {}
    if decoders:
        dev_lp = log_probs(model, feature_extractor, dev_rows, args.batch_seconds)
        for language, decoder in decoders.items():
            pairs = [(r["text"], lp) for r, lp in zip(dev_rows, dev_lp, strict=True) if r["language"] == language]
            best = None
            for alpha, beta in product(ALPHAS, BETAS):
                wer = score([t for t, _ in pairs], [lm_decode(decoder, lp, alpha, beta) for _, lp in pairs])["wer"]
                if best is None or wer < best[0]:
                    best = (wer, alpha, beta)
            assert best is not None
            lm_params[language] = {"alpha": best[1], "beta": best[2], "dev_wer": best[0]}
        for row, lp in zip(rows, test_lp, strict=True):
            params = lm_params.get(row["language"])
            if params:
                row["lm"] = lm_decode(decoders[row["language"]], lp, params["alpha"], params["beta"])

    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        cells[(row["language"], row["corpus"])].append(row)
        cells[(row["language"], "ALL")].append(row)
    metrics = []
    for (language, corpus), cell in sorted(cells.items()):
        refs = [r["text"] for r in cell]
        entry = {"language": language, "corpus": corpus, "hours": round(sum(r["duration"] for r in cell) / 3600, 2),
                 "greedy": score(refs, [r["greedy"] for r in cell])}
        if all("lm" in r for r in cell):
            entry["lm"] = score(refs, [r["lm"] for r in cell])
        metrics.append(entry)

    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            keep = ("utt_id", "language", "dialect", "corpus", "duration", "text", "greedy", "lm")
            out.write(json.dumps({k: row[k] for k in keep if k in row}, ensure_ascii=False) + "\n")
    overall = [m for m in metrics if m["corpus"] == "ALL"]
    summary = {
        "model": str(args.model),
        "split": args.split,
        "macro_language_greedy_cer": round(float(np.mean([m["greedy"]["cer"] for m in overall])), 2),
        "macro_language_greedy_wer": round(float(np.mean([m["greedy"]["wer"] for m in overall])), 2),
        "lm_params": lm_params,
        "cells": metrics,
    }
    if overall and all("lm" in m for m in overall):
        summary["macro_language_lm_cer"] = round(float(np.mean([m["lm"]["cer"] for m in overall])), 2)
        summary["macro_language_lm_wer"] = round(float(np.mean([m["lm"]["wer"] for m in overall])), 2)
    (args.out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    with (args.out / "metrics.tsv").open("w") as out:
        out.write("language\tcorpus\thours\tutterances\tgreedy_cer\tgreedy_wer\tlm_cer\tlm_wer\n")
        for m in metrics:
            lm = m.get("lm", {})
            out.write(f"{m['language']}\t{m['corpus']}\t{m['hours']}\t{m['greedy']['utterances']}\t"
                      f"{m['greedy']['cer']}\t{m['greedy']['wer']}\t{lm.get('cer', '')}\t{lm.get('wer', '')}\n")
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("macro")}))


if __name__ == "__main__":
    main()
