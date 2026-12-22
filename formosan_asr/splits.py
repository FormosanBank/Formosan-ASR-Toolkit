"""Filter the manifest and write frozen train/dev/test splits and the CTC vocabulary.

    python -m formosan_asr.splits --data DATA/v1

Rules (docs/ARCHITECTURE.md):
- Splits are made per language and corpus by recording group, so clips cut
  from one recording or lesson stay together.
- Each corpus gives about 10% to test and 5% to dev (85/5/10), so every
  language is tested on every corpus it trains on, in proportion.
  A recording group that would overshoot a target stays in training.
- No dev or test sentence appears in training for that language: training
  rows with the same normalized text are dropped, and test text is removed
  from dev the same way.
- Clips under 2 s or of a single word train only.
- Every dropped row keeps its reason in excluded.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from formosan_asr.text import build_vocab, covered, normalize, rejection_reason, write_vocab

MIN_SECONDS, MAX_SECONDS = 0.4, 30.0
MAX_CHARS_PER_SECOND = 25.0
SLOW_CHARS_PER_SECOND, SLOW_MIN_SECONDS = 1.0, 4.0
SHORT_SECONDS = 2.0
# Per language and corpus: (fraction, minimum seconds, maximum fraction for small corpora).
EVAL_TARGETS = (("test", 0.10, 900.0, 0.20), ("dev", 0.05, 600.0, 0.10))
OVERSHOOT = 1.25
MIN_CHAR_COUNT = 20
SPLITS = ("train", "dev", "test")


def stable_order(key: str, seed: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def quality_reason(row: dict) -> str | None:
    if row["status"] != "ok":
        return row["status"]
    if row["error"]:
        return "audio_error"
    reason = rejection_reason(row["text_raw"], row["text"])
    if reason:
        return reason
    duration = row["duration"]
    if duration < MIN_SECONDS:
        return "too_short"
    if duration > MAX_SECONDS:
        return "too_long"
    if row["peak"] < 100:
        return "silent"
    chars = len(row["text"].replace(" ", ""))
    if chars / duration > MAX_CHARS_PER_SECOND:
        return "text_too_long_for_audio"
    if duration >= SLOW_MIN_SECONDS and chars / duration < SLOW_CHARS_PER_SECOND:
        return "text_too_short_for_audio"
    return None


def drop_duplicate_audio(rows: list[dict], excluded: list[dict]) -> list[dict]:
    """Keep one row per identical audio; drop every copy when the copies disagree on text."""
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_hash[row["audio_sha256"]].append(row)
    kept = []
    for copies in by_hash.values():
        if len({c["text"] for c in copies}) > 1:
            excluded.extend({**c, "reason": "duplicate_audio_conflicting_text"} for c in copies)
            continue
        kept.append(copies[0])
        excluded.extend({**c, "reason": "duplicate_audio"} for c in copies[1:])
    return kept


def eval_eligible(row: dict) -> bool:
    return row["duration"] >= SHORT_SECONDS and " " in row["text"]


def assign_groups(rows: list[dict], seed: str) -> dict[str, str]:
    """Split one language-corpus cell by recording group; returns group -> split."""
    seconds: Counter = Counter()
    for row in rows:
        if eval_eligible(row):
            seconds[row["group"]] += row["duration"]
    groups = sorted(seconds, key=lambda g: stable_order(g, seed))
    total = sum(seconds.values())
    split_of = {}
    for split, fraction, floor, cap in EVAL_TARGETS:
        target = min(max(fraction * total, floor), cap * total)
        taken = 0.0
        for group in groups:
            if taken >= target:
                break
            if group in split_of or taken + seconds[group] > OVERSHOOT * target:
                continue
            split_of[group] = split
            taken += seconds[group]
    return split_of


def make_splits(rows: list[dict], seed: str) -> tuple[dict[str, list[dict]], list[dict]]:
    excluded: list[dict] = []
    usable = []
    for row in rows:
        row["text"] = normalize(row["text_raw"], row["language"])
        reason = quality_reason(row)
        if reason:
            excluded.append({**row, "reason": reason})
        else:
            usable.append(row)
    usable = drop_duplicate_audio(usable, excluded)

    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in usable:
        cells[(row["language"], row["corpus"])].append(row)
    splits: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for (language, corpus), cell in sorted(cells.items()):
        split_of = assign_groups(cell, f"{seed}:{language}:{corpus}")
        for row in cell:
            split = split_of.get(row["group"], "train")
            if split != "train" and not eval_eligible(row):
                excluded.append({**row, "reason": "short_clip_in_eval_group"})
                continue
            splits[split].append({**row, "split": split})

    # Text disjointness per language: test text leaves dev and train, dev text leaves train.
    test_text = {(r["language"], r["text"]) for r in splits["test"]}
    dev_text = {(r["language"], r["text"]) for r in splits["dev"]}
    kept_dev = []
    for row in splits["dev"]:
        if (row["language"], row["text"]) in test_text:
            excluded.append({**row, "reason": "text_in_test"})
        else:
            kept_dev.append(row)
    splits["dev"] = kept_dev
    kept_train = []
    for row in splits["train"]:
        key = (row["language"], row["text"])
        if key in test_text or key in dev_text:
            excluded.append({**row, "reason": "text_in_eval"})
        else:
            kept_train.append(row)
    splits["train"] = kept_train
    return splits, excluded


def apply_vocab(splits: dict[str, list[dict]], excluded: list[dict]) -> dict[str, int]:
    vocab, _ = build_vocab([r["text"] for r in splits["train"]], MIN_CHAR_COUNT)
    for split in SPLITS:
        kept = []
        for row in splits[split]:
            if covered(row["text"], vocab):
                kept.append(row)
            else:
                excluded.append({**row, "reason": "rare_character"})
        splits[split] = kept
    return vocab


def report(splits: dict[str, list[dict]], excluded: list[dict]) -> dict:
    hours: dict = defaultdict(lambda: defaultdict(float))
    for split, rows in splits.items():
        for row in rows:
            hours[row["language"]][split] += row["duration"] / 3600
            hours[row["language"]][f"{split}_{row['corpus']}"] += row["duration"] / 3600
    reasons = Counter(r["reason"] for r in excluded)
    reason_hours = Counter()
    for r in excluded:
        reason_hours[r["reason"]] += r["duration"] / 3600
    return {
        "utterances": {s: len(rows) for s, rows in splits.items()},
        "hours": {s: round(sum(r["duration"] for r in rows) / 3600, 2) for s, rows in splits.items()},
        "hours_by_language": {lang: {k: round(v, 2) for k, v in sorted(h.items())} for lang, h in sorted(hours.items())},
        "excluded": {k: {"utterances": n, "hours": round(reason_hours[k], 2)} for k, n in reasons.most_common()},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="dataset folder holding manifest.jsonl")
    parser.add_argument("--seed", default="formosan-asr-v1")
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.data / "manifest.jsonl").open(encoding="utf-8")]
    splits, excluded = make_splits(rows, args.seed)
    vocab = apply_vocab(splits, excluded)
    out = args.data / "splits"
    out.mkdir(exist_ok=True)
    for split, split_rows in splits.items():
        write_jsonl(out / f"{split}.jsonl", split_rows)
    write_jsonl(out / "excluded.jsonl", excluded)
    write_vocab(vocab, out / "vocab.json")
    summary = report(splits, excluded)
    summary["vocab_size"] = len(vocab)
    summary["seed"] = args.seed
    (out / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("utterances", "hours", "vocab_size")}))


if __name__ == "__main__":
    main()
