"""Training data: utterance dataset, language-balanced batch sampler and CTC collator."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
from torch.utils.data import Dataset, Sampler


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(line) for line in rows]


class UtteranceDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        audio, _ = sf.read(row["audio"], dtype="float32")
        return {"audio": audio, "text": row["text"], "index": index}


def language_weights(rows: list[dict], temperature: float) -> dict[str, float]:
    """Sampling probability per language, proportional to its hours to the power ``temperature``.

    1.0 samples in proportion to data; 0.0 samples every language equally.
    """
    hours: dict[str, float] = defaultdict(float)
    for row in rows:
        hours[row["language"]] += row["duration"]
    scaled = {lang: h**temperature for lang, h in hours.items()}
    total = sum(scaled.values())
    return {lang: v / total for lang, v in scaled.items()}


class BalancedBatchSampler(Sampler[list[int]]):
    """Yields batches capped by padded audio seconds, drawing languages by temperature.

    The plan covers ``total_seconds`` of audio, normally the whole training run,
    so a resumed run skips into the same sequence. Languages are picked by
    weight and utterances uniformly within a language, without replacement
    until that language is used up. Draws are sorted by length in chunks of
    about 50 batches so padding stays small, then batch order is shuffled.
    """

    def __init__(self, rows: list[dict], batch_seconds: float, max_batch_size: int,
                 temperature: float, total_seconds: float, seed: int):
        self.durations = [r["duration"] for r in rows]
        self.by_language: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(rows):
            self.by_language[row["language"]].append(i)
        weights = language_weights(rows, temperature)
        self.languages = sorted(weights)
        self.weights = [weights[lang] for lang in self.languages]
        self.batch_seconds = batch_seconds
        self.max_batch_size = max_batch_size
        self.total_seconds = total_seconds
        self.seed = seed
        self._batches = self._plan()

    def _plan(self) -> list[list[int]]:
        rng = random.Random(self.seed)
        pools = {lang: [] for lang in self.languages}
        drawn: list[int] = []
        seconds = 0.0
        while seconds < self.total_seconds:
            lang = rng.choices(self.languages, self.weights)[0]
            if not pools[lang]:
                pools[lang] = self.by_language[lang][:]
                rng.shuffle(pools[lang])
            index = pools[lang].pop()
            drawn.append(index)
            seconds += self.durations[index]

        batches: list[list[int]] = []
        chunk = max(1, int(50 * self.batch_seconds / max(1e-9, np.mean([self.durations[i] for i in drawn]))))
        for start in range(0, len(drawn), chunk):
            ordered = sorted(drawn[start:start + chunk], key=self.durations.__getitem__)
            batch: list[int] = []
            longest = 0.0
            for index in ordered:
                longest_after = max(longest, self.durations[index])
                # Padded cost is the longest clip times the batch size.
                if batch and (longest_after * (len(batch) + 1) > self.batch_seconds or len(batch) >= self.max_batch_size):
                    batches.append(batch)
                    batch, longest_after = [], self.durations[index]
                batch.append(index)
                longest = longest_after
            if batch:
                batches.append(batch)
        rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


class CTCCollator:
    """Turns raw audio and text into model inputs and CTC labels (padding labelled -100)."""

    def __init__(self, feature_extractor, tokenizer):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer

    def __call__(self, items: list[dict]) -> dict:
        features = self.feature_extractor(
            [item["audio"] for item in items], sampling_rate=16_000, padding=True,
            return_attention_mask=True, return_tensors="pt",
        )
        labels = self.tokenizer([item["text"] for item in items], padding=True, return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        batch = dict(features)
        batch["labels"] = ids
        return batch

