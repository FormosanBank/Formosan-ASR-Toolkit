"""Transcript normalization and the CTC character vocabulary.

Normalized text is what models train on and what CER/WER are computed against.
Rows whose text cannot be normalized faithfully (digits, Han characters, Latin
abbreviations) are rejected instead of being silently stripped, because deleting
characters would leave words in the audio that the reference no longer has.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

APOSTROPHES = str.maketrans({c: "'" for c in "’‘ʼʻʽꞌ＇´′`"})
# Marks that carry meaning in Formosan orthographies (glottal stop, length, stress, affix boundaries).
ORTHOGRAPHIC_MARKS = frozenset("'^:-")
# Punctuation and symbols that never carry pronunciation.
PUNCTUATION_RE = re.compile(r"[.,!?;\"“”«»()\[\]{}…、。，！？；：「」『』《》/\\|~*=_•·˙♪&@%<>]")
HAN_RE = re.compile(r"[㐀-鿿豈-﫿]")
DIGIT_RE = re.compile(r"\d")
SPACE_RE = re.compile(r"\s+")
WORD_DELIMITER = "|"
SPECIAL_TOKENS = ("[PAD]", "[UNK]")


def normalize(text: str, language: str) -> str:
    """Return the training form of a transcript: NFC, lowercase, one apostrophe, no punctuation.

    Kavalan keeps uppercase R, which its orthography uses for a separate phoneme.
    """
    # Map apostrophe look-alikes first: NFKC would turn the acute accent into a combining mark.
    s = unicodedata.normalize("NFKC", text.translate(APOSTROPHES))
    s = "".join(c if language == "ckv" and c == "R" else c.lower() for c in s)
    s = PUNCTUATION_RE.sub(" ", s)
    words = []
    for word in SPACE_RE.split(s):
        word = word.strip("-:^")
        if word and word != "'":
            words.append(word)
    return " ".join(words)


def rejection_reason(raw: str, normalized: str) -> str | None:
    """Why a transcript can't be used for ASR, or None if it can."""
    if HAN_RE.search(raw):
        return "han_characters"
    if DIGIT_RE.search(raw):
        return "digits"
    if not normalized:
        return "empty_text"
    for c in normalized:
        if c != " " and not (c.isalpha() or unicodedata.category(c).startswith("M") or c in ORTHOGRAPHIC_MARKS):
            return "unexpected_character"
    return None


def build_vocab(texts: list[str], min_count: int) -> tuple[dict[str, int], Counter]:
    """CTC vocabulary from training transcripts: characters seen at least ``min_count`` times."""
    counts = Counter(c for t in texts for c in t if c != " ")
    chars = sorted(c for c, n in counts.items() if n >= min_count)
    vocab = {token: i for i, token in enumerate((*SPECIAL_TOKENS, WORD_DELIMITER, *chars))}
    return vocab, counts


def write_vocab(vocab: dict[str, int], path: Path) -> None:
    path.write_text(json.dumps(vocab, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def covered(text: str, vocab: dict[str, int]) -> bool:
    return all(c == " " or c in vocab for c in text)
