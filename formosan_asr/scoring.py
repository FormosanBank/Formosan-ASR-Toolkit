"""CER and WER, shared by evaluation and the model card."""

from __future__ import annotations

import jiwer


def score(refs: list[str], hyps: list[str]) -> dict:
    # jiwer rejects empty hypotheses, so an empty transcript counts as one wrong character.
    hyps = [h or "-" for h in hyps]
    return {"cer": round(100 * jiwer.cer(refs, hyps), 2), "wer": round(100 * jiwer.wer(refs, hyps), 2),
            "utterances": len(refs)}
