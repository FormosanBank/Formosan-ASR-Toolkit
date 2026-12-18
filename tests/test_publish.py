from formosan_asr.publish import LANGUAGES, render_card


def test_card_lists_every_language_and_corpus_with_both_decoders():
    cells = []
    for code in LANGUAGES:
        for corpus in ("ALL", "ePark"):
            cells.append({"language": code, "corpus": corpus, "hours": 1.5,
                          "greedy": {"cer": 12.0, "wer": 34.0, "utterances": 5},
                          "lm": {"cer": 11.0, "wer": 25.0, "utterances": 5}})
    metrics = {"macro_language_greedy_cer": 12.0, "macro_language_greedy_wer": 34.0,
               "macro_language_lm_cer": 11.0, "macro_language_lm_wer": 25.0, "lm_params": {}, "cells": cells}
    report = {"hours": {"train": 548.2}, "hours_by_language": {c: {"train": 30, "dev": 2, "test": 4} for c in LANGUAGES}}
    config = {"base_model": "facebook/mms-1b-all", "max_steps": 50000, "learning_rate": 5e-5, "warmup_steps": 2000,
              "batch_seconds": 240, "grad_accum": 2, "language_temperature": 0.5}
    lm_summary = {"languages": {c: {"words": 10} for c in LANGUAGES}}
    card = render_card("FormosanBank/formosan-asr", config, metrics, report, lm_summary)
    assert card.startswith("---\nlicense: cc-by-nc-sa-4.0")
    assert "11.0% CER and 25.0% WER with the language model (12.0% CER and 34.0% WER" in card
    for name in LANGUAGES.values():
        assert f"| {name} (`" in card and f"| {name} | ePark |" in card
    assert "nan" not in card
