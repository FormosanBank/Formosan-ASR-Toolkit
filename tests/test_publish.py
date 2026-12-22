import pytest

from formosan_asr.publish import (
    CORPORA,
    LANGUAGES,
    MODELS,
    dialect_scores,
    new_sentence_scores,
    render_card,
)


def cell(**fields):
    return {**fields, "greedy": {"cer": 12.0, "wer": 34.0, "utterances": 5},
            "lm": {"cer": 11.0, "wer": 25.0, "utterances": 5}}


def prediction(text, lm, dialect="A", language="ami"):
    return {"language": language, "dialect": dialect, "text": text, "greedy": lm, "lm": lm}


@pytest.mark.parametrize("name", MODELS)
def test_card_covers_every_language_corpus_and_companion(name):
    cells = [cell(language=code, corpus=corpus) for code in LANGUAGES for corpus in ("ALL", *CORPORA)]
    metrics = {"macro_language_greedy_cer": 12.0, "macro_language_greedy_wer": 34.0,
               "macro_language_lm_cer": 11.0, "macro_language_lm_wer": 25.0, "cells": cells,
               "dialects": [cell(language="tay", dialect="Sekolik")], "new_sentences": cell(share=57.0)}
    report = {"hours": {"train": 548.2}, "vocab_size": 39,
              "hours_by_language": {c: {"train": 30, "dev": 2, "test": 4, "train_ePark": 20} for c in LANGUAGES}}
    config = {"base_model": "facebook/base", "max_steps": 50000, "learning_rate": 5e-5, "warmup_steps": 2000,
              "batch_seconds": 240, "grad_accum": 2, "language_temperature": 0.5}
    lm_summary = {"languages": {c: {"words": 10} for c in LANGUAGES}}
    release = {"run": "run", "formosanbank_commit": "abc", "splits_sha256": "def", "toolkit_commit": "123"}
    repo_id = MODELS[name][0]
    card = render_card(repo_id, config, metrics, report, lm_summary, release)
    assert card.startswith("---\nlicense: cc-by-nc-sa-4.0")
    assert f"# {repo_id.split('/')[1]}\n" in card
    assert card.count("**this model**") == 1
    for other, _ in MODELS.values():
        assert other == repo_id or f"https://huggingface.co/{other})" in card
    for code, language in LANGUAGES.items():
        assert f"| {language} (`{code}`) | 5 | 11.00 | 25.00 | 12.00 | 34.00 |" in card
        assert f"| {language} | ePark textbook readings | 5 |" in card
    assert "| Atayal | Sekolik | 5 |" in card
    assert "| ePark textbook readings | read | 300 |" in card


def test_dialect_scores_skip_unlabelled_clips_and_single_dialect_languages():
    rows = [prediction("a b", "a b", "North"), prediction("a b", "a c", "South"), prediction("a b", "", "unknown"),
            prediction("a b", "a b", "Only", "tsu")]
    cells = {(c["language"], c["dialect"]): c["lm"]["wer"] for c in dialect_scores(rows)}
    assert cells == {("ami", "North"): 0.0, ("ami", "South"): 50.0}


def test_new_sentence_scores_leave_out_near_copies_of_training_text():
    rows = [prediction("maolah kako to wawa", "maolah kako to wawa"), prediction("xyz qrs", "xyz qrt")]
    result = new_sentence_scores(rows, {"ami": {"maolah kako to wawas"}})
    assert result["share"] == 50.0
    assert result["lm"] == {"cer": 14.29, "wer": 50.0, "utterances": 1}
