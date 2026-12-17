from formosan_asr.splits import make_splits


def row(i, text, group, corpus="ePark", language="ami", duration=4.0, sha=None):
    return {"utt_id": f"u{i}", "language": language, "corpus": corpus, "group": group, "text_raw": text,
            "duration": duration, "audio_sha256": sha or f"h{i}", "status": "ok", "error": "", "peak": 9000}


def word(n):
    return "".join("abcdefghij"[int(d)] for d in str(n))


def corpus(n_groups=200, per_group=5):
    rows = []
    for g in range(n_groups):
        for k in range(per_group):
            rows.append(row(len(rows), f"kako {word(g)} {word(k)}", f"g{g}"))
    return rows


def test_groups_stay_in_one_split_and_eval_text_never_appears_in_train():
    rows = corpus()
    rows.append(row(99_999, rows[0]["text_raw"], "other"))  # same sentence, different recording
    splits, excluded = make_splits(rows, "seed")
    groups = {s: {r["group"] for r in splits[s]} for s in splits}
    assert not (groups["train"] & groups["test"]) and not (groups["dev"] & groups["test"])
    for language_text in {(r["language"], r["text"]) for r in splits["test"] + splits["dev"]}:
        assert language_text not in {(r["language"], r["text"]) for r in splits["train"]}
    assert splits["test"] and splits["dev"]


def test_eval_shares_follow_85_5_10_and_oversized_groups_train():
    rows = corpus(n_groups=400)
    rows += [row(10**6 + k, f"wawa {word(k)} kako", "huge") for k in range(800)]  # 40% of the cell
    splits, _ = make_splits(rows, "seed")
    total = sum(r["duration"] for r in rows)
    share = {s: sum(r["duration"] for r in splits[s]) / total for s in splits}
    assert 0.09 <= share["test"] <= 0.125 and 0.045 <= share["dev"] <= 0.0625
    assert "huge" in {r["group"] for r in splits["train"]}

def test_short_and_single_word_clips_never_reach_eval():
    rows = corpus()
    rows += [row(10**6 + i, "tayni", f"g{i}", duration=1.0) for i in range(200)]
    splits, excluded = make_splits(rows, "seed")
    assert all(" " in r["text"] and r["duration"] >= 2.0 for r in splits["test"] + splits["dev"])


def test_quality_filters_record_reasons():
    rows = [row(1, "na 3", "a"), row(2, "kako", "b", duration=0.1), row(3, "kako tayni", "c", duration=40.0),
            row(4, "a" * 200, "d", duration=2.0), row(5, "kako tayni", "e", sha="same"),
            row(6, "kako wawa", "f", sha="same")]
    _, excluded = make_splits(rows, "seed")
    reasons = {r["utt_id"]: r["reason"] for r in excluded}
    assert reasons["u1"] == "digits" and reasons["u2"] == "too_short" and reasons["u3"] == "too_long"
    assert reasons["u4"] == "text_too_long_for_audio"
    assert reasons["u5"] == reasons["u6"] == "duplicate_audio_conflicting_text"
