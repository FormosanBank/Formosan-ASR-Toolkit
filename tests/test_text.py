from formosan_asr.text import build_vocab, covered, normalize, rejection_reason


def test_normalize_unifies_apostrophes_and_strips_punctuation():
    assert normalize("Pitu’ su kaal, la!", "xsy") == "pitu' su kaal la"
    assert normalize("ʼesi marivuraʼʉ.", "xnb") == "'esi marivura'ʉ"


def test_normalize_keeps_kavalan_uppercase_r_only():
    assert normalize("RaRiw Tu", "ckv") == "RaRiw tu"
    assert normalize("RaRiw Tu", "ami") == "rariw tu"


def test_normalize_strips_edge_marks_but_keeps_inner_ones():
    assert normalize("-capacapangʉ", "sxr") == "capacapangʉ"
    assert normalize("ma-ka^a:", "tsu") == "ma-ka^a"


def test_fullwidth_letters_become_ascii():
    assert normalize("ＡＢＣ", "ami") == "abc"


def test_rejection_reasons():
    assert rejection_reason("na 3 tamdaw", normalize("na 3 tamdaw", "ami")) == "digits"
    assert rejection_reason("我 kako", normalize("我 kako", "ami")) == "han_characters"
    assert rejection_reason("...", normalize("...", "ami")) == "empty_text"
    assert rejection_reason("kako", "kako") is None


def test_vocab_drops_rare_characters_and_reserves_specials():
    vocab, counts = build_vocab(["aab", "ab", "ac"], min_count=2)
    assert list(vocab)[:3] == ["[PAD]", "[UNK]", "|"]
    assert "c" not in vocab and {"a", "b"} <= set(vocab)
    assert counts["c"] == 1
    assert covered("ab ba", vocab) and not covered("ac", vocab)
