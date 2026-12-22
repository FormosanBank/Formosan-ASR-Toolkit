import json

import pytest

from formosan_asr.sources import audio_path, extra_utterances, formosanbank_utterances, name_shard

XML = """<?xml version='1.0' encoding='UTF-8'?>
<TEXT id="t" xml:lang="ami" dialect="Coastal" copyright="CC BY-NC-SA 4.0" audio="diarized">
  <S id="0">
    <FORM kindOf="original">Orig.</FORM><FORM kindOf="standard">Tayni kako.</FORM>
    <AUDIO file="lesson_1.wav" url="https://web.klokah.tw/text/sound//2925/40847.mp3" start="0" end="2.5"/>
    <W id="w0"><FORM>tayni</FORM><AUDIO file="word_1.wav" url="https://web.klokah.tw/text/sound//2925/9.mp3"/></W>
  </S>
  <S id="1"><FORM kindOf="standard">no audio here</FORM></S>
  <S id="2"><AUDIO file="untranscribed.wav"/></S>
</TEXT>"""


def write_repo(tmp_path, datasets):
    (tmp_path / "audio_sources.json").write_text(json.dumps({"datasets": datasets}))
    xml = tmp_path / "Corpora/ePark/XML/topic/Amis/Coastal_Amis.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text(XML, encoding="utf-8")
    return xml


def test_reads_sentence_and_word_audio_with_groups(tmp_path):
    dataset = {"corpus": "ePark", "path_mode": "xml_stem", "destination": "Corpora/ePark/Audio/topic",
               "xml_root": "Corpora/ePark/XML/topic"}
    write_repo(tmp_path, [dataset])
    rows = list(formosanbank_utterances(tmp_path))
    assert [r.text_raw for r in rows] == ["Tayni kako.", "tayni"]
    sentence, word = rows
    assert sentence.source_audio.endswith("Corpora/ePark/Audio/topic/Amis/Coastal_Amis/lesson_1.wav")
    assert sentence.group == word.group == "ePark:2925"
    assert (sentence.language, sentence.dialect, sentence.start, sentence.end) == ("ami", "Coastal", 0.0, 2.5)
    assert word.utt_id != sentence.utt_id and sentence.status == "ok"


def test_ilrdf_sharded_languages_use_formosanbank_shards(tmp_path):
    dataset = {"path_mode": "ilrdf", "destination": "D", "xml_root": "X", "sharded_languages": ["Bunun"]}
    xml = tmp_path / "X/Bunun/Bunun.xml"
    path = audio_path(dataset, tmp_path, xml, "Bunun_1.mp3")
    assert path == tmp_path / "D/Bunun/Bunun" / name_shard("Bunun_1.mp3") / "Bunun_1.mp3"


def test_duplicate_xml_roots_are_read_once(tmp_path):
    dataset = {"corpus": "ePark", "path_mode": "xml_stem", "destination": "Corpora/ePark/Audio/topic",
               "xml_root": "Corpora/ePark/XML/topic"}
    write_repo(tmp_path, [dataset, dict(dataset)])
    assert len(list(formosanbank_utterances(tmp_path))) == 2


def test_extra_utterances_read_private_rows_and_name_the_bad_line(tmp_path):
    row = {"utt_id": "f/1", "corpus": "Fieldwork", "language": "ami", "dialect": "Coastal", "license": "private",
           "xml": "", "element_id": "1", "source_audio": "/a.wav", "start": None, "end": None,
           "text_raw": "Tayni kako.", "group": "Fieldwork:1", "status": "ok"}
    path = tmp_path / "private.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert [u.corpus for u in extra_utterances([path])] == ["Fieldwork"]
    path.write_text(json.dumps(row) + "\n" + json.dumps({"utt_id": "f/2"}) + "\n")
    with pytest.raises(ValueError, match="private.jsonl:2"):
        list(extra_utterances([path]))
