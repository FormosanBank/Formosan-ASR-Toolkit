"""Read transcribed utterances from a FormosanBank checkout with its public audio downloaded.

Audio locations follow FormosanBank's own contract in ``audio_sources.json`` (the
``path_mode`` of each Hugging Face dataset). Every sentence- or word-level
``<AUDIO>`` with a transcript becomes one utterance record.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

# Corpora kept out of training until their transcripts are repaired (see docs/ARCHITECTURE.md).
QUARANTINED = {
    "WilangYutasVideos": "transcripts leave out words the speaker said",
}
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
TEXT_LEVEL_AUDIO_VALUES = {"", "diarized", "segmented"}


@dataclass(frozen=True)
class Utterance:
    utt_id: str
    corpus: str
    language: str
    dialect: str
    license: str
    xml: str
    element_id: str
    source_audio: str
    start: float | None
    end: float | None
    text_raw: str
    group: str
    status: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def name_shard(filename: str) -> str:
    """FormosanBank's shard folder for large ILRDF languages (first hex digit of the name's SHA-256)."""
    return hashlib.sha256(filename.encode("utf-8")).hexdigest()[0]


def audio_path(dataset: dict, repo: Path, xml_path: Path, filename: str) -> Path:
    """Where FormosanBank's downloader puts the file an ``<AUDIO file=...>`` names."""
    xml_root = repo / dataset["xml_root"]
    relative = xml_path.relative_to(xml_root)
    mode = dataset["path_mode"]
    if mode == "root_file":
        path = Path(filename)
    elif mode == "language_file":
        path = Path(relative.parts[0]) / filename
    elif mode == "xml_stem":
        path = relative.parent / xml_path.stem / filename
    elif mode == "ilrdf":
        path = relative.parent / xml_path.stem
        if relative.parts[0] in set(dataset.get("sharded_languages", [])):
            path /= name_shard(filename)
        path /= filename
    elif mode == "ntu_paiwan_sources":
        # FormosanBank's post-download step cuts each sentence clip next to its source recording.
        path = relative.parent / filename
    else:
        raise ValueError(f"unknown path_mode {mode!r}")
    return repo / dataset["destination"] / path


def transcript(element: ET.Element) -> str:
    """The element's own standard FORM, falling back to the original or an untyped FORM."""
    forms = {f.get("kindOf", ""): (f.text or "").strip() for f in element.findall("FORM")}
    return forms.get("standard") or forms.get("original") or forms.get("", "")


def recording_group(corpus: str, root: ET.Element, xml_rel: str, audio: ET.Element) -> str:
    """Key for utterances cut from the same recording or lesson; splits keep a group together."""
    text_audio = (root.get("audio") or "").strip()
    if text_audio not in TEXT_LEVEL_AUDIO_VALUES:
        return f"{corpus}:{text_audio}"
    url = audio.get("url") or ""
    if corpus == "ePark" and url:
        # https://web.klokah.tw/text/sound//2925/40847.mp3 -> the lesson text 2925
        parts = [p for p in urlparse(url).path.split("/") if p]
        if len(parts) >= 2:
            return f"ePark:{parts[-2]}"
    if url:
        return f"{corpus}:{url}"
    return f"{corpus}:{xml_rel}:{audio.get('file', '')}"


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def dataset_utterances(dataset: dict, repo: Path) -> Iterator[Utterance]:
    corpus = dataset["corpus"]
    xml_root = repo / dataset["xml_root"]
    status = "quarantined" if corpus in QUARANTINED else "ok"
    for xml_path in sorted(xml_root.rglob("*.xml")):
        root = ET.parse(xml_path).getroot()
        xml_rel = xml_path.relative_to(repo).as_posix()
        language = root.get(XML_LANG) or ""
        for element in root.iter():
            if element.tag not in ("S", "W"):
                continue
            audio = element.find("AUDIO")
            filename = audio.get("file") if audio is not None else None
            if audio is None or not filename:
                continue
            text = transcript(element)
            if not text:
                continue
            element_id = element.get("id", "")
            if element.tag == "W":
                element_id = f"{element_id}/w:{filename}"
            yield Utterance(
                utt_id=f"{xml_rel}#{element_id}",
                corpus=corpus,
                language=language,
                dialect=root.get("dialect") or "unknown",
                license=root.get("copyright") or "",
                xml=xml_rel,
                element_id=element_id,
                source_audio=str(audio_path(dataset, repo, xml_path, filename)),
                start=_float(audio.get("start")),
                end=_float(audio.get("end")),
                text_raw=text,
                group=recording_group(corpus, root, xml_rel, audio),
                status=status,
            )


def formosanbank_utterances(repo: Path) -> Iterator[Utterance]:
    """All transcribed utterances of every canonical audio dataset, each utterance once."""
    manifest = json.loads((repo / "audio_sources.json").read_text(encoding="utf-8"))
    seen: set[tuple[str, str]] = set()
    for dataset in manifest["datasets"]:
        if dataset.get("path_mode") == "explicit" or not dataset.get("xml_root"):
            continue
        # NTU Paiwan ASR is two Hugging Face datasets over one XML tree.
        key = (dataset["corpus"], dataset["xml_root"])
        if key in seen:
            continue
        seen.add(key)
        yield from dataset_utterances(dataset, repo)


def extra_utterances(paths: list[Path]) -> Iterator[Utterance]:
    """Private utterances listed in JSON Lines files, one ``Utterance`` per line."""
    for path in paths:
        with path.open(encoding="utf-8") as rows:
            for number, line in enumerate(rows, 1):
                try:
                    yield Utterance(**json.loads(line))
                except TypeError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
