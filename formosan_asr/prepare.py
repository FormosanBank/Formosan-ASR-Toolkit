"""Build the utterance manifest: one 16 kHz mono FLAC per utterance plus its metadata.

    python -m formosan_asr.prepare --formosanbank SOURCES/formosanbank --out DATA/v1 --workers 32

Source audio is never modified. Offsets in the XML are applied when they select
part of a longer file; clips that already match their offsets are used whole.
Rerunning reuses FLACs that already exist, so a dataset folder is tied to one
FormosanBank commit. ``--extra`` adds private utterances from JSON Lines files
with the fields of ``sources.Utterance``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from formosan_asr.sources import Utterance, extra_utterances, formosanbank_utterances

SAMPLE_RATE = 16_000
# A clip whose length is within this many seconds of its XML span is already cut.
CLIP_TOLERANCE = 0.25


def segment_bounds(file_seconds: float, start: float | None, end: float | None) -> tuple[float, float] | None:
    """The span to read from a file, or None when the offsets don't fit the file."""
    if start is None or end is None or end <= start:
        return 0.0, file_seconds
    if abs((end - start) - file_seconds) <= CLIP_TOLERANCE:
        return 0.0, file_seconds
    if end <= file_seconds + CLIP_TOLERANCE:
        return start, min(end, file_seconds)
    return None


def load_16k(path: str, start: float | None, end: float | None) -> np.ndarray:
    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        return load_16k_ffmpeg(path, start, end)
    bounds = segment_bounds(info.duration, start, end)
    if bounds is None:
        raise ValueError(f"offsets {start}-{end} don't fit a {info.duration:.2f}s file")
    first, last = (round(t * info.samplerate) for t in bounds)
    audio, rate = sf.read(path, start=first, stop=last, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = soxr.resample(audio, rate, SAMPLE_RATE)
    return audio.astype(np.float32)


def load_16k_ffmpeg(path: str, start: float | None, end: float | None) -> np.ndarray:
    """Formats libsndfile can't read (ILRDF has webm and mp4 clips), decoded whole by ffmpeg."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    audio = np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, dtype=np.float32)
    bounds = segment_bounds(len(audio) / SAMPLE_RATE, start, end)
    if bounds is None:
        raise ValueError(f"offsets {start}-{end} don't fit a {len(audio) / SAMPLE_RATE:.2f}s file")
    first, last = (round(t * SAMPLE_RATE) for t in bounds)
    return audio[first:last].copy()


def output_path(out: Path, utt: Utterance) -> Path:
    key = hashlib.sha1(utt.utt_id.encode("utf-8")).hexdigest()
    return out / "audio_16k" / utt.language / key[:2] / f"{key}.flac"


def process(args: tuple[Utterance, Path]) -> dict:
    utt, out = args
    row = asdict(utt)
    target = output_path(out, utt)
    try:
        if target.is_file():
            audio, _ = sf.read(target, dtype="int16")
        else:
            audio = np.clip(load_16k(utt.source_audio, utt.start, utt.end) * 32767, -32768, 32767).astype(np.int16)
            target.parent.mkdir(parents=True, exist_ok=True)
            sf.write(target, audio, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        row.update(
            audio=str(target),
            duration=round(len(audio) / SAMPLE_RATE, 3),
            audio_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
            peak=int(np.abs(audio.astype(np.int32)).max()) if len(audio) else 0,
            error="",
        )
    except Exception as exc:  # noqa: BLE001 - a bad file is recorded in the manifest, not fatal
        row.update(audio="", duration=0.0, audio_sha256="", peak=0, error=f"{type(exc).__name__}: {exc}")
    return row


def check_same_sources(summary_path: Path, sources: dict) -> None:
    """Refuse to mix FLACs cut from different source versions in one dataset folder."""
    if not summary_path.exists():
        return
    built = json.loads(summary_path.read_text())
    if any(built.get(key, []) != value for key, value in sources.items()):
        raise SystemExit(f"{summary_path.parent} was built from other sources; use a new --version")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formosanbank", type=Path, required=True, help="FormosanBank checkout with audio downloaded")
    parser.add_argument("--out", type=Path, required=True, help="dataset version folder, e.g. .../data/v1")
    parser.add_argument("--extra", type=Path, action="append", default=[], help="JSON Lines of private utterances")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    commit = subprocess.run(["git", "-C", str(args.formosanbank), "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    extra = [{"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in args.extra]
    sources = {"formosanbank_head": commit, "extra_sources": extra}
    check_same_sources(args.out / "prepare_summary.json", sources)
    utterances = [*formosanbank_utterances(args.formosanbank), *extra_utterances(args.extra)]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.jsonl"
    errors = 0
    with ProcessPoolExecutor(args.workers) as pool, manifest.open("w", encoding="utf-8") as out:
        for i, row in enumerate(pool.map(process, ((u, args.out) for u in utterances), chunksize=256), 1):
            errors += bool(row["error"])
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 20_000 == 0:
                print(f"{i}/{len(utterances)} utterances, {errors} errors", flush=True)
    summary = {"utterances": len(utterances), "errors": errors, **sources}
    (args.out / "prepare_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
