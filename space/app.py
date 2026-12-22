"""FormosanBank speech recognition demo: one CTC model for 15 languages, with a language model for each."""
# ruff: noqa: I001  (spaces must be imported before torch)

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import spaces  # before torch: ZeroGPU patches CUDA at import
import gradio as gr
import numpy as np
import soxr
import torch
from huggingface_hub import hf_hub_download
from pyctcdecode import build_ctcdecoder
from transformers import AutoFeatureExtractor, AutoModelForCTC, Wav2Vec2CTCTokenizer

MODEL = os.environ.get("MODEL_DIR", "FormosanBank/w2v-bert-2.0-formosan-asr")
SAMPLE_RATE = 16_000
CHUNK_SECONDS, STRIDE_SECONDS = 20.0, 2.0
MAX_SECONDS = 300
BEAM_WIDTH = 32

LANGUAGES = {
    "Amis": "ami", "Atayal": "tay", "Bunun": "bnn", "Kanakanavu": "xnb", "Kavalan": "ckv", "Paiwan": "pwn",
    "Puyuma": "pyu", "Rukai": "dru", "Saaroa": "sxr", "Saisiyat": "xsy", "Sakizaya": "szy",
    "Seediq / Truku": "trv", "Thao": "ssf", "Tsou": "tsu", "Yami / Tao": "tao",
}

# Recognition runs on the Space's CPU. On ZeroGPU every GPU call counts against the caller's
# daily quota, and visitors who are not logged in to Hugging Face get only a few runs a day,
# so the model never touches the GPU. ZeroGPU still requires one decorated function.
model = AutoModelForCTC.from_pretrained(MODEL).eval()
features = AutoFeatureExtractor.from_pretrained(MODEL)
tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(MODEL)
_special = {tokenizer.pad_token: "", tokenizer.unk_token: "⁇", "|": " "}
LABELS = [_special.get(token, token) for token, _ in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1])]


@spaces.GPU(duration=1)
def _zerogpu_placeholder() -> None:
    """Never called; ZeroGPU Spaces must define at least one GPU function."""


def model_file(name: str) -> str:
    local = Path(MODEL) / name
    return str(local) if local.exists() else hf_hub_download(MODEL, name)


LM_PARAMS = json.loads(Path(model_file("lm/params.json")).read_text())
_decoders: dict = {}
_lock = threading.Lock()


def decoder_for(code: str):
    with _lock:
        if code not in _decoders:
            params = LM_PARAMS[code]
            _decoders[code] = build_ctcdecoder(LABELS, kenlm_model_path=model_file(f"lm/{code}.arpa"),
                                               alpha=params["alpha"], beta=params["beta"])
        return _decoders[code]


def log_probs(audio: np.ndarray) -> np.ndarray:
    """CTC log-probabilities for audio of any length: 20 s windows that overlap by 2 s on each side."""
    chunk, stride = int(CHUNK_SECONDS * SAMPLE_RATE), int(STRIDE_SECONDS * SAMPLE_RATE)
    pieces, start = [], 0
    while True:
        lo, hi = max(0, start - stride), min(len(audio), start + chunk + stride)
        inputs = features(audio[lo:hi], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            lp = torch.log_softmax(model(**inputs).logits[0].float(), -1).numpy()
        frames_per_sample = len(lp) / (hi - lo)
        keep_from = round((start - lo) * frames_per_sample)
        keep_to = round((min(start + chunk, len(audio)) - lo) * frames_per_sample)
        pieces.append(lp[keep_from:keep_to])
        start += chunk
        if start >= len(audio):
            return np.concatenate(pieces)


def transcribe(audio: tuple[int, np.ndarray] | None, language: str, use_lm: bool = True) -> str:
    """Transcribe speech in a Formosan language. Returns lowercase text without punctuation.

    Args:
        audio: A recording of at most 5 minutes.
        language: The language spoken, e.g. "Amis".
        use_lm: Decode with that language's word model, which makes fewer word errors.
    """
    if audio is None:
        raise gr.Error("Record or upload some audio first.")
    if language not in LANGUAGES:
        raise gr.Error(f"Unknown language: {language}")
    rate, samples = audio
    scale = np.iinfo(samples.dtype).max if np.issubdtype(samples.dtype, np.integer) else 1
    samples = samples.astype(np.float32) / scale
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if len(samples) > MAX_SECONDS * rate:
        raise gr.Error(f"Please use clips under {MAX_SECONDS // 60} minutes.")
    if len(samples) < rate // 4:
        raise gr.Error("The audio is too short.")
    if rate != SAMPLE_RATE:
        samples = soxr.resample(samples, rate, SAMPLE_RATE)
    lp = log_probs(samples)
    if use_lm:
        return decoder_for(LANGUAGES[language]).decode(lp, beam_width=BEAM_WIDTH).strip()
    return tokenizer.decode(lp.argmax(-1).tolist()).strip()


CSS = """
.gradio-container {max-width: 900px !important; margin: auto}
#title h1 {font-size: 2rem; margin-bottom: .2rem}
#title p {color: var(--body-text-color-subdued); margin-top: 0}
footer {display: none !important}
"""
THEME = gr.themes.Soft(primary_hue="emerald", neutral_hue="stone",
                       font=[gr.themes.GoogleFont("Noto Sans"), "sans-serif"])

with gr.Blocks(title="Formosan Speech Recognition", theme=THEME, css=CSS) as demo:
    gr.Markdown(
        "# Formosan Speech Recognition\n"
        "Transcribe speech in 15 Formosan languages. A research model from "
        "[FormosanBank](https://huggingface.co/FormosanBank); transcripts are drafts.",
        elem_id="title",
    )
    with gr.Row():
        language = gr.Dropdown(list(LANGUAGES), value="Amis", label="Language", scale=2)
        use_lm = gr.Checkbox(value=True, label="Use the language model (more accurate words, a little slower)",
                             scale=3)
    audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speech")
    run = gr.Button("Transcribe", variant="primary")
    text = gr.Textbox(lines=4, label="Transcript", show_copy_button=True)
    gr.Markdown(
        "**About.** One model fine-tuned on FormosanBank's transcribed audio for all 15 languages, plus a word "
        "4-gram language model for each language. Scores by language, corpus and dialect are on the "
        f"[model card](https://huggingface.co/{MODEL}). "
        "Transcripts are lowercase without punctuation. It does best on clear read speech and makes more "
        "mistakes on conversation and noisy audio. Licensed CC BY-NC-SA 4.0."
    )
    run.click(transcribe, [audio, language, use_lm], text, concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=32).launch()
