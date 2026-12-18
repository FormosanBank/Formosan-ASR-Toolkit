"""FormosanBank speech recognition demo: one CTC model for 15 languages, with per-language LMs."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import soxr
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, AutoModelForCTC, Wav2Vec2CTCTokenizer

REPO = os.environ.get("MODEL_DIR", "FormosanBank/formosan-asr")
SAMPLE_RATE = 16_000
CHUNK_SECONDS, STRIDE_SECONDS = 20.0, 2.0
MAX_SECONDS = 300
BEAM_WIDTH = 32

LANGUAGES = {
    "Amis": "ami", "Atayal": "tay", "Bunun": "bnn", "Kanakanavu": "xnb", "Kavalan": "ckv", "Paiwan": "pwn",
    "Puyuma": "pyu", "Rukai": "dru", "Saaroa": "sxr", "Saisiyat": "xsy", "Sakizaya": "szy",
    "Seediq / Truku": "trv", "Thao": "ssf", "Tsou": "tsu", "Yami / Tao": "tao",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count() or 2)
model = AutoModelForCTC.from_pretrained(REPO).to(DEVICE).eval()
features = AutoFeatureExtractor.from_pretrained(REPO)
tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(REPO)
_vocab = sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1])
LABELS = ["" if t == tokenizer.pad_token else " " if t == "|" else "⁇" if t == tokenizer.unk_token else t
          for t, _ in _vocab]


def repo_file(name: str) -> str:
    local = Path(REPO) / name
    return str(local) if local.exists() else hf_hub_download(REPO, name)


LM_PARAMS = json.loads(Path(repo_file("lm/params.json")).read_text())
_decoders: dict = {}
_lock = threading.Lock()


def decoder_for(code: str):
    from pyctcdecode import build_ctcdecoder

    with _lock:
        if code not in _decoders:
            params = LM_PARAMS[code]
            _decoders[code] = build_ctcdecoder(LABELS, kenlm_model_path=repo_file(f"lm/{code}.arpa"),
                                               alpha=params["alpha"], beta=params["beta"])
        return _decoders[code]


def log_probs(audio: np.ndarray) -> np.ndarray:
    """CTC log-probabilities for audio of any length: 20 s windows that overlap by 2 s on each side."""
    chunk, stride = int(CHUNK_SECONDS * SAMPLE_RATE), int(STRIDE_SECONDS * SAMPLE_RATE)
    pieces, start = [], 0
    while True:
        lo, hi = max(0, start - stride), min(len(audio), start + chunk + stride)
        inputs = features(audio[lo:hi], sampling_rate=SAMPLE_RATE, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            lp = torch.log_softmax(model(**inputs).logits[0].float(), -1).cpu().numpy()
        frames_per_sample = len(lp) / (hi - lo)
        keep_from = round((start - lo) * frames_per_sample)
        keep_to = round((min(start + chunk, len(audio)) - lo) * frames_per_sample)
        pieces.append(lp[keep_from:keep_to])
        start += chunk
        if start >= len(audio):
            return np.concatenate(pieces)


def transcribe(recording, language: str, use_lm: bool):
    if recording is None:
        raise gr.Error("Record or upload some audio first.")
    rate, audio = recording
    audio = audio.astype(np.float32)
    if np.issubdtype(recording[1].dtype, np.integer):
        audio /= np.iinfo(recording[1].dtype).max
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = soxr.resample(audio, rate, SAMPLE_RATE)
    if len(audio) < SAMPLE_RATE // 4:
        raise gr.Error("The audio is too short.")
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        raise gr.Error(f"Please use clips under {MAX_SECONDS // 60} minutes.")
    lp = log_probs(audio)
    code = LANGUAGES[language]
    if use_lm and code in LM_PARAMS:
        return decoder_for(code).decode(lp, beam_width=BEAM_WIDTH).strip()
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
        "4-gram language model per language. Scores by language and corpus are on the "
        "[model card](https://huggingface.co/FormosanBank/formosan-asr). "
        "Transcripts are lowercase without punctuation. It does best on clear read speech and makes more "
        "mistakes on conversation and noisy audio. Licensed CC BY-NC-SA 4.0."
    )
    run.click(transcribe, [audio, language, use_lm], text, concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
