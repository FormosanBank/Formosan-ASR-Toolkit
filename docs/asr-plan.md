# Formosan ASR plan

Written 2026-12-17 from an audit of Andromeda, Hugging Face and the FormosanBank repo. Status on 2026-12-17: approved and built. See "What was built" at the end; the sections before it are the original audit and plan.

## Audio we have (verified)
- Public FormosanBank audio on Hugging Face (licensed, versioned, dialect-labeled): 724 h transcribed. ePark has 476 h (CC BY-NC-SA), ILRDF dictionaries 206 h, the NTU Formosan Corpus 21 h, NTU Paiwan ASR 13 h, Wilang Yutas videos 7 h, Yedda Palemeq 1 h.
- Public untranscribed audio: 44 h (Tang Taroko 21 h, Whitehorn 13 h, Tousvusvutu Kita 9 h, Wild-Lehmann 0.5 h).
- Transcribed hours by language: Rukai 85, Atayal 81, Seediq+Taroko 71, Paiwan 68, Bunun 67, Amis 63, Puyuma 63, Yami 38, Kanakanavu 35, Kavalan 29, Sakizaya 27, Saisiyat 26, Tsou 24, Saaroa 24, Thao 23.
- Private audio on Andromeda:
  - Bible audio, 127 h: Amis, Rukai, Tsou, one reader each, rights unclear.
  - ILRDF YouTube colloquial videos, 95 h: subtitle-timed, quarantined in July.
  - Collart-Zeitoun Paiwan, 0.35 h.
- These Andromeda folders are copies, not extra data:
  - `hunter_formosan_audio` (102 GB) is Eric's `Formosan` folder (139 GB) plus newer ILRDF and NTU files.
  - `Official_Formo` (201 GB) is Eric's June 2025 FormosanBank snapshot.
  - `hunter_formosan_audio_tacl` (121 GB) holds derived 16 kHz audio and Whisper packs.
  - All three are older and smaller than today's public data. For example, the summer runs had 151 h of ILRDF; today there are 206 h.
- No corpus has speaker IDs. ePark has dialect labels and source-recording IDs that can be used to group splits.
- "Josh's new audio" is read here as the datasets added to FormosanBank since June (NTU Paiwan Y2, Tousvusvutu Kita, Wild-Lehmann, Tang, Whitehorn). Not confirmed.

## What the summer (TACL) runs show (verified from saved predictions)
- Setup: 616 h in 81 language-corpus cells. Models were XLS-R 53, Whisper small and MMS-300M, trained per language, pooled, pan-Formosan, and with continued pretraining.
- Results: XLS-R and Whisper small scored about the same, and both beat MMS-300M. The pan-Formosan and continued-pretraining variants gained only 1 to 2 WER points.
- The cells near 70% WER have three different causes:
  - Paiwan YouTube (74% WER, 33% CER): the subtitle text doesn't match the clip audio. Exclude it.
  - Atayal Wilang Yutas (72% WER, 37% CER): spontaneous speech, and the transcripts leave out words the speaker said. Quarantine it.
  - NTU, in 9 languages (35 to 75% WER, 6 to 39% CER): the transcripts are right. The speech is spontaneous, there are only 1 to 2 h per language, and the transcripts split words and mark glottal stops differently from the other corpora. Keep it.
- The good scores are inflated:
  - 29 to 41% of ePark test sentences appear word for word in training, read in a different recording.
  - Bible test sets are a single reader reading verses.
- The August Hugging Face models:
  - They were trained on YouTube, and the Amis and Rukai models also on Bible.
  - Their test splits had the text overlap above.
  - They are labeled CC BY 4.0, but ePark audio is CC BY-NC-SA. That needs fixing.

## What to include or exclude
- Exclude from supervised training:
  - YouTube, both versions.
  - Bible, because of unclear rights and a single reader. A private comparison run is fine.
  - Any clip that fails an alignment check.
- Quarantine until realigned with a good model: Wilang Yutas, and the 95 h of ILRDF YouTube. That YouTube audio is our largest pool of spontaneous speech.
- Keep: ePark, ILRDF dictionaries, NTU corpus, NTU Paiwan ASR, Yedda Palemeq. Use single-word clips (under 2 s, about 70 h) for training only, not testing.
- Use about 140 h of untranscribed audio for continued pretraining only.

## Folder layout (one source of truth)
- Shared root: `/projects/prudlab/formosan_asr/`
  - `sources/formosanbank/`: FormosanBank checkout with its audio, downloaded by FormosanBank's own downloader at the revisions pinned in `audio_sources.json`. Read-only.
  - `sources/private/{bible,collart_zeitoun,xuan,ilrdf_youtube}/`: private audio moved out of the old trees. Read-only.
  - `data/v1/`: `audio_16k/` (16 kHz mono FLAC), `manifest.jsonl` (one row per utterance, with the reason for any exclusion), `splits/`, `lm/` and `SHA256SUMS`.
  - `legacy/`: June and July audio admin notes.
- Code: the Formosan-ASR-Toolkit repo at `~/workspace/projects/asr/Formosan-ASR-Toolkit`. Runs and logs go in `/scratch/scheppat/projects/asr/`.
- Retired on 2026-12-17 (lists and log in `/scratch/scheppat/archive/cleanup_manifests/20261217_mt_asr_reorg/`):
  - TACL and EMNLP model weights; results and predictions were kept, along with the pan-Formosan TACL weights.
  - Old copies of public audio in `hunter_formosan_audio*`. `ePark3` and `ILRDF` hold Eric's files, so they were left alone.
  - The YouTube derived audio. Code and reports were moved to `/scratch/scheppat/projects/legacy/youtube_2026_07/`.
  - Intermediate NLLB and fairseq checkpoints; the final checkpoint of each run was kept.

## Manifest and split rules
- Text: start from FormosanBank's standardized FORM text. Apply Unicode NFC, lowercase, use one apostrophe and glottal-stop convention, and strip punctuation. Keep the raw text alongside.
- Splits, per language:
  - Group by source recording.
  - Stratify by dialect.
  - No test sentence may appear in any training corpus for that language.
- Test sets per language and domain: read textbook (ePark), dictionary sentences (ILRDF), and spontaneous speech (NTU, plus realigned YouTube later). Report CER first, then WER.
- Cleaning: after the first model, drop training clips with extreme alignment error, and log each one.

## Model architecture
- Train one pan-Formosan model, not 15 separate ones:
  - In the summer runs, pooled and pan-Formosan models matched or beat per-corpus models.
  - 2025 to 2026 low-resource studies favor large multilingual CTC encoders (MMS-1B, omniASR CTC 1B, w2v-BERT 2.0) over Whisper large-v3.
- Coverage:
  - Meta's omniASR (Apache 2.0) already covers 9 of our 15 languages. Amis and Yami have the most training data; Atayal, Truku, Paiwan, Bunun, Sakizaya and Rukai have 7 to 12 h each.
  - MMS-1B-all covers only Amis and Yami, and it is non-commercial.
- Plan:
  - Fine-tune omniASR CTC 1B into one pan-Formosan model, with language-balanced sampling and one shared character set. Move to 3B only if the bake-off shows a clear gain.
  - Add a 4-gram language model for each language, built from FormosanBank text with test sentences removed.
  - Fine-tune a separate model for a language only where it beats the shared model on validation.
- Bake-off first, on Amis, Paiwan and Saaroa with the new splits:
  - Fine-tune XLS-R 53 (the summer baseline), w2v-BERT 2.0, MMS-1B-all, omniASR CTC 1B, and Whisper large-v3-turbo.
  - Also score omniASR without fine-tuning.
- Stretch goals: omniASR LLM 7B with LoRA, and continued pretraining on the untranscribed audio.
- Meta's published omniASR CER for our languages (0.5 to 4.1% from the 7B model) is probably on read speech from its own training sources, so treat it as optimistic. The Amis figure matches our own Bible results.
- Unknown: how omniASR scores on our test sets. A zero-shot test on 3,366 clips (9 languages, Bible/ePark/ILRDF/NTU) was being set up on 2026-12-17.
- Unknown: whether omniASR or MMS saw our test audio in pretraining. A zero-shot test score far better than the validation score would suggest it.

## Infrastructure
- Scratch is at 740 GB of its 1 TB soft limit, mostly old ASR runs. It needs the cleanup above before any training. The lab share is at 4.5 of 10 TB, and the new tree needs about 100 GB.
- A 1B model fits on the L40S GPUs (48 GB), which are the most available. 3B and 7B need the single, heavily contested H200 node. The A100 80 GB nodes are down.
- Our scheduling priority will drop after the MT runs, so run the bake-off on L40S once MT training finishes.

## Roadmap
1. Get Hunter's approval on exclusions and folder retirement, and Eric's on his folders.
2. Download public FormosanBank audio at pinned revisions and move the private sources. Build the v1 manifest and splits, check that test text is disjoint from training, and write a report.
3. Run the 3-language bake-off and pick the base model.
4. Train the pan-Formosan model, add the language models, and fine-tune per language where it helps.
5. Realign YouTube and Wilang Yutas with the new model, add back the clips that pass, and retrain.
6. Compare against the August models and zero-shot omniASR on the new test sets. Analyze errors by language, domain and dialect.
7. Publish.

## Hugging Face
- `FormosanBank/formosan-asr` is the main release: the pan-Formosan model, with each language's language model in the same repo. Make per-language repos only where a separate fine-tune wins.
- Deprecate the 16 August repos: point them to the new model and fix their license.
- License: CC BY-NC-SA 4.0, because ePark requires share-alike.
- Model card: CER and WER per language and domain, how the test sets were built, training data with pinned revisions, and inference examples with and without the language model.
- Publish the manifests and splits (not audio) as a dataset so the results can be reproduced.

## What was built (2026-12-17)
- Model choice changed: omniASR checkpoints only load in fairseq2, so the first runs fine-tune MMS-1B-all (adapters dropped) and w2v-BERT 2.0 with CTC on all 15 languages. Those two runs are the bake-off. omniASR CTC 1B stays the next candidate.
- `data/v1` was built from FormosanBank 1ab2bb9d:
  - 559,422 utterances. 1,880 failed to decode, mostly ePark clips shorter than their XML offsets and 87 unreadable ILRDF mp3s.
  - After filtering, split 85/5/10 within every language and corpus: 548 h of training data, 29 h of dev and 57 h of test. Every corpus a language trains on is also in its dev and test.
  - Every language has 19 to 75 training hours and about 1 to 4 test hours.
  - The vocabulary has 39 symbols.
- The largest exclusions:
  - Clips over 30 s: 35 h, mostly NTU recordings. Segmenting them is future work.
  - Duplicate audio with conflicting text: 8 h.
  - Text containing digits: 7 h.
  - Sentences that also appear in eval: 6 h.
  - Wilang Yutas, quarantined: 4 h.
