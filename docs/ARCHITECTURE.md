# Architecture

## Data

`build_data.sh` runs four steps. Each writes into `data/<version>/`.

| Step | Module | Output |
|---|---|---|
| Fetch | FormosanBank's `QC/utilities/download_audio.py` | `sources/formosanbank/` with audio at pinned Hugging Face revisions |
| Cut | `formosan_asr/sources.py`, `prepare.py` | `audio_16k/`, `manifest.jsonl`, `prepare_summary.json` |
| Split | `formosan_asr/text.py`, `splits.py` | `splits/{train,dev,test,excluded}.jsonl`, `vocab.json`, `report.json` |
| Language models | `formosan_asr/lm.py` | `lm/<language>.arpa`, `summary.json` |

A dataset folder is tied to one FormosanBank commit. Building the same version from another commit fails; use a new
`--version`.

### Text

Transcripts come from FormosanBank's `standard` tier, or `original` when there is none. They are lowercased, stripped
of punctuation, and use one apostrophe. Kavalan keeps uppercase `R`, a separate sound in its spelling. Transcripts
with digits, Chinese characters or unexpected symbols are left out, because removing the characters would leave words
in the audio that the text no longer has.

### Splits

- Every language and corpus is split about 85/5/10 into train, dev and test, so each language is tested on every
  corpus it trains on.
- Clips from one recording or lesson stay in the same split.
- No dev or test sentence appears word for word in training for that language.
- Clips under 2 seconds or of one word train only.
- `excluded.jsonl` keeps every dropped clip with its reason.

Known limits:

- FormosanBank does not record speakers, so test voices may also be in training.
- About 4 in 10 test sentences have a similar sentence in training (70 or more out of 100 by edit similarity). The
  model card reports scores on the rest separately.

### Left out for now

- Wilang Yutas videos (Atayal): the transcripts skip words that are spoken.
- Clips over 30 seconds, mostly from the NTU Formosan Corpus: they need cutting first.

## Model

One CTC model is trained on all languages with one shared character set. Summer 2026 experiments found that pooled
models matched or beat separate models per language. Batches draw languages by hours to the power 0.5, so small
languages are seen more often. The checkpoint with the lowest dev character error rate, averaged over languages, is
kept.

Each language also has a word 4-gram language model from FormosanBank text, with dev and test sentences removed. Its
weights are tuned on dev for word error rate.

| Config | Base model | Test CER / WER with LM | Released as |
|---|---|---:|---|
| `w2v-bert-2.0.json` | w2v-BERT 2.0 | 4.09 / 16.18 | [w2v-bert-2.0-formosan-asr](https://huggingface.co/FormosanBank/w2v-bert-2.0-formosan-asr) |
| `mms-1b-all.json` | MMS 1B | 4.22 / 16.73 | [mms-1b-formosan-asr](https://huggingface.co/FormosanBank/mms-1b-formosan-asr) |

## Next

1. Cut the long NTU recordings with the released model and add them. Conversation is the weakest area.
2. Realign the Wilang Yutas transcripts and add the clips that fit.
3. Improve the weakest dialects (Maolin Rukai, Kaqun and Zhuoqun Bunun).
4. Try omniASR CTC 1B as a base. Its checkpoints need fairseq2.
