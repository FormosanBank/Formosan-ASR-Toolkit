# Data Policy

This repository tracks code, small configs, documentation and tests. It never tracks audio,
transcripts, language models or credentials, even when they are public elsewhere.

## Public data

`build_data.sh` uses only [FormosanBank](https://github.com/FormosanBank/FormosanBank) and the public audio
datasets that its `audio_sources.json` pins on [Hugging Face](https://huggingface.co/FormosanBank). Anyone can
rebuild it. Dataset `v1` is public only, and so are the released models trained on it.

Each corpus keeps its own license. ePark is CC BY-NC-SA 4.0, so models trained on it are released under
CC BY-NC-SA 4.0.

## Private data

Audio that can't be shared is added at build time and stays outside the repository:

```bash
./build_data.sh --root /data/formosan_asr --skip-fetch --version v1_private \
  --extra /secure/recordings.jsonl
```

Each line of the file describes one utterance:

```json
{"utt_id": "fieldwork/0001", "corpus": "Fieldwork", "language": "ami", "dialect": "Coastal", "license": "private",
 "xml": "", "element_id": "0001", "source_audio": "/secure/audio/0001.wav", "start": null, "end": null,
 "text_raw": "Tayni kako.", "group": "Fieldwork:0001", "status": "ok"}
```

- `group` keeps clips from one recording in the same split.
- `corpus` should be a new name. Each corpus is split on its own, so the public corpora keep the same test
  recordings and scores stay comparable with `v1`.
- Private text is never added to the language models.
- `formosan_asr.publish` refuses a model trained on a dataset with private utterances.

## Never commit

- `.env` files, tokens, passwords or keys;
- audio, transcripts, manifests or splits;
- names, paths or counts of private collections;
- checkpoints, predictions or cluster logs;
- personal or cluster paths. Those go in `slurm/site.env`, which git ignores.

Run `python scripts/check_public_release.py` before pushing. CI runs it too.
