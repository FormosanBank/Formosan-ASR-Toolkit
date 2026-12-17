"""Fine-tune a pretrained speech encoder with CTC on all Formosan languages at once.

    python -m formosan_asr.train --config configs/mms-1b-all.json --data DATA/v1 --out RUN_DIR

The run resumes from its latest checkpoint, so a long run can span several
Slurm jobs. Slurm sends SIGUSR1 shortly before the time limit (see
slurm/train.sl); the run then saves and exits, and the next job continues.
When ``max_steps`` is reached the best checkpoint by dev CER (averaged over
languages) is written to RUN_DIR/best.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoModelForCTC,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    set_seed,
)

from formosan_asr.data import BalancedBatchSampler, CTCCollator, UtteranceDataset, read_jsonl


class StopOnSignal(TrainerCallback):
    """Save and stop at the next step after SIGUSR1."""

    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGUSR1, self._request)

    def _request(self, signum, frame):
        self.requested = True

    def on_step_end(self, args, state, control, **kwargs):
        if self.requested:
            control.should_save = True
            control.should_training_stop = True


class BalancedTrainer(Trainer):
    def __init__(self, *args, train_sampler: BalancedBatchSampler, collator: CTCCollator, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_sampler = train_sampler
        self.collator = collator

    def get_train_dataloader(self):
        assert isinstance(self.train_dataset, UtteranceDataset)
        loader = torch.utils.data.DataLoader(
            self.train_dataset, batch_sampler=self.train_sampler, collate_fn=self.collator,
            num_workers=self.args.dataloader_num_workers, pin_memory=True,
            persistent_workers=self.args.dataloader_num_workers > 0,
        )
        return self.accelerator.prepare(loader)


def dev_subset(rows: list[dict], per_language: int) -> list[dict]:
    """A fixed sample of dev rows per language, shortest padding first."""
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_language[row["language"]].append(row)
    chosen = []
    for language in sorted(by_language):
        ranked = sorted(by_language[language], key=lambda r: hashlib.sha256(r["utt_id"].encode()).hexdigest())
        chosen.extend(ranked[:per_language])
    return sorted(chosen, key=lambda r: r["duration"])


def metrics_function(tokenizer, languages: list[str]):
    def compute(prediction) -> dict:
        # Trainer pads both arrays with -100 when it joins batches.
        pred_ids = np.where(prediction.predictions == -100, tokenizer.pad_token_id, prediction.predictions)
        label_ids = np.where(prediction.label_ids == -100, tokenizer.pad_token_id, prediction.label_ids)
        hyps = tokenizer.batch_decode(pred_ids)
        refs = tokenizer.batch_decode(label_ids, group_tokens=False)
        by_language: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
        for language, ref, hyp in zip(languages, refs, hyps, strict=True):
            by_language[language][0].append(ref)
            by_language[language][1].append(hyp or "-")
        cer = {lang: 100 * jiwer.cer(r, h) for lang, (r, h) in by_language.items()}
        wer = {lang: 100 * jiwer.wer(r, h) for lang, (r, h) in by_language.items()}
        result = {"cer": float(np.mean(list(cer.values()))), "wer": float(np.mean(list(wer.values())))}
        result.update({f"cer_{lang}": v for lang, v in cer.items()})
        return result

    return compute


def argmax_logits(logits, labels):
    return logits.argmax(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="dataset folder with splits/")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "best" / "config.json").exists():
        print(f"{args.out}/best exists; training is finished")
        return
    set_seed(cfg["seed"])

    splits = args.data / "splits"
    train_rows = read_jsonl(splits / "train.jsonl")
    dev_rows = dev_subset(read_jsonl(splits / "dev.jsonl"), cfg["dev_per_language"])
    tokenizer = Wav2Vec2CTCTokenizer(
        str(splits / "vocab.json"), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|",
        do_lower_case=False,
    )
    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg["base_model"])
    model = AutoModelForCTC.from_pretrained(
        cfg["base_model"],
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
        ignore_mismatched_sizes=True,
        **cfg.get("model_overrides", {}),
    )
    if cfg.get("freeze_feature_encoder") and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()

    seconds_per_step = cfg["batch_seconds"] * cfg["grad_accum"]
    sampler = BalancedBatchSampler(
        train_rows, cfg["batch_seconds"], cfg["max_batch_size"], cfg["language_temperature"],
        total_seconds=cfg["max_steps"] * seconds_per_step * 1.2, seed=cfg["seed"],
    )
    collator = CTCCollator(feature_extractor, tokenizer)
    training_args = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        per_device_eval_batch_size=cfg["eval_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["learning_rate"],
        warmup_steps=cfg["warmup_steps"],
        max_steps=cfg["max_steps"],
        lr_scheduler_type=cfg["lr_scheduler"],
        weight_decay=cfg["weight_decay"],
        bf16=True,
        gradient_checkpointing=cfg["gradient_checkpointing"],
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_steps=cfg["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        logging_steps=50,
        report_to=[],
        dataloader_num_workers=cfg["dataloader_workers"],
        remove_unused_columns=False,
        seed=cfg["seed"],
    )
    trainer = BalancedTrainer(
        model=model,
        args=training_args,
        train_dataset=UtteranceDataset(train_rows),
        eval_dataset=UtteranceDataset(dev_rows),
        data_collator=collator,
        compute_metrics=metrics_function(tokenizer, [r["language"] for r in dev_rows]),
        preprocess_logits_for_metrics=argmax_logits,
        callbacks=[StopOnSignal()],
        train_sampler=sampler,
        collator=collator,
    )
    checkpoints = sorted((args.out / "checkpoints").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=bool(checkpoints))
    if trainer.state.global_step < cfg["max_steps"]:
        print(f"stopped at step {trainer.state.global_step} of {cfg['max_steps']}; the next job resumes")
        return

    best = args.out / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    feature_extractor.save_pretrained(str(best))
    summary = {
        "config": cfg,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_dev_cer": trainer.state.best_metric,
        "steps": trainer.state.global_step,
        "train_utterances": len(train_rows),
        "train_hours": round(sum(r["duration"] for r in train_rows) / 3600, 2),
        "dev_utterances": len(dev_rows),
        "log_history": trainer.state.log_history,
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
