"""Fine-tune Salesforce/blip-vqa-base on RSVQA-LR-2k within 6GB VRAM (e.g., RTX 3050).

Features:
  - Loads local datasets/rsvqa_lr/ first, falling back to Hugging Face (dmarsili/RSVQA-LR-2k)
  - Splits by unique image hash (80/20 by default) and saves held-out val_split.json
  - Freezes vision_model by default or unfreezes last N vision encoder blocks with differential LRs
  - Applies satellite-safe geometric augmentations (flips + 90-degree rotations) on train split only
  - Trains with AdamW, warmup + cosine LR scheduler, gradient checkpointing, FP16 AMP, and grad clipping
  - Runs batched beam-search validation (num_beams=3) with per-category accuracy breakdown
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _report_path(path: Path) -> str:
    """Return a repository-relative artifact path when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _compute_image_group_key(row: dict[str, Any]) -> tuple[str, bool]:
    """Identify identical images so multi-question groups never leak across train/val."""
    for key in ("img_id", "image_id"):
        if key in row and row[key] is not None:
            return f"{key}:{row[key]}", True
    image = row["image"].convert("RGB")
    digest = hashlib.sha1(image.tobytes()).hexdigest()
    return f"sha1:{digest}", False


def _split_dataset_by_image(
    ds: Any,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[Any, Any, list[int], list[str], bool]:
    """Split a Hugging Face Dataset into leak-free train/val subsets grouped by image."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")

    groups: dict[str, list[int]] = {}
    has_explicit_ids = False
    for idx in range(len(ds)):
        key, is_explicit = _compute_image_group_key(ds[idx])
        has_explicit_ids = has_explicit_ids or is_explicit
        groups.setdefault(key, []).append(idx)

    group_keys = list(groups.keys())
    if len(group_keys) < 2:
        raise RuntimeError(f"Need at least 2 distinct images to split train/val, found {len(group_keys)}.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(group_keys))
    val_group_count = max(1, min(len(group_keys) - 1, round(len(group_keys) * val_fraction)))

    val_indices: list[int] = []
    train_indices: list[int] = []
    val_group_keys: list[str] = []
    for pos, group_idx in enumerate(perm):
        g_key = group_keys[int(group_idx)]
        indices = groups[g_key]
        if pos < val_group_count:
            val_indices.extend(indices)
            val_group_keys.append(g_key)
        else:
            train_indices.extend(indices)

    train_indices.sort()
    val_indices.sort()
    return ds.select(train_indices), ds.select(val_indices), val_indices, val_group_keys, has_explicit_ids


def _load_rsvqa_splits(
    dataset_dir: Path,
    hf_dataset: str,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[Any, Any, dict[str, Any], str]:
    """Load RSVQA-LR-2k from local disk first, falling back to Hugging Face."""
    from datasets import DatasetDict, load_dataset, load_from_disk

    if dataset_dir.exists():
        loaded = load_from_disk(str(dataset_dir))
        source_desc = f"local:{_report_path(dataset_dir)}"
    else:
        loaded = load_dataset(hf_dataset)
        source_desc = f"hf:{hf_dataset}"

    if isinstance(loaded, DatasetDict):
        if "train" in loaded and ("validation" in loaded or "val" in loaded or "test" in loaded):
            val_key = "validation" if "validation" in loaded else ("val" if "val" in loaded else "test")
            val_ds = loaded[val_key]
            val_indices = list(range(len(val_ds)))
            val_ids = [
                str(val_ds[i].get("img_id") or val_ds[i].get("image_id") or "")
                for i in val_indices
            ]
            val_ids = [x for x in val_ids if x]
            meta = {
                "data_source": f"{source_desc} (existing splits: train/{val_key})",
                "split_mode": f"existing:{val_key}",
                "dataset_split": val_key,
                "total_rows": int(len(loaded["train"]) + len(val_ds)),
                "val_count": int(len(val_ds)),
                "val_indices": val_indices,
                "val_image_ids": val_ids,
                "seed": seed,
                "val_fraction": val_fraction,
            }
            return loaded["train"], val_ds, meta, meta["data_source"]

        base_split_name = "validation" if "validation" in loaded else next(iter(loaded.keys()))
        base_ds = loaded[base_split_name]
        train_ds, val_ds, val_indices, val_group_keys, has_explicit = _split_dataset_by_image(
            base_ds, val_fraction=val_fraction, seed=seed
        )
        desc = f"{source_desc} ({base_split_name} split by image)"
        meta = {
            "data_source": desc,
            "split_mode": f"image_grouped:{base_split_name}",
            "dataset_split": base_split_name,
            "total_rows": int(len(base_ds)),
            "val_count": int(len(val_ds)),
            "val_indices": val_indices,
            "val_image_ids": val_group_keys,
            "has_explicit_image_ids": has_explicit,
            "seed": seed,
            "val_fraction": val_fraction,
        }
        return train_ds, val_ds, meta, desc

    train_ds, val_ds, val_indices, val_group_keys, has_explicit = _split_dataset_by_image(
        loaded, val_fraction=val_fraction, seed=seed
    )
    desc = f"{source_desc} (split by image)"
    meta = {
        "data_source": desc,
        "split_mode": "image_grouped:single_dataset",
        "dataset_split": None,
        "total_rows": int(len(loaded)),
        "val_count": int(len(val_ds)),
        "val_indices": val_indices,
        "val_image_ids": val_group_keys,
        "has_explicit_image_ids": has_explicit,
        "seed": seed,
        "val_fraction": val_fraction,
    }
    return train_ds, val_ds, meta, desc


def _augment_satellite_image(image: Image.Image) -> Image.Image:
    """Apply satellite-safe geometric augmentations (random flips + 0/90/180/270 rotations)."""
    transpose_ns = getattr(Image, "Transpose", Image)
    if random.random() < 0.5:
        image = image.transpose(transpose_ns.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        image = image.transpose(transpose_ns.FLIP_TOP_BOTTOM)
    rot_k = random.randint(0, 3)
    if rot_k == 1:
        image = image.transpose(transpose_ns.ROTATE_90)
    elif rot_k == 2:
        image = image.transpose(transpose_ns.ROTATE_180)
    elif rot_k == 3:
        image = image.transpose(transpose_ns.ROTATE_270)
    return image


class RSVQADataset(Dataset):
    """PyTorch Dataset wrapper yielding (RGB PIL Image, question, answer)."""

    def __init__(self, hf_split: Any, *, augment: bool = False) -> None:
        self.hf_split = hf_split
        self.augment = augment

    def __len__(self) -> int:
        return len(self.hf_split)

    def __getitem__(self, idx: int) -> tuple[Any, str, str]:
        row = self.hf_split[idx]
        image = row["image"].convert("RGB")
        if self.augment:
            image = _augment_satellite_image(image)
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        return image, question, answer


def _make_collate_fn(
    processor: Any,
    *,
    max_question_length: int,
    max_answer_length: int,
) -> Callable[[list[tuple[Any, str, str]]], dict[str, Any]]:
    """Build a collate_fn compatible with BlipForQuestionAnswering training & generation."""
    tokenizer = processor.tokenizer
    pad_token_id = tokenizer.pad_token_id

    def _collate(batch: list[tuple[Any, str, str]]) -> dict[str, Any]:
        images = [item[0] for item in batch]
        questions = [item[1] for item in batch]
        answers = [item[2] for item in batch]

        encoded = processor(
            images=images,
            text=questions,
            padding=True,
            truncation=True,
            max_length=max_question_length,
            return_tensors="pt",
        )
        answer_encoded = tokenizer(
            answers,
            padding=True,
            truncation=True,
            max_length=max_answer_length,
            return_tensors="pt",
        )

        # Keep valid token IDs in decoder_input_ids; mask padding to -100 only in labels.
        decoder_input_ids = answer_encoded["input_ids"]
        labels = decoder_input_ids.clone()
        if pad_token_id is not None:
            labels = labels.masked_fill(labels == pad_token_id, -100)

        return {
            "pixel_values": encoded["pixel_values"],
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": answer_encoded["attention_mask"],
            "labels": labels,
            "answers_text": answers,
        }

    return _collate


def _configure_trainable_layers(
    model: Any,
    unfreeze_vision_layers: int,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], int, int]:
    """Freeze vision_model (except optional last N encoder blocks) and split vision/text params."""
    for param in model.vision_model.parameters():
        param.requires_grad = False

    if unfreeze_vision_layers > 0:
        encoder = getattr(model.vision_model, "encoder", None)
        layers = getattr(encoder, "layers", []) if encoder is not None else []
        for block in layers[-unfreeze_vision_layers:]:
            for param in block.parameters():
                param.requires_grad = True
        post_ln = getattr(model.vision_model, "post_layernorm", None)
        if post_ln is not None:
            for param in post_ln.parameters():
                param.requires_grad = True

    vision_param_ids = {id(p) for p in model.vision_model.parameters()}
    vision_params = [p for p in model.vision_model.parameters() if p.requires_grad]
    text_params = [p for p in model.parameters() if p.requires_grad and id(p) not in vision_param_ids]

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return vision_params, text_params, trainable, total


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create a linear-warmup + cosine-decay learning-rate scheduler over optimizer steps."""
    total_steps = max(total_steps, 1)
    warmup_steps = min(max(int(round(total_steps * warmup_ratio)), 0), max(total_steps - 1, 0))
    cosine_steps = max(total_steps - warmup_steps, 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=1e-7)
    if warmup_steps == 0:
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )


def _categorize_answer(gold_normalized: str) -> str:
    if gold_normalized in {"yes", "no"}:
        return "yes_no"
    if gold_normalized in {"rural", "urban"}:
        return "rural_urban"
    if gold_normalized.isdigit():
        return "numeric"
    return "other"


@torch.inference_mode()
def evaluate_vqa(
    model: Any,
    loader: DataLoader,
    processor: Any,
    *,
    device: str,
    use_fp16: bool,
    max_answer_length: int,
    num_beams: int = 3,
) -> dict[str, Any]:
    """Compute batched validation loss, beam-search exact/relaxed accuracy, and category breakdown."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    exact_hits = 0
    relaxed_hits = 0
    by_type: dict[str, list[int]] = {"yes_no": [], "numeric": [], "rural_urban": [], "other": []}

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        decoder_input_ids = batch["decoder_input_ids"].to(device, non_blocking=True)
        decoder_attention_mask = batch["decoder_attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        gold_answers: list[str] = batch["answers_text"]

        with torch.cuda.amp.autocast(enabled=use_fp16):
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                labels=labels,
            )
            generated_ids = model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_answer_length,
                num_beams=num_beams,
            )

        bs = len(gold_answers)
        total_loss += float(outputs.loss.item()) * bs
        total_items += bs

        preds = processor.batch_decode(generated_ids, skip_special_tokens=True)
        for pred_raw, gold_raw in zip(preds, gold_answers):
            pred = _normalize_text(pred_raw)
            gold = _normalize_text(gold_raw)
            is_exact = int(pred == gold)
            exact_hits += is_exact
            if gold and (gold in pred or pred in gold):
                relaxed_hits += 1
            by_type[_categorize_answer(gold)].append(is_exact)

    category_breakdown = {
        k: {"count": len(v), "exact_match_accuracy": float(np.mean(v))}
        for k, v in by_type.items()
        if v
    }
    return {
        "loss": total_loss / max(total_items, 1),
        "exact_match_accuracy": exact_hits / max(total_items, 1),
        "relaxed_match_accuracy": relaxed_hits / max(total_items, 1),
        "category_breakdown": category_breakdown,
    }


def _format_category_summary(category_breakdown: dict[str, dict[str, Any]]) -> str:
    parts: list[str] = []
    for key in ("yes_no", "numeric", "rural_urban", "other"):
        entry = category_breakdown.get(key)
        if entry:
            parts.append(f"{key}={entry['exact_match_accuracy']:.4f} (n={entry['count']})")
    return ", ".join(parts)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BLIP-VQA on RSVQA-LR-2k within 6GB VRAM.")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "datasets" / "rsvqa_lr")
    parser.add_argument("--hf-dataset", type=str, default="dmarsili/RSVQA-LR-2k")
    parser.add_argument("--model-name", type=str, default="Salesforce/blip-vqa-base")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "models" / "blip_vqa_rsvqa")
    parser.add_argument("--metrics-path", type=Path, default=REPO_ROOT / "evaluation" / "rsvqa_training_metrics.json")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate for text/multimodal layers.")
    parser.add_argument("--vision-lr", type=float, default=1e-5, help="Differential LR for unfrozen vision layers.")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--unfreeze-vision-layers", type=int, default=0)
    parser.add_argument("--num-beams", type=int, default=3)
    parser.add_argument("--max-question-length", type=int, default=48)
    parser.add_argument("--max-answer-length", type=int, default=16)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-gpu", action="store_true", help="Fail fast instead of falling back to CPU.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from transformers import AutoProcessor, BlipForQuestionAnswering

    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_gpu and device != "cuda":
        raise RuntimeError("--require-gpu was specified, but CUDA GPU is not available.")
    use_fp16 = bool(args.fp16 and device == "cuda")
    print(
        f"Training on device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
        + f" | fp16={use_fp16}"
    )

    train_split, val_split, split_meta, data_desc = _load_rsvqa_splits(
        args.dataset_dir,
        args.hf_dataset,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(f"Loaded RSVQA-LR from {data_desc}: train={len(train_split)}, val={len(val_split)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_split_path = args.output_dir / "val_split.json"
    val_split_path.write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    print(f"Saved held-out validation split metadata to {val_split_path}")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = BlipForQuestionAnswering.from_pretrained(args.model_name)
    vision_params, text_params, trainable_params, total_params = _configure_trainable_layers(
        model, args.unfreeze_vision_layers
    )
    print(
        f"Trainable parameters: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(total_params, 1):.2f}%, "
        f"unfreeze_vision_layers={args.unfreeze_vision_layers}, "
        f"vision_params={sum(p.numel() for p in vision_params):,}, "
        f"text_params={sum(p.numel() for p in text_params):,})"
    )

    grad_ckpt_enabled = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        grad_ckpt_enabled = True
        print("Enabled gradient checkpointing.")

    model = model.to(device)

    collate_fn = _make_collate_fn(
        processor,
        max_question_length=args.max_question_length,
        max_answer_length=args.max_answer_length,
    )
    train_loader = DataLoader(
        RSVQADataset(train_split, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        RSVQADataset(val_split, augment=False),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=collate_fn,
    )

    grad_accum = max(args.grad_accum, 1)
    steps_per_epoch = max(math.ceil(len(train_loader) / grad_accum), 1)
    total_optim_steps = steps_per_epoch * max(args.epochs, 1)

    optimizer_groups: list[dict[str, Any]] = []
    if text_params:
        optimizer_groups.append({"params": text_params, "lr": args.lr, "role": "text"})
    if vision_params:
        optimizer_groups.append({"params": vision_params, "lr": args.vision_lr, "role": "vision"})

    trainable_param_list = text_params + vision_params
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=args.weight_decay)
    scheduler = _build_cosine_scheduler(
        optimizer,
        total_steps=total_optim_steps,
        warmup_ratio=args.warmup_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    before_metrics = evaluate_vqa(
        model,
        val_loader,
        processor,
        device=device,
        use_fp16=use_fp16,
        max_answer_length=args.max_answer_length,
        num_beams=args.num_beams,
    )
    print(
        f"Before training (Epoch 0) | val_loss={before_metrics['loss']:.4f} | "
        f"val_exact={before_metrics['exact_match_accuracy']:.4f} | "
        f"val_relaxed={before_metrics['relaxed_match_accuracy']:.4f}"
    )
    print(f"  Categories: {_format_category_summary(before_metrics['category_breakdown'])}")

    history: list[dict[str, Any]] = []
    best_exact = -1.0
    best_metrics = before_metrics

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            decoder_input_ids = batch["decoder_input_ids"].to(device, non_blocking=True)
            decoder_attention_mask = batch["decoder_attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_fp16):
                outputs = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    decoder_attention_mask=decoder_attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()

            bs = int(input_ids.shape[0])
            running_loss += float(outputs.loss.item()) * bs
            seen += bs

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                if args.grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_param_list, max_norm=args.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate_vqa(
            model,
            val_loader,
            processor,
            device=device,
            use_fp16=use_fp16,
            max_answer_length=args.max_answer_length,
            num_beams=args.num_beams,
        )
        current_text_lr = float(optimizer.param_groups[0]["lr"])
        current_vision_lr = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else 0.0
        epoch_record: dict[str, Any] = {
            "epoch": float(epoch),
            "lr": current_text_lr,
            "vision_lr": current_vision_lr,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_exact_match_accuracy": val_metrics["exact_match_accuracy"],
            "val_relaxed_match_accuracy": val_metrics["relaxed_match_accuracy"],
            "val_category_breakdown": val_metrics["category_breakdown"],
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{args.epochs} | lr={current_text_lr:.2e} | vision_lr={current_vision_lr:.2e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_exact={val_metrics['exact_match_accuracy']:.4f} | "
            f"val_relaxed={val_metrics['relaxed_match_accuracy']:.4f}"
        )

        if val_metrics["exact_match_accuracy"] >= best_exact:
            best_exact = val_metrics["exact_match_accuracy"]
            best_metrics = val_metrics
            model.save_pretrained(args.output_dir)
            processor.save_pretrained(args.output_dir)
            print(f"  -> Saved new best checkpoint to {args.output_dir} (val_exact={best_exact:.4f})")
            print(f"  -> Best per-category accuracy: {_format_category_summary(val_metrics['category_breakdown'])}")

    summary = {
        "model_name": args.model_name,
        "output_dir": _report_path(args.output_dir),
        "val_split_path": _report_path(val_split_path),
        "validation_split": split_meta,
        "data_source": data_desc,
        "train_samples": len(train_split),
        "val_samples": len(val_split),
        "training_config": {
            "device": device,
            "fp16": use_fp16,
            "gradient_checkpointing": grad_ckpt_enabled,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": args.batch_size * grad_accum,
            "lr": args.lr,
            "vision_lr": args.vision_lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "grad_clip_norm": args.grad_clip_norm,
            "unfreeze_vision_layers": args.unfreeze_vision_layers,
            "num_beams": args.num_beams,
            "train_augmentations": ["hflip", "vflip", "rot90"],
            "trainable_params": trainable_params,
            "total_params": total_params,
            "seed": args.seed,
        },
        "before_val": before_metrics,
        "after_val": best_metrics,
        "history": history,
    }
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved training metrics to {args.metrics_path}")
    return summary


if __name__ == "__main__":
    main()
