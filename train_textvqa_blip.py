import argparse
import importlib
import json
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


def _ensure_hf_datasets_for_trainer() -> None:
    """Ensure `transformers.trainer` sees the HuggingFace `datasets` package.

    This repo contains a local `datasets/` folder that can shadow the external
    `datasets` library on PYTHONPATH, breaking `transformers.Trainer`.
    """

    repo_root = os.path.dirname(os.path.abspath(__file__))

    existing = sys.modules.get("datasets")
    existing_file = getattr(existing, "__file__", "") if existing is not None else ""
    if existing is not None and existing_file and os.path.abspath(existing_file).startswith(repo_root):
        del sys.modules["datasets"]

    removed: List[str] = []
    # sys.path[0] is usually script directory; also guard against '' and cwd
    candidates = {repo_root, "", os.getcwd()}
    for p in list(sys.path):
        if p in candidates:
            removed.append(p)
            while p in sys.path:
                sys.path.remove(p)

    try:
        hf_datasets = importlib.import_module("datasets")
    finally:
        # Restore path entries to keep other local imports sane
        sys.path[:0] = removed

    # Ensure subsequent `import datasets` resolves to HF package.
    sys.modules["datasets"] = hf_datasets


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _normalize_answer(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _pick_target_answer(answers: List[str]) -> str:
    if not answers:
        return ""
    normalized = [_normalize_answer(a) for a in answers if isinstance(a, str)]
    normalized = [a for a in normalized if a]
    if not normalized:
        return ""
    return Counter(normalized).most_common(1)[0][0]


def _vqa_soft_accuracy(pred: str, answers: List[str]) -> float:
    """VQA-style soft accuracy approximation.

    For VQA, accuracy is min(#humans_agree/3, 1). Here we use normalized string match.
    """

    pred_n = _normalize_answer(pred)
    if not pred_n:
        return 0.0
    normalized = [_normalize_answer(a) for a in answers if isinstance(a, str)]
    agree = sum(1 for a in normalized if a == pred_n)
    return min(agree / 3.0, 1.0)


class TextVQABlipDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        images_dir: str,
        processor: Any,
        max_question_length: int = 64,
        max_answer_length: int = 16,
        indices: Optional[List[int]] = None,
    ) -> None:
        self.data_path = data_path
        self.images_dir = images_dir
        self.processor = processor
        self.max_question_length = max_question_length
        self.max_answer_length = max_answer_length

        with open(data_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, dict) and "data" in payload:
            records = payload["data"]
        elif isinstance(payload, list):
            records = payload
        else:
            raise ValueError(
                "Unsupported annotation JSON format. Expected dict with 'data' or a list of records."
            )

        if not isinstance(records, list):
            raise ValueError("Unsupported annotation JSON format: 'data' must be a list")

        self.records: List[Dict[str, Any]] = records
        if indices is None:
            self.indices = list(range(len(self.records)))
        else:
            self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def _image_path(self, image_id: str) -> str:
        return os.path.join(self.images_dir, f"{image_id}.jpg")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[self.indices[idx]]
        question = rec.get("question", "")
        image_id = rec.get("image_id", "")
        answers = rec.get("answers", [])

        if not image_id:
            raise ValueError("Missing 'image_id' in a record")

        img_path = self._image_path(str(image_id))
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = Image.open(img_path).convert("RGB")
        target_answer = _pick_target_answer(answers if isinstance(answers, list) else [])

        enc = self.processor(
            images=image,
            text=question,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_question_length,
        )

        label_ids = self.processor.tokenizer(
            target_answer,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_answer_length,
        ).input_ids

        pad_id = self.processor.tokenizer.pad_token_id
        decoder_input_ids = label_ids.clone()
        decoder_attention_mask = (
            (decoder_input_ids != pad_id).long() if pad_id is not None else torch.ones_like(decoder_input_ids)
        )

        # Keep -100 only in labels for loss masking; do NOT feed -100 into decoder embeddings.
        labels = label_ids.clone()
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Squeeze batch dim
        item = {
            "pixel_values": enc["pixel_values"].squeeze(0),
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "decoder_input_ids": decoder_input_ids.squeeze(0),
            "decoder_attention_mask": decoder_attention_mask.squeeze(0),
            "labels": labels.squeeze(0),
            "meta": {
                "image_id": image_id,
                "question_id": rec.get("question_id"),
                "target_answer": target_answer,
                "question": question,
            },
        }
        return item


@dataclass
class BlipCollator:
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        pixel_values = torch.stack([f["pixel_values"] for f in features])
        input_ids = torch.stack([f["input_ids"] for f in features])
        attention_mask = torch.stack([f["attention_mask"] for f in features])
        decoder_input_ids = torch.stack([f["decoder_input_ids"] for f in features])
        decoder_attention_mask = torch.stack([f["decoder_attention_mask"] for f in features])
        labels = torch.stack([f["labels"] for f in features])
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }


def _split_indices(n: int, train_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split = int(n * train_ratio)
    train_idx = indices[:split]
    eval_idx = indices[split:]
    return train_idx, eval_idx


@torch.no_grad()
def _eval_predictions(
    model: Any,
    processor: Any,
    dataset: TextVQABlipDataset,
    batch_size: int,
    device: torch.device,
    max_new_tokens: int = 16,
    max_items: int = 0,
) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    soft_sum = 0.0

    def _chunks(lst: List[int], bs: int):
        for i in range(0, len(lst), bs):
            yield lst[i : i + bs]

    indices = list(range(len(dataset)))
    if len(indices) == 0:
        return {"exact_match": 0.0, "soft_acc": 0.0, "n": 0}

    if max_items and max_items > 0:
        indices = indices[: min(len(indices), max_items)]

    for chunk in _chunks(indices, batch_size):
        batch = [dataset[i] for i in chunk]
        pixel_values = torch.stack([b["pixel_values"] for b in batch]).to(device)
        input_ids = torch.stack([b["input_ids"] for b in batch]).to(device)
        attention_mask = torch.stack([b["attention_mask"] for b in batch]).to(device)
        targets = [b.get("meta", {}).get("target_answer", "") for b in batch]
        all_answers = [
            dataset.records[dataset.indices[i]].get("answers", [])
            for i in chunk
        ]

        generated = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
        )
        preds = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
        preds = [_normalize_answer(p) for p in preds]
        targets = [_normalize_answer(t) for t in targets]

        for p, t, ans_list in zip(preds, targets, all_answers):
            total += 1
            if p == t and t != "":
                correct += 1
            if isinstance(ans_list, list):
                soft_sum += _vqa_soft_accuracy(p, ans_list)

    return {
        "exact_match": (correct / total) if total else 0.0,
        "soft_acc": (soft_sum / total) if total else 0.0,
        "n": total,
    }


@torch.no_grad()
def _write_eval_predictions_jsonl(
    model: Any,
    processor: Any,
    dataset: TextVQABlipDataset,
    device: torch.device,
    out_path: str,
    batch_size: int = 1,
    max_new_tokens: int = 16,
    max_items: int = 0,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    model.eval()

    indices = list(range(len(dataset)))
    if max_items and max_items > 0:
        indices = indices[: min(len(indices), max_items)]

    def _chunks(lst: List[int], bs: int):
        for i in range(0, len(lst), bs):
            yield lst[i : i + bs]

    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in _chunks(indices, batch_size):
            batch = [dataset[i] for i in chunk]
            pixel_values = torch.stack([b["pixel_values"] for b in batch]).to(device)
            input_ids = torch.stack([b["input_ids"] for b in batch]).to(device)
            attention_mask = torch.stack([b["attention_mask"] for b in batch]).to(device)

            generated = model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
            )
            preds = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)

            for i, pred in zip(chunk, preds):
                rec = dataset.records[dataset.indices[i]]
                row = {
                    "question_id": rec.get("question_id"),
                    "image_id": rec.get("image_id"),
                    "question": rec.get("question"),
                    "pred": pred,
                    "answers": rec.get("answers", []),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune BLIP on local TextVQA images + questions.")
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/textvqa/annotations/TextVQA_val_with_images.json",
        help="Path to filtered TextVQA annotations JSON (with image_id/question/answers).",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default="data/textvqa/images/val",
        help="Directory containing local images named as <image_id>.jpg.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="Salesforce/blip-vqa-base",
        help="HF model name or local path.",
    )
    parser.add_argument("--output_dir", type=str, default="runs/textvqa_blip")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    parser.add_argument("--max_train_samples", type=int, default=512)
    parser.add_argument("--max_eval_samples", type=int, default=128)

    parser.add_argument("--max_question_length", type=int, default=64)
    parser.add_argument("--max_answer_length", type=int, default=16)

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--logging_steps", type=int, default=20)

    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Only run evaluation (load model from --model_name_or_path) and skip training.",
    )
    parser.add_argument(
        "--eval_max_items",
        type=int,
        default=0,
        help="If >0, evaluate on at most this many eval samples (0 = full eval split).",
    )
    parser.add_argument(
        "--eval_pred_path",
        type=str,
        default="",
        help="If set, write eval predictions to this jsonl path; default is <output_dir>/eval_preds.jsonl",
    )

    args = parser.parse_args()

    # Must happen BEFORE importing transformers.Trainer because this repo has a local `datasets/` folder.
    _ensure_hf_datasets_for_trainer()

    from transformers import (
        BlipForQuestionAnswering,
        BlipProcessor,
        TrainingArguments,
        Trainer,
    )

    _set_seed(args.seed)

    # Be forgiving with paths: users often pass only a filename.
    if not os.path.exists(args.data_path):
        candidates = []
        if os.path.basename(args.data_path) == args.data_path:
            candidates.append(os.path.join("data", "textvqa", "annotations", args.data_path))
            candidates.append(os.path.join("data", "textvqa", "annotations", "TextVQA_val_with_images.json"))
        candidates.append(os.path.join(os.path.dirname(__file__), args.data_path))
        for cand in candidates:
            if os.path.exists(cand):
                args.data_path = cand
                break

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(
            "data_path not found: {}\n"
            "Try: --data_path data/textvqa/annotations/TextVQA_val_with_images.json".format(args.data_path)
        )

    if not os.path.isdir(args.images_dir):
        # If user passed only 'val', resolve default images folder.
        if os.path.basename(args.images_dir) == args.images_dir:
            cand = os.path.join("data", "textvqa", "images", args.images_dir)
            if os.path.isdir(cand):
                args.images_dir = cand

    if not os.path.isdir(args.images_dir):
        raise FileNotFoundError(
            "images_dir not found: {}\n"
            "Try: --images_dir data/textvqa/images/val".format(args.images_dir)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device={device}")
    print(f"[info] data_path={args.data_path}")
    print(f"[info] images_dir={args.images_dir}")

    processor = BlipProcessor.from_pretrained(args.model_name_or_path)
    model = BlipForQuestionAnswering.from_pretrained(args.model_name_or_path)
    model.to(device)

    # Load once to split deterministically
    with open(args.data_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    if not isinstance(records, list):
        raise ValueError("Unsupported JSON format for records")

    train_idx, eval_idx = _split_indices(len(records), args.train_ratio, args.seed)

    if args.max_train_samples > 0:
        train_idx = train_idx[: args.max_train_samples]
    if args.max_eval_samples > 0:
        eval_idx = eval_idx[: args.max_eval_samples]

    train_dataset = TextVQABlipDataset(
        data_path=args.data_path,
        images_dir=args.images_dir,
        processor=processor,
        max_question_length=args.max_question_length,
        max_answer_length=args.max_answer_length,
        indices=train_idx,
    )
    eval_dataset = TextVQABlipDataset(
        data_path=args.data_path,
        images_dir=args.images_dir,
        processor=processor,
        max_question_length=args.max_question_length,
        max_answer_length=args.max_answer_length,
        indices=eval_idx,
    )

    # Quick sanity check: first sample must load image
    _ = train_dataset[0]
    print(f"[info] train_size={len(train_dataset)} eval_size={len(eval_dataset)}")

    eval_pred_path = args.eval_pred_path or os.path.join(args.output_dir, "eval_preds.jsonl")

    if args.eval_only:
        metrics = _eval_predictions(
            model=model,
            processor=processor,
            dataset=eval_dataset,
            batch_size=max(1, args.per_device_eval_batch_size),
            device=device,
            max_items=args.eval_max_items,
        )
        print(
            "[eval] exact_match={:.4f} soft_acc={:.4f} n={}".format(
                metrics["exact_match"], metrics["soft_acc"], int(metrics["n"])
            )
        )
        _write_eval_predictions_jsonl(
            model=model,
            processor=processor,
            dataset=eval_dataset,
            device=device,
            out_path=eval_pred_path,
            batch_size=max(1, args.per_device_eval_batch_size),
            max_items=args.eval_max_items,
        )
        print(f"[eval] wrote predictions: {eval_pred_path}")
        return

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        evaluation_strategy="steps" if len(eval_dataset) > 0 else "no",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=2,
        remove_unused_columns=False,
        fp16=args.fp16,
        bf16=args.bf16,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if len(eval_dataset) > 0 else None,
        data_collator=BlipCollator(),
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    if len(eval_dataset) > 0:
        metrics = _eval_predictions(
            model=model,
            processor=processor,
            dataset=eval_dataset,
            batch_size=args.per_device_eval_batch_size,
            device=device,
            max_items=args.eval_max_items,
        )
        print(
            "[eval] exact_match={:.4f} soft_acc={:.4f} n={}".format(
                metrics["exact_match"], metrics["soft_acc"], int(metrics["n"])
            )
        )
        _write_eval_predictions_jsonl(
            model=model,
            processor=processor,
            dataset=eval_dataset,
            device=device,
            out_path=eval_pred_path,
            batch_size=max(1, args.per_device_eval_batch_size),
            max_items=args.eval_max_items,
        )
        print(f"[eval] wrote predictions: {eval_pred_path}")


if __name__ == "__main__":
    main()
