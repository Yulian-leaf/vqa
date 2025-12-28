from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def _ensure_hf_datasets_for_transformers() -> None:
    """Ensure `transformers` resolves the HuggingFace `datasets` package.

    This repo contains a local `datasets/` folder that can shadow the external
    `datasets` pip package, which can break some `transformers` internals.
    """

    repo_root = os.path.dirname(os.path.abspath(__file__))

    existing = sys.modules.get("datasets")
    existing_file = getattr(existing, "__file__", "") if existing is not None else ""
    if existing is not None and existing_file and os.path.abspath(existing_file).startswith(repo_root):
        del sys.modules["datasets"]

    removed: List[str] = []
    candidates = {repo_root, "", os.getcwd()}
    for p in list(sys.path):
        if p in candidates:
            removed.append(p)
            while p in sys.path:
                sys.path.remove(p)

    try:
        hf_datasets = importlib.import_module("datasets")
    finally:
        sys.path[:0] = removed

    sys.modules["datasets"] = hf_datasets


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _format_choices(choices: List[str]) -> str:
    return " ".join([f"({chr(65 + i)}) {c}" for i, c in enumerate(choices)])


def build_prompt(sample: dict, *, use_hint: bool, use_choices_in_prompt: bool) -> str:
    question = (sample.get("question") or "").strip()
    hint = (sample.get("hint") or "").strip()
    choices = sample.get("choices") or []

    parts = [f"Question: {question}"]
    if use_hint and hint:
        parts.append(f"Context: {hint}")

    if use_choices_in_prompt and choices:
        parts.append(f"Choices: {_format_choices([str(c) for c in choices])}")
        parts.append("Answer:")
    else:
        parts.append("Answer:")

    return "\n".join(parts).strip()


@dataclass
class Item:
    pixel_values: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    decoder_input_ids: torch.Tensor
    decoder_attention_mask: torch.Tensor
    labels: torch.Tensor
    meta: Dict[str, Any]


class ScienceQABlipDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        data_dir: str,
        processor: Any,
        *,
        use_hint: bool,
        use_choices_in_prompt: bool,
        max_question_length: int,
        max_answer_length: int,
        max_samples: int = 0,
        require_image_file: bool = True,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.use_hint = use_hint
        self.use_choices_in_prompt = use_choices_in_prompt
        self.max_question_length = max_question_length
        self.max_answer_length = max_answer_length

        rows = _read_jsonl(self.jsonl_path)
        self.total_rows = len(rows)
        kept: List[dict] = []
        for r in rows:
            choices = r.get("choices") or []
            ans = r.get("answer")
            if not isinstance(choices, list) or not choices:
                continue
            if not isinstance(ans, int) or ans < 0 or ans >= len(choices):
                continue
            image_file = r.get("image_file")
            if require_image_file and not image_file:
                continue
            if image_file:
                img_path = self.data_dir / str(image_file)
                if not img_path.exists():
                    continue
            kept.append(r)
            if max_samples and max_samples > 0 and len(kept) >= max_samples:
                break

        self.rows = kept
        self.kept_rows = len(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Item:
        r = self.rows[idx]
        prompt = build_prompt(r, use_hint=self.use_hint, use_choices_in_prompt=self.use_choices_in_prompt)
        choices = [str(c) for c in (r.get("choices") or [])]
        answer_idx = int(r.get("answer"))
        target = choices[answer_idx]

        image_file = r.get("image_file")
        if not image_file:
            raise ValueError("Missing image_file in record")
        img_path = self.data_dir / str(image_file)
        image = Image.open(img_path).convert("RGB")

        enc = self.processor(
            images=image,
            text=prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_question_length,
        )

        label_ids = self.processor.tokenizer(
            target,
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

        labels = label_ids.clone()
        if pad_id is not None:
            labels[labels == pad_id] = -100

        return Item(
            pixel_values=enc["pixel_values"].squeeze(0),
            input_ids=enc["input_ids"].squeeze(0),
            attention_mask=enc["attention_mask"].squeeze(0),
            decoder_input_ids=decoder_input_ids.squeeze(0),
            decoder_attention_mask=decoder_attention_mask.squeeze(0),
            labels=labels.squeeze(0),
            meta={
                "id": r.get("id"),
                "image_file": image_file,
                "prompt": prompt,
                "choices": choices,
                "answer_idx": answer_idx,
                "target": target,
            },
        )


@dataclass
class BlipCollator:
    def __call__(self, batch: List[Item]) -> Dict[str, Any]:
        return {
            "pixel_values": torch.stack([b.pixel_values for b in batch]),
            "input_ids": torch.stack([b.input_ids for b in batch]),
            "attention_mask": torch.stack([b.attention_mask for b in batch]),
            "decoder_input_ids": torch.stack([b.decoder_input_ids for b in batch]),
            "decoder_attention_mask": torch.stack([b.decoder_attention_mask for b in batch]),
            "labels": torch.stack([b.labels for b in batch]),
            "meta": [b.meta for b in batch],
        }


@torch.inference_mode()
def _score_choice_nll(
    model: Any,
    processor: Any,
    *,
    pixel_values: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    choice_text: str,
    device: torch.device,
) -> float:
    # Tokenize choice as decoder labels. Use the same masking trick as training.
    labels = processor.tokenizer(choice_text, return_tensors="pt", padding=True, truncation=True).input_ids.to(device)
    pad_id = processor.tokenizer.pad_token_id
    labels = labels.clone()
    if pad_id is not None:
        labels[labels == pad_id] = -100

    out = model(
        pixel_values=pixel_values.unsqueeze(0),
        input_ids=input_ids.unsqueeze(0),
        attention_mask=attention_mask.unsqueeze(0),
        labels=labels,
    )

    # loss is mean over non-ignored tokens; scale by token count
    token_count = int((labels != -100).sum().item())
    return float(out.loss.item()) * max(token_count, 1)


@torch.inference_mode()
def _score_choices_nll_batch(
    model: Any,
    processor: Any,
    *,
    pixel_values: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    choice_texts: List[str],
    device: torch.device,
    max_answer_length: int = 32,
) -> List[float]:
    """Score multiple choices in one forward pass.

    Returns per-choice NLL (sum over non-pad tokens). Lower is better.
    """

    if not choice_texts:
        return []

    tok = processor.tokenizer(
        [str(x) for x in choice_texts],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_answer_length,
        add_special_tokens=True,
    )

    decoder_input_ids = tok.input_ids.to(device)
    decoder_attention_mask = tok.attention_mask.to(device)

    pad_id = processor.tokenizer.pad_token_id
    labels = decoder_input_ids.clone()
    if pad_id is not None:
        labels[labels == pad_id] = -100

    b = decoder_input_ids.shape[0]
    pv = pixel_values.unsqueeze(0).to(device).repeat(b, 1, 1, 1)
    ii = input_ids.unsqueeze(0).to(device).repeat(b, 1)
    am = attention_mask.unsqueeze(0).to(device).repeat(b, 1)

    out = model(
        pixel_values=pv,
        input_ids=ii,
        attention_mask=am,
        decoder_input_ids=decoder_input_ids,
        decoder_attention_mask=decoder_attention_mask,
        return_dict=True,
    )

    logits = out.logits  # [b, seq, vocab]
    if logits is None:
        raise RuntimeError("Model returned logits=None")

    # Standard causal LM loss: predict token t based on <t.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    vocab = shift_logits.shape[-1]
    token_losses = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=-100,
    )
    token_losses = token_losses.view(b, -1)

    nll = token_losses.sum(dim=1)  # sum over non-ignored tokens
    return [float(x.item()) for x in nll]


@torch.inference_mode()
def eval_mc_accuracy(
    model: Any,
    processor: Any,
    dataset: ScienceQABlipDataset,
    *,
    device: torch.device,
    max_eval_samples: int = 0,
) -> Dict[str, float]:
    model.eval()

    n = len(dataset)
    if n == 0:
        return {"eval_acc": 0.0, "n": 0}

    limit = n
    if max_eval_samples and max_eval_samples > 0:
        limit = min(limit, max_eval_samples)

    correct = 0
    for i in tqdm(range(limit), desc="eval(mc-scoring)"):
        item = dataset[i]
        choice_texts = [str(c) for c in (item.meta.get("choices") or [])]
        scores: List[Tuple[int, float]] = []

        # Fast path: score all choices in one forward pass.
        try:
            nlls = _score_choices_nll_batch(
                model,
                processor,
                pixel_values=item.pixel_values,
                input_ids=item.input_ids,
                attention_mask=item.attention_mask,
                choice_texts=choice_texts,
                device=device,
                max_answer_length=dataset.max_answer_length,
            )
            scores = list(enumerate(nlls))
        except Exception:
            # Fallback (slower but robust)
            for ci, ctext in enumerate(choice_texts):
                nll = _score_choice_nll(
                    model,
                    processor,
                    pixel_values=item.pixel_values.to(device),
                    input_ids=item.input_ids.to(device),
                    attention_mask=item.attention_mask.to(device),
                    choice_text=str(ctext),
                    device=device,
                )
                scores.append((ci, nll))

        scores.sort(key=lambda x: x[1])
        pred = scores[0][0] if scores else -1
        if pred == int(item.meta["answer_idx"]):
            correct += 1

    acc = correct / float(limit)
    print(f"eval_acc={acc:.4f} n={limit}")
    return {"eval_acc": float(acc), "n": int(limit)}


def main() -> None:
    _ensure_hf_datasets_for_transformers()

    try:
        from transformers import BlipForQuestionAnswering, BlipProcessor
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Missing dependency 'transformers'. Install requirements.txt first.") from exc

    ap = argparse.ArgumentParser(description="Train BLIP on local ScienceQA (image + multiple-choice scoring eval).")
    ap.add_argument("--data_dir", type=str, default="data/scienceqa")
    ap.add_argument("--train_split", type=str, default="train")
    ap.add_argument("--eval_split", type=str, default="validation")

    ap.add_argument("--model_name", type=str, default="Salesforce/blip-vqa-base")
    ap.add_argument("--output_dir", type=str, default="runs/scienceqa_blip")

    ap.add_argument("--use_hint", action="store_true", help="Include hint/context in the prompt.")
    ap.add_argument("--use_choices_in_prompt", action="store_true", help="Include formatted choices in the prompt.")

    ap.add_argument("--max_question_length", type=int, default=192)
    ap.add_argument("--max_answer_length", type=int, default=32)

    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")

    ap.add_argument("--max_train_samples", type=int, default=0, help="0 means no limit")
    ap.add_argument("--max_eval_samples", type=int, default=200, help="0 means full eval (slow)")
    ap.add_argument("--eval_every_steps", type=int, default=0, help="0 disables mid-epoch eval")
    ap.add_argument("--eval_only", action="store_true", help="Only run eval on eval_split using --model_name")

    args = ap.parse_args()

    _set_seed(args.seed)

    data_dir = Path(args.data_dir)
    train_path = data_dir / f"{args.train_split}.jsonl"
    eval_path = data_dir / f"{args.eval_split}.jsonl"

    if not eval_path.exists():
        raise SystemExit(f"Missing eval split: {eval_path}")
    if not args.eval_only and not train_path.exists():
        raise SystemExit(f"Missing train split: {train_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.fp16 and device.type != "cuda":
        print("Warning: --fp16 set but CUDA is not available; disabling fp16")
        args.fp16 = False

    # Keep weights in fp32 for stability; use AMP autocast for fp16 compute.
    # Loading fp16 weights + GradScaler can trigger: "Attempting to unscale FP16 gradients."
    torch_dtype = torch.float32

    print(f"Loading model: {args.model_name} device={device} dtype={torch_dtype}")
    processor = BlipProcessor.from_pretrained(args.model_name)
    model = BlipForQuestionAnswering.from_pretrained(args.model_name, torch_dtype=torch_dtype)
    model.to(device)

    # For quick smoke tests, users often pass --max_eval_samples; cap the eval dataset
    # as well so the printed size matches what will be evaluated.
    eval_ds = ScienceQABlipDataset(
        str(eval_path),
        str(data_dir),
        processor,
        use_hint=args.use_hint,
        use_choices_in_prompt=args.use_choices_in_prompt,
        max_question_length=args.max_question_length,
        max_answer_length=args.max_answer_length,
        max_samples=args.max_eval_samples,
        require_image_file=True,
    )

    if args.eval_only:
        eval_mc_accuracy(model, processor, eval_ds, device=device, max_eval_samples=args.max_eval_samples)
        return

    train_ds = ScienceQABlipDataset(
        str(train_path),
        str(data_dir),
        processor,
        use_hint=args.use_hint,
        use_choices_in_prompt=args.use_choices_in_prompt,
        max_question_length=args.max_question_length,
        max_answer_length=args.max_answer_length,
        max_samples=args.max_train_samples,
        require_image_file=True,
    )

    if len(train_ds) == 0:
        raise SystemExit("No training samples after filtering (check image paths and splits)")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    collator = BlipCollator()
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.fp16 and device.type == "cuda"))

    train_note = "" if not args.max_train_samples else f" (capped from {getattr(train_ds, 'kept_rows', len(train_ds))})"
    eval_note = "" if not args.max_eval_samples else f" (capped from {getattr(eval_ds, 'kept_rows', len(eval_ds))})"
    print(
        f"Train: {args.train_split} n={len(train_ds)}{train_note}; jsonl_total={getattr(train_ds, 'total_rows', len(train_ds))}"
    )
    print(
        f"Eval : {args.eval_split} n={len(eval_ds)}{eval_note}; jsonl_total={getattr(eval_ds, 'total_rows', len(eval_ds))}"
    )
    print(f"GradAccum: {args.gradient_accumulation_steps}")

    best = -1.0
    global_step = 0

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        optim.zero_grad(set_to_none=True)
        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}")

        for step, batch in enumerate(pbar, start=1):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)
            decoder_attention_mask = batch["decoder_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=bool(args.fp16 and device.type == "cuda")):
                out = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    decoder_attention_mask=decoder_attention_mask,
                    labels=labels,
                )
                loss = out.loss
                if loss is None:
                    raise RuntimeError("Model returned loss=None")
                loss = loss / float(args.gradient_accumulation_steps)

            scaler.scale(loss).backward()

            if step % int(args.gradient_accumulation_steps) == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                global_step += 1

            pbar.set_postfix(loss=float(loss.item()) * float(args.gradient_accumulation_steps), gs=global_step)

            if args.eval_every_steps and global_step and (global_step % int(args.eval_every_steps) == 0):
                metrics = eval_mc_accuracy(
                    model,
                    processor,
                    eval_ds,
                    device=device,
                    max_eval_samples=args.max_eval_samples,
                )
                acc = float(metrics.get("eval_acc") or 0.0)
                if acc > best:
                    best = acc
                    model.save_pretrained(out_dir)
                    processor.save_pretrained(out_dir)

        # epoch-end eval
        metrics = eval_mc_accuracy(model, processor, eval_ds, device=device, max_eval_samples=args.max_eval_samples)
        acc = float(metrics.get("eval_acc") or 0.0)
        if acc > best:
            best = acc
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)

    print(f"Best eval_acc={best:.4f} saved_to={out_dir}")


if __name__ == "__main__":
    main()
