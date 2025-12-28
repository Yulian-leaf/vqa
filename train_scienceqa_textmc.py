import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from transformers import AutoModelForMultipleChoice, AutoTokenizer
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Missing dependency 'transformers'. Install requirements.txt first.") from exc


def set_seed(seed: int) -> None:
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


def build_stem_text(sample: dict, *, use_hint: bool, use_choices_in_stem: bool) -> str:
    question = (sample.get("question") or "").strip()
    hint = (sample.get("hint") or "").strip()
    choices = sample.get("choices") or []

    parts = [f"Question: {question}"]
    if use_hint and hint:
        parts.append(f"Context: {hint}")

    if use_choices_in_stem and choices:
        formatted = " ".join([f"({chr(65 + i)}) {c}" for i, c in enumerate(choices)])
        parts.append(f"Choices: {formatted}")

    return "\n".join(parts).strip()


@dataclass
class Example:
    stem: str
    choices: List[str]
    label: int


class ScienceQAMCDataset(Dataset):
    def __init__(self, examples: List[Example]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Example:
        return self.examples[idx]


def accuracy(pred: torch.Tensor, gold: torch.Tensor) -> float:
    if pred.numel() == 0:
        return 0.0
    return (pred == gold).float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a simple text-only multiple-choice baseline on local ScienceQA jsonl.")
    ap.add_argument("--data_dir", type=str, default="data/scienceqa")
    ap.add_argument("--train_split", type=str, default="validation")
    ap.add_argument("--eval_split", type=str, default="test")

    ap.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    ap.add_argument("--output_dir", type=str, default="runs/scienceqa_textmc")

    ap.add_argument("--num_choices", type=int, default=4, help="Pad/truncate each question to this many choices.")
    ap.add_argument("--use_hint", action="store_true", help="Include ScienceQA hint/context in the stem.")
    ap.add_argument(
        "--use_choices_in_stem",
        action="store_true",
        help="Also include all choices inside the stem text (often helps for small models).",
    )

    ap.add_argument("--max_length", type=int, default=160)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument(
        "--eval_only",
        action="store_true",
        help="Only run evaluation on eval_split using --model_name (no training).",
    )
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_train_samples", type=int, default=0, help="0 means no limit.")
    ap.add_argument("--max_eval_samples", type=int, default=0, help="0 means no limit.")
    args = ap.parse_args()

    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    train_path = data_dir / f"{args.train_split}.jsonl"
    eval_path = data_dir / f"{args.eval_split}.jsonl"
    if not eval_path.exists():
        raise SystemExit(f"Missing split file: {eval_path}")

    if not args.eval_only and not train_path.exists():
        raise SystemExit(f"Missing split file: {train_path}")

    train_rows = _read_jsonl(train_path) if not args.eval_only else []
    eval_rows = _read_jsonl(eval_path)

    def to_examples(rows: List[dict], max_samples: int) -> List[Example]:
        exs: List[Example] = []
        for r in rows:
            choices = [str(c) for c in (r.get("choices") or [])]
            if not choices:
                continue
            label = r.get("answer")
            if not isinstance(label, int):
                continue

            # Truncate/skip if answer would be out of range.
            if len(choices) > args.num_choices:
                if label >= args.num_choices:
                    continue
                choices = choices[: args.num_choices]

            # Pad choices to fixed length per batch.
            if len(choices) < args.num_choices:
                choices = choices + [""] * (args.num_choices - len(choices))

            stem = build_stem_text(r, use_hint=args.use_hint, use_choices_in_stem=args.use_choices_in_stem)
            if not stem:
                continue
            exs.append(Example(stem=stem, choices=choices, label=label))
            if max_samples and len(exs) >= max_samples:
                break
        return exs

    train_examples = to_examples(train_rows, args.max_train_samples) if not args.eval_only else []
    eval_examples = to_examples(eval_rows, args.max_eval_samples)

    if not eval_examples:
        raise SystemExit("No valid eval examples after filtering.")

    if not args.eval_only and not train_examples:
        raise SystemExit("No valid training examples after filtering.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForMultipleChoice.from_pretrained(args.model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def collate(batch: List[Example]) -> Dict[str, torch.Tensor]:
        stems = [b.stem for b in batch]
        # [bs, num_choices]
        choice_texts = [b.choices for b in batch]
        labels = torch.tensor([b.label for b in batch], dtype=torch.long)

        # Flatten across choices to tokenize, then reshape back.
        flat_stems: List[str] = []
        flat_choices: List[str] = []
        for s, cs in zip(stems, choice_texts):
            for c in cs:
                flat_stems.append(s)
                flat_choices.append(c)

        enc = tokenizer(
            flat_stems,
            flat_choices,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )

        # Reshape to [bs, num_choices, seq]
        for k in ("input_ids", "attention_mask"):
            enc[k] = enc[k].view(len(batch), args.num_choices, -1)
        enc["labels"] = labels
        return enc

    train_dl = None
    if not args.eval_only:
        train_dl = DataLoader(
            ScienceQAMCDataset(train_examples),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate,
        )
    eval_dl = DataLoader(ScienceQAMCDataset(eval_examples), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optim = None
    if not args.eval_only:
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    @torch.no_grad()
    def eval_loop() -> float:
        model.eval()
        accs = []
        for batch in eval_dl:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds = torch.argmax(logits, dim=-1)
            accs.append(accuracy(preds, labels))
        acc = float(sum(accs) / max(1, len(accs)))
        print(f"eval_acc={acc:.4f}")
        return acc

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Train split: {args.train_split} examples={len(train_examples)}")
    print(f"Eval  split: {args.eval_split} examples={len(eval_examples)}")
    print(f"Num choices (fixed): {args.num_choices}")
    print(f"Device: {device}")

    if args.eval_only:
        eval_loop()
        return

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        if train_dl is None or optim is None:
            raise RuntimeError("Internal error: train dataloader/optimizer missing in training mode")
        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss
            if loss is None:
                logits = out.logits
                loss = F.cross_entropy(logits, labels)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            pbar.set_postfix(loss=float(loss.item()))

        acc = eval_loop()
        if acc > best:
            best = acc
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)


if __name__ == "__main__":
    main()
