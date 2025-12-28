import argparse
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.nn.functional as F

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Missing dependency 'transformers'. Install requirements.txt first."
    ) from exc


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def majority_vote(answers: List[str]) -> str:
    c = Counter(normalize_text(a) for a in answers if isinstance(a, str) and a.strip())
    if not c:
        return ""
    return c.most_common(1)[0][0]


def build_input_text(question: str, image_classes: Optional[List[str]], sep_token: str, use_image_classes: bool) -> str:
    q = (question or "").strip()
    if not use_image_classes:
        return q
    classes = [c.strip() for c in (image_classes or []) if isinstance(c, str) and c.strip()]
    if not classes:
        return q
    # Keep it short to avoid wasting context length.
    classes = classes[:20]
    return f"{q} {sep_token} objects: {', '.join(classes)}"


@dataclass
class Example:
    text: str
    label: int


class TextVQADataset(Dataset):
    def __init__(self, examples: List[Example]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Example:
        return self.examples[idx]


def load_textvqa(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected JSON schema in {path}")


def train_val_split(n: int, val_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    idx = list(range(n))
    rnd = random.Random(seed)
    rnd.shuffle(idx)
    val_n = max(1, int(n * val_ratio))
    return idx[val_n:], idx[:val_n]


def accuracy(pred: torch.Tensor, gold: torch.Tensor) -> float:
    if pred.numel() == 0:
        return 0.0
    return (pred == gold).float().mean().item()


def masked_accuracy(pred: torch.Tensor, gold: torch.Tensor, mask: torch.Tensor) -> float:
    if mask.numel() == 0:
        return 0.0
    mask = mask.bool()
    if mask.sum().item() == 0:
        return 0.0
    return accuracy(pred[mask], gold[mask])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", type=str, default="TextVQA/TextVQA_Val.json")
    ap.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    ap.add_argument("--output_dir", type=str, default="runs/textvqa_textcls")

    ap.add_argument("--top_k", type=int, default=1000, help="Top-K frequent answers to keep as classes")
    ap.add_argument("--use_image_classes", action="store_true", help="Append image_classes as text features")

    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--other_weight",
        type=float,
        default=1.0,
        help="Loss weight for the <other> class (id=0). Set <1 (e.g. 0.1) to reduce <other> dominance.",
    )

    args = ap.parse_args()

    set_seed(args.seed)

    data_path = Path(args.data_path)
    records = load_textvqa(data_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    sep = tokenizer.sep_token or "[SEP]"

    # Build canonical answer per sample
    labels_text = [majority_vote(r.get("answers", [])) for r in records]

    train_idx, val_idx = train_val_split(len(records), args.val_ratio, args.seed)

    train_counts = Counter(labels_text[i] for i in train_idx if labels_text[i])
    most_common = [a for a, _ in train_counts.most_common(args.top_k)]

    # Reserve 0 for <other>
    answer_to_id: Dict[str, int] = {"<other>": 0}
    for i, a in enumerate(most_common, start=1):
        answer_to_id[a] = i

    def to_examples(indices: List[int]) -> List[Example]:
        out: List[Example] = []
        for i in indices:
            rec = records[i]
            label = labels_text[i]
            if not label:
                continue
            label_id = answer_to_id.get(label, 0)
            text = build_input_text(rec.get("question", ""), rec.get("image_classes"), sep, args.use_image_classes)
            if not text:
                continue
            out.append(Example(text=text, label=label_id))
        return out

    train_examples = to_examples(train_idx)
    val_examples = to_examples(val_idx)

    num_labels = len(answer_to_id)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    @torch.no_grad()
    def eval_loop(dl: DataLoader) -> float:
        model.eval()
        all_acc = []
        in_vocab_acc = []
        in_vocab_cov = []
        preds_all = []
        labels_all = []
        for batch in dl:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds = torch.argmax(logits, dim=-1)

            # collect for confusion/analysis
            preds_all.extend(preds.cpu().tolist())
            labels_all.extend(labels.cpu().tolist())

            all_acc.append(accuracy(preds, labels))
            mask = labels != 0
            in_vocab_acc.append(masked_accuracy(preds, labels, mask))
            in_vocab_cov.append(mask.float().mean().item())

        acc_all = float(sum(all_acc) / max(1, len(all_acc)))
        acc_in = float(sum(in_vocab_acc) / max(1, len(in_vocab_acc)))
        cov_in = float(sum(in_vocab_cov) / max(1, len(in_vocab_cov)))
        print(f"val_acc_all={acc_all:.4f} val_acc_in_vocab={acc_in:.4f} val_in_vocab_coverage={cov_in:.4f}")
        # Build simple confusion-like summary (sparse representation)
        from collections import Counter, defaultdict
        conf = defaultdict(lambda: defaultdict(int))
        for g, p in zip(labels_all, preds_all):
            conf[str(g)][str(p)] += 1

        pred_counts = Counter(preds_all)
        # per-class accuracy for most frequent gold labels
        gold_counts = Counter(labels_all)
        correct_by_gold = defaultdict(int)
        for g, p in zip(labels_all, preds_all):
            if g == p:
                correct_by_gold[g] += 1

        top_gold = [g for g, _ in gold_counts.most_common(10)]
        per_class_acc = {str(g): float(correct_by_gold[g]) / gold_counts[g] if gold_counts[g] else 0.0 for g in top_gold}

        # write analysis file
        outp = Path(args.output_dir) / "eval_confusion.json"
        try:
            with outp.open("w", encoding="utf-8") as fo:
                json.dump(
                    {
                        "total_examples": len(labels_all),
                        "val_acc_all": acc_all,
                        "val_acc_in_vocab": acc_in,
                        "val_in_vocab_coverage": cov_in,
                        "pred_counts": pred_counts.most_common(20),
                        "per_class_acc_top_gold": per_class_acc,
                        "confusion_sparse": {g: dict(ps) for g, ps in conf.items()},
                    },
                    fo,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"Wrote eval analysis: {outp}")
            print("Top predicted labels:", pred_counts.most_common(10))
            print("Per-class acc (top gold labels):", per_class_acc)
        except Exception as exc:
            print("Failed to write eval analysis:", exc)
        return acc_all

    def collate(batch: List[Example]) -> Dict[str, torch.Tensor]:
        texts = [b.text for b in batch]
        labels = torch.tensor([b.label for b in batch], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    train_dl = DataLoader(TextVQADataset(train_examples), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(TextVQADataset(val_examples), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Optional class weighting to avoid the classifier collapsing to <other>.
    class_weight = None
    if args.other_weight != 1.0:
        class_weight = torch.ones(num_labels, dtype=torch.float)
        class_weight[0] = float(args.other_weight)
        class_weight = class_weight.to(device)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(Path(args.output_dir) / "answer_vocab.json", "w", encoding="utf-8") as f:
        json.dump({"answer_to_id": answer_to_id}, f, ensure_ascii=False, indent=2)

    print(f"Loaded {len(records)} records")
    print(f"Train examples: {len(train_examples)} | Val examples: {len(val_examples)}")
    print(f"Num labels: {num_labels} (top_k={args.top_k}, <other>=0)")
    print(f"Device: {device}")

    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            if class_weight is None:
                loss = F.cross_entropy(logits, labels)
            else:
                loss = F.cross_entropy(logits, labels, weight=class_weight)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()

            pbar.set_postfix(loss=float(loss.item()))

        val_acc = eval_loop(val_dl)
        print(f"epoch={epoch} val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)

    print(f"best_val_acc={best_val:.4f}")
    print(f"saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
