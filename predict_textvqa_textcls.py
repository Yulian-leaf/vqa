import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import torch

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Missing dependency 'transformers'. Install requirements.txt first."
    ) from exc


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
    classes = classes[:20]
    return f"{q} {sep_token} objects: {', '.join(classes)}"


def load_textvqa(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected JSON schema in {path}")


def invert_answer_vocab(answer_to_id: Dict[str, int]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for a, i in answer_to_id.items():
        out[int(i)] = a
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, default="runs/textvqa_textcls_smoke2")
    ap.add_argument("--data_path", type=str, default="TextVQA/TextVQA_Val.json")
    ap.add_argument("--use_image_classes", action="store_true")

    ap.add_argument("--num_examples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topn", type=int, default=5)
    ap.add_argument("--question_id", type=int, default=None, help="If set, only run this question_id")
    ap.add_argument(
        "--only_in_vocab",
        action="store_true",
        help="Only show examples whose GT majority answer is within the trained top_k vocab (i.e. not mapped to <other>)",
    )
    ap.add_argument(
        "--max_scan",
        type=int,
        default=50000,
        help="Max records to scan when --only_in_vocab is set (safety for very large datasets)",
    )

    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    vocab_path = model_dir / "answer_vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(f"Missing {vocab_path} (expected from training run)")

    answer_to_id = json.loads(vocab_path.read_text(encoding="utf-8"))["answer_to_id"]
    id_to_answer = invert_answer_vocab(answer_to_id)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    records = load_textvqa(Path(args.data_path))

    if args.question_id is not None:
        chosen = [r for r in records if int(r.get("question_id", -1)) == int(args.question_id)]
        if not chosen:
            raise ValueError(f"question_id={args.question_id} not found")
    else:
        rnd = random.Random(args.seed)
        if args.only_in_vocab:
            eligible = []
            for rec in records[: min(len(records), args.max_scan)]:
                gt = majority_vote(rec.get("answers", []))
                gt_id = answer_to_id.get(gt, 0)
                if gt_id != 0:
                    eligible.append(rec)
            if not eligible:
                raise ValueError(
                    "No in-vocab examples found. Try increasing --top_k during training or disable --only_in_vocab."
                )
            chosen = rnd.sample(eligible, k=min(args.num_examples, len(eligible)))
        else:
            chosen = rnd.sample(records, k=min(args.num_examples, len(records)))

    sep = tokenizer.sep_token or "[SEP]"

    for rec in chosen:
        qid = rec.get("question_id")
        question = rec.get("question", "")
        answers = rec.get("answers", [])
        gt = majority_vote(answers)
        gt_id = answer_to_id.get(gt, 0)
        in_vocab = gt_id != 0

        text = build_input_text(question, rec.get("image_classes"), sep, args.use_image_classes)
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            logits = model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1)

        topn = min(args.topn, probs.numel())
        top_probs, top_ids = torch.topk(probs, k=topn)

        print("=" * 80)
        print(f"question_id: {qid}")
        print(f"Q: {question}")
        if args.use_image_classes:
            classes = rec.get("image_classes") or []
            print(f"image_classes(top10): {classes[:10]}")
        print(f"GT majority: {gt!r} | gt_id={gt_id} | in_vocab={in_vocab}")
        print("Predictions:")
        for p, i in zip(top_probs.tolist(), top_ids.tolist()):
            ans = id_to_answer.get(int(i), "<unk>")
            print(f"  - {ans!r}\tprob={p:.4f}\tid={i}")


if __name__ == "__main__":
    main()
