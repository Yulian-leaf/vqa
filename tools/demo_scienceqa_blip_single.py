from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import sys

# Allow importing repo-root scripts when this file is executed as `python tools/...py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing dependency 'torch'.\n"
        "请用安装了依赖的 Python 解释器运行（例如 conda 环境 vic），或先执行：pip install -r requirements.txt\n"
        "在 Windows + conda 下通常类似：C:/ProgramData/Anaconda3/envs/vic/python.exe tools/demo_scienceqa_blip_single.py ..."
    ) from exc

from PIL import Image

try:
    from transformers import BlipForQuestionAnswering, BlipProcessor
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing dependency 'transformers'.\n"
        "请先执行：pip install -r requirements.txt"
    ) from exc

# Reuse the exact prompt + scoring logic from training for consistency.
from train_scienceqa_blip import (
    _read_jsonl,
    _score_choice_nll,
    _score_choices_nll_batch,
    build_prompt,
)


def _pick_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda was set but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_row(rows: List[dict], *, index: Optional[int], sample_id: Optional[str]) -> Dict[str, Any]:
    if sample_id is not None:
        for r in rows:
            if str(r.get("id")) == str(sample_id):
                return r
        raise SystemExit(f"Sample id not found: {sample_id}")

    if index is None:
        index = 0
    if index < 0 or index >= len(rows):
        raise SystemExit(f"--index out of range: {index} (n={len(rows)})")
    return rows[index]


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Demo: run single-sample ScienceQA prediction using a fine-tuned BLIP checkpoint (choice scoring)."
    )
    ap.add_argument("--model_dir", type=str, default="runs/scienceqa_blip_full", help="Local fine-tuned checkpoint dir")
    ap.add_argument("--data_dir", type=str, default="data/scienceqa", help="Local ScienceQA prepared folder")
    ap.add_argument("--split", type=str, default="validation", help="jsonl split name (train/validation/test)")
    ap.add_argument("--index", type=int, default=0, help="Row index in split jsonl")
    ap.add_argument("--id", type=str, default=None, help="Optional sample id to locate instead of --index")

    ap.add_argument("--use_hint", action="store_true", help="Include hint/context in the prompt")
    ap.add_argument("--use_choices_in_prompt", action="store_true", help="Include formatted choices in the prompt")

    ap.add_argument("--max_question_length", type=int, default=192)
    ap.add_argument("--max_answer_length", type=int, default=32)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--topk", type=int, default=4, help="How many choices to print with scores")
    args = ap.parse_args()

    device = _pick_device(args.device)

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise SystemExit(f"Missing model_dir: {model_dir}")

    data_dir = Path(args.data_dir)
    jsonl_path = data_dir / f"{args.split}.jsonl"
    if not jsonl_path.exists():
        raise SystemExit(f"Missing split file: {jsonl_path}")

    rows = _read_jsonl(jsonl_path)
    row = _load_row(rows, index=args.index, sample_id=args.id)

    image_file = row.get("image_file")
    if not image_file:
        raise SystemExit("Sample has no image_file")
    img_path = data_dir / str(image_file)
    if not img_path.exists():
        raise SystemExit(f"Image not found: {img_path}")

    choices = [str(c) for c in (row.get("choices") or [])]
    if not choices:
        raise SystemExit("Sample has no choices")

    gt_idx = row.get("answer")
    gt_idx = int(gt_idx) if isinstance(gt_idx, int) or (isinstance(gt_idx, str) and gt_idx.isdigit()) else None

    prompt = build_prompt(row, use_hint=args.use_hint, use_choices_in_prompt=args.use_choices_in_prompt)

    processor = BlipProcessor.from_pretrained(model_dir)
    model = BlipForQuestionAnswering.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    image = Image.open(img_path).convert("RGB")
    enc = processor(
        images=image,
        text=prompt,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=args.max_question_length,
    )

    pixel_values = enc["pixel_values"].squeeze(0)
    input_ids = enc["input_ids"].squeeze(0)
    attention_mask = enc["attention_mask"].squeeze(0)

    # Try fast batched scoring first; fall back to per-choice loss scoring if
    # the current transformers BLIP output does not expose logits.
    try:
        nlls = _score_choices_nll_batch(
            model,
            processor,
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            choice_texts=choices,
            device=device,
            max_answer_length=args.max_answer_length,
        )
    except Exception:
        nlls = [
            _score_choice_nll(
                model,
                processor,
                pixel_values=pixel_values.to(device),
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                choice_text=str(c),
                device=device,
            )
            for c in choices
        ]

    ranked = sorted(list(enumerate(nlls)), key=lambda x: x[1])
    pred_idx = ranked[0][0] if ranked else None

    def _letter(i: int) -> str:
        return chr(ord("A") + i)

    sample_id = row.get("id")
    question = (row.get("question") or "").strip()

    print("=" * 80)
    print(f"model_dir: {model_dir}")
    print(f"split: {args.split}  index: {args.index}  id: {sample_id}")
    print(f"image: {img_path}")
    print("-")
    print(f"Q: {question}")
    if args.use_hint and row.get("hint"):
        print(f"hint: {(row.get('hint') or '').strip()}")
    print("-")
    print("prompt:\n" + prompt)
    print("-")

    if pred_idx is not None:
        print(f"PRED: {_letter(pred_idx)} ({pred_idx})  text={choices[pred_idx]}")
    else:
        print("PRED: (none)")

    if gt_idx is not None and 0 <= gt_idx < len(choices):
        ok = (pred_idx == gt_idx)
        print(f"GT  : {_letter(gt_idx)} ({gt_idx})  text={choices[gt_idx]}  correct={ok}")

    print("-")
    k = min(max(args.topk, 1), len(ranked))
    print(f"Top-{k} (lower NLL is better):")
    for i, (ci, nll) in enumerate(ranked[:k], start=1):
        print(f"  {i:>2}. {_letter(ci)} ({ci})  nll={nll:.4f}  text={choices[ci]}")

    print("=" * 80)


if __name__ == "__main__":
    main()
