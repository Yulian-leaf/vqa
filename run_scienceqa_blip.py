import argparse
import random
import re
import site
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch

# NOTE: This repo already contains a local `datasets/` package (used by GCN_Training).
# That shadows HuggingFace's `datasets` pip package. For this script we need HF datasets,
# so we remove the repo root / CWD from sys.path before importing.
_REPO_ROOT = str(Path(__file__).resolve().parent)
for _p in ("", _REPO_ROOT):
    while _p in sys.path:
        sys.path.remove(_p)

# Prefer conda env site-packages over the user site-packages directory.
# We don't hard-remove user-site, because some users may have installed
# HuggingFace deps there (e.g. `datasets`). Instead, we demote it to the
# end of sys.path to avoid shadowing the conda environment.
try:
    _user_site = site.getusersitepackages()
except Exception:
    _user_site = None

if _user_site and _user_site in sys.path:
    while _user_site in sys.path:
        sys.path.remove(_user_site)
    sys.path.append(_user_site)

from datasets import concatenate_datasets, load_dataset
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_choice_text(x: str) -> str:
    return re.sub(r"\s+", " ", x.strip().lower())


def build_prompt(sample: dict, *, use_hint: bool, use_choices: bool) -> str:
    question = sample.get("question", "").strip()
    hint = (sample.get("hint") or "").strip()
    choices = sample.get("choices") or []

    parts = [f"Question: {question}"]
    if use_hint and hint:
        parts.append(f"Context: {hint}")

    if use_choices and choices:
        # ScienceQA choices is a list[str]
        formatted = " ".join([f"({chr(65+i)}) {c}" for i, c in enumerate(choices)])
        parts.append(f"Choices: {formatted}")
        parts.append(
            "Answer: (choose one option; reply with ONLY the option letter A/B/C/D or the index 0/1/2/3; do NOT reply yes/no)"
        )
    else:
        parts.append("Answer:")

    return "\n".join(parts)


def build_context_prompt(sample: dict, *, use_hint: bool) -> str:
    question = sample.get("question", "").strip()
    hint = (sample.get("hint") or "").strip()

    parts = [f"Question: {question}"]
    if use_hint and hint:
        parts.append(f"Context: {hint}")
    parts.append("Answer:")
    return "\n".join(parts)


def parse_pred_choice(text: str, choices: Optional[list] = None) -> Optional[int]:
    if not text:
        return None

    raw = text.strip()
    raw_lower = raw.lower()

    # First try a leading digit 0-9
    m = re.search(r"\b([0-9])\b", text)
    if m:
        return int(m.group(1))

    # Then try letters A-D
    m = re.search(r"\b([A-D])\b", text.upper())
    if m:
        return ord(m.group(1)) - ord("A")

    # Try matching the textual choice directly.
    if choices:
        norm_choices = [normalize_choice_text(str(c)) for c in choices]
        norm_pred = normalize_choice_text(raw)

        # Exact match
        if norm_pred in norm_choices:
            return norm_choices.index(norm_pred)

        # Heuristics: yes/no often corresponds to true/false.
        if norm_pred in {"yes", "yeah", "y"}:
            for i, c in enumerate(norm_choices):
                if c in {"true", "correct", "yes"}:
                    return i
        if norm_pred in {"no", "nope", "n"}:
            for i, c in enumerate(norm_choices):
                if c in {"false", "incorrect", "no"}:
                    return i

    return None


@torch.inference_mode()
def predict_one(
    processor: BlipProcessor,
    model: BlipForQuestionAnswering,
    image: Image.Image,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int,
    num_beams: int,
) -> str:
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )
    return processor.decode(out_ids[0], skip_special_tokens=True)


@torch.inference_mode()
def predict_choice_by_scoring(
    processor: BlipProcessor,
    model: BlipForQuestionAnswering,
    image: Image.Image,
    context_prompt: str,
    choices: list,
    *,
    device: torch.device,
) -> Tuple[Optional[int], list]:
    if not choices:
        return None, []

    inputs = processor(images=image, text=context_prompt, return_tensors="pt").to(device)

    scores = []
    for i, choice in enumerate(choices):
        choice_text = str(choice)
        labels = processor.tokenizer(
            choice_text,
            return_tensors="pt",
            add_special_tokens=True,
        ).input_ids.to(device)
        labels = labels.clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100

        out = model(**inputs, labels=labels)
        # loss is mean over non-ignored tokens; scale by token count for comparability
        token_count = int((labels != -100).sum().item())
        nll = float(out.loss.item()) * max(token_count, 1)
        scores.append((i, nll, choice_text))

    scores.sort(key=lambda x: x[1])
    best_idx = scores[0][0] if scores else None
    return best_idx, scores


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a BLIP baseline on ScienceQA (image + choices).")
    ap.add_argument("--model_name", type=str, default="Salesforce/blip-vqa-base")
    ap.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="HuggingFace cache directory (recommended to set on Windows for stability).",
    )
    ap.add_argument(
        "--local_model_dir",
        type=str,
        default=None,
        help="If set, download the model snapshot into this folder (resume supported).",
    )
    ap.add_argument("--max_samples", type=int, default=50, help="How many samples to evaluate (after filtering).")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--grade", type=str, default="grade8", help="ScienceQA grade filter.")
    ap.add_argument("--use_hint", action="store_true", help="Include ScienceQA hint/context in the prompt.")
    ap.add_argument("--use_choices", action="store_true", help="Include multiple-choice options in the prompt.")
    ap.add_argument(
        "--mc_scoring",
        action="store_true",
        help="When choices are present, pick the answer by scoring each choice likelihood (recommended).",
    )
    ap.add_argument("--max_new_tokens", type=int, default=10)
    ap.add_argument("--num_beams", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"]) 
    args = ap.parse_args()

    set_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was set but CUDA is not available")

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"Loading model: {args.model_name} on {device} ({torch_dtype})")

    # Pre-download with resume support, then load from the local snapshot path.
    # This is more robust than relying on a single streaming download.
    if args.local_model_dir:
        local_model_dir = Path(args.local_model_dir)
        local_model_dir.mkdir(parents=True, exist_ok=True)
        model_path = snapshot_download(
            repo_id=args.model_name,
            cache_dir=args.cache_dir,
            local_dir=str(local_model_dir),
            local_dir_use_symlinks=False,
            resume_download=True,
        )
    else:
        model_path = snapshot_download(
            repo_id=args.model_name,
            cache_dir=args.cache_dir,
            resume_download=True,
        )

    processor = BlipProcessor.from_pretrained(model_path, cache_dir=args.cache_dir)
    model = BlipForQuestionAnswering.from_pretrained(
        model_path,
        cache_dir=args.cache_dir,
        torch_dtype=torch_dtype,
    )
    model.to(device)
    model.eval()

    print("Loading dataset: derek-thomas/ScienceQA")
    ds = load_dataset("derek-thomas/ScienceQA")
    ds_val_test = concatenate_datasets([ds["validation"], ds["test"]])

    # Match the notebook demo: require image != None and grade==grade8
    filtered = []
    for sample in ds_val_test:
        if sample.get("image") is None:
            continue
        if args.grade and sample.get("grade") != args.grade:
            continue
        filtered.append(sample)

    print(f"Filtered samples: {len(filtered)}")
    if not filtered:
        raise SystemExit("No samples after filtering. Try a different --grade or check dataset.")

    n = min(args.max_samples, len(filtered))
    filtered = filtered[:n]

    correct = 0
    parsed = 0

    for i, sample in enumerate(filtered):
        image = sample["image"]
        if not isinstance(image, Image.Image):
            # datasets can return numpy arrays in some configs
            image = Image.fromarray(image)

        gt = sample.get("answer")

        choices = sample.get("choices") or []
        pred_text = ""
        pred_choice = None
        scored = []

        if args.use_choices and choices and args.mc_scoring:
            context_prompt = build_context_prompt(sample, use_hint=args.use_hint)
            pred_choice, scored = predict_choice_by_scoring(
                processor,
                model,
                image,
                context_prompt,
                choices,
                device=device,
            )
        else:
            prompt = build_prompt(sample, use_hint=args.use_hint, use_choices=args.use_choices)
            pred_text = predict_one(
                processor,
                model,
                image,
                prompt,
                device=device,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
            )
            pred_choice = parse_pred_choice(pred_text, choices)

        if pred_choice is not None:
            parsed += 1

        ok = (pred_choice == gt) if pred_choice is not None else False
        correct += int(ok)

        if i < 5:
            print("=" * 80)
            print(f"#{i}")
            print(f"Q: {sample.get('question')}")
            if args.use_hint:
                print(f"Hint: {sample.get('hint')}")
            if args.use_choices:
                print(f"Choices: {sample.get('choices')}")
            print(f"GT answer (index): {gt}")
            if pred_text:
                print(f"Pred raw: {pred_text!r}")
            if scored:
                top = scored[:3]
                print("Top scored choices:")
                for j, nll, ctext in top:
                    print(f"  idx={j} nll={nll:.2f} text={ctext[:120]!r}")
            print(f"Pred parsed: {pred_choice}")
            print(f"Correct: {ok}")

    acc = correct / len(filtered)
    print("\nDone")
    print(f"accuracy: {acc:.4f} ({correct}/{len(filtered)})")
    print(f"parsed_rate: {parsed/len(filtered):.4f} ({parsed}/{len(filtered)})")


if __name__ == "__main__":
    main()
