from __future__ import annotations

import argparse
import json
import os
import site
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def _sanitize_sys_path_for_hf() -> None:
    """Avoid this repo's local `datasets/` package shadowing HuggingFace `datasets`."""

    repo_root = str(Path(__file__).resolve().parents[1])
    for p in ("", repo_root):
        while p in sys.path:
            sys.path.remove(p)

    # Prefer conda env site-packages. Demote user site-packages to the end.
    try:
        user_site = site.getusersitepackages()
    except Exception:
        user_site = None

    if user_site and user_site in sys.path:
        while user_site in sys.path:
            sys.path.remove(user_site)
        sys.path.append(user_site)


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _iter_splits(ds, splits: List[str]):
    for s in splits:
        if s not in ds:
            raise ValueError(f"Split '{s}' not found. Available: {list(ds.keys())}")
        yield s, ds[s]


def main() -> None:
    ap = argparse.ArgumentParser(description="Export ScienceQA (HF) to a local folder with images + jsonl")
    ap.add_argument("--out_dir", type=str, default="data/ScienceQA")
    ap.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help=(
            "Optional HuggingFace cache directory. On Windows / long-lived envs this is recommended. "
            "If set, the script will also set HF_HOME/HF_DATASETS_CACHE to isolate caches and avoid "
            "incompatible metadata from previous datasets versions."
        ),
    )
    ap.add_argument(
        "--splits",
        type=str,
        default="validation,test",
        help="Comma-separated splits to export (e.g. train,validation,test)",
    )
    ap.add_argument("--max_samples", type=int, default=-1, help="<=0 means all")
    ap.add_argument("--grade", type=str, default=None, help="Optional filter, e.g. grade8")
    ap.add_argument("--require_image", action="store_true", help="Only keep samples with image != None")
    args = ap.parse_args()

    # If the machine has an older/incompatible cached DatasetInfo, `datasets` may crash
    # while parsing `dataset_info.json`. Using an isolated cache directory is the
    # most robust fix.
    if args.cache_dir:
        cache_dir = str(Path(args.cache_dir).resolve())
        os.environ.setdefault("HF_HOME", cache_dir)
        os.environ.setdefault("HF_DATASETS_CACHE", cache_dir)

    _sanitize_sys_path_for_hf()
    from datasets import load_dataset  # type: ignore

    out_dir = Path(args.out_dir)
    _safe_mkdir(out_dir)

    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    print(f"Loading HF dataset: derek-thomas/ScienceQA splits={splits}")
    ds = load_dataset("derek-thomas/ScienceQA", cache_dir=args.cache_dir)

    exported_total = 0
    for split_name, split_ds in _iter_splits(ds, splits):
        images_dir = out_dir / "images" / split_name
        _safe_mkdir(images_dir)
        out_jsonl = out_dir / f"{split_name}.jsonl"

        print(f"Exporting split={split_name} -> {out_jsonl}")
        wrote = 0
        kept = 0

        with out_jsonl.open("w", encoding="utf-8") as f:
            for i, sample in enumerate(split_ds):
                if args.max_samples and args.max_samples > 0 and kept >= args.max_samples:
                    break

                if args.grade and str(sample.get("grade") or "") != str(args.grade):
                    continue

                img = sample.get("image")
                if args.require_image and img is None:
                    continue

                # Build an id
                sid = str(sample.get("qid") or sample.get("id") or i)

                image_file = None
                if img is not None:
                    # HF returns PIL Image
                    image_file = f"images/{split_name}/{sid}.png"
                    img_path = out_dir / image_file
                    try:
                        img.save(img_path)
                    except Exception:
                        # Fallback: convert to RGB then save
                        img = img.convert("RGB")
                        img.save(img_path)

                record = {
                    "id": sid,
                    "split": split_name,
                    "question": sample.get("question"),
                    "hint": sample.get("hint"),
                    "choices": sample.get("choices"),
                    "answer": sample.get("answer"),
                    "image_file": image_file,
                    "grade": sample.get("grade"),
                    "subject": sample.get("subject"),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1

                if kept % 500 == 0:
                    print(f"  kept={kept}")

        exported_total += kept
        print(f"Split done: {split_name} kept={kept}")

    manifest = {
        "dataset": "derek-thomas/ScienceQA",
        "out_dir": str(out_dir.as_posix()),
        "splits": splits,
        "exported_total": exported_total,
        "grade": args.grade,
        "require_image": bool(args.require_image),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
