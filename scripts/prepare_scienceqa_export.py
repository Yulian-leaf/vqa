from __future__ import annotations

import argparse
import json
import site
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from tqdm import tqdm


def _avoid_local_shadowing() -> None:
    """Avoid importing this repo's local `datasets/` package.

    This repo contains a top-level `datasets/` folder used by GCN_Training.
    It shadows HuggingFace's `datasets` pip package, so we demote repo paths.
    """

    repo_root = str(Path(__file__).resolve().parent.parent)
    for p in ("", repo_root):
        while p in sys.path:
            sys.path.remove(p)

    # Demote user-site to reduce accidental shadowing of conda env site-packages.
    try:
        user_site = site.getusersitepackages()
    except Exception:  # noqa: BLE001
        user_site = None

    if user_site and user_site in sys.path:
        while user_site in sys.path:
            sys.path.remove(user_site)
        sys.path.append(user_site)


def _iter_split(ds_split: Any, max_samples: int) -> Iterable[Dict[str, Any]]:
    if max_samples == -1:
        for x in ds_split:
            yield x
    else:
        for i, x in enumerate(ds_split):
            if i >= max_samples:
                break
            yield x


def main() -> None:
    _avoid_local_shadowing()

    from datasets import load_dataset  # type: ignore

    ap = argparse.ArgumentParser(description="Download ScienceQA via HuggingFace and export to local images+manifest.")
    ap.add_argument("--out_root", type=str, default="data/scienceqa")
    ap.add_argument("--cache_dir", type=str, default=None)
    ap.add_argument(
        "--splits",
        type=str,
        default="validation,test",
        help="Comma-separated: train,validation,test",
    )
    ap.add_argument("--max_samples", type=int, default=1000, help="Safety cap. Use -1 for all.")
    ap.add_argument("--require_image", action="store_true", help="Only export samples with an image")
    ap.add_argument("--grade", type=str, default=None, help="Optional grade filter, e.g. grade8")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print("Loading dataset: derek-thomas/ScienceQA")
    ds = load_dataset("derek-thomas/ScienceQA", cache_dir=args.cache_dir)

    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    for split in splits:
        if split not in ds:
            raise SystemExit(f"Split not found in dataset: {split}. Available: {list(ds.keys())}")

        images_dir = out_root / "images" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_root / f"{split}_manifest.jsonl"

        rows = []
        exported = 0
        skipped = 0

        it = list(_iter_split(ds[split], int(args.max_samples)))
        for i, sample in enumerate(tqdm(it, desc=f"export {split}")):
            if args.grade is not None:
                if str(sample.get("grade") or "").strip() != str(args.grade).strip():
                    skipped += 1
                    continue

            img = sample.get("image")
            if args.require_image and img is None:
                skipped += 1
                continue

            # Build a stable-ish id.
            sid = sample.get("question_id")
            if sid is None:
                sid = sample.get("id")
            if sid is None:
                sid = f"{split}_{i}"
            sid = str(sid)

            rel_image_path: Optional[str] = None
            if img is not None:
                # HF returns a PIL image.
                image_path = images_dir / f"{sid}.png"
                try:
                    img.save(image_path)
                    rel_image_path = str(image_path.as_posix())
                except Exception:  # noqa: BLE001
                    # Some samples may have non-PIL images or corrupted data.
                    skipped += 1
                    continue

            row = {
                "id": sid,
                "split": split,
                "image_path": rel_image_path,
                "question": sample.get("question"),
                "choices": sample.get("choices"),
                "answer": sample.get("answer"),
                "hint": sample.get("hint"),
                "solution": sample.get("solution"),
                "grade": sample.get("grade"),
                "subject": sample.get("subject"),
                "topic": sample.get("topic"),
                "category": sample.get("category"),
            }
            rows.append(row)
            exported += 1

        with manifest_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"[{split}] images: {images_dir}")
        print(f"[{split}] manifest: {manifest_path}")
        print(f"[{split}] exported={exported} skipped={skipped}")


if __name__ == "__main__":
    raise SystemExit(main())
