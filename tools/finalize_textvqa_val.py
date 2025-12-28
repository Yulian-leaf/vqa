from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Set, Tuple


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _load_textvqa(path: Path) -> Tuple[str, List[dict]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or "data" not in obj:
        raise ValueError(f"Unexpected schema: {path}")
    dataset_type = str(obj.get("dataset_type") or "")
    data = obj.get("data")
    if not isinstance(data, list):
        raise ValueError(f"Unexpected 'data' type in {path}")
    return dataset_type, data


def _iter_existing_image_ids(images_dir: Path) -> Set[str]:
    if not images_dir.exists():
        return set()
    ids: Set[str] = set()
    for p in images_dir.iterdir():
        if not p.is_file():
            continue
        # image filenames are like {image_id}.jpg/.png
        stem = p.stem
        if stem:
            ids.add(stem)
    return ids


def _pick_url(rec: dict) -> Optional[str]:
    for k in ("flickr_300k_url", "flickr_original_url"):
        u = rec.get(k)
        if isinstance(u, str) and u.strip():
            return u.strip()
    return None


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Finalize TextVQA val: generate a filtered annotation JSON that only keeps samples whose images exist locally, "
            "and export a failures jsonl based on val_manifest.jsonl if present."
        )
    )
    ap.add_argument("--input_json", type=str, default="TextVQA/TextVQA_Val.json")
    ap.add_argument("--out_dir", type=str, default="data/textvqa")
    ap.add_argument("--split", type=str, default=None)
    ap.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Override images dir (defaults to <out_dir>/images/<split>)",
    )
    ap.add_argument(
        "--write_missing",
        action="store_true",
        help="Write missing_<split>.jsonl and missing_<split>_image_ids.txt based on local image existence",
    )
    args = ap.parse_args()

    input_json = Path(args.input_json)
    dataset_type, records = _load_textvqa(input_json)
    split = args.split or dataset_type or "val"

    out_dir = Path(args.out_dir)
    images_dir = Path(args.images_dir) if args.images_dir else (out_dir / "images" / split)

    _safe_mkdir(out_dir)

    existing_ids = _iter_existing_image_ids(images_dir)
    if not existing_ids:
        raise SystemExit(
            f"No images found under {images_dir}. Did you run tools/prepare_textvqa_images.py first?"
        )

    kept: List[dict] = []
    missing_records: List[dict] = []
    dropped = 0
    for rec in records:
        image_id = str(rec.get("image_id") or "")
        if image_id and image_id in existing_ids:
            kept.append(rec)
        else:
            dropped += 1
            if args.write_missing:
                missing_records.append(
                    {
                        "image_id": image_id,
                        "question_id": rec.get("question_id"),
                        "url": _pick_url(rec),
                        "reason": "missing_local_image",
                    }
                )

    # Write filtered annotations
    annotations_dir = out_dir / "annotations"
    _safe_mkdir(annotations_dir)
    filtered_path = annotations_dir / f"TextVQA_{split}_with_images.json"

    out_obj = {
        "dataset_type": split,
        "dataset_name": "textvqa",
        "data": kept,
        "meta": {
            "source_json": str(input_json.as_posix()),
            "images_dir": str(images_dir.as_posix()),
            "filtered_reason": "keep only records whose image_id file exists locally",
        },
    }
    filtered_path.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")

    missing_path = out_dir / f"missing_{split}.jsonl"
    missing_ids_path = out_dir / f"missing_{split}_image_ids.txt"
    failures_path = out_dir / f"failed_{split}.jsonl"  # backward-compatible alias

    missing_unique_ids: Set[str] = set()
    if args.write_missing:
        with missing_path.open("w", encoding="utf-8") as f:
            for r in missing_records:
                iid = r.get("image_id")
                if isinstance(iid, str) and iid:
                    missing_unique_ids.add(iid)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        missing_ids_path.write_text("\n".join(sorted(missing_unique_ids)) + "\n", encoding="utf-8")
        failures_path.write_text(missing_path.read_text(encoding="utf-8"), encoding="utf-8")

    # Final manifest
    manifest_path = out_dir / f"manifest_{split}_final.json"
    manifest = {
        "dataset": "TextVQA",
        "split": split,
        "source_json": str(input_json.as_posix()),
        "images_dir": str(images_dir.as_posix()),
        "records_total": len(records),
        "records_kept_with_images": len(kept),
        "records_dropped_missing_image": dropped,
        "unique_images_present": len(existing_ids),
        "filtered_annotations": str(filtered_path.as_posix()),
        "missing_jsonl": str(missing_path.as_posix()) if args.write_missing else None,
        "missing_image_ids": str(missing_ids_path.as_posix()) if args.write_missing else None,
        "failures_jsonl": str(failures_path.as_posix()) if args.write_missing else None,
        "notes": [
            "TextVQA image URLs can permanently expire (HTTP 404/410).",
            "This finalization makes the dataset usable by dropping samples without local images.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"TextVQA {split}: total={len(records)} kept={len(kept)} dropped={dropped}")
    print(f"Images present: {len(existing_ids)} under {images_dir}")
    print(f"Wrote filtered annotations: {filtered_path}")
    if args.write_missing:
        print(f"Wrote missing: {missing_path} (records={len(missing_records)})")
        print(f"Wrote missing ids: {missing_ids_path} (unique_images={len(missing_unique_ids)})")
        print(f"Wrote failures alias: {failures_path}")
    print(f"Wrote final manifest: {manifest_path}")


if __name__ == "__main__":
    main()
