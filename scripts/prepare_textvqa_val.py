from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import requests
from tqdm import tqdm


def _safe_filename(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s.strip())
    return s[:200] if s else "file"


def _pick_url(rec: dict) -> Optional[str]:
    # Prefer the smaller/normalized url when available.
    for k in ("flickr_300k_url", "flickr_original_url", "url", "image_url"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _guess_ext(url: str) -> str:
    # Very rough; default to jpg.
    m = re.search(r"\.(jpg|jpeg|png|bmp|webp)(?:\?|$)", url.lower())
    if not m:
        return ".jpg"
    ext = m.group(1)
    return ".jpg" if ext == "jpeg" else f".{ext}"


@dataclass(frozen=True)
class Task:
    image_id: str
    url: str
    out_path: Path


def _download_one(
    session: requests.Session,
    task: Task,
    *,
    timeout: float,
    retries: int,
    user_agent: str,
) -> Tuple[str, bool, str]:
    """Return (image_id, ok, msg)."""

    if task.out_path.exists() and task.out_path.stat().st_size > 0:
        return task.image_id, True, "exists"

    task.out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = task.out_path.with_suffix(task.out_path.suffix + ".part")

    headers = {"User-Agent": user_agent}
    last_exc: Optional[Exception] = None

    for attempt in range(1, retries + 2):
        try:
            with session.get(task.url, headers=headers, timeout=timeout, stream=True) as r:
                r.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                tmp_path.replace(task.out_path)
                return task.image_id, True, "downloaded"
            return task.image_id, False, "empty_download"
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            # Backoff a bit.
            time.sleep(min(2.0 * attempt, 5.0))

    return task.image_id, False, f"failed: {last_exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare TextVQA val split: download images + write a local manifest.")
    ap.add_argument("--input_json", type=str, default="TextVQA/TextVQA_Val.json")
    ap.add_argument("--out_root", type=str, default="data/textvqa")
    ap.add_argument("--split", type=str, default="val")
    ap.add_argument(
        "--max_images",
        type=int,
        default=1000,
        help="Safety cap. Use -1 to download all images (can be large).",
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument(
        "--user_agent",
        type=str,
        default="magic-vqa-dataset-prep/1.0 (contact: local)",
        help="Some hosts block default python user agents.",
    )
    args = ap.parse_args()

    input_path = Path(args.input_json)
    if not input_path.exists():
        raise SystemExit(f"Input JSON not found: {input_path}")

    out_root = Path(args.out_root)
    images_dir = out_root / "images" / args.split
    manifest_path = out_root / f"{args.split}_manifest.jsonl"

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise SystemExit("Unexpected schema: expected a dict with a 'data' list")

    records = payload["data"]
    if args.max_images != -1:
        records = records[: args.max_images]

    tasks: list[Task] = []
    manifest_lines = []

    for rec in records:
        image_id = str(rec.get("image_id") or "").strip()
        if not image_id:
            continue
        url = _pick_url(rec)
        if not url:
            continue
        ext = _guess_ext(url)
        out_path = images_dir / f"{_safe_filename(image_id)}{ext}"
        tasks.append(Task(image_id=image_id, url=url, out_path=out_path))

        # Write manifest line now (even if download later fails); add status later.
        manifest_lines.append(
            {
                "image_id": image_id,
                "url": url,
                "local_path": str(out_path.as_posix()),
                "question": rec.get("question"),
                "answers": rec.get("answers"),
                "question_id": rec.get("question_id"),
                "set_name": rec.get("set_name"),
            }
        )

    if not tasks:
        raise SystemExit("No downloadable items found in input JSON")

    ok_count = 0
    fail_count = 0
    status: dict[str, str] = {}

    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futures = [
                ex.submit(
                    _download_one,
                    session,
                    t,
                    timeout=float(args.timeout),
                    retries=int(args.retries),
                    user_agent=str(args.user_agent),
                )
                for t in tasks
            ]

            for fut in tqdm(as_completed(futures), total=len(futures), desc="downloading"):
                image_id, ok, msg = fut.result()
                status[image_id] = msg
                if ok:
                    ok_count += 1
                else:
                    fail_count += 1

    out_root.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest_lines:
            row["download_status"] = status.get(row["image_id"], "unknown")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Images dir: {images_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Downloaded/exists: {ok_count} | Failed: {fail_count} | Total: {len(tasks)}")


if __name__ == "__main__":
    raise SystemExit(main())
