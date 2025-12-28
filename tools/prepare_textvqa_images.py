from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import requests


@dataclass
class DownloadResult:
    image_id: str
    ok: bool
    url: str
    out_path: Path
    error: Optional[str] = None


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _pick_url(rec: dict) -> Optional[str]:
    # Prefer the resized URL (usually more stable) then fall back.
    for k in ("flickr_300k_url", "flickr_original_url"):
        u = rec.get(k)
        if isinstance(u, str) and u.strip():
            return u.strip()
    return None


def _guess_ext_from_url(url: str) -> str:
    # Keep it simple; default to jpg.
    lowered = url.lower().split("?")[0]
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        if lowered.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    return ".jpg"


def _download_one(
    session: requests.Session,
    image_id: str,
    url: str,
    out_path: Path,
    *,
    timeout: float,
    retries: int,
    sleep_base: float,
) -> DownloadResult:
    _safe_mkdir(out_path.parent)

    if out_path.exists() and out_path.stat().st_size > 0:
        return DownloadResult(image_id=image_id, ok=True, url=url, out_path=out_path)

    last_err: Optional[str] = None
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")
            out_path.write_bytes(resp.content)
            if out_path.stat().st_size == 0:
                raise RuntimeError("downloaded empty file")
            return DownloadResult(image_id=image_id, ok=True, url=url, out_path=out_path)
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(sleep_base * (2**attempt))
            else:
                break

    return DownloadResult(image_id=image_id, ok=False, url=url, out_path=out_path, error=last_err)


def load_textvqa_json(path: Path) -> Tuple[str, List[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "data" not in data:
        raise ValueError(f"Unexpected schema: {path}")
    dataset_type = str(data.get("dataset_type") or "")
    records = data.get("data")
    if not isinstance(records, list):
        raise ValueError(f"Unexpected 'data' type in {path}")
    return dataset_type, records


def main() -> None:
    ap = argparse.ArgumentParser(description="Download TextVQA images from URLs in TextVQA_Val.json")
    ap.add_argument("--input_json", type=str, default="TextVQA/TextVQA_Val.json")
    ap.add_argument("--out_dir", type=str, default="data/TextVQA")
    ap.add_argument(
        "--split",
        type=str,
        default=None,
        help="Override split name (defaults to dataset_type in JSON, usually 'val')",
    )
    ap.add_argument("--max_images", type=int, default=-1, help="<=0 means all")
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--sleep_base", type=float, default=0.5)
    args = ap.parse_args()

    input_json = Path(args.input_json)
    dataset_type, records = load_textvqa_json(input_json)
    split = args.split or dataset_type or "val"

    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images" / split
    _safe_mkdir(images_dir)

    failures_path = out_dir / f"failed_{split}.jsonl"

    # Build jobs
    jobs: List[Tuple[str, str, Path]] = []
    skipped_no_url = 0
    for rec in records:
        image_id = str(rec.get("image_id") or "")
        if not image_id:
            continue
        url = _pick_url(rec)
        if not url:
            skipped_no_url += 1
            continue
        ext = _guess_ext_from_url(url)
        out_path = images_dir / f"{image_id}{ext}"
        jobs.append((image_id, url, out_path))

    if args.max_images and args.max_images > 0:
        jobs = jobs[: args.max_images]

    print(f"Input: {input_json}")
    print(f"Split: {split}")
    print(f"Records: {len(records)} | With URL: {len(jobs)} | No URL: {skipped_no_url}")
    print(f"Output images dir: {images_dir}")

    ok = 0
    fail = 0
    t0 = time.time()

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "magic-vqa-data-prep/1.0 (TextVQA downloader; for research use)",
        }
    )

    with ThreadPoolExecutor(max_workers=max(1, int(args.num_workers))) as ex:
        futs = [
            ex.submit(
                _download_one,
                session,
                image_id,
                url,
                out_path,
                timeout=float(args.timeout),
                retries=int(args.retries),
                sleep_base=float(args.sleep_base),
            )
            for (image_id, url, out_path) in jobs
        ]

        with failures_path.open("w", encoding="utf-8") as fail_f:
            for i, fut in enumerate(as_completed(futs), start=1):
                r = fut.result()
                if r.ok:
                    ok += 1
                else:
                    fail += 1
                    print(f"[FAIL] {r.image_id} url={r.url} err={r.error}")
                    fail_f.write(
                        json.dumps(
                            {
                                "image_id": r.image_id,
                                "url": r.url,
                                "out_path": str(r.out_path.as_posix()),
                                "error": r.error,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                if i % 200 == 0 or i == len(futs):
                    print(f"Progress: {i}/{len(futs)} ok={ok} fail={fail}")

    dt = time.time() - t0
    print(f"Done: ok={ok} fail={fail} elapsed={dt:.1f}s")

    # Write a small manifest for downstream use.
    manifest_path = out_dir / f"manifest_{split}.json"
    manifest = {
        "input_json": str(input_json.as_posix()),
        "split": split,
        "images_dir": str(images_dir.as_posix()),
        "downloaded_ok": ok,
        "downloaded_fail": fail,
        "failures_jsonl": str(failures_path.as_posix()),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
