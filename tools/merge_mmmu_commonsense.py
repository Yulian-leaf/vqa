from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_commonsense(path: Path) -> Dict[str, dict]:
    """Load *_commonsense.json and map by id."""
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Unexpected commonsense schema: {path}")
    out: Dict[str, dict] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        mid = item.get("id")
        if isinstance(mid, str) and mid:
            out[mid] = item
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Merge MMMU official samples with MAGIC-VQA commonsense outputs. "
            "Note: this repo does NOT contain MMMU original questions/images; you must provide them."
        )
    )
    ap.add_argument("--mmmu_official_json", type=str, required=True, help="Path to official MMMU samples JSON (list[dict])")
    ap.add_argument("--commonsense_json", type=str, required=True, help="Path to one *_commonsense.json in MMMU/")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    official_path = Path(args.mmmu_official_json)
    commonsense_path = Path(args.commonsense_json)
    out_path = Path(args.out_json)

    official = load_json(official_path)
    if not isinstance(official, list):
        raise ValueError("Expected official MMMU JSON to be a list of dict samples")

    cs_map = load_commonsense(commonsense_path)

    merged = []
    missing = 0
    for s in official:
        if not isinstance(s, dict):
            continue
        sid = s.get("id")
        if not isinstance(sid, str):
            merged.append(s)
            continue
        cs = cs_map.get(sid)
        if cs is None:
            missing += 1
            merged.append(s)
        else:
            out = dict(s)
            out["question_commonsense"] = cs.get("question_commonsense")
            out["image_commonsense"] = cs.get("image_commonsense")
            merged.append(out)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"merged": merged, "missing_commonsense": missing}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote: {out_path} (merged={len(merged)} missing_commonsense={missing})")


if __name__ == "__main__":
    main()
