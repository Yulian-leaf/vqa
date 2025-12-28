from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _iter_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def _count_files(dir_path: Path, exts: Optional[Set[str]] = None) -> int:
    if not dir_path.exists():
        return 0
    n = 0
    for p in dir_path.iterdir():
        if not p.is_file():
            continue
        if exts is not None and p.suffix.lower() not in exts:
            continue
        n += 1
    return n


def _unique_image_ids_from_failed_jsonl(path: Path) -> Tuple[int, int]:
    if not path.exists():
        return 0, 0
    ids: Set[str] = set()
    lines = 0
    for r in _iter_jsonl(path):
        lines += 1
        iid = r.get("image_id")
        if isinstance(iid, str) and iid:
            ids.add(iid)
    return lines, len(ids)


def main() -> None:
    out_path = ROOT / "DATA_STATUS.md"
    today = date.today().isoformat()

    # --- TextVQA ---
    textvqa_dir = ROOT / "data" / "textvqa"
    textvqa_manifest = textvqa_dir / "manifest_val.json"
    textvqa_final = textvqa_dir / "manifest_val_final.json"
    textvqa_images = textvqa_dir / "images" / "val"
    textvqa_failed = textvqa_dir / "failed_val.jsonl"
    textvqa_missing = textvqa_dir / "missing_val.jsonl"

    textvqa_manifest_obj = _read_json(textvqa_manifest) if textvqa_manifest.exists() else {}
    textvqa_final_obj = _read_json(textvqa_final) if textvqa_final.exists() else {}

    textvqa_images_count = _count_files(textvqa_images, exts={".jpg", ".jpeg", ".png", ".webp"})
    missing_lines, missing_unique = _unique_image_ids_from_failed_jsonl(
        textvqa_missing if textvqa_missing.exists() else textvqa_failed
    )

    # --- ScienceQA ---
    scienceqa_dir = ROOT / "data" / "scienceqa"
    scienceqa_manifest = scienceqa_dir / "manifest.json"
    scienceqa_manifest_obj = _read_json(scienceqa_manifest) if scienceqa_manifest.exists() else {}

    scienceqa_splits = list(scienceqa_manifest_obj.get("splits") or [])
    if not scienceqa_splits:
        # fallback to files present
        scienceqa_splits = []
        for p in scienceqa_dir.glob("*.jsonl"):
            scienceqa_splits.append(p.stem)

    scienceqa_split_stats: List[str] = []
    total_scienceqa = 0
    for split in scienceqa_splits:
        jsonl = scienceqa_dir / f"{split}.jsonl"
        images_dir = scienceqa_dir / "images" / split
        n_jsonl = _count_jsonl_lines(jsonl)
        n_imgs = _count_files(images_dir, exts={".png"})
        total_scienceqa += n_jsonl
        scienceqa_split_stats.append(f"  - {split}: jsonl={n_jsonl}, images={n_imgs}")

    # quick consistency check (sample a few records)
    scienceqa_missing_image_file = 0
    checked = 0
    for split in scienceqa_splits:
        jsonl = scienceqa_dir / f"{split}.jsonl"
        for r in _iter_jsonl(jsonl):
            image_file = r.get("image_file")
            if image_file:
                img_path = scienceqa_dir / str(image_file)
                checked += 1
                if not img_path.exists():
                    scienceqa_missing_image_file += 1
            if checked >= 200:
                break
        if checked >= 200:
            break

    # --- MMMU ---
    mmmu_source_dir = ROOT / "MMMU"
    mmmu_out_dir = ROOT / "data" / "mmmu"
    mmmu_commonsense_files = sorted(mmmu_source_dir.glob("*_commonsense.json")) if mmmu_source_dir.exists() else []

    # Write report
    lines: List[str] = []
    lines.append(f"# 数据集补齐最终状态（{today}）")
    lines.append("")
    lines.append("本报告基于当前 workspace 本地文件生成，用于确认 TextVQA / ScienceQA / MMMU 的补齐完成度与可用性。")
    lines.append("")

    lines.append("## 1) TextVQA")
    lines.append("")
    lines.append(f"- 目录：`data/textvqa/`")
    if textvqa_final.exists():
        lines.append(f"- 最终 manifest：`{textvqa_final.as_posix()}`")
    if textvqa_dir.exists():
        lines.append(f"- 图片目录：`{textvqa_images.as_posix()}`（实际文件数：{textvqa_images_count}）")
    if textvqa_missing.exists() or textvqa_failed.exists():
        p = textvqa_missing if textvqa_missing.exists() else textvqa_failed
        lines.append(f"- 缺图清单：`{p.as_posix()}`（行数：{missing_lines}，去重 image_id：{missing_unique}）")

    if textvqa_manifest_obj:
        ok = textvqa_manifest_obj.get("downloaded_ok")
        fail = textvqa_manifest_obj.get("downloaded_fail")
        lines.append(f"- 下载汇总（来自 manifest_val.json）：ok={ok} fail={fail}")

    if textvqa_final_obj:
        lines.append(
            "- 标注过滤（只保留本地有图样本）："
            f"total={textvqa_final_obj.get('records_total')} "
            f"kept={textvqa_final_obj.get('records_kept_with_images')} "
            f"dropped={textvqa_final_obj.get('records_dropped_missing_image')}"
        )
        lines.append(f"- 最终标注：`{textvqa_final_obj.get('filtered_annotations')}`")

    lines.append("")
    lines.append("说明：TextVQA 的图片源是 Flickr URL，存在不可恢复的 404/410；最终做法是生成 ‘with_images’ 标注以保证训练/评测不被缺图打断。")
    lines.append("")

    lines.append("## 2) ScienceQA")
    lines.append("")
    lines.append(f"- 目录：`data/scienceqa/`")
    if scienceqa_manifest.exists():
        lines.append(f"- manifest：`{scienceqa_manifest.as_posix()}`")
        lines.append(
            f"- 导出设置：require_image={scienceqa_manifest_obj.get('require_image')} grade={scienceqa_manifest_obj.get('grade')}"
        )
        lines.append(f"- 导出总条数（manifest 记录）：{scienceqa_manifest_obj.get('exported_total')}")
    if scienceqa_split_stats:
        lines.append("- 分 split 统计：")
        lines.extend(scienceqa_split_stats)
    lines.append(f"- 抽样一致性检查：checked={checked} missing_image_file={scienceqa_missing_image_file}")
    lines.append("")

    lines.append("## 3) MMMU")
    lines.append("")
    lines.append(f"- 仓库内可用文件：`MMMU/*_commonsense.json`（数量：{len(mmmu_commonsense_files)}）")
    lines.append(f"- 输出目录（已创建）：`{mmmu_out_dir.as_posix()}`")
    lines.append(
        "- 状态：无法仅凭仓库现有文件补齐为完整 MMMU（缺官方原始题目与图片）。\n"
        "  拿到官方数据后，使用 `tools/merge_mmmu_commonsense.py` 按 id 合并 commonsense。"
    )
    lines.append("")

    lines.append("## 推荐下一步")
    lines.append("")
    lines.append("- 训练/评测 TextVQA：优先使用 `data/textvqa/annotations/TextVQA_val_with_images.json`，避免缺图报错。")
    lines.append("- 训练/评测 ScienceQA：直接读取 `data/scienceqa/{split}.jsonl` 与对应 `image_file` 即可。")
    lines.append("- 补齐 MMMU：提供官方原始数据后再合并与整理。")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
