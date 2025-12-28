"""Generate per-folder FILE_INDEX.md files.

Goal: create/refresh a FILE_INDEX.md in each directory, listing the direct child
files with a short description of their purpose.

Heuristics:
- For .py: module docstring (first line), else top comment block, else filename rules.
- For .md/.txt: first non-empty line (trim leading '#'), else filename rules.
- For other text: filename rules.

By default we skip large/cache/output folders (data/, runs/, __pycache__/ etc.).
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]

# Skip folders that are either caches, large data, or generated outputs.
SKIP_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
    "runs",
    "data",
}

# Skip single files that are very large or not useful to index.
SKIP_FILE_NAMES = {
    "FILE_INDEX.md",
}

# Only attempt content extraction for these suffixes.
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".cfg",
}

MAX_READ_BYTES = 80_000

# If a folder's FILE_INDEX.md contains this marker, we will not overwrite it.
MANUAL_INDEX_MARKER = "<!-- FILE_INDEX_MANUAL -->"


@dataclass(frozen=True)
class Entry:
    name: str
    rel_path_posix: str
    desc: str


def _to_posix(rel_path: Path) -> str:
    return str(rel_path).replace("\\", "/")


def _read_text(path: Path) -> str:
    try:
        data = path.read_bytes()[:MAX_READ_BYTES]
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _first_nonempty_line(text: str) -> Optional[str]:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s
    return None


def _clean_md_title(line: str) -> str:
    # Strip common markdown heading markers.
    line = re.sub(r"^#+\s*", "", line.strip())
    return line.strip()


def _extract_py_doc(path: Path) -> Optional[str]:
    src = _read_text(path)
    if not src.strip():
        return None

    # Prefer module docstring.
    try:
        mod = ast.parse(src)
        doc = ast.get_docstring(mod)
        if doc:
            first = doc.strip().splitlines()[0].strip()
            if first:
                return first
    except Exception:
        pass

    # Fallback: grab contiguous leading comment block.
    lines = src.splitlines()
    buf: list[str] = []
    for line in lines[:80]:
        s = line.strip()
        if not s:
            if buf:
                break
            continue
        if s.startswith("#!"):
            # shebang is not a description
            continue
        if s.startswith("#"):
            buf.append(s.lstrip("#").strip())
            continue
        # stop on first non-comment
        break

    joined = " ".join([x for x in buf if x])
    if joined:
        return joined

    # Fallback: try first class/function docstring.
    try:
        mod = ast.parse(src)
        for node in mod.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                if doc:
                    first = doc.strip().splitlines()[0].strip()
                    if first:
                        return first
    except Exception:
        pass

    # Fallback: detect argparse description.
    m = re.search(r"ArgumentParser\(\s*description\s*=\s*([\"'])(.+?)\1", src, flags=re.DOTALL)
    if m:
        desc = re.sub(r"\s+", " ", m.group(2)).strip()
        if desc:
            return desc

    return None


def _infer_from_name(file_name: str) -> Optional[str]:
    lower = file_name.lower()

    if lower in {"readme.md", "architecture.md"}:
        return "项目说明/架构文档"

    if lower.endswith(".ipynb"):
        return "Jupyter Notebook：交互式实验/演示"

    if lower.startswith("train_") and lower.endswith(".py"):
        return "训练入口脚本"

    if lower.startswith("predict_") and lower.endswith(".py"):
        return "推理/预测入口脚本"

    if lower.startswith("run_") and lower.endswith(".py"):
        return "运行/实验入口脚本"

    if lower.startswith("prepare_") and lower.endswith(".py"):
        return "数据准备/预处理脚本"

    if lower.startswith("finalize_") and lower.endswith(".py"):
        return "结果后处理/整理脚本"

    if lower.startswith("merge_") and lower.endswith(".py"):
        return "数据/结果合并脚本"

    if lower.startswith("write_") and lower.endswith(".py"):
        return "生成报告/导出文件脚本"

    if lower.endswith("_demo.ipynb"):
        return "Notebook 演示"

    if lower.endswith("requirements.txt"):
        return "Python 依赖列表"

    if lower.endswith("module_doc.md"):
        return "模块级说明文档"

    if lower.endswith("datasets.py"):
        return "数据集定义与加载入口"

    # GCN_Training common components
    if lower == "encoder_decoder.py":
        return "Seq2Seq 编码器-解码器与 GNN 融合模型"
    if lower == "base_rnn.py":
        return "RNN 基类与通用封装"
    if lower == "attention.py":
        return "注意力机制模块"
    if lower == "model.py":
        return "图网络（GIN 等）模型定义"
    if lower == "match.py":
        return "图匹配/对齐（GraphMatcher）实现"
    if lower == "dataset.py":
        return "GCN/程序生成任务的数据集定义"
    if lower == "parser.py":
        return "程序/图结构解析相关逻辑"
    if lower == "preprocess.py":
        return "训练前数据预处理与特征准备"
    if lower == "train.py":
        return "GCN/Seq2Seq 训练入口"
    if lower == "utils.py":
        return "GCN 训练相关工具函数"

    if lower == "__init__.py":
        return "包初始化文件"

    return None


def _describe_file(path: Path) -> str:
    name = path.name

    inferred = _infer_from_name(name)

    # For a few text formats, try to extract a description from content.
    suffix = path.suffix.lower()
    if suffix == ".py":
        extracted = _extract_py_doc(path)
        if extracted:
            return extracted
        if inferred:
            return inferred
        return "TODO: 补充该文件用途说明"

    if suffix in {".md", ".txt"}:
        text = _read_text(path)
        line = _first_nonempty_line(text)
        if line:
            cleaned = _clean_md_title(line)
            if cleaned:
                return cleaned
        if inferred:
            return inferred
        return "文档/说明文件"

    if suffix in {".yml", ".yaml", ".toml", ".ini", ".cfg"}:
        if inferred:
            return inferred
        return "配置文件"

    if suffix == ".json":
        if inferred:
            return inferred
        return "数据/配置（JSON）"

    # Unknown/binary
    if inferred:
        return inferred
    return "文件"


def _should_skip_dir(path: Path) -> bool:
    if path.name in SKIP_DIR_NAMES:
        return True
    # Skip hidden folders except repo root.
    if path.name.startswith(".") and path != REPO_ROOT:
        return True
    return False


def _iter_dirs(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, _filenames in os.walk(root):
        p = Path(dirpath)

        # mutate dirnames in-place to control recursion
        kept: list[str] = []
        for d in dirnames:
            if d in SKIP_DIR_NAMES:
                continue
            if d.startswith("."):
                continue
            kept.append(d)
        dirnames[:] = kept

        if _should_skip_dir(p):
            continue
        yield p


def _render_index(dir_path: Path, entries: list[Entry], subdirs: list[Path]) -> str:
    rel_dir = dir_path.relative_to(REPO_ROOT)
    title = "." if rel_dir == Path(".") else _to_posix(rel_dir)

    lines: list[str] = []
    lines.append(f"# 文件索引：{title}")
    lines.append("")
    lines.append("本文件由 `tools/generate_file_indexes.py` 自动生成/更新。")
    lines.append("")

    if subdirs:
        lines.append("## 子目录")
        lines.append("")
        for sd in sorted(subdirs, key=lambda x: x.name.lower()):
            sd_rel = _to_posix(sd.relative_to(REPO_ROOT))
            lines.append(f"- [{sd_rel}](./{sd.name}/FILE_INDEX.md)")
        lines.append("")

    lines.append("## 文件")
    lines.append("")
    if not entries:
        lines.append("- （无）")
    else:
        for e in sorted(entries, key=lambda x: x.name.lower()):
            # Link relative to current folder
            lines.append(f"- [{e.name}](./{e.name})：{e.desc}")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    wrote = 0
    for d in _iter_dirs(REPO_ROOT):
        # Collect direct child files only
        files: list[Entry] = []
        subdirs: list[Path] = []

        try:
            children = list(d.iterdir())
        except Exception:
            continue

        for c in children:
            if c.is_dir():
                if _should_skip_dir(c):
                    continue
                subdirs.append(c)
                continue

            if c.name in SKIP_FILE_NAMES:
                continue

            # Skip very large files (> 20MB) to avoid reading.
            try:
                if c.stat().st_size > 20 * 1024 * 1024:
                    desc = "大文件（未读取内容）"
                else:
                    desc = _describe_file(c)
            except Exception:
                desc = _infer_from_name(c.name) or "文件"

            rel = _to_posix(c.relative_to(REPO_ROOT))
            files.append(Entry(name=c.name, rel_path_posix=rel, desc=desc))

        out_path = d / "FILE_INDEX.md"
        # Respect manual indexes.
        try:
            if out_path.exists():
                existing = out_path.read_text(encoding="utf-8", errors="ignore")
                if MANUAL_INDEX_MARKER in existing:
                    continue
        except Exception:
            pass

        content = _render_index(d, files, subdirs)
        try:
            out_path.write_text(content, encoding="utf-8")
            wrote += 1
        except Exception:
            # Keep going; some folders might be read-only.
            continue

    print(f"Generated/updated {wrote} FILE_INDEX.md files under {REPO_ROOT}")


if __name__ == "__main__":
    main()
