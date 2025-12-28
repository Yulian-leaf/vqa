# 数据集补齐最终状态（2025-12-27）

本报告基于当前 workspace 本地文件生成，用于确认 TextVQA / ScienceQA / MMMU 的补齐完成度与可用性。

## 1) TextVQA

- 目录：`data/textvqa/`
- 最终 manifest：`D:/python-learn/program/nlp/magic_vqa-main/data/textvqa/manifest_val_final.json`
- 图片目录：`D:/python-learn/program/nlp/magic_vqa-main/data/textvqa/images/val`（实际文件数：2708）
- 缺图清单：`D:/python-learn/program/nlp/magic_vqa-main/data/textvqa/missing_val.jsonl`（行数：728，去重 image_id：458）
- 下载汇总（来自 manifest_val.json）：ok=4272 fail=728
- 标注过滤（只保留本地有图样本）：total=5000 kept=4272 dropped=728
- 最终标注：`data/textvqa/annotations/TextVQA_val_with_images.json`

说明：TextVQA 的图片源是 Flickr URL，存在不可恢复的 404/410；最终做法是生成 ‘with_images’ 标注以保证训练/评测不被缺图打断。

## 2) ScienceQA

- 目录：`data/scienceqa/`
- manifest：`D:/python-learn/program/nlp/magic_vqa-main/data/scienceqa/manifest.json`
- 导出设置：require_image=True grade=None
- 导出总条数（manifest 记录）：4114
- 分 split 统计：
  - validation: jsonl=2097, images=2097
  - test: jsonl=2017, images=2017
- 抽样一致性检查：checked=200 missing_image_file=0

## 3) MMMU

- 仓库内可用文件：`MMMU/*_commonsense.json`（数量：30）
- 输出目录（已创建）：`D:/python-learn/program/nlp/magic_vqa-main/data/mmmu`
- 状态：无法仅凭仓库现有文件补齐为完整 MMMU（缺官方原始题目与图片）。
  拿到官方数据后，使用 `tools/merge_mmmu_commonsense.py` 按 id 合并 commonsense。

## 推荐下一步

- 训练/评测 TextVQA：优先使用 `data/textvqa/annotations/TextVQA_val_with_images.json`，避免缺图报错。
- 训练/评测 ScienceQA：直接读取 `data/scienceqa/{split}.jsonl` 与对应 `image_file` 即可。
- 补齐 MMMU：提供官方原始数据后再合并与整理。
