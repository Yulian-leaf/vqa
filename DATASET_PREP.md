# 数据集补齐（本仓库）

这个 workspace 里目前包含的 `ScienceQA/`、`TextVQA/`、`MMMU/` 主要是 **模型结果 / 常识抽取结果**，并不等于“原始完整数据集（尤其图片）”。

本文件提供两条可以自动补齐的路径：

## 1) TextVQA（从 JSON 里的 URL 下载图片）

- 输入：`TextVQA/TextVQA_Val.json`（包含 `data` 列表，每条有 `image_id` 和 `flickr_*_url`）
- 输出：
  - 图片：`data/textvqa/images/val/<image_id>.<ext>`
  - 清单：`data/textvqa/val_manifest.jsonl`

运行（Windows / PowerShell）：

- 先小规模试跑 1000 张（默认）：
  - `C:\ProgramData\Anaconda3\envs\vic\python.exe scripts/prepare_textvqa_val.py`
- 全量下载（可能很久，且部分 Flickr 链接可能失效）：
  - `C:\ProgramData\Anaconda3\envs\vic\python.exe scripts/prepare_textvqa_val.py --max_images -1`

## 2) ScienceQA（从 HuggingFace 下载并导出图片+标注）

- 数据源：HuggingFace `derek-thomas/ScienceQA`
- 输出：
  - 图片：`data/scienceqa/images/<split>/<id>.png`
  - 清单：`data/scienceqa/<split>_manifest.jsonl`

运行（默认导出 validation+test 各 1000 条）：
- `C:\ProgramData\Anaconda3\envs\vic\python.exe scripts/prepare_scienceqa_export.py --require_image`

导出全量：
- `C:\ProgramData\Anaconda3\envs\vic\python.exe scripts/prepare_scienceqa_export.py --require_image --max_samples -1`

## 3) MMMU（无法仅靠当前 JSON 自动补齐）

当前 `MMMU/*_commonsense.json` 与 `MMMU_qwen2_vl_zero_shot_results_*.json` 不包含完整的题目+图片路径/图片文件。
要“形成完整 MMMU 数据集”，需要你额外提供 MMMU 的原始数据来源/下载路径（受数据集许可与发布方式影响）。

你把 MMMU 原始数据放到本地后，我可以再写一个转换脚本，把它整理成统一的 `manifest.jsonl + images/` 结构。
