# 本项目数据集目录检查（2025-12-27）

本文总结：这个仓库里“和数据集相关”的目录很多，但**可直接训练/评测用的本地数据资产**主要集中在 `data/`；同时也有少量**必要的源文件**位于仓库根目录的 `TextVQA/`、`MMMU/` 等目录里，所以结论是：**不是只有 `data/` 文件夹有用**。

## 结论（最重要的一句话）

- 若你关心“能跑训练/评测且不依赖外网的本地数据集资产”，优先看 `data/`。
- 但如果你要复现本仓库的数据准备流程（下载/整理），还需要保留：
  - `TextVQA/TextVQA_Val.json`（TextVQA 的源标注与图片 URL）
  - `MMMU/*_commonsense.json`（MMMU 的 commonsense 输出，合并时作为输入）

## 目录用途速查（按‘数据资产’视角）

### 1) `data/`（最关键：本地可用数据集输出/缓存）

当前 workspace 的 `data/` 下主要包含：

- `data/textvqa/`：TextVQA **本地图片 + 过滤后标注**（推荐作为可用数据集形态）
  - `images/val/`：下载到本地的图片
  - `annotations/TextVQA_val_with_images.json`：只保留“本地有图”的样本（避免训练/评测因缺图报错）
  - `manifest_val*.json`、`missing_val*.txt/jsonl`：下载与缺图统计
- `data/scienceqa/`：从 HuggingFace 导出后的 **ScienceQA 图片 + jsonl 标注**
  - `validation.jsonl` / `test.jsonl`
  - `images/<split>/<id>.png`
  - `manifest.json`
- `data/mmmu/`：MMMU 的“补齐输出目录”（**注意：没有官方原始题目+图片就无法成为完整 MMMU**）
- `data/clevr_vocab.json`：CLEVR/GCN 相关脚本的词表输入（如果你跑 `GCN_Training/` 路线会用到）
- `data/hf_cache_scienceqa_isolated/`：HuggingFace 缓存隔离目录（**可删，可重建**；删除后只会导致下次重新下载）

### 2) `TextVQA/`（源输入：标注 JSON + 一些推理结果）

- `TextVQA/TextVQA_Val.json`：TextVQA 的源标注（包含图片 URL）。
  - 数据准备脚本会用它下载图片并生成 `data/textvqa/`。
  - 目前仓库里的 `train_textvqa_textcls.py` / `predict_textvqa_textcls.py` 默认也直接读取它（作为纯文本分类基线），因此**不建议删除**。
- `TextVQA/qwen2_vl_*.json`：推理/分析结果（不是“原始数据集”必需文件）。

### 3) `ScienceQA/`（多为模型输出/中间结果，不是本地数据集）

- 该目录下的 `ScienceQA_*.json` 更像是模型输出或实验产物。
- 真正“可离线使用的本地 ScienceQA 数据集”在 `data/scienceqa/`。
- 另外：`run_scienceqa_blip.py` 这种脚本会**直接从 HuggingFace 在线加载** ScienceQA，不依赖 `data/scienceqa/`（除非你改造成离线读本地导出）。

### 4) `MMMU/`（commonsense 输出，不等于完整 MMMU 数据集）

- `MMMU/*_commonsense.json`：按 id 存的 commonsense 三元组（用于后续 merge 回官方样本）。
- `MMMU/MMMU_qwen2_vl_zero_shot_results_*.json`：模型输出（不含官方题干/图片）。
- **缺少官方原始题目/选项/图片时，`MMMU/` 并不能被视为“可直接训练/评测的 MMMU 数据集”。**
- 如果你打算做 MMMU 的“补齐/合并”，`MMMU/` 这批 commonsense 输入文件需要保留。

### 5) 其他常见目录（与“数据集资产”不同类）

- `runs/`：运行记录/训练输出（可删，会丢实验记录）
- `__pycache__/`、`**/__pycache__/`：Python 缓存（可删）
- `datasets/`（代码包，不是“数据集目录”）：注意它会 shadow HuggingFace 的 `datasets` 包；本仓库里若要用 HF 的 `datasets`，相关脚本已做了 sys.path 规避。

## 最小保留建议（按你的目标）

### A) 只想跑“可离线的数据集训练/评测”（尽量不依赖外网）

建议保留：
- `data/textvqa/`、`data/scienceqa/`（这是核心数据资产）
- `TextVQA/TextVQA_Val.json`（不少脚本默认读它；也是 TextVQA 源标注）
- 如果跑 CLEVR/GCN：`data/clevr_vocab.json`（以及你自己准备的 `data/CLEVR_v1.0/` 原始数据）

可选：
- `data/hf_cache_scienceqa_isolated/`（缓存，可删）

### B) 想复现“数据准备/补齐流程”（下载图片、导出 ScienceQA）

建议保留：
- `TextVQA/TextVQA_Val.json`
- `data/`（作为输出）
- 如果做 MMMU 合并：`MMMU/*_commonsense.json` + 你自己提供的官方 MMMU 样本与图片

## Windows 注意点（路径大小写）

你当前 workspace 同时出现了 `data/TextVQA` 与 `data/textvqa`、`data/ScienceQA` 与 `data/scienceqa` 这种大小写差异。

- 在 Windows（默认大小写不敏感）通常不会直接报错，但在：
  - 迁移到 Linux / WSL
  - 或者用某些严格路径比较的脚本
  可能会踩坑。
- 建议统一约定：输出都用小写目录：`data/textvqa`、`data/scienceqa`。
  - 例如运行数据准备时显式传参：`--out_dir data/textvqa` / `--out_dir data/scienceqa`。
