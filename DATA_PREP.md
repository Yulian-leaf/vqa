# 数据补齐（把 JSON 变成可用的本地数据目录）

这个 workspace 里很多文件是“结果/常识检索输出”，并不自带图片。
下面脚本会帮你把 **TextVQA/ScienceQA** 补齐为“本地带图片的可用数据目录”。

> 说明：MMMU 的原始数据（题目+图片）不在该仓库里，无法仅靠现有 `MMMU/*_commonsense.json` 或 `MMMU_qwen2_vl_zero_shot_results_*.json` 自动还原完整数据集。

## 1) TextVQA：从 URL 下载图片

输入：TextVQA/TextVQA_Val.json（包含 flickr url）

输出：data/TextVQA/images/val/*.jpg + data/TextVQA/manifest_val.json

命令：

```powershell
C:/ProgramData/Anaconda3/envs/vic/python.exe tools/prepare_textvqa_images.py --input_json TextVQA/TextVQA_Val.json --out_dir data/TextVQA --num_workers 16
```

可选：只下前 1000 张

```powershell
C:/ProgramData/Anaconda3/envs/vic/python.exe tools/prepare_textvqa_images.py --max_images 1000
```

## 2) ScienceQA：从 HuggingFace 下载并导出图片+标注

输入：HuggingFace 数据集 `derek-thomas/ScienceQA`

输出：
- data/ScienceQA/images/{split}/*.png
- data/ScienceQA/{split}.jsonl
- data/ScienceQA/manifest.json

命令（导出 validation + test 且要求有图片）：

```powershell
C:/ProgramData/Anaconda3/envs/vic/python.exe tools/prepare_scienceqa_hf.py --splits validation,test --require_image
```

可选：只导出 grade8（和 notebook demo 常用过滤一致）

```powershell
C:/ProgramData/Anaconda3/envs/vic/python.exe tools/prepare_scienceqa_hf.py --splits validation,test --require_image --grade grade8
```

## 3) MMMU：合并 commonsense（需要你提供官方原始数据）

你当前的 MMMU 文件主要是：
- `MMMU/*_commonsense.json`：按 id 存的 commonsense 三元组
- `MMMU/MMMU_qwen2_vl_zero_shot_results_*.json`：模型输出文本（不含题目/图片）

如果你有官方 MMMU 的样本 JSON（至少要包含 `id`），可以用下面命令把 commonsense 合并进去：

```powershell
C:/ProgramData/Anaconda3/envs/vic/python.exe tools/merge_mmmu_commonsense.py --mmmu_official_json <PATH_TO_OFFICIAL_MMMU_JSON> --commonsense_json MMMU/Accounting_commonsense.json --out_json data/MMMU/Accounting_merged.json
```
