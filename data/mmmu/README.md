# MMMU 数据补齐说明

本仓库的 `MMMU/` 目录里主要是 *commonsense 输出*（如 `*_commonsense.json`）以及部分模型推理结果（如 `MMMU_qwen2_vl_zero_shot_results_*.json`）。

这些文件 **不包含** MMMU 官方原始样本的完整题干/选项/图片，因此无法仅凭仓库现有文件自动还原为“可直接训练/评测的完整 MMMU 数据集”。

你需要准备（至少其一）：
- 官方 MMMU 原始样本 JSON（需包含稳定的 `id` 字段，且能与 commonsense 的 id 对齐）
- 对应图片文件（官方数据结构里的图片目录/路径）

拿到官方数据后，可使用 [tools/merge_mmmu_commonsense.py](../../tools/merge_mmmu_commonsense.py) 将 `*_commonsense.json` 合并回官方样本（按 `id`）。


## 运行与记录（把效果保存为 Markdown）

仓库中新增了一个小工具用于运行任意命令并把 stdout/stderr、时间戳、git commit、Python 环境信息保存为 Markdown：

- 脚本位置：[tools/run_and_record.py](tools/run_and_record.py)

基本用法示例（Windows PowerShell）：

```powershell
conda activate your_env
python tools/run_and_record.py --out runs/example.md -- python -u predict_textvqa_textcls.py --help
```

运行任意命令并自动生成 Markdown（不指定 `--out` 时自动在 `runs/` 下生成带时间戳的文件）：

```powershell
python tools/run_and_record.py -- python -c "print('hello world')"
```

生成的 Markdown 包含：
- 命令行（Command）
- 运行时间（Timestamp）
- 退出码（Exit code）
- `stdout` / `stderr`（以代码块形式保存）
- 可选：当前 `git` 提交哈希与 `pip freeze` 列表

建议流程：
1. 创建或激活 conda 环境并安装依赖：

```powershell
conda create -n myenv python=3.9 -y
conda activate myenv
pip install -r requirements.txt
```

2. 用 `run_and_record.py` 运行训练或推理脚本，保存结果到 `runs/`：

```powershell
python tools/run_and_record.py --out runs/train_myexp.md -- python -u train_textvqa_textcls.py --config configs/myconfig.yaml
```

3. 打开 `runs/` 下生成的 `.md` 查看详细输出与环境信息，便于复现与汇报。

如果需要，我可以：
- 帮你定制 `run_and_record.py`，自动从脚本日志中抽取常见指标（如 accuracy、loss）并写入 README。
- 或者现在为你运行一个示例并生成一个 md 文件（请确认要运行的命令）。
