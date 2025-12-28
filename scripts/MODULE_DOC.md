**模块名称**: scripts

**用途**: 包含数据准备、合并、导出和记录的脚本集合，用于预处理与构建数据集或评估集。

**关键文件**:
- `prepare_scienceqa_export.py`, `prepare_textvqa_val.py`, `finalize_textvqa_val.py`, `prepare_textvqa_images.py`：与数据准备和验证相关的脚本。
- `merge_mmmu_commonsense.py`：合并常识数据的脚本。
- `run_and_record.py`、`write_data_status_md.py`：用于实验记录与状态输出。

**使用方法**:
- 运行对应脚本准备数据或导出评估文件。例如：
  - `python scripts/prepare_textvqa_val.py`
