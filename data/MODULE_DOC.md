**模块名称**: data

**用途**: 存放项目运行所需的数据文件、数据集缓存和数据准备状态文档。

**关键文件/目录**:
- `clevr_vocab.json`：CLEVR 词表示例文件。
- `hf_cache_scienceqa/`：HuggingFace 缓存（scienceqa）数据。
- `hf_cache_scienceqa_isolated/`：隔离的 HF 缓存。
- `mmmu/`：MMMU 相关资源与结果文件目录。
- `scienceqa/`：ScienceQA 数据集文件目录。
- `textvqa/`：TextVQA 数据集文件目录。
- `DATASETS_CHECK.md`：数据集检查说明（当前文件所在位置）。

**使用方法**:
- 将原始数据放到对应子目录，或按项目 README 中的数据准备脚本生成。
- 多数数据预处理脚本（如 `scripts/prepare_*`）会读取本目录下的数据。

**注意事项**:
- 请勿将大型原始数据直接提交到仓库，使用外部存储并在本目录放置下载/标注脚本或小型示例。
