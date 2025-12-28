# 文件索引：tools

本文件由 `tools/generate_file_indexes.py` 自动生成/更新。

## 文件

- [finalize_textvqa_val.py](./finalize_textvqa_val.py)：结果后处理/整理脚本
- [generate_file_indexes.py](./generate_file_indexes.py)：Generate per-folder FILE_INDEX.md files.
- [merge_mmmu_commonsense.py](./merge_mmmu_commonsense.py)：Load *_commonsense.json and map by id.
- [MODULE_DOC.md](./MODULE_DOC.md)：**模块名称**: tools
- [prepare_scienceqa_hf.py](./prepare_scienceqa_hf.py)：Avoid this repo's local `datasets/` package shadowing HuggingFace `datasets`.
- [prepare_textvqa_images.py](./prepare_textvqa_images.py)：Download TextVQA images from URLs in TextVQA_Val.json
- [run_and_record.py](./run_and_record.py)：Run a command and record outputs to a Markdown file
- [write_data_status_md.py](./write_data_status_md.py)：生成报告/导出文件脚本
