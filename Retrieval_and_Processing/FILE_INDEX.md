# 文件索引：Retrieval_and_Processing

本文件由 `tools/generate_file_indexes.py` 自动生成/更新。

## 文件

- [.DS_Store](./.DS_Store)：文件
- [__init__.py](./__init__.py)：clip retrieval
- [cli.py](./cli.py)：cli entry point
- [clip_back.py](./clip_back.py)：Clip back: host a knn service using clip as an encoder
- [clip_client.py](./clip_client.py)：Clip client is a simple python module that allows you to query the backend remotely.
- [clip_end2end.py](./clip_end2end.py)：clip end2end combines img2dataset, inference, index, back and front to produce a retrieval system in one command
- [clip_filter.py](./clip_filter.py)：clip filter is a tool to use a knn index and a image/text collection to extract interesting subsets
- [clip_front.py](./clip_front.py)：clip front
- [clip_index.py](./clip_index.py)：Clip index is a tool to index clip embeddings using autofaiss
- [Commonsense_Retrieval_Demo.ipynb](./Commonsense_Retrieval_Demo.ipynb)：Jupyter Notebook：交互式实验/演示
- [MODULE_DOC.md](./MODULE_DOC.md)：**模块名称**: Retrieval_and_Processing
