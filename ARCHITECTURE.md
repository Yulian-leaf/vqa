# 项目架构概览

本项目主要分为以下模块：

- data：数据与缓存存放位置（datasets 缓存、mmmu 资源等）。
- datasets：数据集接口与加载器实现。
- executors：执行器层，用于执行解析/程序化表示。
- GCN_Training：基于图模型/GCN 的训练与模型代码。
- MMMU：外部常识资源与实验评估结果集。
- options：训练/运行参数配置代码。
- Retrieval_and_Processing：检索与索引工具，用于外部知识检索。
- rsmlkit：工具集合（如自定义 logging/collections）。
- runs：实验运行输出目录。
- ScienceQA：ScienceQA 任务相关资源与配置。
- scripts：数据准备与导出脚本集合。
- TextVQA：TextVQA 任务相关数据与评估文件。
- tools：杂项工具脚本。
- utils：通用工具代码。

建议阅读顺序：
1. `ARCHITECTURE.md`（此文件）获取整体视图。
2. `README.md` 查阅环境依赖与快速启动说明。
3. 进入对应模块文件夹，阅读 `MODULE_DOC.md` 了解模块细节与使用方法。
