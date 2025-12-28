**模块名称**: GCN_Training

**用途**: 包含基于图卷积网络（GCN）或图结构模型的训练/建模代码，常用于关系推理与结构化信息建模。

**关键文件**:
- `Model.py`：模型定义入口。
- `Train.py`：训练流程脚本（训练循环、优化器、日志）。
- `Dataset.py`：为 GCN 任务准备数据的 Dataset 类。
- `Encoder_Decoder.py`, `base_rnn.py`：编码/解码相关模块。
- `Match.py`, `Parser.py`, `preprocess.py`, `programs.py`：与程序化推理和预处理相关的工具。
- `utils.py`, `attention.py`：辅助功能与注意力实现。

**使用方法**:
- 运行 `Train.py` 启动训练（查看脚本头部的参数与配置）。

**建议**:
- 在 `MODULE_DOC.md` 中补充每个主要类/函数的快速说明，便于后续扩展与复现训练实验。
