**模块名称**: datasets

**用途**: 封装数据集接口与数据加载逻辑，提供给训练/评估管线使用的 Dataset 类和加载器。

**关键文件**:
- `datasets.py`：核心数据集定义与加载入口。
- `__init__.py`：包初始化。

**职责**:
- 统一数据读取、切分、格式化为模型输入。
- 提供与 PyTorch/其它框架适配的 Dataset/Loader 接口（如有）。

**使用示例**:
- 在训练脚本中导入 `datasets.datasets` 来获取数据迭代器。

**扩展建议**:
- 明确记录每个数据集支持的字段（例如 image, question, answer, program）。
