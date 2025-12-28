# 文件索引：GCN_Training（详细版）

<!-- FILE_INDEX_MANUAL -->

本文件是对 `GCN_Training/` 目录下代码的“可读版索引”：按文件解释它做什么、关键类/函数是什么、在训练流程中扮演什么角色。

## 快速入口

- 训练入口：`python GCN_Training/Train.py`
- 训练脚本会依赖：
	- `options/train_options.py` 解析参数（如 `--run_dir`、`--num_iters`、`--reinforce`、`--gembd_vec_dim` 等）
	- `datasets.get_dataloader()` 产出 batch
	- `executors.get_executor()` 执行 CLEVR 程序以计算 reward/accuracy
	- `GCN_Training/Parser.py` 构建模型并封装 forward/backward

> 注意：这个子目录主要对应“CLEVR 程序生成/执行 + 图匹配(GNN)增强”的那条研究线，和根目录下的 ScienceQA/TextVQA（BLIP）训练脚本是两套相对独立的 pipeline。

## 各文件说明

### Train.py

用途：训练主循环与评估逻辑（既支持 supervised 的 seq2seq，也支持 REINFORCE 强化学习）。

关键内容：
- `Trainer`：封装训练/验证循环
	- `train()`：
		- `reinforce=True`：调用 `model.reinforce_forward()` 采样程序序列 → 用 `executor.run()` 得到 reward → `model.reinforce_backward()`
		- `reinforce=False`：调用 `model.supervised_forward()` 计算 NLLLoss → `model.supervised_backward()`
	- `check_val_accuracy()`：对 val loader 逐 batch 解析程序并执行，统计准确率
	- `check_val_loss()`：仅 supervised 模式下计算验证 loss

输入/输出：
- 输入 batch 形态（由 dataloader 决定）：`(x, y, ans, idx, g_data)`
	- `x`：问题 token 序列
	- `y`：目标程序 token 序列（supervised 需要）
	- `ans`：答案 id（用于计算 reward/acc）
	- `idx`：image index（executor 需要）
	- `g_data`：图结构或图 embedding（用于 GNN 增强）
- 输出：
	- `run_dir/checkpoint*.pt`：模型 checkpoint
	- `run_dir/stats.json`：训练统计
	- `curr_valid_predictions.txt`：验证集上打印的预测/GT（可选展示用）

依赖关系：
- 依赖 `GCN_Training/Parser.py` 的 `Seq2seqParser` 作为模型接口
- 依赖 `executors/` 执行程序、计算 reward

### Parser.py

用途：模型“统一接口层”，把 `Seq2seqGNN`（见 Encoder_Decoder.py）包装成可训练/可解析的对象。

关键内容：
- `Seq2seqParser`：
	- `__init__()`：加载 vocab（`get_vocab`）→ 创建网络（`create_seq2seq_gnn_net`）或加载 checkpoint
	- `set_input()`：把 batch 移到 device；在 `variable_lengths=True` 时按序列长度排序（RNN pack/pad 需要）
	- `supervised_forward()/backward()`：标准 teacher-forcing + NLLLoss
	- `reinforce_forward()/backward()`：采样输出序列并回传 REINFORCE 梯度
	- `parse()`：推理时 `sample_output()`

这一层的价值：训练脚本只需要关心 `model.xxx_forward/backward()`，不用直接操作底层网络细节。

### Encoder_Decoder.py

用途：核心网络结构定义：Encoder/Decoder（RNN）+ 可选 Attention +（可选）GNN 图匹配 embedding 融合。

关键内容：
- `Encoder`：
	- 输入：问题 token 序列 `x`，以及图 embedding `g_embd`
	- 做法：把 `g_embd` 扩展到每个时间步并与 word embedding 拼接，作为 RNN 输入（当 `gembd_vec_dim > 0`）
- `Decoder`：
	- 标准 RNN decoder，支持 dot-product attention（`GCN_Training/attention.py`）
	- 支持 `forward_sample()` 逐步采样 token（greedy 或采样，用于 REINFORCE）
- `Seq2seqGNN`：
	- `_gnn_forward()`：
		- end-to-end：`GraphMatcher(GIN(...))` 对 (Gs, Gt) 做匹配并产出 embedding
		- 或直接使用预先算好的 `g_data` embedding
	- `forward()`：`encoder(x, g_embd)` → `decoder(y, encoder_outputs, encoder_hidden)`
- `create_seq2seq_gnn_net()`：默认实例化 `GIN` + `GraphMatcher`，并返回 `Seq2seqGNN`

备注：文件中还有 `create_seq2seq_net()` 返回 `Seq2seq(...)`，但该符号在当前快照里未定义，实际训练一般走 `create_seq2seq_gnn_net()`。

### Model.py

用途：图网络基础模块。

关键内容：
- `GIN`：基于 `torch_geometric.nn.GINConv` 的 GIN 网络，用于对图节点特征做消息传递得到节点 embedding
- `MLP`：GIN 内部用的多层感知机

### Match.py

用途：图匹配/对齐模块（Graph Matcher）。

关键内容：
- `GraphMatcher`：
	- 先用 `psi_1`（通常是 `GIN`）分别对 source/target 图做节点编码：`h_s`, `h_t`
	- 计算相似度矩阵 `S_hat = h_s @ h_t^T`，在 mask 下 softmax 得到匹配权重 `S_0`
	- 用 `S_0 @ h_t` 得到对齐后的表示 `r_s`
	- 聚合（mean/cat）后通过 MLP 映射到固定维度 `gembd_vec_dim`，作为给 Encoder 的图 embedding

输出：返回 `(out, S_0)`，其中 `out` 通常会在上层取 mean 得到 `[B, gembd_vec_dim]`。

### Dataset.py

用途：更偏“离线数据预处理/构造”的脚本：把 CLEVR 问题、程序、场景图等加工成训练可用的 h5 + 图数据（并构建 vocab）。

关键内容：
- `preprocess_clevr_mgn(...)`：
	- 读取 questions json 与 parsed scenes json
	- 用 `clevr_parser.Parser/Embedder` 解析文本与图像场景，生成 Gs/Gt 以及对应 embedding/边
	- 生成/扩展 vocab（`_process_vocab`）
	- 保存：
		- `.h5`（问题 token、程序 token、答案、image idx 等）
		- 图数据（`save_graph_pairdata`）与 embedding/edge（通常是 `.npz`/`.pt`）

依赖：根目录的 `clevr_parser.py` 与 `utils/mgn_preproc_utils.py` 等工具链。

### preprocess.py

用途：最基础的文本处理与词表工具（和上层 `Dataset.py` 的 vocab 构建/encode 配套）。

关键内容：
- `SPECIAL_TOKENS`：`<NULL>/<START>/<END>/<UNK>`
- `tokenize()`：分词并可选加 start/end token，处理标点
- `build_vocab()`：从序列集合构建 token→idx
- `encode()/decode()`：token 与 idx 互转

### programs.py

用途：CLEVR “程序（program）表示”转换工具（从 Facebook clevr-iep 借鉴）。

关键内容：
- 判断链式结构 `is_chain()`
- list/tree/prefix/postfix 互转：`list_to_tree()`、`tree_to_prefix()`、`tree_to_postfix()`、`tree_to_list()`

### attention.py

用途：Decoder 的 dot-product attention。

输入/输出：
- 输入：`decoder_outputs (B,T,H)`，`encoder_outputs (B,S,H)`
- 输出：`combined (B,T,H)` 与 `attn_weights (B,T,S)`

### base_rnn.py

用途：Encoder/Decoder 的 RNN 基类（当前仓库快照里是一个“最小可运行版本”）。

关键点：
- 负责根据 `rnn_cell` 选择 `nn.LSTM/nn.GRU/nn.RNN`
- 提供 `input_dropout`、`hidden_size`、`n_layers` 等公共属性

### utils.py

用途：GCN/CLEVR 这条 pipeline 的通用工具函数集合。

关键内容（常用）：
- `load_vocab()`：加载 vocab 并补充 idx→token 反查表（带缓存）
- `load_data_from_h5()`：读取 `.h5` 训练数据
- `load_mgn_graph_data()`：读取图结构（gpickle）、embedding（npz）、边（pt）并组装返回
- `get_prog_from_seq()`：把预测的程序 token 序列转成人类可读字符串（用于 debug/日志）

### MODULE_DOC.md

用途：该模块的简要说明（更偏概览）。如果你希望，我也可以把这里同步补充成“与本索引一致的详细说明”。
