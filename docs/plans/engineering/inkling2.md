# Inkling 2 Mini 接入与架构验证

状态：**方案**（2026-11-29）。目标模型 `thinkingmachines/Inkling-2-Mini`（`Inkling2LoopForConditionalGeneration`，
`model_type = inkling2_loop`），HF 与 GGUF 两种制品都走同一条 provider → recipe → compiler → backend 路径。

这个模型的拓扑与现有 Qwen/Llama 家族差异很大，正好用来检验分层是否成立：新架构只应在
**provider / recipe（拓扑）**、**IR/SPI（新算子语义）**、**backend（kernel）** 和 **GGUF 适配器（命名）**
各自的归属层扩展；scheduler、runtime、state 不应出现模型名或专门分支。哪一层被迫破例，就是架构缺陷，
记录在第 6 节，单独修，不在接入 PR 里绕过。

## 1. 模型事实

来源：ModelScope `thinkingmachines/Inkling-2-Mini` 的 `config.json`、`hf_quant_config.json`、README；
Transformers `models/inkling2`、`models/inkling2_loop`；llama.cpp `src/models/inkling2-loop.cpp`。

| 项 | 值 |
|---|---|
| 参数 | 26.4B 总、3.4B 激活；中段循环三次后有效激活 5.4B |
| 主干 | 24 层权重，`hidden 2304`，词表 201024（输出只取前 200058 行），`rms_norm_eps 1e-6` |
| 循环 | 层 6–17 共享权重跑 3 遍：每 token 48 次层应用；第 2、3 遍从循环前状态重启，并经 message gate 接收上一遍的 block 状态 |
| 注意力 | 20 层滑窗（窗口 1024）+ 4 层全局（层 5、11、17、23）；24 头、8 KV 头、`head_dim 128`；无 RoPE |
| 位置 | 隐状态条件化的相对位置偏置：每 token 每头 `d_rel=16` 维状态 × 可学习 `[16, 1024]` 偏置库，距离 `0..1024` 内生效 |
| Q/K/V | Q：线性 → 每头缩放 → L2 截断（22.63）；全局层再乘位置对数缩放 `1 + 0.1·ln(max((p+1)/8192, 1))`。K：线性 → 短卷积 → L2 截断。V：线性 → 短卷积 → 无权 RMSNorm |
| 短卷积 | 核长 4，残差后除以 `sqrt(k+1)`；全局层的 K/V 卷积核 = 静态核 + 每 token 投影出的动态核（每 KV 头共享） |
| 注意力尾部 | 每头一个 sink logit（`sink_proj(x)`）；输出先乘 `sigmoid(gate_proj(x))` 再 `o_proj`；之后再过一次短卷积 |
| 残差 | 块注意力残差：每 6 层收拢成一个 block 状态，每层的注意力输入与 MLP 输入都是对「历史 block 状态 + 当前部分和」的 softmax 加权（可学习 query，全局层 3 个 query 分别给 Q/K/V） |
| MoE | 128 专家 top-8，无共享专家；sigmoid 打分 + `e_score_correction_bias` 选路，`route_scale 8`；专家激活 `softcap₄(g)·σ(g)·softcap₂₅(u)`；MLP 后再过一次短卷积 |
| 输出 | 末端块注意力残差 → RMSNorm → BF16 unembed（F32 输出）→ `30·tanh(z/30)` |
| 精度 | 20 层专家 NVFP4（权重 `[1,16]` 块，激活每 token NVFP4，`fouroversix_mae` 选 scale）；4 层专家 MXFP8（权重 `[32,32]` 块、UE8M0，激活每 32 元素 MXFP8）；其余 BF16/F32 |
| 附加 | 视觉塔（23 层 ViT，patch 20）；MTP 草稿（3 层、block 8、markov head） |
| 制品 | HF：`model-00001-of-00001.safetensors`（19.5 GB）+ `mtp.safetensors`；GGUF：`ggml-org/Inkling-2-Mini-GGUF` 的 `Q8_0`（25.9 GB）与 mmproj |

## 2. 缺口与归属

| 能力 | 现状 | 归属与做法 |
|---|---|---|
| 循环三遍、共享权重、每遍独立 KV/卷积状态 | K3 已完成 | **recipe**：`block_residual::lower` 展开成 48 次层应用；`Builder::weight` 按槽去重，同一层的三遍读同一个权重张量；每次应用 1 个 KV + 4 个卷积状态。runtime/state 只看到更多状态张量，不知道有循环 |
| 块注意力残差（对少量 block 状态的 softmax 加权） | K2 已加 | **IR**：`DepthMix { queries, hidden, epsilon }`，输入为 query 权重与若干来源（block 状态 + 部分和），每个来源先做无权 RMS 归一，输出 `queries` 个混合结果；上一遍的 message 读取同用此算子（K2） |
| message gate（拼接后降维、tanh 门） | K3 已完成；2026-12-05 融合 | `UnitNorm` 接受多个输入并按序拼接归一结果，直接接 `[64, 4608]` 降维权重，不需要权重切片；`GatedUpdate` 一次算出 `x - tanh(f)·x + tanh(g)·m`。一个门从 11 个 kernel 降到 5 个，三个投影仍走通用 linear 路径（权重格式由它负责） |
| 每头缩放 + L2 截断 + 位置对数缩放；V 的无权 RMSNorm | K2 已加 | **IR**：`HeadClip { heads, head_dim, threshold, scaled, log_scale: Option<LogScale> }`（Q、K、相对偏置状态共用），`UnitNorm { head_dim, epsilon }`（V、message gate）；位置来自已有的逐行位置元数据 |
| 相对位置偏置 + sink 的注意力 | IR 与 CPU 参考 K2 已加 | **IR**：`Attention` 加 `bias: Option<RelativeBias{rank, extent}>` 与 `sinks: bool`（serde 默认值，旧图不变），偏置状态、偏置库与 sink 作为节点输入；CUDA 与 Metal 在加载时明确拒绝，K4 实现 prefill/decode/分页 |
| 短卷积（静态与动态核） | K2 已加 | **IR**：新算子 `ShortConv { channels, kernel, dynamic_heads }`，含残差与 `1/sqrt(taps+1)`、无激活；不扩展 `Conv`：后者带 SiLU、无残差，是 GDN 的语义，混在一起会让现有 kernel 认错。状态仍是 `StateKind::Conv` |
| 卷积残差与 `1/sqrt(k+1)` | 并入 `ShortConv` | IR 没有常量张量，`Scale` 需要一个权重输入；残差与缩放属于该卷积的定义，放进算子 |
| sigmoid + 偏置选路、route scale | K2 已加 | **IR**：`MoeRoute` 加 `scoring: RouteScoring`（默认 `Softmax`；`Sigmoid { scale }` 时第二个输入是 correction bias）；CUDA 加载时明确拒绝 |
| 软截断 SwiGLU | 2026-12-05 融合 | **IR**：`SoftcapGlu { gate_cap, up_cap, run }` 按 w13 输出的存储顺序（`run` 个 gate 后接 `run` 个 up）直接读 gate/up，一次算出 `softcap(g)·sigmoid(g)·softcap(u)`；参考实现由 `Softcap`、`Sigmoid` 组合，取代原来的 split + 6 个逐元素算子 |
| 输出 softcap、截断词表 | LM head = Linear | `Softcap{30}` 节点；`unpadded_vocab_size` 由 provider 在绑定时切掉 padding 行，`vocab_size` 报 200058 |
| modelopt 量化包（`hf_quant_config.json` 的 `parameter_groups`，同一包内 NVFP4、MXFP8、BF16、F32 混合） | 加载只接受 compressed-tensors 或 FP8 包，在读图之前就拒绝 | **package**：按张量组解析编码，交给已有的 NVFP4/FP8 绑定；未知组显式报错 |
| MXFP8 专家（32×32 UE8M0 权重块，MXFP8 激活） | 有 FP8 block（128×128）与 NVFP4 | **package**：新权重编码 `Mxfp8Block{32,32}`（UE8M0 精确转 F32 scale）；**CUDA**：SM120 原生 `mxf8f6f4` MMA，或先走块缩放 FP8 GEMM 的 32×32 实例。不得静默解成 BF16 |
| NVFP4 专家的 `fouroversix_mae` 激活 scale 规则 | NVFP4 激活走静态/每 token amax | 先对照 Transformers/llama.cpp 的实际实现确定是否需要复现；若影响数值，作为激活量化策略在 **package 声明、kernel 实现**，不在调度层出现 |
| 48 套 KV（40 次滑窗、8 次全局层应用） | KV 按层分页，滑窗已有 `window` | **state/backend** 不变：滑窗层的 KV 只保留窗口；容量报价按实际层应用数算 |
| 视觉塔、MTP | Qwen 视觉/MTP 专用 | 后续阶段；首版 `--text-only`，MTP 明确 unsupported |

## 3. 正确性参考

- **端到端**：最新 llama.cpp（CPU，必要时部分层上 GPU）跑 `Q8_0` GGUF，固定提示词取 prefill 全词表 logits 与
  64 个 greedy token；同一 GGUF 在本引擎上对照。llama.cpp 与 Transformers 的差异单独记录，不作为放宽容差的理由。
- **算子**：每个新算子在 `crates/testing/cpu/reference-ops` 有独立标量实现；用 Transformers 的模块在单层真实
  权重上导出 golden（输入、各中间量、输出），覆盖 prefill 分块、decode、窗口边界（距离 1023/1024）、sink、截断阈值两侧。
- **循环**：单独校验第 2、3 遍的 message 与状态重启：截断到 1 遍、2 遍时与 Transformers 设 `loop_num_passes` 的结果逐层一致。

## 4. 阶段与验收

| 阶段 | 内容 | 完成标准 |
|---|---|---|
| K0 参考 | 下载 HF/GGUF 制品；构建最新 llama.cpp；导出端到端与单层 golden | golden 与生成脚本入 `tools/fixtures`（不含权重）；证据目录记录制品哈希 |
| K1 导入 | `PositionSpec` 区分 rotary 与图内相对位置；`providers/inkling` 解析配置、按执行顺序声明 48 次层应用的 `ModelIr` 与状态、原生 `model.llm.*` 命名 | 发布配置导入后几何、全局层位置与状态数正确；生成执行图时报 unsupported 并列出缺失算子 |
| K1 → K3 | 整套张量的名字与形状校验依赖图中的权重槽，随 K3 拓扑一起做 | 每个存储张量都有去处，缺失或多余都显式报错（K3：发布检查点的 822 个主干张量全部被图读到，`examples/inkling2-mini/tensors.json`） |
| K2 IR 与 CPU 参考 | 第 2 节的新算子/扩展字段，backend 显式拒绝，CPU 参考算子 | 算子 golden（`tools/fixtures/export-inkling-operators.py`：Transformers 模块、随机参数、逐 token）在 CPU 参考上通过；现有模型的图与输出不变 |
| K3 拓扑 | provider 生成 48 次层应用的完整图（BF16/F32 权重，专家暂用参考路径） | 图在真实权重上逐节点执行（`tools/fixtures/check-dataflow-graph.py`，NVFP4/MXFP8 专家按需反量化），与 llama.cpp `Q8_0` 的 greedy token 一致（K3：5 个提示各 8/8） |
| K4 CUDA 算子 | 相对偏置 + sink 注意力（prefill、decode、分页、滑窗）、DepthMix、HeadClip、动态卷积、Softcap、sigmoid 选路 | 各 kernel 对独立参考通过，含尾块、窗口边界与 sink（K4：`kernels/inkling-ops` 手写 CUDA C，5 组设备测试对 `infer-reference-ops`）；缩小模型 `examples/inkling2-tiny` 在 CUDA 的 decode、prefill32、verification3 上对 Transformers golden 通过（最大绝对误差 1.7e-4） |
| K5 量化与服务 | NVFP4 专家、MXFP8 专家、状态报价、prefix 兼容性 | 端到端 logits 对 llama.cpp `Q8_0` 与 HF 参考在声明容差内，64 token greedy 一致；C1/C8 服务稳定、资源报价与实际分配一致（K5 第一步：modelopt 包与 NVFP4/MXFP8/Q8_0 专家库上 CUDA，HF 与 GGUF 两种制品在 CUDA 上对 llama.cpp greedy 各 5×16/16；服务、报价与性能为后续） |
| K6 GGUF | `inkling2_loop` 适配器：配置合成与张量名映射 | 同一提示在 HF 与 GGUF 制品上走同一条执行路径；GGUF `Q8_0` 对 llama.cpp 对照通过（K6 宿主侧：704 个张量全部映射、6800 个槽全部绑定；同一 `Q8_0` 权重上逐节点执行与 llama.cpp greedy 5×8/8；分词与 llama.cpp 5/5、与 HF 3/3） |
| K7 扩展 | 视觉塔、MTP 草稿 | 各自单列方案 |

性能在 K5 之后按[性能基线方案](../performance/baseline.md)对 llama.cpp/vLLM 建立 C1/C8 对照；接入阶段只要求
不让现有模型回退。

## 5. 首个 PR 的范围

本方案 + K0 的参考脚本 + K1 的导入与显式拒绝。之后每个阶段一个 PR，按上表验收。

## 6. 架构验证记录

接入过程中凡是需要在非归属层改动的地方，记录在这里（问题、原因、修法、PR），作为分层是否成立的证据。

| 问题 | 归属判断 | 处理 |
|---|---|---|
| `ModelIr` 只能表达 RoPE：`validate` 要求 `rope_theta > 0`，Inkling 没有旋转位置 | IR 缺陷：位置编码是模型语义，不该假定一种实现 | `PositionSpec` 改为 `Rotary(Rotary)` / `Relative { relative_extent }`；untagged 序列化，旧快照仍读作 `Rotary`；decoder 配方与 CUDA RoPE 绑定在非 rotary 模型上明确报错（#326） |
| CUDA 的注意力与选路代码按字段穷举解构 `TensorOp::Attention` / `MoeRoute`（约 20 处），新字段要逐处补 `..` | 归属正确（backend 自己的 lowering），但说明这些路径默认「看到的就是能算的」 | 加载期 `check_kernel_geometry` 先拒绝 bias/sink/sigmoid，再由各处 `..` 忽略；MoE capture 只匹配 `Softmax`，其余落到显式错误；Metal 原有 `_ => {}` 兜底改为显式拒绝新算子（K2） |
| `graph(&ModelIr)` 只拿得到 `ModelIr`，而 Inkling 的拓扑参数（循环、block 大小、截断阈值、softcap、对数缩放）不在其中 | IR 缺陷：`ModelIr` 只描述「每层一个 mixer + 一个 FFN」的残差流 | `ModelIr.topology: Option<Topology>`，`Topology::BlockResidual` 按结构命名、不含模型名；serde 默认 `None`，现有模型不变（K3） |
| 同一权重槽被循环的三遍引用时，`DataflowGraph::validate` 报重复槽 | recipe 的问题，不是 IR：一个槽本来就该是一个张量 | `Builder::weight` 按槽去重并校验形状一致；IR 规则不变（K3） |
| llama.cpp 把滑窗层的静态卷积与全局层动态卷积的静态核存成同一个名字，适配器只看张量名和形状分不开 | GGUF 平台契约缺口：`GgufArchitecture::tensor` 拿不到元数据 | `tensor` 增加 `text: &Metadata` 参数，三个已有适配器不受影响（K6） |
| llama.cpp 转置了相对偏置库、把动态卷积静态核存成 `flip(0).T` | 存储格式差异，归 GGUF 适配器 | `ValueTransform` 增加 `Transposed`/`FlippedTransposed`（带形状），`undo` 改为可失败；只用于读回时解码成 F32 的浮点张量（K6） |
| 融合 gate-up 专家的行序（HF 交错、GGUF 前后两半）和 message query 的分组（HF 两个 `[24,H]`、GGUF 每层 `[4,H]`）不同 | 权重布局是模型语义的一部分，与 `ValueHeadOrder` 同类 | `BlockResidual.gate_up_rows` / `message_queries` 记录存储布局，recipe 按存储方式切分或混合，加载器不搬数据（K6） |
| 词表张量按对齐补齐到 201024 行，模型只有 200058 | 包层缺口：绑定只认整张量 | SPI `ModelProvider::padded_rows`；HF 与 GGUF 都绑定前导行视图，嵌入按行读取也接受这种视图（K6） |
| GGUF 包里没有专家库视图，也读不了张量的一段 | 包层缺口：GGUF 此前没有 MoE | `{p}.experts.{e}.{bank}` 在两种格式下都绑定堆叠库中专家 `e` 的视图；`GgufFile::read_range` + `GgufPackage::block_range` 按块边界读一段（K6） |
| GGUF 分词器把 Qwen 的 NFC 归一化和合并规则当成所有 BPE 的默认 | GGUF 平台的隐含假设 | 预分词器按 `tokenizer.ggml.pre` 带出切分、是否 NFC、`ignore_merges`；`inkling2` 用 GPT-4o 切分、无归一化、忽略合并（K6） |
| `open_auto` 遇到同目录 mmproj 一律附加，不接受视觉的架构因此打不开 | 平台行为过宽 | 只在架构接受视觉时附加，否则按纯文本打开；显式 `open_with_vision` 仍然拒绝（K6） |
| 新算子在 CUDA 的接入点：capture 分发、状态记录、checkpoint、MoE 选路、校验与 registry | 归属正确（backend） | 新增 `capture_block_residual.rs` 一处承载；池化 decode 不改 `dispatch32`，未知算子本来就走逐 lane 的 Row 路径；模式不提供逐行元数据的捕获（Batched/PrefillRotary）显式拒绝（K4） |
| modelopt 包（`hf_quant_config.json` 的 `parameter_groups`）在读图之前就被拒绝 | 包层缺口 | 按张量组解析编码（cast / NVFP4 amax-denominator / MXFP8）；专家库按声明编码绑定逐专家视图；新编码 `Nvfp4Amax`、`Mxfp8` 只作专家库，投影路径显式拒绝（K5） |
| CUDA 专家库只有 BF16 与 FP8；NVFP4 转 FP8 块虽然精确，但 Inkling 放不进 32 GB | 后端缺口 | `ExpertWeight` 增加 NVFP4（只权重）、MXFP8、`Q8_0`，`expert-ops` 手写核按存储格式直接读；`ExpertBank` 用自己的 `ExpertStorage`，不影响稠密投影（K5） |
| GGUF 的非整瓦片小矩阵（24 行 sink 投影）、填充词表的 `Q8_0` 嵌入与 unembed | 后端缺口 | 不在 16 行瓦片上的 grouped-int 矩阵解码成 BF16 稠密投影；量化嵌入解码后取视图的前导行；非 2 的幂的 Split 走通用列拷贝核（K5） |
