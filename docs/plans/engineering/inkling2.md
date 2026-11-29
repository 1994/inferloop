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
| 循环三遍、共享权重、每遍独立 KV/卷积状态 | 图里同一权重可被多节点引用；状态按节点绑定 | **provider/recipe**：展开成 48 次层应用，权重槽共享，状态按遍分配。runtime/state 只看到更多状态张量，不知道有循环 |
| 块注意力残差（对少量 block 状态的 softmax 加权） | 无 | **IR**：新算子 `DepthMix { sources, queries }`（输入为 block 状态列表 + 部分和，输出 `queries` 个混合结果）；CPU 参考算子 + CUDA kernel |
| message gate（拼接后降维、tanh 门） | 有 Linear/Multiply/Add，无 tanh、无拼接 | `down(cat(a,b)) = W₁a + W₂b`：provider 在绑定时把权重切成两半，**不加拼接算子**；IR 新增 `Tanh`（或通用 `Softcap{cap}`，`cap=1` 即 tanh） |
| 每头缩放 + L2 截断 + 位置对数缩放 | 有 `Norm`（RMS） | **IR**：新算子 `HeadClip { heads, head_dim, threshold, log_position: Option<LogScale> }`，位置来自已有的逐行位置元数据 |
| 相对位置偏置 + sink 的注意力 | `Attention{window}`，无偏置、无 sink | **IR**：扩展 `Attention`，加 `bias: Option<RelativeBias{extent, rank}>` 与 `sinks: bool`，偏置库与 sink 作为节点输入；**kernel-api** 声明能力，**CUDA** 新增 prefill/decode/分页实现；不支持的 backend 在编译期明确拒绝 |
| 动态短卷积 | `Conv{channels, kernel}` 静态核 | **IR**：`Conv` 增加可选动态核输入（`dynamic_heads`）；状态仍是 `StateKind::Conv` |
| 卷积残差与 `1/sqrt(k+1)` | 有 Add/Scale | 图内组合，不加新算子 |
| sigmoid + 偏置选路、route scale | `MoeRoute{experts, active, normalize}`（softmax） | **IR**：`MoeRoute` 增加 `scoring: Softmax|Sigmoid`、可选 `correction_bias` 输入与 `scale` |
| 软截断 SwiGLU | Silu/Multiply | `Softcap{cap}` + `Sigmoid` + `Multiply` 组合；后端可融合 |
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
| K1 → K3 | 整套张量的名字与形状校验依赖图中的权重槽，随 K3 拓扑一起做 | 每个存储张量都有去处，缺失或多余都显式报错 |
| K2 IR 与 CPU 参考 | 第 2 节的新算子/扩展字段，compiler 校验，CPU 参考算子 | 单层 golden 在 CPU 参考上通过；现有模型的图与输出不变 |
| K3 拓扑 | provider 生成 48 次层应用的完整图（BF16/F32 权重，专家暂用参考路径） | CPU 参考执行一层、一遍、三遍与 Transformers 逐层一致 |
| K4 CUDA 算子 | 相对偏置 + sink 注意力（prefill、decode、分页、滑窗）、DepthMix、HeadClip、动态卷积、Softcap、sigmoid 选路 | 各 kernel 对独立参考通过，含尾块、窗口边界与 sink；`make test-cuda` 通过 |
| K5 量化与服务 | NVFP4 专家、MXFP8 专家、状态报价、prefix 兼容性 | 端到端 logits 对 llama.cpp `Q8_0` 与 HF 参考在声明容差内，64 token greedy 一致；C1/C8 服务稳定、资源报价与实际分配一致 |
| K6 GGUF | `inkling2-loop` 适配器：配置合成与张量名映射 | 同一提示在 HF 与 GGUF 制品上走同一条执行路径；GGUF `Q8_0` 对 llama.cpp 对照通过 |
| K7 扩展 | 视觉塔、MTP 草稿 | 各自单列方案 |

性能在 K5 之后按[性能基线方案](../performance/baseline.md)对 llama.cpp/vLLM 建立 C1/C8 对照；接入阶段只要求
不让现有模型回退。

## 5. 首个 PR 的范围

本方案 + K0 的参考脚本 + K1 的导入与显式拒绝。之后每个阶段一个 PR，按上表验收。

## 6. 架构验证记录

接入过程中凡是需要在非归属层改动的地方，记录在这里（问题、原因、修法、PR），作为分层是否成立的证据。

| 问题 | 归属判断 | 处理 |
|---|---|---|
| `ModelIr` 只能表达 RoPE：`validate` 要求 `rope_theta > 0`，Inkling 没有旋转位置 | IR 缺陷：位置编码是模型语义，不该假定一种实现 | `PositionSpec` 改为 `Rotary(Rotary)` / `Relative { relative_extent }`；untagged 序列化，旧快照仍读作 `Rotary`；decoder 配方与 CUDA RoPE 绑定在非 rotary 模型上明确报错（本 PR） |
