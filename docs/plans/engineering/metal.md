# Metal 后端追赶计划

状态：**方案**（2026-12-01）。目标：让 Metal 在 Apple Silicon 上成为可用于服务的后端，先追上同机
llama.cpp Metal 的单流性能，再补齐跨序列批处理与 GGUF 量化。凡是 CUDA 后端里与设备无关的语义，
先提到平台层，Metal 只实现 kernel 与设备资源，不复制第二份逻辑。

## 1. 现状

| 项 | Metal | CUDA |
|---|---|---|
| 代码量 | 约 5.1k 行 Rust（含测试），一个 152 行的 `kernels.metal` | 约 129k 行 Rust，加上 `cuda-kernels` 与 resident kernel |
| 算子 | 14 个：embedding、linear、norm、split、rope、attention、conv、delta、gated norm、unary、binary | 另有 MoE、量化 GEMM/GEMV、视觉、MTP/DFlash2 等，多数路径已融合 |
| 精度 | 权重保持 F32/BF16/F16 原字节，shader 内转 F32；激活、累加、KV、recurrent state 全 F32 | 按 `PrecisionPolicy` 选择 BF16/FP8/NVFP4 |
| 批处理 | `encode_batch` 按 task 逐个 encode，每个序列各读一遍全部权重 | slot pool 与跨序列 GEMV/GEMM |
| 执行 | 每节点一次 dispatch；compute flight 深度 1；整份 logits 回读到主机采样 | 设备驻留图回放、设备端 greedy、非阻塞 submit/poll |
| 调优与画像 | 无 `execution_profile`，无 tuning，只有 command buffer 级 GPU 时间 | roofline 并发推导、加载期 tuning、逐节点设备计时 |

### 1.1 基线（M4，10 核 GPU，16 GB；release；2026-12-01；单次运行，作为量级参考）

| 模型 | 负载 | 结果 |
|---|---|---|
| Qwen3-0.6B BF16 | C1，输入 128 / 输出 32 | TTFT 6.79 s，max TPOT 147 ms，2.9 tok/s |
| Qwen3.5-2B BF16 | C1，输入 128 / 输出 32 | 加载失败：`dataflow scratch exceeds program workspace budget` |

0.6B 的权重约 1.2 GB，按 M4 约 120 GB/s 的带宽，decode 的带宽下限约 10 ms/token。现状比下限慢约 15 倍，
prefill 更慢（约 19 tok/s）。命令见第 7 节。

### 1.2 代码中的直接原因

| 位置 | 问题 |
|---|---|
| `kernels.metal` `attention` | 每个线程负责一个 (row, head)，两遍扫描全部历史，`out[q+d]+=` 反复写 device memory |
| `kernels.metal` `linear` | 每个 simdgroup 只算一个输出元素，标量 load，每个元素都按 `weight_formats` 运行时分支 |
| `kernels.metal` `linear_prefill` | 4×4 标量 tile，没有用 `simdgroup_matrix` |
| `kernels.metal` `norm` / `gated_norm` | 一个线程串行归约整行 |
| `kernels.metal` `delta` | 一个线程负责一个 value head，串行更新 `key_dim × value_dim` 状态 |
| `executor/forward.rs` `encode_chunk` | 每个 token、每个节点 push 一个 `OpTrace`，并 clone 三个 `Vec` |
| `executor/execution.rs` | 每步 `format!` 生成 command buffer label |
| `executor/submission.rs` `encode_batch` | 序列之间没有合批 |
| `executor/provider.rs` `free_state_bytes` + `support/serving.rs` `program_workspace_limit` | 编译器拿“扣掉 scratch 后的剩余字节”去检查 scratch，scratch 被算了两次，2B 因此加载失败 |

## 2. 原则

- **语义只写一次。** 批布局、融合模式、采样、投机解码编排、roofline 并发、tuning 协议都属于平台层；
  Metal 与 CUDA 只把共同语义映射到各自的 kernel 和资源。
- **能力驱动选择。** Metal kernel 通过 `KernelRegistration` 声明 dtype、形状与 GPU family 要求；不支持的
  能力在编译期报错，不在运行时退回慢路径。
- **推导优先。** 内存、KV 池、prefill 宽度、并发上限从设备属性（`recommendedMaxWorkingSetSize`、GPU family、
  核数）与模型推导，再由加载期测量修正；不新增环境变量开关。
- **对标对象。** 同机 llama.cpp Metal（GGUF）与 MLX 是性能基线，也是 kernel 设计参考（MLX 为 MIT 许可）。
  不把 MLX 当作执行后端引入：它自带运行时与内存模型，会形成与本引擎并行的第二套 KV、调度与资源契约。

## 3. 任务与优先级

每项一个 PR，验收写在行内。M 系列在 Metal 后端内，L 系列是平台层提取（第 4 节）。

| 优先级 · 编号 | 内容 | 依赖 | 验收 |
|---|---|---|---|
| P0 · M0 | **正确性与热路径清理**：修复 workspace 预算重复计算 scratch（2B 可加载）；`OpTrace` 改为不分配的记录（预分配 ring，按 `OpId` 引用节点 IO，不 clone `Vec`）；去掉每步 `format!` label | 无 | 2B 可加载并生成；0.6B/2B golden 不变；tiny 包 `make test-metal` 通过 |
| P0 · M1 | **Decode kernel 重写**：GEMV 用 function constant 特化权重格式、向量化 load、一个 simdgroup 算多行；norm/gated norm 改为 threadgroup 归约；decode attention 改为每个 head 一个 simdgroup、online softmax、一遍扫描 | M0 | 独立 CPU 参考对照（含尾块、GQA、滑窗边界）；0.6B C1 TPOT 降到带宽下限的 2 倍以内 |
| P0 · M2 | **设备端 greedy 与回读**：argmax 在 GPU 上做，只回读 token id；完整 logits 只在请求需要时回读。语义取自 L3 | M0 | greedy 输出逐 token 一致；TPOT 下降并报告 |
| P1 · M3 | **Prefill GEMM 与 attention**：`simdgroup_matrix` 8×8 MMA 的分块 GEMM；prefill flash attention；prefill chunk 宽度按设备推导 | M1 | 对参考 GEMM/attention 通过；0.6B/2B 的 128/1K token TTFT 报告，对比 llama.cpp |
| P1 · M4 | **GatedDeltaNet / conv**：delta 按 value 维并行，状态列放寄存器；prefill 用 chunked scan | M1 | 对 `recurrent-delta` fixture 与 2B golden 通过；2B C1 TPOT 报告 |
| P1 · M5 | **跨序列批处理**：消费 L1 的 `PackedBatch`；GEMV 变为多行 GEMV/小 GEMM；attention 按行读取各自的 position 与 page table；发布 `execution_profile` 的并发建议（L2） | M1、L1、L2 | C1/C4/C8 吞吐与 TPOT 报告，C4 吞吐明显高于 C1；状态不变性测试 |
| P1 · M6 | **流水深度 2**：scratch 双缓冲，CPU encode 下一步与 GPU 执行重叠；完成协议沿用 ticket/fence | M5 | 取消、排空、跨 owner 拒绝测试；TPOT 中 CPU encode 占比报告 |
| P2 · M7 | **半精度激活与 KV**：BF16/F16 激活与 KV（数值契约已允许 BF16），`--kv-cache-dtype` 在 Metal 上开放 | M3、M5 | 质量门 64 题与 F32 对照；KV 容量翻倍；TPOT 报告 |
| P2 · M8 | **融合**：消费 L4 的融合 IR op：residual+norm、SwiGLU、QK-norm+RoPE+KV append | L4、M1 | dispatch 数与 TPOT 报告；golden 不变 |
| P2 · M9 | **encode 开销**：argument buffer / indirect command buffer 复用每步不变的绑定 | M8 | 每步 CPU encode 时间报告 |
| P2 · M10 | **零拷贝加载**：safetensors 页对齐区间用 `newBufferWithBytesNoCopy` 直接映射 | M0 | 冷启动时间与峰值内存报告；校验与 hash 不变 |
| P2 · M11 | **GGUF 量化 GEMV/GEMM**：Q8_0、Q4_0、Q4_K，复用 `model/format` 的块语义与 CPU 参考；编码类型来自 L5 | M1、L5 | 对 CPU 参考与 llama.cpp 输出通过；同 GGUF 文件与 llama.cpp Metal 对比 TPOT/TTFT |
| P3 · M12 | **MLX 量化格式**：仿射分组量化（weight/scales/biases，4/8 bit，group 32/64）的格式适配器，复用 M11 kernel | M11、L5 | mlx-community 包可加载，对 MLX 输出对照 |
| P3 · M13 | **MoE、投机解码、视觉** | L6、L7、L8 | 各自单列方案 |
| P3 · M14 | **设备计时**：`MTLCounterSampleBuffer` 在 dispatch 边界采样，接入 `ir/device_timing` | M1 | 逐节点时间可导出，与 command buffer 总时间一致 |

M0–M2 完成后，0.6B 单流应接近带宽下限；M3–M6 决定 serving 能力；M7–M11 让 Metal 在同机对标中具备竞争力。

## 4. 平台层提取

| 编号 | 内容 | 现在的位置 | 提取后 |
|---|---|---|---|
| L1 | **批布局契约** `PackedBatch`：行到序列的映射、每行 position、page table 视图、readout 行 | CUDA `resident/slot_batch*`、`slot_*` | IR/SPI 描述符；scheduler 产出、backend 消费 |
| L2 | **Roofline 并发推导** | CUDA `loading/concurrency.rs`（算法与设备无关，只读速率与图） | 设备速率进入 `DeviceCapabilities`（Metal 按 GPU family/核数填写或加载期测量），推导算法共享 |
| L3 | **设备端采样语义**：greedy/top-k/top-p/seed | CUDA `resident/greedy*`；CPU 采样在 `workloads/sampling` | 语义与 CPU 参考在 workloads/IR，各后端只实现 kernel |
| L4 | **融合 pass** | CUDA `resident/norm_lowering`、`gated_norm_discovery`、`fusion_batch`、`attention_lowering`、`capture_rope` | compiler 识别模式并产出融合 IR op；后端注册对应 kernel，未注册时编译器保留未融合形式（这是图的合法形态，不是运行时回退） |
| L5 | **权重编码枚举** `WeightEncoding` | GGUF 块语义在 `model/format`，NVFP4/FP8 绑定在 CUDA `loading` | IR 级枚举，经 `BackendProvider::formats()` 声明，各后端 repack |
| L6 | **投机解码编排** | CUDA `executor/drafter*`、`drafting.rs` | 草稿/验证/接受/回滚状态机按 [SPI 方案](../speculation/spi.md)、[状态重放](../speculation/state-replay.md) 放到 runtime/SPI |
| L7 | **视觉编码器图** | CUDA `vision/` | 用 IR 算子表达 patch embed、LayerNorm、GELU、双向 attention |
| L8 | **Tuning 协议** | CUDA `tuning/search.rs`（Trial/Evidence/Protocol/Record 已经是泛型） | 共享 crate（`kernel-api` 或新的 tuning crate），缓存键含设备身份 |

已经在平台层、无需再动的：`PrefixCache<V, M>`、`KvPages`、`StateRecipe`、`ir/device_timing`。

顺序：L1、L2 随 M5 做，L3 随 M2 做，L4 随 M8 做，L5 随 M11 做；L6–L8 等对应 M 项启动时再做。
每次提取都在同一 PR 里把 CUDA 改为使用共享实现，不保留两份。

## 5. 自审

- **为什么先做 M0–M2，而不是先做批处理？** 单流离带宽下限差 15 倍，批处理只能摊薄权重读取，摊不掉
  attention、norm 与 CPU 侧的低效；先把单行 kernel 做对，M5 的多行 kernel 也建立在它上面。
- **为什么 L1 不在 M1 之前？** M1 不需要跨序列布局；先定 `PackedBatch` 而没有第二个消费者，容易定成 CUDA 的形状。
  等到 M5 时 Metal 是第二个真实消费者，接口才能被检验。
- **为什么不用 MPS / MPSGraph？** MPS 的矩阵乘可用于 prefill，但它不能表达分页 KV、GQA 和 recurrent 状态，
  只会得到一半是 MPS、一半是自写 kernel 的混合路径，且无法和融合共享缓冲布局。先用 `simdgroup_matrix` 自写；
  如果 M3 的 GEMM 明显落后 MPS，再把 MPS 作为一个可注册的 GEMM kernel 单独评估。
- **为什么 M7 半精度排在批处理之后？** F32 KV 只在长上下文或高并发时成为瓶颈；先改精度会让 M1–M5 的数值对照多一个变量。
- **被否决的方案**：引入 MLX 作为后端（第 2 节）；给 Metal 单独写一套批处理或采样逻辑（违反“语义只写一次”）；
  用环境变量切换新旧 kernel（违反推导优先；新 kernel 通过对照后直接替换）。

## 6. 验证

- 数值：每个新 kernel 对 `crates/testing/cpu/reference-ops` 的独立标量参考，覆盖尾块、padding、GQA、窗口边界、空/单 token；
  端到端以 `examples/qwen-hybrid-tiny` golden 与 0.6B/2B 的 greedy 输出对照。
- 性能：本机 M4 上 Qwen3-0.6B 与 Qwen3.5-2B（BF16），C1 输入 128/输出 32 与输入 1K/输出 128；M5 起加 C4/C8。
  每个性能 PR 报告改前/改后，至少 3 次重复取中位数；M3 起同机对照 llama.cpp Metal。
- 门禁：`cargo fmt --all --check`、`make check-rust`、`make test-metal`。大模型与长矩阵不进日常迭代。

## 7. 复现命令

```bash
cargo build --release -p infer-cli --no-default-features
./target/release/infer --backend metal benchmark --package ~/models/Qwen3-0.6B \
  --requests 1 --input-tokens 128 --output-tokens 32 --output c1.json
./target/release/infer --backend metal benchmark --package ~/models/Qwen3.5-2B \
  --requests 1 --input-tokens 128 --output-tokens 32 --output 2b-c1.json
```

模型从 GPU 主机 `~/models/Qwen3-0.6B`、`~/models/Qwen3.5-2B` 拷贝到本机 `~/models/`。

## 8. 进度

| 编号 | 状态 |
|---|---|
| M0 | 待做 |
