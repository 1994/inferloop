# Metal 后端追赶与 backend 填空化

状态：**方案**（2026-12-01）。两个目标，按这个顺序成立：

1. **新增 backend 是填空题。** 一个新后端（Metal 的重建、将来的 ROCm）只需要实现设备原语和按 ABI 写的 kernel；
   执行器、批布局、KV、采样、投机编排、准入报价、并发推导、tuning 协议、一致性测试全部由平台层提供一次。
2. **Metal 追上来。** 以 Metal 作为这套平台层的第一个实现者补齐功能，再追同机 llama.cpp Metal 的性能。

Metal 是平台层的第一个实现者，而不是 CUDA：Metal 执行器只有约 2.5k 行，和平台层要提供的东西形状一致；
CUDA 的 resident 路径（约 43k 行）深度绑定图捕获与 slot pool，在平台层成形后按叶子逐步迁入。

## 1. 现状

| 项 | Metal | CUDA |
|---|---|---|
| 代码量 | 约 5.1k 行 Rust（含测试），一个 152 行的 `kernels.metal` | 约 129k 行 Rust，加上 `cuda-kernels` 与 resident kernel |
| 算子 | 14 个：embedding、linear、norm、split、rope、attention、conv、delta、gated norm、unary、binary | 另有 MoE、量化 GEMM/GEMV、视觉、MTP/DFlash2 等，多数路径已融合 |
| 精度 | 权重保持 F32/BF16/F16 原字节，shader 内转 F32；激活、累加、KV、recurrent state 全 F32 | 按 `PrecisionPolicy` 选择 BF16/FP8/NVFP4 |
| 批处理 | `encode_batch` 按 task 逐个 encode，每个序列各读一遍全部权重 | slot pool 与跨序列 GEMV/GEMM |
| 执行 | 每节点一次 dispatch；compute flight 深度 1；整份 logits 回读到主机采样 | 设备驻留图回放、设备端 greedy、非阻塞 submit/poll |
| 调优与画像 | 无 `execution_profile`，无 tuning，只有 command buffer 级 GPU 时间 | roofline 并发推导、加载期 tuning、逐节点设备计时 |
| 平台层共享 | `backend/api` + `kernel-api` 合计约 900 行：提交描述符、batch arena、kernel registry、attention 描述 | 同左；其余全部在各自后端 |

### 1.1 基线（M4，10 核 GPU，16 GB；release；2026-12-01；单次运行，作为量级参考）

| 模型 | 负载 | TTFT | max TPOT |
|---|---|---|---|
| Qwen3-0.6B BF16 | C1，输入 128 / 输出 32 | 6.49–6.79 s | 137–147 ms |
| Qwen3.5-2B BF16 | C1，输入 128 / 输出 32 | 19.36 s | 212 ms |

0.6B 的权重约 1.2 GB，按 M4 约 120 GB/s 的带宽，decode 的带宽下限约 10 ms/token，现状慢约 15 倍；2B 的下限约 36 ms。
命令见第 8 节。2B 起初无法测量：`benchmark` 不走 `serve` 的自动配置，用了 1 MiB 的默认 workspace，
放不下 248K 词表的一行 F32 logits（M0 已修）。

### 1.2 代码中的直接原因

| 位置 | 问题 |
|---|---|
| `kernels.metal` `attention` | 每个线程负责一个 (row, head)，两遍扫描全部历史，`out[q+d]+=` 反复写 device memory |
| `kernels.metal` `linear` | 每个 simdgroup 只算一个输出元素，标量 load，每个元素都按 `weight_formats` 运行时分支 |
| `kernels.metal` `linear_prefill` | 4×4 标量 tile，没有用 `simdgroup_matrix` |
| `kernels.metal` `norm` / `gated_norm` | 一个线程串行归约整行 |
| `kernels.metal` `delta` | 一个线程负责一个 value head，串行更新 `key_dim × value_dim` 状态 |
| `executor/submission.rs` `encode_batch` | 序列之间没有合批 |
| `constants.rs` | 绑定槽与 `Params` 布局手工镜像 `kernels.metal`（“must stay in lockstep”），没有机器校验 |
| `support/serving.rs` `program_workspace_limit` | 拿请求状态的剩余字节当 program workspace 上限，而 Metal 的剩余字节已扣过 scratch，两个预算混在一起（大模型下未触发，G1 中改为 arena 规划） |

## 2. Backend 填空化

### 2.1 一个 backend 必须写什么

| 空 | 内容 | Metal 规模估计 | ROCm 对应 |
|---|---|---|---|
| **设备原语** `Device` | buffer 分配（device / shared / pinned host 三种驻留）、异步拷贝（H2D、D2H、D2D）、队列提交、fence（poll + 完成回调唤醒 owner）、设备属性（内存、带宽、各 dtype 算力、SIMD 宽度） | 约 600 行（现 `device.rs` 437 行） | `hipMalloc`/`hipHostMalloc`、`hipMemcpyAsync`、`hipStream`、`hipEvent`、`hipDeviceProp` |
| **可选能力** | 图录制与回放（CUDA graph / HIP graph / Metal indirect command buffer）、时间戳采样 | 约 300 行 | `hipGraph`、`hipEventElapsedTime` |
| **kernel** | 对平台层定义的每个 kernel ABI，给出一个或多个实现并注册（dtype、编码、形状与能力要求、可调参数） | 每个 ABI 一个 MSL 函数 | HIP C++；CUDA C++ kernel 可 hipify 复用，cuTile 与手写 PTX 不能复用 |
| **kernel 装载** | 源码/二进制到可启动对象（MSL→pipeline、PTX/cubin、HSACO） | 现有 | `hipModuleLoad` |

除此之外的一切都不该在 backend 里出现。判据：**两个后端会写出语义相同的代码，它就属于平台层。**

### 2.2 平台层提供什么

| 组件 | 职责 | 现在的位置 |
|---|---|---|
| **Kernel ABI**（`kernel-api`） | 每个 IR 算子（及融合算子）的规范参数：`#[repr(C)]` 参数块、绑定槽顺序、批布局视图；在 Rust 中定义一次，构建时生成 C 头（`infer_abi.h`）给 MSL / CUDA / HIP 引用。kernel 作者只看这个头 | Metal 手写 `Params` + `constants.rs` 镜像；CUDA 各 kernel 自定义参数 |
| **批布局** `PackedBatch` | 行 → 序列映射、每行 position、page table 视图、readout 行；scheduler 产出，执行器上传，kernel 只按 ABI 读 | CUDA `resident/slot_batch*`；Metal 无 |
| **通用执行器**（新 crate `infer-executor`，泛型于 `Device`） | 节点序列化为 kernel 启动、scratch arena（沿用 dataflow lifetime）、权重上传与 repack 流水、序列状态与 `KvPages`、prefix 复用、ticket/fence 完成协议、取消与排空、checkpoint、`StateRecipe` 准入报价、readout 与采样作为普通算子 | Metal `executor/` 与 CUDA `executor/` 各一份 |
| **图回放策略** | 选择要捕获的几何档位、捕获失效与重捕、报价计入保留内存；设备只提供录制/回放原语 | CUDA `resident/capture*`、`ProgramGeometry` |
| **并发与几何推导** | roofline：设备速率 × 图的字节与 FLOP → 并发、prefill 宽度、KV 池 | CUDA `loading/concurrency.rs` |
| **采样语义** | greedy / top-k / top-p / seed 的规范与 CPU 参考；设备 kernel 按 ABI 实现 | CUDA `resident/greedy*`、`workloads/sampling` |
| **融合 pass**（compiler） | 识别 residual+norm、SwiGLU、QK-norm+RoPE+KV append 等模式，产出融合 IR 算子；后端注册了对应 kernel 才会选用，否则保持未融合形式（这是图的合法形态，不是运行时回退） | CUDA `resident/norm_lowering`、`gated_norm_discovery`、`fusion_batch`、`attention_lowering`、`capture_rope` |
| **权重编码** `WeightEncoding` | GGUF Q4/Q8/K、FP8 block、NVFP4、MLX 仿射分组的语义与 CPU 参考；backend 声明支持的编码与 repack 目标 | `model/format` + CUDA `loading` |
| **投机编排** | 草稿、验证、接受、回滚状态机（[SPI](../speculation/spi.md)、[状态重放](../speculation/state-replay.md)） | CUDA `executor/drafter*` |
| **Tuning 协议** | Trial / Evidence / Protocol / Record 与缓存键（含设备身份）；backend 只声明候选 | CUDA `tuning/search.rs`（已是泛型） |
| **一致性套件**（新 dev crate `crates/testing/conformance`） | 对任意 `Device` + kernel 集合运行：每个 ABI 对 `reference-ops` 的数值矩阵（尾块、padding、GQA、窗口、mask、各 dtype/编码）；执行器协议（取消、排空、过期/跨 owner ticket、prefix COW、checkpoint）；tiny 包端到端 golden | 散落在各后端测试 |

已经在平台层、保持不变：`PrefixCache<V, M>`、`KvPages`、`StateRecipe`、`ir/device_timing`、CLI 与基准工具。

### 2.3 平台层完成后，新增 ROCm 要做的事

1. `crates/backend/rocm`：实现 `Device`（HIP FFI，约 600–900 行，unsafe 限于此处）与图录制能力。
2. 按 `infer_abi.h` 写 kernel：从 hipify 后的 CUDA C++ kernel 起步，按 CDNA/RDNA 的 wavefront（64/32）调参；
   cuTile 与手写 PTX 路径需要重写。
3. 注册 kernel 与能力；在 `foundation/ir/src/hardware` 加 `rocm.rs`；CLI 加选择 adapter。
4. 运行一致性套件与基准工具。

不需要写：执行器、批布局、KV/prefix、准入、并发推导、采样、投机、融合识别、tuning 协议、测试矩阵。

### 2.4 设计约束

- **热路径零动态分发。** 执行器对 `Device` 泛型单态化，不用 `dyn Device`；kernel 启动表在加载期解析成数组，按节点下标取用。
- **ABI 单一来源。** 参数块在 Rust 中定义，C 头由构建生成，CI 校验没有漂移；backend 不手写镜像常量。
- **按能力选择，不按名称。** 选择 kernel 只看注册的 dtype、编码、形状上限、workspace 与设备能力；没有匹配就在编译期报错。
- **后端特有优化仍有位置。** 整段子图的 megakernel 作为“融合算子的一个 kernel”注册；CUDA 的 resident 优化因此不必塞进平台层，也不会阻碍平台层。
- **迁移期间的重复是显式的。** CUDA 在迁入前保留自己的执行器；每迁一块就删掉对应的 CUDA 实现，进度记在第 7 节，不长期并存两份。

## 3. 任务与优先级

G 系列建平台层，M 系列是 Metal 的 kernel 与功能。每项一个 PR，验收写在行内。

执行顺序：M0 → G0 → M1 → G7+M10 → G1 → G2 → M3 → M12 → G3+M2 → G4+M5 → M4 → M6 → G5+M7 → G8 → 其余。
权重量化提前到批处理之前：Mac 上 decode 受带宽限制，4bit 权重读取的字节约为 BF16 的 1/3.5，同等内存能装下更大的模型，
而 Mac 上的现成模型基本是 GGUF 或 MLX 4bit。推测解码先做 MTP（无需额外草稿模型内存），依赖多行 decode（M3/M5）、
GDN 状态回滚（[R1](../speculation/state-replay.md)）与编排进平台层（G8）。

| 优先级 · 编号 | 内容 | 依赖 | 验收 |
|---|---|---|---|
| P0 · M0 | `benchmark` 走与 `serve` 相同的自动配置（2B 可测）；op trace 热路径改为不分配的紧凑记录，读取时再还原；去掉每步 `format!` label | 无 | 2B 可加载生成；Metal 测试通过 |
| P0 · G0 | **Kernel ABI 与 `Device` trait**：在 `kernel-api` 定义现有 14 个算子的参数块与绑定，生成 `infer_abi.h`；在 `backend/api` 定义 `Device`（原语 + 可选图/计时能力）。Metal 改为引用生成头并实现 `Device`，删除手写镜像常量 | M0 | MSL 只 include 生成头；头文件漂移检查进 CI；golden 不变；TPOT 不回退 |
| P0 · G1 | **通用执行器**：把 Metal `executor/` 中设备无关的部分（序列状态、KV、prefix、ticket/fence、checkpoint、准入、readout、arena）迁到 `infer-executor`，泛型于 `Device`；Metal crate 只剩 FFI、MSL 与注册；同时把 workspace 预算改为 arena 规划 | G0 | Metal 全部测试与 `make test-metal` 通过；Metal crate 不含执行器逻辑；TPOT/TTFT 不回退 |
| P0 · G2 | **一致性套件**：`crates/testing/conformance`，ABI 数值矩阵 + 执行器协议 + tiny golden；Metal 作为第一个被测后端 | G1 | Metal 通过全部用例；用例数登记进测试清单 |
| P1 · M1 | **Decode kernel 重写**：GEMV（function constant 特化编码、向量化 load、一个 simdgroup 算多行）、norm 并行归约、decode attention（每个 head 一个 simdgroup、online softmax、一遍扫描） | G0（只依赖 ABI，可与 G1/G2 并行） | 一致性套件通过；0.6B C1 TPOT 降到带宽下限的 2 倍以内 |
| P1 · G3 + M2 | **设备端采样**：采样语义与 ABI 进平台层，执行器把 readout+采样当算子；Metal 实现 argmax/top-k；CUDA 的 greedy 改为按同一 ABI 注册 | G1 | greedy 逐 token 一致；只回读 token id；CUDA 不回退 |
| P1 · G4 + M5 | **跨序列批处理**：`PackedBatch` 进 IR/SPI，执行器构建并上传；Metal GEMV 多行化、attention 按行读 position/page table；roofline 并发推导迁入平台层，由 Metal 填设备速率 | G1、M1 | C1/C4/C8 吞吐与 TPOT 报告，C4 吞吐明显高于 C1；状态不变性测试 |
| P1 · M3 | **Prefill**：`simdgroup_matrix` GEMM 与 flash attention；prefill 宽度由推导给出 | M1、G4 | 一致性套件；128/1K token TTFT，对照 llama.cpp Metal |
| P1 · M4 | **GatedDeltaNet / conv**：按 value 维并行、状态放寄存器、chunked scan | M1 | 一致性套件；2B golden；2B TPOT |
| P1 · M6 | **MoE**：`MoeRoute`、`ExpertLinear`、`MoeCombine`、`Scale` 的 Metal kernel（IR 与 CPU 参考已有） | G2 | `qwen-moe-tiny`、`qwen-next-moe-tiny` golden 通过 |
| P1 · G5 + M7 | **流水深度 2**：执行器层面的双缓冲 scratch 与重叠 encode；设备只提供 fence | G1 | 取消/排空/跨 owner 测试；CPU encode 占比报告 |
| P2 · G6 + M8 | **融合**：compiler 产出融合算子，CUDA 的发现逻辑迁入；Metal 注册对应 kernel | G0、M1 | dispatch 数与 TPOT 报告；CUDA 不回退 |
| P2 · M9 | **半精度激活与 KV**（BF16/F16；M1/M2 没有原生 BF16 时用 F16）。F16 KV 已完成（页字节减半，见 [GGUF KV](gguf-kv-cache.md#metal-实现)）；半精度激活待做 | M3、G4 | 64 题质量门；KV 容量翻倍；TPOT |
| P1 · G7 + M10 | **权重编码**：`WeightEncoding` 进平台层；Metal 实现 GGUF Q8_0、Q4_0、Q4_K 的 GEMV/GEMM | G2 | 对参考与 llama.cpp 对照；同一 GGUF 文件与 llama.cpp Metal 比较 |
| P2 · M11 | **encode 开销与零拷贝加载**：indirect command buffer 回放（经 `Device` 图能力）；`newBufferWithBytesNoCopy` 映射权重 | G1 | 每步 CPU encode 时间、冷启动与峰值内存 |
| P1 · M12 | MLX 仿射分组量化格式（复用 M10 kernel；MLX 包检测与加载） | G7 | mlx-community 包对 MLX 输出对照 |
| P3 · G8 | 投机编排迁入平台层，Metal 接入 MTP | G3、G4 | 按 SPI 方案验收 |
| P3 · G9 | 视觉编码器图化，Metal 接入 | G6 | 按视觉方案验收 |
| P3 · G10 | Tuning 协议迁入平台层；CUDA 执行器按叶子迁入 `infer-executor` | G1 | 每次迁移删除对应 CUDA 实现，CUDA 性能不回退 |

## 4. 自审

- **为什么先 G0–G2 再补 Metal 功能？** 如果先在 Metal 执行器里写批处理、采样、MoE 编排，这些就是第二份 backend 私有实现，
  之后还要再抽一次。G0–G2 之后，每个功能的“语义一半”落在平台层，“kernel 一半”落在 Metal，ROCm 直接复用前一半。
- **为什么 M1 可以与 G1 并行？** kernel 只依赖 ABI（G0），不依赖执行器放在哪里；性能工作不必等重构结束。
- **为什么让 Metal 先当实现者，而不是从 CUDA 抽？** 从 CUDA 抽会把 slot pool 与图捕获的形状写进平台层；Metal 小而直接，
  抽出的执行器形状更中性。CUDA 迁入时如果平台层表达不了它的某个需求，那是平台层的缺口，按 G10 补，不在 CUDA 里绕过。
- **为什么不用 `dyn Device`？** 每步每节点都要启动 kernel，虚调用和无法内联的参数打包会落在热路径上；backend 集合是编译期封闭的，泛型足够。
- **为什么 ABI 要生成 C 头？** 现在 Metal 的 `constants.rs` 写着“must stay in lockstep with that file”，这类约定靠人维护，
  到三个后端时必然漂移；生成并校验把它变成编译期事实。
- **为什么不用 MPS / MPSGraph，也不引入 MLX 作为后端？** 它们表达不了分页 KV、GQA 与 recurrent 状态，会形成半 MPS 半自写的混合路径；
  MLX 自带运行时与内存模型，等于并行的第二套执行器。两者都只作为性能参照与 kernel 设计参考。
- **被否决的方案**：给每个后端各写一套批处理/采样（违反“语义只写一次”）；用环境变量切换新旧 kernel（新 kernel 通过一致性套件后直接替换）；
  为将来的 ROCm 预先加 `Rocm` 变体或 feature（没有消费者，等 ROCm 真正接入时再加）。

## 5. 硬件差异

Apple GPU 的分层远少于 CUDA：一家厂商、统一内存、M1 起都有 `simdgroup_matrix`，着色器由系统驱动编译，不需要按架构打包二进制。
仍需在能力里表达的差异：M1/M2 没有原生 BF16 运算；M5 起 GPU 有矩阵加速单元（经 Metal 4 tensor API 使用，可能需要第二套 GEMM kernel）；
带宽从约 120 GB/s 到约 800 GB/s 不等，所以并发与宽度必须推导。

## 6. 验证

- 数值：一致性套件（G2）是所有 kernel 的准入门；端到端用 `examples/` tiny 包 golden 与 0.6B/2B 的 greedy 输出。
- 性能：本机 M4 上 Qwen3-0.6B 与 Qwen3.5-2B（BF16），C1 输入 128/输出 32 与输入 1K/输出 128；G4 起加 C4/C8。
  每个性能 PR 报告改前/改后，至少 3 次重复取中位数；M3 起同机对照 llama.cpp Metal。
- 门禁：`cargo fmt --all --check`、`make check-rust`、`make test-metal`。大模型与长矩阵不进日常迭代。

## 7. 进度

| 编号 | 状态 |
|---|---|
| M0 | PR #329：`benchmark` 走服务配置；op trace 热路径不分配；删除未实现的 MLX 声明 |
| G0 | PR #330：kernel ABI（`infer_kernel_api::abi`、`NodeArgs::lower`、生成的 `infer_abi.h`） |
| 平台修复 | PR #332：设备步预算对所有后端生效（Metal 原先逐 token 喂 prompt；0.6B TTFT 6.0 → 0.98 s） |
| M1 | PR #334：协作式 attention / delta / norm、向量化投影；0.6B TPOT 125 → 15.6 ms，2B 207 → 44 ms，2B TTFT 14.9 → 1.1 s；prefill 与 decode 逐位一致 |
| G7 + M10 | PR #335：ABI 编码覆盖 GGML 分组整数；Metal 改走共用 `QuantizedPackage`；8 种格式的投影与 embedding。2B Q4_K_M decode 19.4 ms（llama.cpp Metal 17.3 ms），贪心文本与 llama.cpp 一致 |
| M3 | PR #337：≥16 行的 prefill 投影走 simdgroup 矩阵单元；prompt 宽度经 `execution_profile` 进平台推导（默认 256）；prefix 只在 chunk 内最后一个边界切分。2B BF16 512 token TTFT 4.38 → 0.95 s；llama.cpp pp512 仍约快 2 倍 |
| M12 | PR #339：`AffineFormat`、MLX 适配器注册（按 `model_type`，Qwen3.5）、`ValueTransform` 与 GGUF 共用；Metal 把 MLX 组重排成块复用 kernel。2B 4/8 bit 转换与 MLX F32 逐 token 一致 |
| G4 + M5（一） | PR #340：单 token 解码任务合批，行无关节点一次 launch；0.6B C8 58 → 135 tok/s。第二步：`PackedBatch`（逐行位置/页表 + 池化递归状态）让 attention/conv/delta 也合批 |
| M6 | PR #341：MoE（专家库 ABI：激活、路由、拼接专家库三槽）；两个 MoE tiny 包与官方 golden 一致 |
| G4 + M5（二） | PR #343：`RowInfo`/`RunInfo` 行表 + 递归状态地址表，embedding/RoPE/KV/attention/conv/delta 也一次 launch；0.6B C16 143 → 152，2B Q4_K_M C4 51 → 54 tok/s |
| 调整 | 合批先于设备端采样（G3）：前者是 N 倍权重读取，后者每 token 节省亚毫秒回读 |
| M3（二） | PR #410–#412：decode attention 的相对位置偏置改为按 lane 分 rank 归约；prompt 行走分块矩阵单元 attention（32 行 × 1 head，跨 run 的块留给逐行 kernel）；多行 pass 的路由专家按专家收集任务后走矩阵单元 tile。Inkling Q2 约 2.5k token TTFT 89.5 → 27.1 s（llama.cpp pp512 约 146 tok/s，约 17 s），长上下文 TPOT 85.8 → 67 ms；Qwen3.5-2B TTFT 8.67 → 7.0 s。剩余瓶颈：专家 FP32 tile 约 1.2 TFLOPS，半精度 tile 需要数值契约决定 |
| 下一步（性能） | 2–15 行的投影：现有 4 行块 kernel 每 4 行解码一次权重、按输出重读激活，8 行一步约为 1 行的 4 倍。已试：降低矩阵单元阈值（4 行时 2B C8 58.9 → 39.3）与 8 token 矩阵瓦片（C4 56 → 34）都更差，未合入。方向：激活常驻 threadgroup、每个权重只解码一次的小批 GEMV |

## 8. 复现命令

```bash
cargo build --release -p infer-cli --no-default-features
./target/release/infer --backend metal benchmark --package ~/models/Qwen3-0.6B \
  --requests 1 --input-tokens 128 --output-tokens 32 --output c1.json
./target/release/infer --backend metal benchmark --package ~/models/Qwen3.5-2B \
  --requests 1 --input-tokens 128 --output-tokens 32 --output 2b-c1.json
```

模型从 GPU 主机 `~/models/Qwen3-0.6B`、`~/models/Qwen3.5-2B` 拷贝到本机 `~/models/`。
