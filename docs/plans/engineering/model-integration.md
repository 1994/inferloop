# 降低新模型接入成本

状态：方案（2026-12-07）。平台层的总体分工见 [Metal 追赶与 backend 填空化](metal.md) 第 2–4 节，本文不重复。本文只从“接入一个新模型要写多少代码”这个角度，用数据排出平台层各项的先后，并补上那份方案没有覆盖的两条规则（覆盖矩阵、组合优先）。

## 1. 目标与判据

目标：一个新模型在 CUDA 和 Metal 上都能正确运行，且主要工作落在模型侧（`model/package`、`model/recipes`）。性能优化另算，并且优化成果应该能被下一个使用相同模式的模型复用。

判据（每接入一个模型都记录）：

- `model/` 之外手写的代码行数（生成的 PTX、表格不计）；
- 新增的 `TensorOp` 个数，以及每个新算子在各后端上的状态；
- 第一次在两个后端上跑通 greedy golden 所需的 PR 数。

## 2. 数据：Qwen4 接入的代码落在哪里

统计范围：#376、#377、#378、#379、#380，只计手写代码（排除 `*.ptx`、`*.json`）。

| 位置 | 行数 | 性质 |
|---|---:|---|
| `model/recipes` + `foundation/ir` + `model/package/providers` | ≈ 0.6k | 模型描述 |
| `model/package/storage` | ≈ 1.2k | NVFP4 safetensors 格式加载，所有模型通用 |
| `backend/cuda/src`（resident、loading、executor） | ≈ 4.6k | 见下表 |
| `backend/cuda/kernels/*.cu` + `backend/cuda-kernels/src` | ≈ 6.0k | 见下表 |

后端代码按用途细分：

| 类别 | 内容 | 行数 | 能否被下一个模型复用 |
|---|---|---:|---|
| 模型专属算子：PLE | `loading/ple.rs` 626、`capture_ple.rs` 169、`tile/ple.rs` 275、`contract/ple.rs` 140 | ≈ 1.2k | 只有用 PLE 的模型能用；Metal 要再写一份 |
| 模型专属算子：hyper-connection | `capture_hyper_connection.rs` 416、`tile/hyper_connection.rs` 282、`contract` 118、`hyper_ops.cu` 377 | ≈ 1.2k | 同上 |
| 热点算子 × 编码 | dense GEMV（`dense_gemv.rs` 870 + `.cu` ≈ 1.5k）、NVFP4 打包 MoE（`moe/packed.rs` 736 + `.cu` ≈ 1.2k） | ≈ 4.3k | 能：任何用相同编码的模型都受益 |
| 推测与服务 | `slot_verify.rs` 336、`dflash2` 281、`exact_lm_head.rs` 268 | ≈ 0.9k | 大部分能 |

结论：模型描述只占约 5%。真正按模型重复付出的成本是**模型专属算子**：每个算子族在 CUDA 上约 1.2k 行，分布在 IR、参考实现、CUDA kernel、cuTile 封装、contract、capture 胶水六处，Metal 还要再写一遍。热点算子 × 编码的投入是合理的，属于"性能集中在少数热点"的那部分。

## 3. 覆盖矩阵（2026-12-07，main）

36 个 `TensorOp`：CPU 参考（`reference-ops`）全部覆盖，CUDA capture 全部覆盖。Metal 走 `infer_kernel_api::abi::NodeArgs::lower`，有 9 个不支持：

`Concat`、`Subtract`、`GatedUpdate`、`ShortConv`、`DepthMix`、`HeadClip`、`Softcap`、`SoftcapGlu`（Inkling 2 一族）、`MediaFeature`。

所以 Inkling 2 在 Metal 上跑不了。原因不是 Metal 能力不够，而是这些算子当时只为 CUDA 实现过。现在没有任何门禁会把这种缺口暴露出来。

## 4. 根因

1. **新数学默认变成新算子。** PLE、hyper-connection、Inkling 的 8 个算子都是新的 `TensorOp`。每多一个算子，就要在每个后端各写 kernel 和胶水，成本是"算子数 × 后端数"。
2. **CUDA 不走公共的 kernel ABI。** Metal 用 `NodeArgs::lower` 做参数校验和形状计算；CUDA 的 `resident/capture*` 自己再算一遍。同一个算子的 lowering 写了两份。
3. **融合写在 CUDA capture 里。** `Capture::record_run` 依次尝试 7 个手写匹配器（HC up-gate、dense group、normed mix、normed group、MoE、HC、SiLU×Mul），`capture_hyper_connection.rs` 里另有 4 个按节点个数匹配的融合（HC up-gate 已计入前面 7 个）。Metal 用不上这些匹配，下一个模型如果出现相同模式，也得在 CUDA 里再加一个匹配器。
4. **缺口不可见。** 没有门禁检查"一个算子在每个后端是否都有实现"，所以缺口要等真正去跑才会发现。

## 5. 方案与顺序

每一步都要有当前就存在的使用者，并且 CUDA 性能不能回退。

| 编号 | 内容 | 使用者 | 验收 |
|---|---|---|---|
| MI1 | **覆盖矩阵门禁**：从 `TensorOp` 枚举、`NodeArgs::lower`、CUDA capture 和 `reference-ops` 自动生成覆盖表；新增算子必须同时带 CPU 参考，并在每个后端上要么实现、要么登记到明确的未支持清单（棘轮：清单只能缩短） | 每个新算子；当前 9 个 Metal 缺口 | `tools/check` 输出覆盖表；新增算子漏后端时 CI 失败 |
| MI2 | **组合优先**：新模型的数学先用已有原语表达，这样第一天就能在所有后端正确运行；只有原语表达不了，或者 profile 证明是热点，才新增 `TensorOp`。同时审计现有 9 个缺口算子里哪些能改写成组合（例如 `Subtract`、`Concat`、`GatedUpdate`） | 下一个模型；Inkling 2 上 Metal | 写入 [adding-a-model](../../guides/adding-a-model.md)；能组合的算子改为组合后，CUDA 数值和 TPOT 不变 |
| MI3 | **融合 pass**（即 [metal.md](metal.md) 的 G6）：把 CUDA capture 里的匹配器迁到 compiler，产出带组合语义的融合 IR 节点；后端注册了对应 kernel 就用融合版本，否则保持未融合。先迁通用模式（SiLU×Mul、Sigmoid×Mul 门控、Norm-Sigmoid-Mul），再迁 HC/MoE 专属模式 | CUDA 现有约 11 个匹配器；Metal | CUDA 的 dispatch 序列和 TPOT 不变；Metal 拿到融合后 dispatch 数下降 |
| MI4 | **CUDA 参数走公共 ABI**（metal.md G10 的第一步）：CUDA capture 从 `NodeArgs` 取参数和形状，不再自己计算 | CUDA、Metal | 一个算子的 lowering 只有一份；CUDA 行为不变 |
| MI5 | **接入工具**：一条命令完成"导入模型 → CPU 参考逐层对照 HF golden → 各后端逐层对照"（在已有的 `tools/fixtures/check-dataflow-graph.py` 上扩展） | 每个新模型 | 新模型出问题时，能直接定位到第一层出现偏差的算子 |
| MI6 | **共享逐元素数学**：长尾算子的标量数学（激活、softcap、门控更新、头裁剪系数等）写成一份可移植 device 函数头 `kernel-api/include/infer_math.h`，CUDA `.cu` 和 MSL 都 include；索引、归约和启动仍由各后端自己写 | Inkling 2 的 7 个长尾 kernel；以后新后端 | 两个后端的这些函数只有一份定义；CUDA PTX 的算术指令不变；Metal golden 通过 |

顺序：MI1 → MI2 → MI3 → MI4，MI5 可以并行。MI1 风险最低，并且后面每一步的进度都由它来度量。

进度：MI1 由 `tools/check/coverage.py` 实现（`make check-rust` 的 lint 部分会运行它）。门禁同时登记 lowering 内部拒绝的算子变体（错误信息为 "no dense kernel ABI for …"），因为只统计算子会漏掉这类缺口：Inkling 2 在 Metal 上还卡在 sigmoid 路由和带偏置/sink 的 attention 上，覆盖数却显示这两个算子已支持。当前输出为 36 个算子：CPU 36，CUDA 36，Metal 34（`Concat`、`Subtract` 在 Metal 上还没有模型使用；`MediaFeature` 已注册但不能 lower，因为 Metal 不支持多模态；双向 attention 的偏置/sink 变体被拒绝）。Inkling 2 已能在 Metal 上运行：`inkling2-tiny` 的官方 golden 逐 token 和整段 prompt 两种方式都通过（最大绝对误差 3.4e-5）。

MI2 审计（2026-12-07）——Metal 缺的 8 个算子能否用已有原语精确组合：

| 算子 | 结论 |
|---|---|
| `Subtract` | 能：`Add(a, ScaleConst(b, -1))`，取负在 f32 下精确，逐位相同 |
| `GatedUpdate`、`Softcap`、`SoftcapGlu` | 补一个 `Tanh` 原语后能：IR 规定每步运算后按顺序舍入，用逐元素原语按同样顺序组合，结果逐位一致；`Softcap` 的 `x / cap` 还需要一个除以常数的原语（乘倒数会改变舍入） |
| `ShortConv` | 静态权重的情况待核对是否能用 `Conv + Add + ScaleConst` 表达；带动态权重的不能 |
| `Concat`、`HeadClip`、`DepthMix` | 不能，需要 kernel |

结论：已有算子改写成组合，必须等 MI3 能把组合识别回 CUDA 的融合 kernel（例如 `SoftcapGlu`），否则 CUDA 会变慢。在此之前，让 Inkling 2 跑上 Metal，直接按 kernel ABI 补这 8 个 Metal kernel 更省事。组合优先目前只作为新模型的规则执行。

MI3 进度（第一步）：融合模式定义在 `infer_ir::FusedRun`（`crates/foundation/ir/src/fusion.rs`），没有放在 compiler 里。原因有两个：kernel ABI（`infer-kernel-api`）要 lower 融合 run，而它不依赖 compiler；后端在 capture 时匹配的是自己绑定的图，包括派生出来的 prompt 图和 draft 图。融合 run 不是新的 `TensorOp`，它的语义就是被覆盖节点的组合，所以 CPU 参考和覆盖门禁都不受影响。识别规则（结构、形状一致、中间张量在 run 之后无读者、输入都来自 run 之前）只写一份；适用性（模式、缓冲区长度）留给后端判断。已迁移的模式是 `GatedProduct`（SiLU×Mul、Sigmoid×Mul）和 `SigmoidGatedNorm`（Norm-Sigmoid-Mul）。CUDA 的对应三个匹配器改为调用 `FusedRun::at`；Metal 新增 `gated_product` kernel，`gated_norm` 改为可选门控函数。实测（M4，Qwen3.5-2B，128 输入 / 128 输出）：每次 forward 少 30 个 dispatch（共 435 个节点）；C1 的 TPOT 从 43.81 降到 43.75 ms，C4 从 91.55 降到 91.41 ms，都在噪声内；两组 token 逐位一致。下一步迁移 HC 和 MoE 的专属模式，然后把 MI2 的组合改写（`Subtract`、`Softcap*`）接上来。

MI6 方案（2026-12-08）。对照 CUDA `inkling_ops.cu` 和 Metal 的同名 kernel，同一个算子的数学已经各写各的，并且开始出现分歧：Metal 的 `gated_update` 用 `fma` 合并了乘加，违反 IR "每步运算后舍入" 的约定（CUDA 以 `--fmad=false` 编译，是逐步舍入的）；`head_clip` 对负位置的处理不同；`short_conv` 的除数 CUDA 写死、Metal 走参数。新后端照这个方式接入，每个算子都要再抄一遍、再分歧一次。

- **范围**：只共享标量函数（输入输出都是 `float`，不碰指针和地址空间），由各后端 kernel 在自己的索引和归约里调用。热点 kernel（GEMV/GEMM、attention、MoE）不动，因为它们的性能取决于各平台的数据搬运和矩阵指令，没法共享。
- **可移植层**：`infer_math.h` 用一个限定符宏（CUDA 为 `__device__ __forceinline__`，MSL 为 `inline`）和一组数学原语（`tanh`、`exp`、`log`、`sqrt`、`min`/`max`）把 CUDA C++ 和 MSL 的差别收在头部十几行里，函数体只写一份。新后端（比如 HIP、Vulkan GLSL 以外的 C++ 方言）只需要补这十几行。
- **接入**：Metal 运行时编译，`shader_source` 把它拼在 `infer_abi.h` 之后（`infer_kernel_api::MATH_HEADER`）。CUDA 用 `nvcc -I` include；kernel 目录登记它为该 kernel 的输入，`provenance.json` 记录它的哈希，头文件改动后不重新生成 PTX 会被 `verify` 拦下。
- **验收**：CUDA 改写后重新生成的 PTX 与原 PTX 指令一致（函数内联后表达式相同），因此没有性能风险，也不需要 A/B；Metal 的 `gated_update` 改为逐步舍入后，`inkling2-tiny` golden 和 device 测试通过，Qwen3.5-2B 的 TPOT 不受影响（它不用这些算子）。
- **进展（第一步）**：`infer_math.h` 定义 `infer_sigmoid`、`infer_silu`、`infer_gelu_tanh`、`infer_softcap`、`infer_softcap_glu`、`infer_gated_update`、`infer_clip_factor`、`infer_position_gain`。Metal 的全部 kernel 改用它们（`common.metal` 删掉了自己的 `sig`/`sil`/`gelu_tanh`）；CUDA 的 `inkling_ops.cu`（SM90 与可移植两档）改为 include。重新生成的两份 PTX 算术指令条数和顺序都不变，只有 `gated_update` 的四次加载被提前到计算之前、两条乘法交换了操作数（IEEE 乘法可交换，结果逐位相同）；CUDA 的 12 个 Inkling device 测试通过。Metal 的 `gated_update` 改为逐步舍入，`head_clip` 改为与 CUDA 相同的 `value * (clip * gain)` 次序，Metal golden（含 `inkling2-tiny`）通过。短卷积没有迁移：两边共有的只剩 `(sum + current) / divisor` 一行，抽出来没有收益。
- **试点之后**：`hyper_ops.cu`、`expert_ops.cu`、`dense_gemv.cu` 里重复的 `sigmoid`/`silu` 等逐个迁入，每次都以 PTX 一致为判据；PTX 改变的迁移单独做 A/B。

自审：
- **为什么不用模板/宏生成整个 kernel？** 整 kernel 的差别主要在线程组织（warp 与 simdgroup、cluster、PDL、threadgroup 内存声明）和地址空间，抽象它等于写一个小 DSL，代价高、调试难。标量数学是两边真正重复且容易分歧的部分，共享它收益最高、风险最低。
- **为什么放在 kernel-api？** 它已经拥有两边共用的 `infer_abi.h`，是 kernel 契约的所在层；放在任一后端里都会让另一个后端反向依赖。
- **数值契约**：共享函数按 IR 的逐步舍入写，不用 `fma`；两边编译都关闭快速数学（CUDA `--fmad=false`，Metal `fastMathEnabled = false`）。

## 6. MLX 专项（Mac 优先格式）

现状（2026-12-07）：平台层已有 `MlxQuantization`、`AffineFormat`，以及和 GGUF 共用的 `ValueTransform`。Metal 把 MLX 分组重排成块，复用 GGUF 的 kernel（#339）。只有 Qwen3.5 有适配器（`providers/qwen/mlx.rs`，45 行，手抄 `mlx_lm` 的 `sanitize`）。只支持 affine 4/8 bit × group 32/64/128；2/3/5/6 bit 和非 affine 模式（如 mxfp4）一律拒绝。`MlxArchitecture` 只能表达改名和逐元素变换，表达不了 MoE 的专家堆叠 `[E, out, in]`。没有和 mlx-lm 的性能对照。

| 编号 | 内容 | 使用者 | 验收 |
|---|---|---|---|
| X1 | **声明式 MLX 布局**：`MlxLayout`（改名、norm 加 1、专家堆叠模块）取代每个家族手写的 `MlxArchitecture`；新家族填一张表，不写绑定代码。GGUF 适配器保留 trait，因为它们要从 metadata 合成 config，不是纯改名 | Qwen3.5、`qwen3_moe` | Qwen3.5 的改名和变换不变；`qwen3_moe` 只是一张表 |
| X2 | **专家库视图**：把 GGUF（K6）已有的"堆叠专家库视图"接到 X1 上 | MoE 的 MLX 包 | 一个 MoE MLX tiny 包的 golden 通过 |
| X3 | **量化编码补全**：2/3/5/6 bit 跨字打包 affine 与 mxfp4，作为平台层编码定义，语义和 CPU 参考写一次；Metal kernel 按位宽参数化 | mlx-community 常见包 | 各编码对照 CPU 参考；端到端对照 mlx-lm 输出 |
| X4 | 即 MI1：算子覆盖门禁，暴露 Metal 缺口 | 每个新架构 | 同 MI1 |
| X5 | **mlx-lm 性能对照**：同一台 Mac、同一 MLX 包，比较 decode TPOT、prefill 和 C4 吞吐 | 判断"重排成块复用 GGUF kernel"这条路是否够快 | 如果明显慢于 mlx-lm，就为 Metal 写原生 affine kernel |

顺序：MI1 → X1 + X2 → X5 → 按 X5 的数据决定 X3 和 Metal kernel 的投入。

进度：X1 + X2 由 `MlxLayout` 与 `bind_mlx_expert` 实现。`qwen3_moe` 布局的 Metal golden（`qwen-moe-tiny` 按 mlx_lm 重排、专家堆叠进 `switch_mlp`）与官方 hidden/logits 一致；4 bit affine 专家库的每个专家都绑定到自己的 codes/scales/biases 切片（`crates/model/package/tests/mlx.rs`）。

## 7. Kernel 语言规则（CUDA）

- **按 kernel 类型选语言，不按"统一"。**
  - **cuTile**：张量核心上的计算密集 kernel（prefill GEMM、prefill attention、大批量 MoE GEMM），以及需要在多代 GPU（sm_90/100/120）上用同一份源码的 kernel。手写 `.cu` 要为每代张量核心与数据搬运硬件（`wgmma`+TMA、`tcgen05`+TMEM）各写一遍；cuTile 由编译器适配，前提是在目标卡上实测达标。
  - **CUDA C++（nvcc AOT）**：受带宽限制的 decode GEMV、小批解量化（int4/FP4，M<16）、控制流不规则的 kernel（MoE 路由、采样）。这类 kernel 在 cuTile 上做不到峰值（小 M 的 `mmai` 退化成标量 IMAD、越界 tile 走慢路径），用 `.cu` 精确控制更直接。
  - 两种语言的参数都从 `infer_abi.h`（`kernel-api` 生成，MSL 也 include）对应的 ABI 取，参数定义只有一份。
- **`.cu` 接入没有 host FFI 成本。** `.cu` 只编译成 PTX，由 Rust 通过 driver API 加载，用 `Recording::foreign` 录进同一张 CUDA graph；kernel 执行和每步回放与 cuTile kernel 相同。
- **已验收的 kernel 不为换语言而重写。** 只有 profile 证明是瓶颈，或者妨碍部署/启动（JIT 编译开销）时才替换，每次都做数值和性能 A/B。接入多代 GPU 时（见 [portable CUDA targets](portable-cuda-targets.md)），优先把 prefill 张量核心路径做成 cuTile，避免逐代手写。
- **cuda-oxide 不整体迁移。** 已有的 oxide attention 保留。和 nvcc 相比，oxide 没有已证明的性能优势（唯一一组同算法对照是已删除的 GDN，差 2–5%，0.4.0 上没有重做），却会让调优缓存失效、工具链变重，而且离 MSL 更远。只有在某个热点 kernel 上做出可复现的明显收益时，才考虑扩大使用。

## 8. 自审

- **为什么不先做通用执行器（G1）？** G1 降低的是接入新后端的成本，不是接入新模型的成本。对模型接入来说，算子和融合是主要成本，所以先做 MI1–MI3。G1 按 metal.md 的原计划推进。
- **为什么不在运行时通用解释图？** 那样会丢掉 CUDA 的图捕获和手写融合，违反性能优先。融合 pass 在编译期把图改写成融合节点，执行路径和今天一样。
- **为什么不做 kernel 自动生成（类似 Triton 或 MLIR）？** 投入太大，而且热点 kernel 仍然需要手写到极致。组合优先加融合 pass 已经能消除大部分按模型重复的工作。
- **组合优先会不会变慢？** 未融合的组合是正确性路径；热点由 MI3 的融合 kernel 覆盖。只有 profile 证明某个组合是瓶颈，才为它新增算子或融合。
- **被否决**：为将来的后端预留抽象（没有使用者）；把 CUDA 的 resident capture 整体搬进平台层（会把 CUDA 的 slot pool 形状写进平台层，按 metal.md 的结论由 Metal 先当实现者）。
