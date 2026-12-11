# 架构 review：性能问题背后的平台层缺口

状态：方案（2026-12-09）。来源是 Inkling-2-Mini Q2 在 M4 上的 Metal 调优（#400、#402、#404）。这几轮里查到的性能问题，根因几乎都在架构上：要么某项优化没有平台层的位置，只能留在一个后端里；要么某项能力缺失，但没有任何地方报出来。本文按"性能表现 → 架构根因 → 改法"列出这些问题。已有计划里覆盖的项目（[model-integration](model-integration.md) 的 MI 系列、[metal](metal.md) 的 G 系列）只引用和排先后，不重复写。

## 1. 证据

| 现象（实测） | 架构根因 |
|---|---|
| Inkling decode 一步约 2000 个 dispatch；norm 类小 kernel 合计 4.4 ms，逐元素和路由 kernel 合计约 6 ms（节点级计时，#400） | 融合规则写在 CUDA 后端内部（`resident/` 5.3 万行，包括 `fusion_batch`、`dense_group`、`capture_*`）；IR 里只有 2 个 `FusedRun` 模式，Metal 用不上其余规则。`model/compiler` 只有 362 行 |
| Metal 一直没有完成唤醒、设备端 greedy 和设备计时，小模型 TPOT 因此慢了约 15%（0.8B 从 12.7 ms 降到 10.7 ms，#402） | `BackendProvider` 有 17 个可选方法的默认实现是空操作（`set_waker`、`device_timing`、`completion_timing`……）；后端没实现时既不报错，也没有清单 |
| 加一个算子要改约 20 个文件（SoftcapGlu 那个提交改了 24 个）；Metal 加 `greedy_token` 时漏改了 `DENSE: [Self; 39]` 的长度 | 同一份信息有多份平行副本：IR 的 `OpClass::of` 和 CUDA `profile.rs` 的 `category()` 是两份分类表；Metal 的 `Pipeline` 有 4 处平行 `match`；CUDA 的 registry、validation、capture 各登记一次 |
| L4 要在 CUDA 上把 8 种低比特格式再实现一遍 | 块格式解码写了三遍：Rust 参考实现、MSL `storage.metal`、CUDA `expert-ops`。共用的只有码本（`infer_codebooks.h`）和逐元素数学（`infer_math.h`） |
| dense GEMV 用不上专家路径的向量化点积 | "单行与多行结果逐位相同"（batch 不变性）是隐含契约，只写在 kernel 注释里，选 kernel 时没法按它判断 |
| `make test-metal` 大约每 4 次失败 1 次（429，#404） | `DEFAULT_WORKER_RESERVE = 7` 写死，10 核 Mac 只剩 3 个 worker，ingress 预算只有 6；轮询退避 25 µs 到 1 ms 也写死 |
| 维护成本：`MetalBackend` 约 50 个字段；CUDA `execution.rs` 2.5k 行，`batch.rs` 2.8k 行 | 设备无关的执行器逻辑留在各后端里（G1 未做） |
| 后端出现模型名：kernel 族 `inkling-ops`、`capture_block_residual`、`dflash2/` | 融合算子和专用 kernel 没有平台层的落脚点，只能按模型命名放进后端 |

## 2. 原则

- **性能问题先找架构根因。** 一项优化如果只能写在一个后端里，说明平台层缺了位置。先补位置，再写优化。
- **决策放在编译期或加载期，热路径零成本。** 设计模式按这条来选：
  - 用 IR 上的 pass 流水线做融合、lowering 和内存规划；
  - 用声明式表作为单一事实来源；
  - 用能力对象加扩展接口，替代空操作默认实现；
  - kernel 选择在加载时绑定（策略在加载期决定，热路径上用 enum 或泛型分发，不用 `dyn`）；
  - 执行计划在构造时完成校验。
  - 不用热路径上的动态分发、抽象工厂，或为抽象而抽象的 trait 层级。
- **每一项都用性能验收。** 平台化以后 CUDA 的 dispatch 序列和 TPOT 不能回退；Metal 的收益用节点级计时（`--device-timing node`）和 TPOT 报告。

## 3. 任务

| 编号 | 内容 | 关系 | 验收 |
|---|---|---|---|
| AR1 | **融合 pass 补齐**：继续 MI3/G6。按 Inkling 节点计时的热点排序，把 norm-残差链、逐元素链、路由（route+combine）、block-residual 的模式迁入 `infer_ir` 的融合 pass，Metal 注册对应 kernel；`inkling-ops` 按算子语义改名并接到融合算子上 | 即 MI3/G6；同时解决后端里的模型名 | Inkling 的 Metal dispatch 数至少降 40%，TPOT 下降；CUDA 的 dispatch 序列与 TPOT 不变；golden 逐 token 一致 |
| AR2 | **能力声明与一致性矩阵**：可选能力（完成唤醒、设备 greedy、设备计时、prefix 复用、检查点……）从空操作默认实现改为显式声明（`Implemented` 或 `Unsupported { reason }`）；`tools/check` 生成"后端 × 能力"矩阵，未声明则 CI 失败，未支持清单按棘轮只减不增 | 与 MI1 的算子覆盖门禁同一机制 | 矩阵进 CI；Metal 和 CUDA 每项都有声明；SPI 里不再有"静默空操作"的可选方法 |
| AR3 | **单一描述表**：Metal 的 `Pipeline` 元数据（名字、是否 grouped、是否 sequential）由一张表派生；CUDA profile 改用 `OpClass` 并删除 `category()`；CUDA registry、validation、capture 的登记从同一份算子描述派生 | 降低 MI 系列的接入成本 | 再加一个算子时，平台层之外的改动只剩 kernel 本身和一行登记；没有平行 `match` |
| AR4 | **共用块格式解码 `infer_formats.h`**：块布局、码本取值和 `accumulate`/`preload` 契约写成一份可移植头文件，MSL 和 CUDA 都 include；Rust 参考实现仍独立，用来对照 | L4 的前置 | MSL 改用该头文件后 golden 和微基准不变；L4 只写 CUDA 的索引和 launch |
| AR5 | **数值属性显式化**：kernel 声明自己的数值属性（例如批次不变、逐步舍入），选择器按需求匹配，不再靠注释约定 | 为 dense 的快路径铺路 | dense decode 可以在声明允许时使用向量化点积，不允许时保持逐位一致 |
| AR6 | **host 策略改为推导**：worker 预留和 ingress 预算从核数与设备推导；有完成唤醒的后端上，轮询退化为兜底 | 遵守"推导优先，不写死常量" | 10 核 Mac 上 8 并发不再触发 429；空闲时轮询开销不增加 |
| AR7 | **通用执行器**：即 G1，把设备无关的执行逻辑迁出 `MetalBackend`，CUDA 按叶子跟进（G10） | 已有计划 | 按 G1 验收 |

## 4. 顺序

AR2 → AR1 → AR3 → AR4 → AR6 → AR5，AR7 按 G1 的原计划推进。

- **AR2 先做**：改动小；没有它，后面每一步缺了什么能力都看不见。
- **AR1 收益最大**：Metal 剩下的 GPU 时间里，固定开销和小 kernel 占的比例最高。
- **AR3、AR4 降低后续每一步的成本**：AR4 必须在 L4 之前做完。

## 5. 自审

- **为什么不先做 G1（通用执行器）？** 它降低的是"接入新后端"的成本，对现有两个后端的性能没有直接作用。AR1 和 AR2 两项既有性能收益，又能把平台层做厚。
- **融合 pass 会不会让 CUDA 变慢？** 迁移规则保持"识别出同一组节点、选同一个 kernel"。每迁一个模式，都对照 CUDA 的 dispatch 序列和 TPOT。
- **能力声明会不会变成繁文缛节？** 声明只有两种状态，矩阵自动生成。目的是让"缺能力"变成可见的事实，而不是新增一层抽象。

## 6. 进度

AR2（第一步）：
- **声明**：可选能力定义为 `infer_spi::BackendFeature`，共 12 项。Metal 和 CUDA 在各自的 `features.rs` 里用穷举 `match` 声明，SPI 新增 `BackendProvider::feature`，`ThreadedBackend` 和 `SelectedBackend` 原样转发。
- **门禁**：`tools/check/features.py` 生成"后端 × 能力"矩阵，同时核对两件事：声明支持的能力确实覆盖了对应的 SPI 方法，声明不支持的没有覆盖；不支持项的数量按棘轮只减不增。
- **当前矩阵里的缺口**：
  - CUDA 不支持执行状态检查点和控制面检查点，也没有 `state_recipe`（admission 走 `state_reservation_bytes`）；
  - Metal 不支持多模态和推测解码。
- **顺带发现**：前缀复用有两套 API，CUDA 用 `reuse_prefix_shared`，Metal 用 `reuse_prefix`。合成一套留作后续。

AR3（第一步）：
- **Metal pipeline 元数据**：Metal `Pipeline` 的 launch 形态改由一个穷举的 `launch()` 给出（重复单位：按行还是按 run；工作项：线程还是线程组），不再用两个带隐式 else 的 `matches!`；`DENSE` 改成切片，不用再手写长度。
- **算子名字**：IR 新增 `TensorOp::label()`，作为算子名字的唯一来源。CUDA profile 的 `category()` 和 `provider_check` 的 `op_census` 两份手写映射都改为直接用它（顺带把 `Scale`、`ScaleConst` 从 "multiply" 里分了出来）。

AR4（方案）：
- **第一步，只搬 Metal**：新建 `crates/backend/kernel-api/include/infer_formats.h`，放块布局常量、每种格式的 `Span`（一次解析一个 32 值 chunk 的 scale）、`decode`/`value`，以及 `accumulate`/`preload` 契约。`storage.metal` 只保留 MSL 专属部分：格式列表 `BLOCK_FORMATS` 和 `matrix_value`。头文件和 `infer_math.h`、`infer_codebooks.h` 的写法一致：用 `__METAL_VERSION__` 区分，地址空间（`device`/`thread`）、函数修饰、`float4` 构造、half/位转换都走宏。
- **验收**：Metal 生成的计算逐位不变（`make test-metal` 和 golden 全过，Qwen/Inkling 输出逐字一致，TPOT/TTFT 不变）。另在 45 号机上用 nvcc 单独编译一个 include 该头文件的测试 `.cu`，确认它也是合法的 CUDA C++。这一步 CUDA 现有 kernel 不 include 它，所以不用重建 CUDA 预编译产物。
- **第二步（L4）**：CUDA 新的低比特 kernel include 这个头文件，只写自己的索引和 launch；CUDA 已有的 Q4_K/Q6_K/IQ4 解码等 L4 时再迁，迁一个对照一个（微基准和 golden）。
- **自审**：
  - 为什么不一步到位把 CUDA 也迁过来？CUDA 的解码是按各自 kernel 的访存手写优化的（如 `__byte_perm` 查表），硬换成共用实现有性能风险，必须逐个测；第一步先把单一来源立起来。
  - 宏会不会让 MSL 难读？宏只出现在函数签名和少数内建函数上，解码逻辑本身是普通 C++。
  - Rust 参考实现仍独立，作为两个后端的对照。

AR4（第一步，#419）：块解码器已搬进 `infer_formats.h`。Metal 输出逐位不变（Qwen、Inkling 各 64 个 prompt 全部一致），TTFT/TPOT 在噪声内；该头文件在 45 号机上用 nvcc 13.5（sm_120，`-Werror`）编译通过。CUDA kernel 随 L4 开始使用它。

AR1（第一步，调度侧）：
- **改动**：Metal 的 compute pass 改用并发 dispatch。每个 launch 的读写集合在准备阶段算好（buffer 按设备地址区分，序列状态按状态张量 id 区分）；只有和上次屏障之后的访问冲突时才插 buffer 屏障，同一输入上的几个投影、attention 前的两个卷积这类独立节点可以重叠执行。
- **定位**：这是对"小 kernel 固定开销"的调度侧处理；融合 pass 减少 dispatch 数，两者互补。冲突判定（`executor/hazards.rs`）与设备无关，等第二个后端需要时再上移到平台层。
- **实测**（M4，ABAB 顺序，每臂 2 个进程）：

| 模型 | TPOT | TTFT |
|---|---|---|
| Inkling Q2 | 52.55 → 49.15 ms（−6.5%） | −4% |
| Qwen3.5-2B Q4_K_M | 17.45 → 16.9 ms（−3.1%） | −6% |
| Qwen3.5-0.8B | 11.1 → 10.9 ms（−1.8%） | — |

- **一致性**：单请求和 C4 的输出都与改动前逐字一致。

AR6（第一步）：
- **改动**：frontdoor 的 ingress 预算（处于准备阶段的请求数上限）原来只按 CPU worker 数算（`2 × workers`，10 核 Mac 上是 6），一个批次大小的突发就会被 429 拒掉，而引擎其实还有余量。现在至少覆盖引擎的一个批次（`max_num_seqs`），和 engine submission 队列的定界方式一致。
- **暂不改的**：`DEFAULT_WORKER_RESERVE` 本身没动，它影响的是 CPU 线程争用，需要单独测量。

Prefill（M3 第二半，#410–#412）：
- **现象**：Inkling 约 2.5k token 的 prompt TTFT 89.5 s。节点计时显示，每个 256 行 chunk 5.5 s 里有 4.3 s 花在路由专家投影上。原因是 prefill 也按"行 × 激活专家"逐个任务跑 GEMV，每个任务都重读整块专家权重。
- **架构根因**：kernel 选择只看"是否多行"，不看任务结构。专家投影多行时，应该按专家分组成 GEMM。
- **改法**：矩阵单元 tile 抽成按"token 行来源"参数化的模板，dense 投影和专家投影共用；专家路径每个 threadgroup 从路由表里收集自己专家的任务。attention 同理：prompt 行走分块 kernel，跨 run 的块仍由逐行 kernel 处理，两边用同一个覆盖判定。
- **结果**：TTFT 89.5 → 27.1 s。
- **半精度 tile（#413）**：非 F32 权重在 tile 里存成 half，激活和累加保持 F32；权重 tile、激活 tile 和结果暂存共用一块 threadgroup 内存，expert kernel 从 22 KB 降到 14 KB，每核驻留的 threadgroup 从 1 个变成 2 个（主要收益来自这一点）。Inkling TTFT 27.1 → 22.4 s，Qwen3.5-2B 7.28 → 6.97 s。数值约定经用户确认。
- **chunk 大小（#415）**：256 行的 chunk 让 Inkling 每个专家平均只有 16 个任务（256 × 8 / 128），刚好一个 token tile。默认值改为按模型推导：MoE 模型放大到每个专家平均两个 tile（Inkling 为 512），上限是 expert kernel 接受的行数；dense 模型保持 256。Inkling TTFT 22.0 → 18.8 s。
- **decode 余量（#417）**：测 #415 时发现，Metal 每轮的 token 预算等于一个 prompt chunk，长 prompt 会占满每一轮，并发 decode 要等整个 prompt 做完（Inkling 停顿 18 s）。Metal 现在如实报告 chunk 宽度是否为推导值，serving 给推导宽度的每一轮都留出 decode 余量（和 CUDA 一致）。Inkling 停顿 18.3 → 4.1 s；Qwen 混合负载 token 间隔 p99 3.6 → 0.6 s，最晚到达请求的 TTFT +6%。
- **dense GEMV（decode）实验**：Qwen3.5-2B Q4_K_M 的 TPOT 16.6–17.0 ms，llama.cpp tg128 15.65 ms（慢约 6%）。层内投影约 82–86 GB/s，LM head（Q6_K）约 106 GB/s。三个实验：每个 SIMD group 8 个输出更慢（+0.7 ms），2 个输出持平；给 Q4_K 加提出 scale/min 的向量化点积只快约 0.3 ms。所以瓶颈不在解码 ALU，而在访存结构：每 4 个输出重读一遍激活，FFN gate 的激活重读（约 12.6 MB）超过权重（7 MB）。要改就得让多个输出从 threadgroup 内存共享激活，同时保持单行与多行逐位一致；收益上限约 6%，暂缓。
- **待办：滑动窗口 KV**：Inkling 在 16 GB 上 KV 只有约 3.8k token，8 路并发时请求排队等页，token 间隔 30 s 以上。原因是所有 attention 都按全长存 KV：24 层里 20 层是窗口 1024 的滑动窗口层，算上第 6–18 层循环 3 次，48 次 attention 里只有 8 次是全局的。如果滑动窗口层只保留窗口内的 KV，长上下文每 token 从约 192 KB 降到约 32 KB，另加每条序列固定约 160 MB。这需要 IR 的 `StateRequirement` 带上窗口、state 层按窗口回收页（并处理前缀复用），后端 attention 按窗口读，属于跨层功能，方案见 [滑动窗口 KV](sliding-window-kv.md)。
