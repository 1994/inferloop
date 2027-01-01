# 第 11 章 后端契约与扩展

正式设备后端是 NVIDIA CUDA 与 Apple Metal。CPU 标量参考算子位于 `crates/testing/cpu`，只用于测试与数值对照，不注册为后端。本章说明后端的能力模型、选择方式、执行契约、kernel ABI，以及新增一个后端需要做什么。

## 11.1 能力与目录

`DeviceCapabilities.backend` 是带 payload 的 `DeviceBackend`：`Cuda(NvidiaCapabilities)` 或 `Metal(MetalCapabilities)`，没有平行的厂商身份字段；`CapabilityRequirements.backend` 同样携带后端专属要求，跨后端匹配会被拒绝。

| 分组 | 内容 |
|---|---|
| Common | device、dtype、memory 与公共诊断 |
| CUDA | compute capability、Tensor Core、warp、graph、TMA / cluster、pinned / IPC / NVLink |
| Metal | SIMD、storage 与 Apple GPU 专属要求 |
| Backend API / SPI | compile、allocation、submit / poll、资源确认、recipe 与生命周期 |

能力定义放在 IR 的 hardware 子模块，执行器、loader 与设备 FFI 放在 `crates/backend/<name>`，CLI 的选择 adapter 放在 `crates/service/cli/src/backend`。目录与注册约定见 [Backend 分组说明](../../crates/backend/README.md)。

## 11.2 选择与隔离

发布版提供 `--backend auto|cuda|metal`：`auto` 按 CUDA → Metal 选择已实现且可用的设备，无可用设备时返回 Unsupported。CUDA 需要编译时启用 `cuda` feature，并通过设备与模型能力检查。`--device N` 选择后端可见集合内的设备序号，并在启动日志、调优身份与健康检查中保持显式。

`ModelIr` / `DataflowGraph` 描述共有语义，`KernelRegistration` / `ExecutionProgram` 绑定后端。编译与执行都校验能力、精度、kernel 与 program target；更换后端需要重新编译，checkpoint 不能跨后端恢复。权重格式的支持由 `BackendDescription::formats` 声明，例如 Metal 能加载 MLX 仿射量化，CUDA 不能，CUDA 打开 MLX 包会在加载前显式拒绝。

后端加载后不再改变的事实（身份、设备能力、格式、可选功能、显存预算等）合成一个 `BackendDescription`，加载时构造一次；随运行状态变化的才是 `BackendProvider` 的方法。描述没有默认值，新增一项事实时每个后端都必须作答。包装另一个后端的类型（线程化 owner、CLI 的后端选择）转发同一份描述，并定义全部方法，由 `tools/check/features.py` 检查。

Runtime 通过静态的 `BackendProvider` 协调资源与 ticket。设备 buffer 与 handle 留在后端，公共 trace / probe / stats 留在 IR。前缀缓存的匹配、预算、LRU 与统计统一在 `PrefixCache<V, M>`，后端通过 `PrefixPolicy` 选择索引、实现 `PrefixReuse<V>` 获取 lease 或恢复设备快照，见 [KV Cache 与前缀复用](../architecture/kv-manager.md)。

后端可以通过 `ExecutionProfileInspection.concurrency` 发布加载期推导出的显存界限、计算 / 带宽拐点和实际选定的宽度。runtime 先保留完成协议容量作为请求上限，再在创建 scheduler workspace 与主机完成缓冲之前应用后端建议与较小的显式上限。未报告建议的后端只受资源准入与给定上限约束，不宣称并发已调优。

### Kernel 目录

同一个算子可以有多个实现：项目自己的 AOT / cuTile kernel、cuBLAS / cuBLASLt、FlashInfer（含 Hopper 上的 FA3）、CUTLASS 等外部库。每个实现在后端的目录里声明为一个 **cell**（`infer_ir::kernel_catalog::KernelCell`），能力报告、兼容性摘要、诊断与实现的合格判断都只读这些声明，接入一个实现就是声明一个 cell，而不是在各个消费方加分支。

| 声明 | 内容 |
|---|---|
| 身份 | 稳定的 `CellId`，证据、诊断与 plan provenance 都用它；`framework` 只是诊断属性 |
| 语义 | `CellFamily`（如 `attention`、`projection`）与覆盖的 `Phase` 集合（prefill / decode / verify / draft / encoder） |
| 数值契约 | 实现的 `NumericProfile` 集合（如同时读块缩放与逐通道 FP8 权重的 GEMV 声明两者）与可读的 KV 编码集合；只有共享 profile 的 cell 可互换。profile 是跨后端共享的固定集合，定义在 `infer-ir`，目录不能临时拼写 |
| 几何 | head dim（离散实例或上限）、行数倍数、KV 页大小、是否支持滑动窗口；launch 几何留在实现内部 |
| 设备要求 | 可移植目标（`From`，如 `sm_80+` fatbin）或架构特化目标（`Exactly`，如 `sm_90a` cubin）、驱动 API 下限、厂商库 |
| 制品 | 实现加载的具名构建制品；加载前判定是否存在，不靠加载失败发现 |

求值分两类硬约束：设备约束（架构、驱动、厂商库、制品）对照 `CellTarget`，场景约束（family、phase、profile、KV 编码、几何）对照 `CellScenario`。每条不满足都是带类型的 `Rejection`，诊断原样显示原因。

`KernelCatalog::resolve_with_evidence`（无实测证据时简写为 `resolve`）是唯一的解析规则：先按硬约束过滤出合格 cell，再取首条与目标制品摘要一致且仍在合格集内的实测证据（`MeasuredEvidence`），无有效实测证据时取声明顺序中的首个合格 cell。声明顺序即基线偏好，顺序全序，解析结果确定；制品摘要变化（`ArtifactSet::Digested`）或硬约束不再满足时，旧实测证据自动失效，绝不选出不合规或已变更的 kernel。无合格 cell 时返回 Unsupported 并列出每个 cell 的原因，不会落到另一个数值契约。

加载期的实现选择与调优候选统一由目录驱动：`KernelCatalog::eligible` 产出每个场景的合格候选，`TuningEngine` 与注意力调优将实测胜出者的 `CellId` 及制品/kernel 摘要写入 `MeasuredEvidence`，并在复用缓存时经 `resolve_with_evidence` 核验硬约束与摘要一致性。以 CUDA 注意力 prefill 为例：tuning 链的每一级都对照下一级测过，每个节点因此得到一架按偏好排序的“资格梯”（如 FlashInfer → 向量合并 → 向量 → 共享 KV → 精确 SIMT → canonical paged prefill），最后一级是任何节点都能跑的 canonical 实现：它读取所有分页 KV 编码，在 F32 中计算，同时服务 BF16 与 FP16 两种激活 profile。加载时先丢掉梯顶上不能运行的 cell（制品未构建、架构不符或模块加载失败），再只加载梯顶 cell 的模块；模块加载失败记作制品不可用，节点退到梯上下一级。回退只会落在该节点测过的实现或 canonical 实现上，也不会让读 BF16 KV 的节点落到只读 FP8 KV 的 kernel。个别架构上有公认的既定实现（Hopper 的 FlashInfer FA3），不要求它在测速中胜出：FP8 KV 的形状由调优核验数值，不合格退回基线；BF16 KV 的形状直接选用，数值由 `hopper-attention-check` 在真机上核验；其中 256 维头另有两个 KV tile 更宽的 FA3 候选，一个直接读分页 KV，一个先把 KV 拼到 staging 里的连续行再读。加载时它们与既定实现都对照 F64 参考核验（乱序分页、部分 chunk、负偏移与窗口）；候选数值合格并在各个历史长度上胜出才能替换既定实现，都胜出时取总耗时最少的一个，既定实现自己不合格则换用便携的 FA2。没有候选的架构不做这项测量。FA3 不读的 KV 编码（NVFP4、F32）继续走 FA2。

注意力的每个阶段以及投影与稀疏路径都有声明好的 cell：除 prefill 外，单块 decode、分页 split-KV decode、普通与叠放张量核 lane 批量 decode、分组 verify、pooled 多槽 verify、稀疏 QSA / 分页回退、以及按行数档位与输出宽度区分的投影（含窄 prompt、skinny 投影、FP8/NVFP4 GEMV、cuBLASLt 与 legacy split-K）均在加载期的 `LoweredGraph` 中一次解析完成并固化，稳态图回放不做选择。lane 批量 decode 的 cell 内，同一序列有多个候选 lane、且一个 KV 头上的“候选 × 查询组”行数不超过 64 时（head 宽 128 或 256，KV 为 BF16、FP8 或 NVFP4），合约谓词选择叠放张量核变体：每个 CTA 处理一个 (KV 头, split, 序列)，partials 按每查询头一行写出，split 数按该图自己的宽度取。

cell 在声明里写出它在激活 arena 之外分配的 scratch（`ScratchFormula`），准入与 workspace 尺寸校验共享同一公式：FlashInfer prefill 与 Hopper FA3 分别声明 `Staging` 与带逐行 LSE 的 `StagingWithLse`；split-KV decode、lane 批量 decode、分组 verify 与 pooled verify 声明 `Partials`；稀疏注意力声明 `SparseSelection` 与 `SparseAttention`；legacy NVFP4 split-K 投影声明 `ProjectionSplitPartials`。`ScratchPlan` 汇总一个程序派发的 (cell, 形状)，按各公式的共享方式计价；verify 几何不接受的分组不分配也不计价。准入与 catalog 报价的 workspace 不得自行写出分区、split 或行数的上限，`tools/check/layout.py` 检查这一点。

编码器的 packed 双向 attention 有两个 cell：原生 FA2 tile 覆盖全部实例化的 head dim 与滑动窗口；CUTLASS FMHA 只声明 head dim 64、全注意力，并加载 `cutlass-fmha` 制品。编码器调优经 `KernelCatalog::eligible` 判定 CUTLASS cell 合格后将其两档 tile 加入候选；它的归约顺序与原生 kernel 不同，所以按容差核验而不是逐位核验，是否选中由冷热两种状态的实测决定。缓存的调优记录以两个模块的内容摘要为键，任一模块变化都会重新测量。外部库头文件的 vendoring 与升级流程见 [kernel 源码说明](../../crates/backend/cuda-kernels/kernels/README.md)。

编译器为每个属于目录 family 的算子绑定一个选择组（`CompiledOp.selection`，类型 `SelectionGroup`），并在编译期证明组内有可运行的 cell；`KernelRegistration` 不再保留占位优先级或耗时估计，注册表按声明顺序绑定算子级契约，并通过 `KernelRegistry::prove_selection` / `resolve_selection` 将算子族内竞争实现的选择交由目录完成。选择组记下 family、算子运行的 phase，以及注意力的头数、head dim 与窗口：
- decoder 算子的 phase 是 prefill 与 decode；verify 只在加载期选定推测草稿时才需要。
- 双向编码器的线性层与注意力归入 encoder 两个 family，phase 为 encoder。

编译期的证明对照只由设备能力导出的 `CellTarget`：只看架构或 SIMD 宽度，不探测驱动、厂商库与制品。它要求每个 phase 至少有一个 cell 接受这些约束，否则返回 Unsupported，并列出每个 cell 的原因。同一份程序被编译两次时结果一致。数值契约与 launch 几何（行数、KV 页大小）在加载期随权重与 KV 编码确定，由加载期解析把选择组收窄到每个 phase 一个 cell（CUDA 与 Metal 均已提供各自目录）。后端没有声明该 family 时，selection 为空，不伪造选择组。family 与 profile 一样，是 `infer-ir` 中跨后端共享的固定集合。

加载后的派发审计（`ExecutionProfileInspection.kernel_dispatches`）直接读取 `LoweredGraph` 为每个节点解析好的 cell、框架与来源（`CellSource`），含经调优选出的变体，不再独立重算候选或重新调用 lowering：
- `baseline`：派发运行的就是目录的首选。
- `selected`：派发按形状规则或实测选了另一个合格 cell，例如 prefill 里单独投影的 prompt-logits 行走矩阵-向量 kernel，或实测胜出者。
- `ineligible`：目录判定该 cell 不能服务这一步，说明声明与派发不一致；启动报告对此逐桶告警。

尚无 cell 的长尾实现（专家层、递推、带相对偏置或 sink 的注意力等）不伪造 cell。`infer diagnose` 在每个桶后列出 cell 与来源。

能力报告是同一份声明的投影：CUDA 的兼容性摘要每一行都是一组有序 cell（第一个为快路径），能力 tier 由 cell 是否能在该架构运行得出；PDL / cluster 这类不是实现的架构特性保留为显式条目。`infer diagnose` 列出每个 `(family, phase, profile)` 在本机的基线解析结果与被拒 cell 的原因。

cell 由 `KernelCell::new` 加链式声明（`serves`、`reads_kv`、`accepts`、`loads`、`allocates`）构造，字段私有，只有这一种写法；未声明 phase 与 profile 的 cell 由目录校验拒绝。设备要求按后端各自判定（`CudaCellRequirements` 对照 `CudaTarget`），新后端增加一对要求与目标，不改通用求值。cell 只在目录声明文件中构造（`kernel_catalog` 模块与各后端的目录文件），其它生产代码不得引用 `KernelFramework`、不得自造 `CellId` 或 cell，由 `tools/check/layout.py` 检查。

## 11.3 执行契约

- **一个后端同时只有一个 compute flight。** ticket 绑定 owner 与不复用的 generation，重复或跨 owner 消费会失败。
- **完成在 fence 之后。** 结果、游标与资源视图在最终 stream fence 成功、且 ticket 被消费后发布。ticket 丢弃、取消和 CPU 返回都不释放仍在使用的设备或 pinned 缓冲；无法确认 fence 时保留所有物理 owner，后端进入故障隔离，禁止复用状态。
- **非阻塞提交。** CUDA 的 prefill、首次 slot 绑定、普通 decode、私有程序与推测解码的 draft / verify / rollback 共用一个有所有权的执行 future；每次 poll 只推进已经就绪的阶段，设备完成通知唤醒 device owner 线程。加载、分配与图捕获在加载或资源准入阶段完成，不进入 compute flight。
- **有界复用。** readback 使用有界、可复用的 pinned 缓冲；图回放、D2D 绑定、草稿追赶与状态恢复保持同一 stream 的顺序。
- **Metal 的共享存储仍需同步。** shared storage 用于 CPU / 设备可见数据，private storage 用于设备私有数据；共享地址仍须遵守完成与 reader 生命周期，见 [Apple 资源同步文档](https://developer.apple.com/documentation/metal/resource-synchronization)。

### 资源报价

资源报价必须覆盖实际选中的执行路径，包括临时 workspace、保留内存、主机镜像与重新捕获。CUDA 的图捕获、projection workspace 与新序列报价共用 `ProgramGeometry`：验证图与宽 / 窄 prompt 图各自记录实际捕获行数；宽窄之间的若干档 prompt 图共享最宽档的 arena 与 split-K partials（前缀视图），只各自分配循环 workspace。复用缓存的 shell 不意味着保留的内存免费；`state_reservation_bytes_for` 与实际 reserve 使用同一算法。报价是已知分配加驱动 headroom 的保守上界，不能称作实测增量显存。

`serve` 在监听前按零需求报价捕获共享池，首个请求即可绑定槽位；调优 worker 与一次性命令不预先捕获。请求保留的 KV 页覆盖实际 prompt 加最大输出长度，物理空闲页与逻辑上下文容量分别统计；超出共享池容量的请求走私有报价与回收路径。活动状态、slot lease 或设备 flight 未完成时不重建池。

## 11.4 Kernel ABI

dense dataflow kernel 的参数在 `infer-kernel-api` 的 `abi` 模块定义一次：每个 kernel 读两个由 32 位标量组成的参数块，一个是节点准备时算好的算子参数（`LinearArgs`、`AttentionArgs` 等），一个是每次 dispatch 变化的 `RowSpan`（行数、首行、位置）。`NodeArgs::lower` 把 `TensorNode` 降为这些参数块，后端不再各自解释 `TensorOp`。绑定槽（`Binding`）、存储编码（`StorageEncoding`）与函数码同样在这里定义。

`abi::header()` 生成对 MSL、CUDA C++ 与 HIP C++ 都有效的 C 声明，提交为 `crates/backend/kernel-api/include/infer_abi.h`，单元测试保证它与 Rust 定义一致。长尾算子的逐元素标量数学（激活、softcap、门控更新等）写在同目录的 `infer_math.h`，CUDA 与 Metal 的 kernel 都 include 它，只各自写索引、归约与启动；共享函数按 IR 的逐步舍入写，不用 `fma`，两边编译都关闭快速数学。后端只决定启动几何（每行多少工作项、线程组形状），不改变参数语义。

融合模式定义在 `infer_ir::FusedRun`：一次融合的语义就是被覆盖节点的组合，识别规则（结构、形状一致、中间张量在 run 之后无读者、输入都来自 run 之前）只写一份。后端注册了对应 kernel 就融合执行，否则逐节点执行，这是图的合法形态而不是回退。

## 11.5 新增后端是填空题

两个后端会写出语义相同的代码，这段代码就属于平台层。一个新后端（例如 ROCm）只应实现：

| 必须实现 | 内容 |
|---|---|
| 设备原语 | `infer_gpu_api::Device`：buffer 分配、排空队列后的读写、批量异步拷贝、按提交返回的 fence（poll、wait、完成回调唤醒 owner、设备耗时）、设备属性，见下文“设备原语契约”；每步主机 I/O 所需的 pinned / shared staging 随执行器迁移加入 |
| 可选能力 | 图录制与回放、时间戳采样 |
| kernel | 对平台层定义的每个 kernel ABI 给出实现并注册（dtype、编码、形状与能力要求、可调参数） |
| kernel 装载 | 源码或二进制到可启动对象 |

执行器、批布局、KV 与前缀、准入报价、并发推导、采样、推测编排、融合识别、tuning 协议与一致性测试都由平台层提供一次。平台层的设计约束是：热路径零动态分发（执行器对设备泛型单态化，kernel 启动表在加载期解析成数组）；ABI 单一来源；按能力选择 kernel，没有匹配就在编译期报错；后端特有的整段子图优化作为“融合算子的一个 kernel”注册，不阻碍平台层。目前 CUDA 与 Metal 仍各自保留部分执行器逻辑，向平台层收敛的方向见[演进方向](../zh/appendix/roadmap.md)。

### 设备原语契约

`infer_gpu_api::Device` 只描述内存、传输、完成与属性，不含 kernel 启动与图回放：

- **一条有序队列。** 同一设备上的提交按提交顺序执行；`write` / `read` 在之前的所有提交完成后进行，返回时字节对后续提交可见。它们排空队列，用于加载与检查，不进入每步路径。
- **先校验后提交。** 越界、溢出、空拷贝，以及同一批中写入区间与同一 buffer 的其他区间重叠，都在提交前拒绝；被拒绝的调用不留下任何设备工作，也不调用完成回调。同一批的各段互相独立，实现可以按任意顺序执行。`validate_copies` 是各实现共用的这条规则。
- **fence 是按提交的值。** 每次 `copy` 返回自己的 fence，owner 可以同时持有多个；丢弃 fence 既不取消也不等待工作。buffer 与 fence 都带打开设备时分配的 `DeviceIdentity`，其他设备的一律拒绝（同一块 GPU 上另开的队列也算其他设备，因为它的提交不受本队列的排空约束）。一次提交的失败只通过它自己的 fence 报告，`synchronize`、`write` 与 `read` 报告的是设备故障。
- **完成回调。** 回调在创建 fence 时登记（Metal 必须在 commit 之前登记），运行时 `poll` 已能观察到结果，但它可能晚于 `wait` 返回；回调只发布状态并唤醒 owner。设备故障后后端可能不再调用回调，所以 owner 的等待有上限并配合 poll。
- **由设备保留存储。** buffer 句柄克隆共享同一分配；句柄与 fence 都丢弃后，只要仍有未完成的提交引用它，设备就保留存储到提交完成。
- **两个实现。** Metal 以 command buffer 为 fence，回调挂在它的完成处理上。CUDA 在每次提交前后各记录一个计时 event，后一个就是 fence；回调用 `cuLaunchHostFunc` 排在提交之后，在驱动线程上运行，运行期间该 stream 停住，所以回调必须短，也不能调用 CUDA。
- **一致性。** `infer-backend-conformance` 的 `device::suite` 检查以上各条：依赖拷贝的顺序、读写等待先前提交、整批拒绝不留部分提交、积压下丢弃句柄后的保留与外来 fence。主机替身 `HostDevice` 只在 owner poll 或 wait 时推进队列，用来验证套件本身；每个后端的实现都必须在测试中运行这一套件，`tools/check/policy.py` 检查这一点。

新增后端的步骤：

1. 在对应分组定义能力、要求与 loader，公共结构不增加厂商专属字段。
2. 实现编译、权重上传、状态报价与 recipe、资源确认、submit / poll 与 fence / reader 契约。
3. 注册匹配目标的 kernel，通过独立数值、状态不变性、取消 / 排空与跨 owner 拒绝测试，并接入 `infer-backend-conformance` 共享一致性套件。
4. 接入 CLI 选择、硬件门禁、profile 与性能报告；未经实机执行的能力保持明确的 Unsupported。

## 11.6 能力边界

| 范围 | 边界 |
|---|---|
| Attention | 通用 dense attention 覆盖 F32、padded head ≤256；paged / 量化 KV、MLA 与稀疏 / 线性 attention 由各模型路径专门实现，不冒充通用 dense SDPA |
| 执行 | 单 compute flight 的非阻塞 submit / poll；稳态 decode 的 GPU 已基本占满，多 flight 重叠不实现，见[否决档案](../performance/findings.md#299-否决档案) |
| 精度与设备 | 按能力与模型的 `PrecisionPolicy` 选择；数值通过不代表编译器生成了预期指令，未在实机验收的架构不宣称支持 |
| 模型与模态 | 内置 provider 与算子覆盖有限，不保证任意 HF 包可运行；音频与混合 image / video prompt 未覆盖 |
| 扩展 | DP 通过每进程单设备部署；TP / PP / PD、offload 与动态加载（C ABI / WASM）未实现 |
| 性能 | 单模型、单设备的实验不能代表通用的 P99 或吞吐；CPU 分配门禁只覆盖指定路径 |

GPU profile 记录 command buffer 或图的时间，OpTrace 记录 CPU encoding，二者都不能当作逐 kernel 的 GPU counter；逐节点设备计时用 `--device-timing node`。CUDA 的分层与改动入口见 [CUDA 后端](cuda.md)，Metal 见 [Metal 后端](metal.md)。
