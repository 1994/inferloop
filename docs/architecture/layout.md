# 第 3 章 代码布局与依赖

目录按职责分组。`lib.rs` 只做模块声明与显式 API 导出，实现放在职责模块中；测试位于所属 crate 的 `tests/` 或 `src/**/tests/`（Tokio 风格 `tests/mod.rs` 与子模块）。

## Crate 职责

| 目录 | Crate | 职责 |
|---|---|---|
| `crates/foundation/core` | `infer-core` | 共享 ID、错误、基础生命周期、credit、摘要与有界 map |
| `crates/foundation/ir` | `infer-ir` | 请求、模型、执行、设备能力、计划与共享输出 |
| `crates/foundation/ggml-tables` | `infer-ggml-tables` | GGML 的 IQ 码本与 FP4 值表，纯数据、没有任何生产依赖；容器解码（`infer-format`）与设备表生成（`infer-kernel-api`）共用这一份 |
| `crates/foundation/spi` | `infer-spi` | 推理核心扩展接口：backend、state、调度、模型、workload、资源、观测（含语义事件环 `event`）与约束；`media` 模块是输入准备与后端共用的媒体几何：prompt 中的媒体数据、占位符对齐、mRoPE 坐标、编码器几何与每 prompt 媒体上限 |
| `crates/foundation/sampling` | `infer-sampling` | 确定性 token 采样原语，由 workload、runtime 与各后端共用 |
| `crates/foundation/speculation` | `infer-speculation` | 与设备无关的推测解码语义：提议门控与预算、序列采样时间线、验证接受判定、拒绝采样与草稿 pool 策略；各后端只实现草稿/验证执行与物理状态提交 |
| `crates/backend/api` | `infer-gpu-api` | 设备描述、传输、批次槽协议与跨后端复用的 slot pool 准入/淘汰状态机 |
| `crates/backend/executor` | `infer-executor` | 设备无关的物理编排：`SequenceRecord` 是运行时与后端对一个序列的共同记录（容量、已提交 token、readout、会话），任务续接、状态归属与 checkpoint 游标的校验只在这里写一次；`StateArena<D>` 持有序列缓冲、KV 页与 prefix 生命周期，提供空闲主机读写与同 command buffer 拷贝的边界；`OutputPool`/`ProbeRing` 汇编完成步骤的 readout 与 layer probes，`StepFlight`/`StepTicket` 与 `CompletionFlight`/`CompletionTicket`/`CompletionNotification` 持有提交状态、唤醒门控、批次形状校验与 fence 生命周期，checkpoint 捕获/恢复编排与通用 KV 读写也在该层；`Executor<D>` 持有设备、模型绑定、arena、flight、readout/probe 池与贪心缓冲，后端的 `BackendProvider` 适配可以薄封装在该执行器之上 |
| `crates/backend/kernel-api` | `infer-kernel-api` | 通用算子描述（含 attention）、kernel 注册与能力选择 |
| `crates/backend/cuda-kernels` | `infer-cuda-kernels` | CUDA kernel 契约（`contract`）与预编译制品的驱动 launcher（`aot`），按算子族组织；非默认成员 |
| `crates/backend/cuda-cutile` | `infer-cuda-cutile` | 同一契约的可选 cuTile 实现，运行期 JIT；仅 `cuda-tile` 构建使用，默认产品不包含 |
| `crates/backend/metal` | `infer-backend-metal` | Metal 设备、加载、forward、提交与完成；核心运行时状态由 `infer-executor` 的 `Executor<D>` 持有 |
| `crates/backend/cuda` | `infer-backend-cuda` | 原生 Rust/cuTile 算子、设备能力选择、融合与常驻图执行；非默认成员。分层与改动入口见 [CUDA 后端](../backends/cuda.md) |
| `crates/model/input` | `infer-model-input` | 模型输入准备：tokenizer、chat 模板、tool 解析/约束、图像/视频/音频预处理、prompt 组装与生成参数解析，媒体对齐与 mRoPE 几何取自 `infer_spi::media`；不依赖 Safetensors/GGUF/MLX 或权重加载 |
| `crates/model/format` | `infer-format` | 容器格式解码（GGUF、MLX 仿射量化）与宿主 F32 张量；只依赖 `infer-core`、`infer-ir` 与 `infer-ggml-tables` |
| `crates/model/package` | `infer-models` | HF/GGUF/MLX 包、索引、Safetensors、readout 文件、内存预检与权重加载；`ModelFamily` 与 `ModelRegistry` 契约（按架构解析）及草稿包结构；不认识任何具体模型家族，后端读包只依赖它 |
| `crates/model/providers` | `infer-model-providers` | 具体模型家族（Qwen、Gemma、Inkling）、`ModelSpec` Builder、内置注册表 `default_registry`、文本/生成/多模态资产读取与草稿挂接；组合根（CLI、测试）依赖它 |
| `crates/model/recipes` | `infer-model-recipes` | 可复用的模型执行配方，定义 decoder/hybrid 的算子连接、权重槽与状态读写 |
| `crates/model/compiler` | `infer-compiler` | 接收模型提供的 dataflow，校验、规划生命周期并选择 kernel |
| `crates/engine/state` | `infer-state` | 逻辑状态、块池、prefix cache、KV manager 与物理对照 |
| `crates/engine/scheduler` | `infer-scheduler` | 多队列、调度策略、公平性、预算、成本校准与进展不变量（`ProgressGuard`） |
| `crates/engine/workloads` | `infer-workloads` | 采样、embedding、rerank、decision 与 projection；只接收模型层已读取的 readout 权重 |
| `crates/engine/runtime` | `infer-runtime` | 请求所有权与运行态生命周期（`RequestStatus`/`WaitReason`/`RequestHandle`）、世代 arena、有界集合、线程亲和性与 NUMA placement、阶段推进、资源交接与故障处理 |
| `crates/diagnostics/observe` | `infer-observe` | 指标、trace、事件、请求测量记录、源码映射与诊断视图 |
| `crates/diagnostics/diagnose` | `infer-diagnose` | 诊断控制面：工具、证据查询、实验与建议；只依赖引擎与诊断 crate，与服务层的 `infer-agentic` 无关 |
| `crates/diagnostics/quality` | `infer-quality` | golden、数值对比、校准、基准汇总与实验判定；消费引擎数据，不被引擎依赖 |
| `crates/diagnostics/explain` | `infer-explain` | 面向人的失败报告：把 `Error`（`Fault` 与上下文）翻译成对象、数值、原因与下一步；所有面向人的错误文案只在这里维护，只依赖 `infer-core` |
| `crates/service/spi` | `infer-service-spi` | 服务层扩展接口：协议适配器、Responses 状态存储、记录原语与工具执行契约；与引擎/后端完全解耦 |
| `crates/service/media` | `infer-media-input` | 可复用的多模态来源读取和媒体解码 |
| `crates/service/realtime` | `infer-realtime` | Omni 全双工会话核心：会话状态机、VAD、窗口预填、按播放位置截断与协议类型；不依赖 HTTP 与后端 |
| `crates/service/agentic` | `infer-agentic` | Responses 生命周期编排（store 租约、链式校验、后台任务、取消）与工具 loop；不依赖 HTTP 与 backend |
| `crates/service/storage-sql` | `infer-storage-sql` | SQL 记录存储：`SqlRecordStore<D>` 写一次记录语义，SQLite（独占连接线程）与 PostgreSQL（连接池 + rustls TLS）只提供方言与执行 |
| `crates/service/storage` | `infer-storage` | 领域存储适配（`RecordResponseStore`）与进程内 `MemoryRecordStore`；只依赖 `infer-service-spi`，不依赖数据库驱动或引擎 SPI |
| `crates/service/frontdoor` | `infer-frontdoor` | 输入准备、单所有者 actor、HTTP/SSE（`FrontdoorServer` builder）与 Responses 线格式；通过 `Upstream` 把已准入的生成交给 agentic，不耦合具体模型名 |
| `crates/service/cli` | `infer-cli` | 参数解析、命令分发、backend 选择与运行支持 |
| `crates/testing/backend/conformance` | `infer-backend-conformance` | `BackendProvider` 共享一致性测试套件（生命周期、模型绑定、预算校验、状态保留与显式错误），任何后端（含第三方）都跑同一套 |
| `crates/testing/storage/conformance` | `infer-storage-conformance` | 记录原语与 Responses store 的一致性测试套件，任何后端（包括第三方）都跑同一套 |
| `crates/testing/cpu/support` | `infer-test-support` | runtime、frontdoor 与诊断测试共用的主机端模型和后端替身 |
| `crates/testing/cpu/cuda-acceptance` | `infer-cuda-acceptance` | 各 CUDA kernel 来源共用的 cell 验收用例与期望值 |
| `crates/testing/cpu/reference-ops` | `infer-reference-ops` | 标量参考算子：设备 kernel 的独立数值对照基准 |

## 依赖方向

基础类型、IR、核心 SPI 与纯采样原语（`infer-sampling`）与推测语义（`infer-speculation`）位于依赖底层；`infer-gpu-api` 承载跨后端复用的批次槽与 pool 准入/淘汰协议；`infer-executor` 在设备 trait 之上持有跨后端的物理状态与 KV/前缀账本；模型编译、state、scheduler 与 workload 各自实现职责；服务层协议与持久化契约独立于 `infer-service-spi`。runtime 组合这些模块并通过 SPI 驱动 backend；frontdoor、agent、cli 位于入口层。

门禁（`tools/check/layout.py`）强制保证：
- 依赖规则按生产依赖的传递闭包检查，而不只看直接依赖：`engine/*` 的闭包不含模型层（`infer-model-providers`、`infer-model-input`、`infer-model-recipes`）、包读取 `infer-models`、诊断工具、具体后端与服务层；`frontdoor` 的闭包不含 `infer-models`、`infer-model-providers`、`infer-model-recipes` 与具体后端；CUDA 与 Metal 后端的闭包不含模型层与后端禁用的 crate，读包只经 `infer-models`，媒体几何只经 `infer_spi::media`。例外登记在 `CLOSURE_EXCEPTIONS`，只减不增，新增条目须写明跟踪 issue 与移除条件；
- `runtime` 不依赖具体后端或模型配方；
- `backend/*` 不反向依赖 `scheduler`、`workloads`、`model-recipes`、`runtime`、`diagnostics` 或任何 `service` / `infer-service-spi`；
- 非服务层 crate（除 `testing/storage/*`）不依赖 `infer-service-spi`；
- `model/input` 只依赖 `infer-core`、`infer-ir` 与 `infer-spi`，不引入权重容器与模型加载；
- `frontdoor` 只依赖 `infer-model-input`（生产依赖禁止引入 `infer-models`），且不引用具体模型预处理函数；
- CUDA host 内部单向分层：`buffers`（操作数）→ `device`（设备）→ `mlp`（投影权重）→ `launch`（发射 kernel）→ `tuning`（选择 kernel）→ `resident`（图）→ `loading`（装载）→ `executor`（执行）。模块只能使用排在自己前面的模块，没有例外；全部模块的次序见 `tools/check/layout.py` 的 `CUDA_LAYERS`；
- `launch` 只认识形状与缓冲，`tuning` 只在形状上比较发射方式；哪些形状需要 kernel 由 `resident` 从模型图枚举；
- `resident` 内的模块互不成环：每个模块脱离它的使用者也能读懂。多个模块共用的定义归更低的模块；状态、几何、权重与激活在底层，`batch`、`program` 与 `slot_batch` 在顶层；
- 谁分配设备内存，谁给出报价：缓冲尺寸写在工作区里，分配与报价读同一份；`loading/budget.rs` 汇总报价，其中的乘法只减不增（尺寸是否真的同源要看类型，由审查把关）；
- 同一种节点只解释一次：投影由 `ProgramWeights::projection` 给出权重、激活格式、形状以及是否输出 logits，普通注意力由 `DenseAttention` 给出几何与 KV 绑定；报价、预热、调优与计划都读它们。仍自行匹配节点的位置登记在 `NODE_VIEWS`，只减不增；
- 上面的 crate 表与 workspace 中 `crates/` 下的成员一致；
- facade `lib.rs` 不跨 crate 重导出（`cuda` 伴生 `cuda-kernels` 除外）且不暴露双公开路径。

## 职责归属

平台层（`foundation/*`、`backend/{api,kernel-api}`、`engine/*`）承担调度、KV 逻辑生命周期、请求状态机、采样与推测验证、slot pool 策略。新增后端只实现 `BackendProvider` 与 `KernelProvider` 并接入一致性套件（见[后端契约与扩展](../backends/overview.md#115-新增后端是填空题)）；新增模型只在 `model/providers/src/<family>` 实现 provider 并注册（见[接入新模型](../models/adding-a-model.md)）。两者都不触碰 scheduler、workloads、runtime 或服务层。

- 队列与调度策略归 `scheduler`；runtime 的 `pipeline/scheduling` 只把请求、就绪视图和资源结果接到策略，不另建队列。
- KV 的逻辑分配与所有权归 `state`；backend 负责设备内存与复制执行；runtime 负责资源票据与请求生命周期的协调。

## 模型执行与设备实现的边界

```text
ModelProvider::import / graph / draft_graph
  → ModelPackage / QuantizedPackage   配置、执行图与权重绑定
  → backend loading                  绑定图中的权重与设备状态
  → BackendProvider::execution_graph 返回已经绑定的模型图
  → compiler::lower / compile        校验、生命周期和 kernel 注册选择
  → backend execution                设备录制、融合、加速与执行
```

模型 provider 决定算子顺序、连接、位置编码以及 speculative draft 拓扑；可复用 `model/recipes`，也可以生成自己的 `DataflowGraph`。没有实现执行配方的 provider 明确返回 unsupported，不自动套用 decoder。compiler 不依赖模型包或配方；runtime 从 backend 获取加载时绑定的图，不从 `ModelIr` 重建拓扑。线程包装与 CLI backend 选择必须转发这份图。调度器只消费计划、预算、状态与完成信息，KV 逻辑生命周期归 state，设备分配和数据搬运归 backend。

通用 attention 描述位于 `kernel-api/attention.rs`，不包含模型名、GPU 型号、cuTile 或 Candle 类型。CUDA 的 `attention` 目录提供计划和 kernel 实现，按维度、mask 和设备能力选择路径。模型里的 attention、MLP 等组合关系属于模型图；等价融合和具体加速策略属于后端。Candle 仅作为隔离性能基线，不进入生产 runtime。

`ModelPackage` 是内部统一名称。

## 推理调用链

```text
CLI / HTTP / SSE
  → frontdoor::ingress / cpu            有界接入与异步输入准备
  → frontdoor::actor                    单所有者驱动、命令与输出交付
  → runtime::preparation / pipeline::admission
  → runtime::pipeline::scheduling       就绪视图、阶段与资源状态衔接
  → scheduler::queue / policy           队列选择、公平性、预算与计划
  → runtime::pipeline::dispatch         计划、resource、任务与 backend 交接
  → BackendProvider                     submit / poll / 资源操作
  → runtime::pipeline::completion       完成反馈与 CPU 输出阶段
  → runtime::pipeline::lifecycle        终止、取消、超时与回收
  → frontdoor::actor::delivery          HTTP/SSE 输出与背压
```

prefill / decode 适配保留在 `runtime/src/stages`，runner 管理 backend 线程与交接。观测由 `runtime/src/observation` 收集并通过 `infer-observe` 输出；checkpoint、snapshot 与 replay 归 `runtime/src/persistence`。

## 模块内组织

- `model/input/src`：文本、图像、视频、音频、工具解析/约束、提示准备与生成参数解析；独立于权重容器。
- `foundation/spi/src/media`：prompt 媒体数据（`PreparedPrompt`、`PromptImage`、`VisualPlacement`）、`media_layout` 占位符对齐、`mrope` 坐标、`vision` 编码器几何与 `MediaLimits`；后端与输入准备共用这一处。
- `model/package/src/providers`：统一 `ModelFamily` 契约、`ModelRegistry`（同时管理 HF/GGUF/MLX 路由）、GGUF/MLX 适配器注册与草稿包（`dflash2/`、`dspine/`）结构。
- `model/providers/src`：按系列组织的模型家族实现（`qwen/`、`gemma/`、`inkling/`）、正交 `ModelSpec` Builder 与内置注册表。
- `model/package/src/storage`：索引、Safetensors、权重绑定、量化存储、内存预检和有界加载。
- `model/providers/src/assets.rs`：从本地包/GGUF 读取文件并组装 `infer-model-input` 资产。
- `model/recipes/src/decoder.rs`：模型侧 decoder/hybrid 配方；不依赖 compiler、runtime 或后端。
- `runtime/src/engine`：类型、构造、检查与不变量，不混入阶段执行。
- `runtime/src/pipeline`：admission、scheduling、dispatch、completion、lifecycle。
- `runtime/src/requests`：请求 record、冷热存储与 tenant 统计。
- `state/src/logical`：reservation、prefix、lifecycle、inspection；`blocks` / `cache` / `kv` 保持独立。
- `metal/src/executor`：loading、setup、state、prefix、forward、submission、execution、completion、checkpoint；`provider` 汇集 SPI 适配。
- `spi/src`：按 provider、model、workload、scheduling、state、backend、kernel、observer 与推理扩展合约拆分；协议、Responses、记录存储与工具执行合约独立在 `service/spi/src`。
- `agentic/src`：`responses` 负责生命周期，`persist` 负责条件写与断连租约，存储语义在 `infer-storage`；frontdoor 的 `http/openai/responses` 只保留线格式和 `Upstream` 实现。契约见 [Responses 状态与存储](../zh/serving/responses-and-storage.md) 与 [Agentic 服务层](../serving/agentic.md)。
- `frontdoor/src/actor`：启动、驱动、命令、准入与交付；`http` 按 native、text、protocol、observability、server、error 拆分。
- `cli/src/commands`：按命令领域组织；`support` 按 engine、JSON、fixtures、execution、server、agent 组织。

公开 API 由 facade 显式导出，依赖在使用处导入，helper 使用最窄可见性。

## 工具与资产

`tools/check` 是统一门禁与架构规则，`tools/validation` 是服务与负载验证，`tools/fixtures` 是独立参考导出，`tools/bench/cpu` 是隔离的分配测量 crate；`tools/attention` 保存独立正确性 oracle 与性能判定，`tools/bench/attention` 是隔离的 Candle 基线 crate。`Makefile` 与 CI 调用同一门禁入口。

模型样例与测试资产归 `examples`，可复用基线归 `benchmarks`，生成日志、临时报告与负载结果归 `artifacts`（不入库）。文档按本书目录组织在 `docs/`。

新增 crate 必须落在职责分组下，新增 backend 必须落在 `backend/<name>`，后端一致性套件位于 `testing/backend`，CPU 对照只能位于 `testing/cpu`，存储一致性套件位于 `testing/storage`。目录门禁校验分组、路径依赖、facade 大小、实现层反向依赖与文档链接，并检查 target 条件依赖，禁止绕过模型 / 编译器 / 调度边界；Rust 门禁继续校验公开 API、feature 隔离与全部 lint。
