# 第 10 章 诊断控制面与错误报告

本章介绍两类面向开发者与运维者的能力：供 coding agent 和工具调用的 JSON-RPC 诊断控制面，以及进程失败时面向人的错误报告。

## 10.1 诊断控制面

`infer-diagnose` 为 Coding Agent 提供引擎诊断、控制与实验能力，自身不调用外部语言模型。依赖方向为 CLI → Diagnose → Runtime / SPI，核心不反向依赖 Diagnose。

模型生成的工具调用属于文本服务协议，见 [OpenAI 兼容接口](../zh/serving/openai-api.md)；服务端工具循环与会话属于 `infer-agentic`，见 [Agentic 服务层](../serving/agentic.md)。两者都与本节的诊断控制面无关。

### 分层

| 层 | 职责 |
|---|---|
| protocol / service | JSON-RPC envelope、通知、顺序 batch、错误与审计 |
| transport | 有界 NDJSON，独立于业务分发 |
| registry | typed 参数、规范名称 / 别名、效果与事务注册 |
| context | 控制会话、Engine、审计与实验记录 |
| commands | runtime、diagnostics、state、quality、observability 分域处理器 |
| AgentBackend | backend / kernel catalog、trace / probe 与 timing adapter |
| graph / experiment | 源码关联、隔离 baseline / candidate 与验收 |

新增工具调用使用 `AgentDispatcher::register`，新增设备实现实现 `AgentBackend`。snapshot 复用 Runtime checkpoint。

### 协议与限额

JSON-RPC 2.0：通知不回复，显式 `id:null` 才回复；batch 按输入顺序执行，不提供跨命令事务。解析 / 请求 / 方法 / 参数错误对应 `-32700` / `-32600` / `-32601` / `-32602`，领域错误保留 `error.data.code`。规范见 [JSON-RPC 2.0](https://www.jsonrpc.org/specification)。

- 单行 ≤ 1 MiB，batch ≤ 64，审计 ≤ 256 条，实验历史 ≤ 16。
- 超大行完整丢弃后继续读取，不执行截断命令；历史公开 dropped 计数。
- 每进程一个本地 stdin 会话与一个 Engine。
- `agent.discover` 返回实际方法、别名、参数与 `read_only` / `control` / `isolated_execution` 效果；效果不是权限机制。
- typed 参数拒绝未知字段，复合 IR 由自身 validator 检查，当前不自动生成完整 JSON Schema。

### 命令

| 入口 | 内容 |
|---|---|
| `agent.discover` / `agent.inspect` | 注册契约与审计 |
| `runtime.*` / `request.*` / `scheduler.*` | inspect / query / explain、submit / tick / cancel、`request.trace`、`scheduler.inspect` |
| `state.*` / `kv.*` / `cache.*` / `snapshot.*` | 状态统计、ownership、checkpoint、restore / replay |
| `runtime.graph` / `runtime.diagnose` | Request→Decision/Step/State→Program/Op→Kernel/Source；生命周期与所有权不变量 |
| `gpu.profile` / `kernel.profile` / `executor.probes` | 后端时间、注册来源、实际执行 op 与有界层探针 |
| `accuracy.verify` / `benchmark.run` / `benchmark.compare` | 数值验证、closed 测量与候选验收 |
| `experiment.run` / `inspect` / `list` | 隔离配置实验及有界结果 |

精确参数与兼容别名以 discovery 为准。关联图来自真实保留记录，并公开 trace / journal / event 的 gap；Source 来自 kernel registration。Metal op elapsed 是 CPU encoding 时间，GPU command 时间单独统计。

最小发现请求：

```json
{"jsonrpc":"2.0","id":1,"method":"agent.discover","params":{}}
```

会话示例见 [examples/agent.jsonl](../../examples/agent.jsonl)。

### 配置实验

`experiment.run` 接收 baseline / candidate `RuntimeConfig`、同一组 CanonicalRequest 与约束。两侧共享模型身份，使用 fork 后的 workload provider，创建独立的 Engine / state / cost / request 空间，顺序运行后释放，不改写当前会话。

- 实际 token、排名和结构严格比较，浮点按 atol / rtol。
- 可提供覆盖全部请求的 `reference_outputs`；未提供时只报告 baseline / candidate parity。
- `experiment.run` 不接受调用者声称的 `correctness_passed`，而是比较实际输出；`benchmark.compare` 中的同名字段仍只是外部证据。
- 约束包括成功率、SLO goodput、P99 E2E、最低 goodput 比例与可选 state bytes 上限；要求字节上限却没有测量证据时拒绝。
- 每侧上限为 30 秒或一百万 tick，最多 256 个请求。
- 结果保存 ExperimentId、workload SHA256、配置、测量、正确性与接受 / 拒绝原因。

实验只比较运行时配置，不执行代码制品变更；自动性能根因分析、远程 adapter、持久实验仓库与硬件 counters 不在接口范围内。

## 10.2 面向人的错误报告

进程级失败（加载、预算、设备、工具链）必须让人在不读代码的情况下知道：什么失败了、在做什么时失败、关键数值、可能的原因和下一步。设计遵守四条规则。

**事实先于文案。** 已知的失败类别是类型化数据 `Fault`（位于 `infer-core`），文案只是它的一个视图。重试、回退、提示与状态码都读同一份事实，不匹配 `message` 文本；新增 `message.contains` 判断由 `tools/check/policy.py` 拒绝。

| `Fault` 变体 | 错误码 | 典型产生点 |
|---|---|---|
| `HostStagingExceeded { tensor, bytes, limit }` | Capacity | 权重读取与主机拷贝超限 |
| `DeviceMemoryShort { what, needed, available }` | Capacity | 显存预算规划 |
| `DeviceOutOfMemory { requested, driver }` | Capacity | 驱动边界的分配失败 |
| `DeviceUnavailable { device, reason }` | Backend | 打开设备 |
| `ToolMissing { tool, found_at }` | Backend | 工具链预检 |
| `LibraryMissing { library, reason }` | Backend | 编码器、嵌入模型与语音输出缺少 cuBLAS |
| `TensorMissing { tensor }` | InvalidInput | 权重索引与绑定 |

`Fault` 不加 `#[non_exhaustive]`：文案、重试判断都对它穷尽匹配，新增一种失败时编译器列出每个必须表态的地方。没有真实产生点与消费方的候选不收录。

**横切，而不是侵入。** `infer_core::Error` 仍是唯一错误类型，只多一个可选的结构化细节（上下文、fault 与创建时的 step 链）。上下文由平台对象自动提供：加载阶段、逐权重绑定循环和各后端加载入口通过 `infer_core::enter_step` 进入一个 TRACE 级 step，此后创建的任何 `Error` 自动捕获当时的 step 链。分类在少数边界上完成（驱动边界、存储平台、预算规划、工具预检），而不是在成千上万个构造点。新加的逻辑只要运行在平台 step 里，就无需写任何错误处理代码；只有出现新的失败类别时，才在 `Fault` 加变体、在文案目录写一段说明。

**一个出口。** 文案只在 `infer-explain`（只依赖 `infer-core`）维护：`explain(&Error) -> Report`，报告包含 headline、context、facts（已转为人可读单位）、cause 与 next。CLI 失败、主线程 panic 与调优子进程都经同一个渲染器。进程失败时 stderr 先输出多行人读报告，最后一行固定是 JSON，脚本取最后一行解析：

```text
error: weight … does not fit the host staging limit
  while: load /models/… › bind backbone weights
  tensor: …
  size:   2.4 GiB
  limit:  2.0 GiB per weight copied through host memory
  cause:  …
  next:   …
{"code":"Capacity","message":"…","detail":{…}}
```

调优子进程只上报结构化 JSON，由父进程渲染。子进程报告了与显存无关的确定性失败（缺 tensor、主机暂存超限、缺工具、设备不可用）时，服务进程必然重遇，父进程直接以该错误失败，不再加载第二遍；显存类与未分类的失败保留回退并给出原因。

**人读输出有回归测试。** 每个 `Fault` 有 golden 报告测试；CLI 用损坏的 fixture 端到端断言报告内容。
