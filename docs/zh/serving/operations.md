# 第 23 章 运行与运维

[English](../../serving/operations.md) | 简体中文

本章说明服务在故障、过载与断连时的行为，日志与指标的稳定契约，以及 Linux 上的 CPU 放置。

## 23.1 故障半径

| 故障 | 影响范围 | 机制 |
|---|---|---|
| 畸形请求（JSON、参数、超长、未知模型） | 只失败该请求（400/404/413/429/501） | frontdoor 与引擎准入双层校验 |
| 准入期资源不足 | 只失败该请求（429） | 容量不足一律视为背压，不进入 fault |
| 输出 / 准备阶段错误（采样 panic、非有限 logits） | 只失败该请求 | 输出 worker 与准备池对每个任务 `catch_unwind`；非不变量错误不隔离引擎 |
| 执行期设备错误（图回放、kernel launch 失败） | 该 step 全部请求失败，引擎永久隔离 | step 标记 poisoned；排空失败即隔离；新提交与 `/health` 返回 503 |
| 内部不变量破裂 | 引擎隔离 | 任何 tick 错误都隔离 |
| engine actor / device worker 线程 panic | 引擎不可用、进程存活 | 通道断开后新请求 503；在途 step 由提交超时转为隔离 |
| HTTP 任务 panic | 只断开该连接 | Tokio 任务隔离 |

**隔离是刻意的 fail-closed 设计**：设备错误之后状态可能已损坏，引擎宁可停止服务也不复用。隔离没有进程内恢复路径，恢复需要重启进程，因此部署必须配合编排层的 liveness probe 与自动重启。

生产代码的 `unwrap` / `expect` / `panic` 由 lint 门禁清零；客户端输入到达不了剩余的不变量断言。

## 23.2 排队与背压

全链路有界，没有无界队列：

| 队列 | 满时行为 |
|---|---|
| ingress 准入信用、CPU 准备池（带超时） | 429 |
| actor 命令与控制通道、设备控制通道 | 429 |
| 请求表与调度队列 | 429 |
| 设备提交环 | 软背压，下一轮重试 |
| 每请求输出通道 | 慢消费者被取消 |

公平与防饥饿由调度器保证（aging、紧迫 deadline、租户 WFQ，见[调度](../../architecture/scheduling.md)），并有队列等待上限，到期失败而不是挂起。`qos.deadline_us` 硬执行；`ttft_slo_us` / `tpot_slo_us` 只参与排序；`reject_infeasible_slo` 默认关闭。原生接口可以设置 QoS，OpenAI 接口使用默认 QoS。

不会挂起的保证：step 卡死由提交 watchdog 转为隔离；资源 ack 有超时兜底，ticket 丢弃有补偿；engine 与 actor 的 tick 全部非阻塞；连续多次空调度触发隔离（ProgressGuard）。客户端断连时主动取消对应请求，在途请求标记待结束，fence 落地即释放 KV 与状态。

## 23.3 过载时客户端看到什么

| 阶段 | 表现 |
|---|---|
| 入口（ingress、准备池、通道、配额满） | 快速 429 |
| 资源报价等待超时 | 503 |
| 已准入、排队等资源 | TTFT 增长，直到队列等待上限后失败 |
| 设备卡死 | watchdog 后在途全部失败，引擎隔离，全站 503 |

## 23.4 请求终态日志与指标

每个请求恰好有一条终态行，目标都是 `infer::request`，并带有 `phase` 字段，所以一条查询就能覆盖所有结局。被引擎接收的请求还会先输出一条 `phase="accepted"` 的接收行，它不算终态行。字段名是稳定契约，可以直接用来 grep 或配置告警。

| 字段 | 取值 | 含义 |
|---|---|---|
| `request` | u64 | 请求 ID，同时出现在 `infer::http` 行上 |
| `session` | u64 | 可选的工作区/缓存会话锚点 ID（由 `prompt_cache_key` 确定性派生，不含原始密钥） |
| `phase` | `finished` / `rejected` / `abandoned` | `finished`：引擎里的请求到达终态；`rejected`：请求在准备阶段或准入时被拒，引擎里没有记录；`abandoned`：请求在准备阶段被放弃 |
| `reason` | `Length` / `Eos` / `Completed` / `Cancelled` / `Deadline` / `Failed(..)` | 仅 `finished` 行有，即 `FinishReason` |
| `cancel` | `client_disconnected` / `shutdown` / `requested` / `backpressure` / `none` | 谁取消了请求：输出流被关闭 / 运行时关停 / 显式调用 cancel 端点 / 客户端读得太慢导致有界输出队列溢出 |
| `stage` | `media` / `preparing` / `admission` / `queued` / `prefill` / `decode` / `output` | 结局被决定时请求所处的阶段；延迟到 fence 之后才完成的结局，也按决定时的阶段记 |
| `error_code` | `invalid_input` / `unsupported` / `capacity` / `not_found` / `conflict` / `invariant` / `backend` / `none` | `Failed` 和拒绝背后的错误码，不再压平成文本 |
| `output_tokens` / `cached_tokens` | usize | 生成的 token 数 / 复用前缀命中的 token 数 |
| `ttft_us` / `max_tpot_us` / `e2e_us` | u64 | 来自现有的 measurement |
| `queue_us` | u64 | 从接收到首次 dispatch 的时间；从未离开队列的请求没有这个字段 |
| `coalesce_wait_us` | u64 | 请求因共享前缀合并（prefix coalescing）等待 leader 发布的累计微秒数 |
| `last_token_age_us` | u64 | 最后一个 token 到终态的时间，可以区分请求是卡住了还是客户端刚走 |
| `elapsed_us` / `bytes` | u64 / usize | 仅准备阶段的行有：准备耗时，以及仍占用的 ingress 字节数 |

各退出路径对应的终态行：

| 路径 | `phase` | `cancel` | `stage` | `error_code` |
|---|---|---|---|---|
| 客户端断开（已准入，流式） | `finished` | `client_disconnected` | 当时的阶段 | `none` |
| 服务端关停 | `finished` | `shutdown` | 当时的阶段 | `none` |
| 显式 cancel（已准入） | `finished` | `requested` | 当时的阶段 | `none` |
| 慢消费者导致有界输出队列溢出 | `finished` | `backpressure` | 当时的阶段 | `none` |
| 准备阶段客户端断开 | `abandoned` | `client_disconnected` | `media` / `preparing` | `none` |
| 准备阶段显式 cancel | `abandoned` | `requested` | `media` / `preparing` | `none` |
| 准备失败（编码、约束构建等） | `rejected` | `none` | `media` / `preparing` | 对应码 |
| 准入拒绝（quarantine、容量、不支持） | `rejected` | `none` | `admission` | 对应码 |
| 已提交给引擎、等准入回复时客户端断开 | `finished` | `client_disconnected` | `queued` 等 | `none`（引擎准入后发现回复无人接收，就取消它；若引擎拒绝，则为上面一行） |
| 队列等待超时 | `finished` | `none` | `queued`（被抢占后重新排队的请求为当时的阶段） | `capacity` |
| deadline | `finished` | `none` | 当时的阶段 | `none`（`reason=Deadline`，另有 `DeadlineExceeded` 诊断） |
| 执行期后端错误、提交失败、非法 completion | `finished` | `none` | `prefill` / `decode` | 后端给出的码 |
| 隔离 drain | `finished` | `none` | 当时的阶段 | 故障本身的码 |
| 输出 worker 失败或超时、资源准备失败或超时 | `finished` | `none` | `output` 或当时的阶段 | 对应码（超时为 `backend`） |

`infer::http` 行带 `request` 字段（如果该 HTTP 交换预留过请求 ID），另外有 `stream`、`client_gone`、`headers_ms`、`elapsed_ms`。长度已知的响应在响应头就绪时记一条。流式响应（SSE）在 body 结束时记一条：客户端提前离开时以 warn 级别记为 `client_gone=true`，不再像以前那样在响应头时刻就记一个 `200`。

指标从 `Finished` 事件计数，不另做记录：

- `infer_requests_cancelled_total{backend,cause}`：按 `cancel` 取值计数。
- `infer_request_failures_total{backend,code}`：按 `Failed` 的错误码计数。
- 现有的 `infer_requests_failed_total{backend}` 保持原义：所有非成功结局，包括取消和 deadline。为了不改变这个已有序列，按错误码拆分的计数另外用了上面的新名字。

排查示例：

```sh
# 某个请求的接收行、终态行和 HTTP 行
grep -E 'request=13( |$)' server.log
# 最近因客户端断开而结束的请求，以及它们停在哪个阶段
grep 'infer::request' server.log | grep 'cancel="client_disconnected"' | grep -o 'stage="[a-z]*"' | sort | uniq -c
```

限制：

- 上表的诊断字段只为日志服务，不进入 checkpoint。从 checkpoint 恢复的请求，这些字段从恢复时刻重新开始记录。
- 预留请求 ID 之前就被拒的请求（ingress 预算已满、请求 ID 重复）没有 `infer::request` 行，只有 `infer::http` 行上的 429/409。
- 提交命令一旦送达引擎，终态行就由引擎负责写，frontdoor 不再写，以免同一请求出现两条终态行。命令没送达的情况（actor 已停止）按准备失败记，阶段是 `preparing`。

## 23.5 CPU 放置与 NUMA

`RuntimeConfig.cpu.placement` 分别配置 `scheduler`、`device` 与 `output` 三类 owner，frontdoor 的准备 worker 使用 `CpuConfig.placement`。默认不指定核号，不猜测机器拓扑。Windows 不支持放置，显式配置会报错。

```json
{
  "cpu": {
    "placement": {
      "scheduler": {"cpus": [2], "numa": {"Bind": 0}},
      "device": {"cpus": [4], "numa": {"Bind": 0}},
      "output": {"cpus": [6, 8], "numa": {"Prefer": 0}}
    }
  }
}
```

核号与节点只是示意，必须替换为目标机器实际允许的值。嵌入方可用 `OwnerPlacement::for_gpu("<PCI 地址>")` 解析 GPU 的 NUMA 节点，并在继承的 cpuset 内为 scheduler 与 device 选择两个不同的物理核。

- 读取线程实际 affinity、`Mems_allowed_list`、SMT sibling 与 GPU PCI 的 `numa_node`；CPU 与 NUMA bitmap 按内核要求动态确定大小。
- GPU 节点未知、节点不在 memory cpuset 内、可用核不足或配置超出继承的 CPU mask 时，启动直接报错，不擅自扩大容器的资源集合。
- `ThreadPlacement::scope` 在冷初始化前设置 affinity 与内存策略，结束或失败时恢复；`spawn` 在线程应用策略成功后才完成启动握手。
- NUMA 策略只影响之后首次触碰的页面，已驻留与分配器复用的页面不会迁移，“配置生效”与“页面实际位于目标节点”需要分别验证。macOS 只提供 QoS 提示。

`make check-linux` 覆盖原生绑核、非法 cpuset 拒绝与失败恢复；`make check-linux-numa` 在目标机器上验证实际线程策略与页面驻留（用 `move_pages` 的查询模式），这两项硬件测试在普通 CI 中为 ignored。
