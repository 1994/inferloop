# 第 4 章 Runtime 执行与观测

Runtime 协调请求、调度、状态、设备和 workload。它只通过 SPI 依赖 backend，不导入具体执行器；职责入口见[代码布局](layout.md)。

## 执行流水线

```text
preparation → resource quote/reserve → ready queues → plan/validate
    → batch publish/launch ack → GPU fence → CPU output/逐请求确认
    → completion commit → delivery/consume → release ack
```

- `SchedulerOwner` 单写请求、队列和逻辑状态；`DeviceSubmitOwner` 单写 device/context、物理 buffer 与 ticket。
- preparation、output、delivery、collector 与 query 使用有界独立执行单元。Tokio 处理网络等待，长期 owner 使用普通线程，具体协议见 [CPU 控制与资源生命周期](cpu-runtime.md)。
- `Engine::tick_into` 先处理完成与 control，再推进资源、规划和提交。GPU 在途期间可构造独立请求的 provisional N+1 plan；提交前重新检查 ready / resource / cost / config epoch。
- 设备 compute depth 为 1，一个批次内可以有多个请求。
- 资源报价与 Reserve / Reset / Prefix / Release 通过 typed command/reply pool 协调。满队列保留意图并重试，确认身份后才提交状态。
- 独立 output worker 处理 sampling 与 projection，逐请求确认；慢 reader 不会阻塞同批其他请求的完成。

## Backend token 输出合同

对合法 plain-greedy 的 Generate 请求，runtime 通过 `ExecutionTask.plain_greedy` 允许 backend 返回精确选中的 `ModelOutput.next_token` 并省略 logits。该 token 位于已接受 `tokens` 前缀之后，保持独立表达；不能通过伪造 logits 或扩大 accepted prefix 代替 sampling 结果。正温度采样的 decode token 只在 backend 自行判定采样结果时才被接受：推测解码的 backend 判定验证后的 token，声明 `BackendFeature::DeviceSampling` 的 backend 以输出阶段的采样规则和随机数抽取。此时 runtime 在无约束的 decode 任务上下发完整 `ExecutionTask.sampling`；backend 无法判定的任务（如带 penalty）照常返回 logits。

backend 必须检查全部有效 logits 有限，并保留 F32 total-order 与最低索引并列规则。output worker 再验证 workload、sampling 条件、词表范围、空 logits 与输出容量，按 accepted prefix、next token 的顺序交付。存在 penalty 等不适用条件时继续使用 CPU sampling；旧序列化结果缺少 next token 时按原路径处理。

CUDA 的必要 hidden readout 与 I32 token readout 共享 stream 和 completion fence，pinned 资源在完成前保留。

无 penalty 的随机采样与 one-hot 验证可以在设备上判定，参数与结果的布局由 `infer-kernel-api` 的 `SampleRow` 与 `SampleStatus` 定义。每行的过滤顺序、tie-break 与 F32 概率舍入都和 `infer-sampling` 相同；随机数由主机按同一索引推导后上传，设备不另实现生成器。权重为 F32 `expf((logit - max) / temperature)`，每个线程对自己负责的元素做补偿 F32 求和，再以固定顺序用 F64 合并，所以同一行在任何批大小与槽位上判定相同。与主机的差别来自 F32 权重与求和顺序的舍入，只影响落在判定边界附近的抽取；验收要求离边界足够远的行与 `infer-sampling` 逐个相同。设备只保留按采样顺序排好的有界前缀；判定需要越过前缀时返回 `Fallback`，调用方须在 logits 被覆盖前读回该行，交给 `infer-sampling` 判定。

CUDA 的池化验证在有任务以无 penalty 的正温度采样时用这一判定：候选 lane 用 `verification_uniforms` 在其序列位置验证，链的最后一条 lane 用输出阶段在 `ExecutionTask.generated_tokens` 处的随机数抽取下一个 token，plain-greedy 任务的每条 lane 取最大 logit，其余任务的 lane 跳过。验证图与采样一起重放后只读回 hidden 和每条 lane 的 token 与状态；回退或跳过的 lane 在下一次重放前再读回 logits，由主机判定。全部任务都是 plain greedy 时仍走设备贪心读出，后端不提供采样 kernel 时读回全部 logits。非推测的池化 decode 也用这一判定，每个任务的 lane 以输出阶段在 `ExecutionTask.generated_tokens` 处的随机数抽取下一个 token。多序列池化的 MTP 草稿提议同样在草稿解码图上采样：每条 lane 用主机草稿采样器在同一序列位置的随机数抽取，plain-greedy 任务取最大 logit，无法在设备上判定的任务跳过；只有回退或跳过的 lane 读回 logits 由主机抽取。

## 故障与排空

- 请求级错误只终止对应请求。
- 无法保证 ownership、batch 或 backend 安全的错误会使引擎隔离：`ready=false`、拒绝新请求并停止 dispatch，但继续 poll 在途 flight、处理 reader 与释放。
- cancel / deadline / timeout 对客户端可见后，仍需保留设备与 CPU reader credits 直到实际结束。
- 非协作的 provider / driver 无法安全强制中止；错误路径不能伪造资源排空。
- shutdown 最多等待 5 秒并返回收敛结果；未收敛时保留 owner 与在途资源，不自动恢复 healthy。

请求状态与 checkpoint 契约见[请求生命周期](request-lifecycle.md)。

## 观测边界

| 层 | 内容与约束 |
|---|---|
| L0 | event ring 写入前更新固定计数与直方图；labels 只用 backend/kind 等低基数维度，不使用 request ID |
| Events | 48-byte POD；owner 独立写入、collector 合并；ring 丢失显式计数 |
| History | 有界共享事件页、reader credits 与 publication barrier；查询窗口冻结并报告 gap / dropped |
| Trace metadata | 注册与退休是可靠生命周期，不依赖可丢事件；完成后按保留策略回收 |
| Query / export | 独立冷 worker 过滤并构建 JSON、Prometheus、Chrome Trace、OTLP payload |

快照无空 slot 时保留上一版并报告 age；只读查询不能长时间占用热表。histogram 报告 bucket 上界，timeline / probe 与 GPU profile 有独立预算。

HTTP 接收 W3C version 00 `traceparent`，非法值忽略。OTLP JSON 表达已保留的 request span，cursor 按 Engine session 隔离；导出格式不等于已实现网络 exporter 或重试。backend timing 区分 CPU encoding、CPU wall 与 GPU command 三类时间。

HTTP 观测接口见[构建与运行](../getting-started.md#24-原生-http-接口)，源码关联与配置实验见[诊断控制面](diagnostics.md)，设备能力边界见[后端契约](../backends/overview.md)。
