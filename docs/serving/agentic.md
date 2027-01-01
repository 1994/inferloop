# 第 21 章 Agentic 服务层

`infer-agentic` 让一次 Responses 请求在服务端完成历史合并、工具循环与续接，客户端只拿最终结果。它与外置网关的根本区别是上游接口：网关只能看到 HTTP 和文本，而进程内的 typed 接口可以在精确位置保留混合模型的 recurrent 状态、按 token 检测调用结束、提高续接轮次的优先级。

三条原则：

1. **执行优先。** 轮次之间不重算已有上下文；工具一旦参数闭合就派发。
2. **观测不阻塞执行。** detokenize、SSE 编码与事件写入都在关键路径之外，慢读者只会滞后。
3. **语义无状态，实现有状态。** 对话记录是唯一事实来源，任何请求都能从记录完整重算；引擎持有的 KV、recurrent 状态只是缓存，丢失只变慢，不变错。

## 21.1 分层

```text
infer-frontdoor      HTTP/SSE 路由与线格式；实现 Upstream（准入、模板编码、parser）
  └─ infer-agentic   Responses 生命周期、工具循环、持久化；不依赖 HTTP 与后端
       └─ infer-service-spi   ResponseStore、ToolExecutor
engine               前缀快照、状态保留、调度优先级
```

frontdoor 依赖 agentic，反之不然：agentic 通过自己定义的 `Upstream` trait 提交生成，frontdoor 用 `RuntimeHandle`、模板与 parser 实现它，测试用脚本化 upstream。agentic 不持有 KV、页或设备状态；持久化 payload 的格式仍归 frontdoor，agentic 只通过 `ResponseDocument` 读取类型化元数据。诊断控制面 `infer-diagnose` 与本 crate 无关。

| 模块 | 职责 |
|---|---|
| `responses` | 生命周期：store 租约、链式校验、后台任务、取消 |
| `persist` | 基于 `ResponseStore` 的条件写与断连租约 |
| 工具循环 | `ToolLoop`、`RoundUpstream`、`RoundDecision`、上限与调用顺序回填 |

## 21.2 工具循环

```text
hydrate ─▶ round ─▶ (参数闭合即派发) ─▶ 生成结束 ─▶ decide ─┬─ Continue ─▶ 追加结果 ─▶ round …
                                                          ├─ RequiresClientAction ─▶ 返回客户端调用
                                                          ├─ Done ─▶ 最终结果
                                                          └─ Incomplete(reason)
```

- **工具归属。** 请求里声明的 function 工具归 client，部署安装的 `ToolExecutor` 声明的工具归 engine；同名时拒绝请求，未知工具这一轮失败、不执行。
- **决定。** 只有 engine 调用 → `Continue`；含 client 调用 → `RequiresClientAction`，同轮 engine 调用的结果一并返回；无调用且正常停止 → `Done`；长度截断、轮数或工具次数到上限、超时 → `Incomplete`。
- **执行。** engine 工具在参数闭合时立即提交到进程级有界池，结果按模型调用顺序回填；超时、错误和输出超限都作为失败输出回传给模型，不伪造成功。
- **取消。** 客户端取消或断连时，依次取消生成、未完成的工具调用（executor future 被 drop）并释放引擎状态。

```rust
pub trait ToolExecutor: Send + Sync {
    fn capabilities(&self) -> ToolExecutorCapabilities; // 名称、效果类别、超时、输出字节上限
    fn call(&self, call: ToolInvocation<'_>) -> ToolFuture<'_, ToolOutput>;
}
```

`ToolSpec` 的效果类别分为只读与有副作用；有副作用的工具需要审批流程，未实现前 `validate` 拒绝它们。

## 21.3 跨轮状态连续性

每一轮都是“上一轮的全部上下文 + 一点新内容”。新的一轮能否接着引擎状态、只计算新增部分，决定了 agent 体验。

**每一轮都按模板完整渲染整段历史，引擎按 token 前缀匹配缓存。** 输入与冷启动相同，所以缓存丢失只变慢。同一个机制服务三类使用方：只发完整历史的无状态客户端、用 `previous_response_id` 续接的客户端，以及服务端工具循环的下一轮，不需要各自的续接通路。

**命中的前提是渲染忠实。** 重新渲染的历史必须等于模型上一轮实际看到并生成的 token。凡是让两者分叉的地方，既是缓存缺陷也是语义缺陷：

| 分叉来源 | 处理 |
|---|---|
| reasoning 不重放 | Chat 的 `reasoning_content` 与 Responses 的 reasoning item 重放到对应 assistant 消息，按模板的 reasoning 槽位渲染 |
| 工具参数重新序列化 | 参数按生成的原文保存与回传 |
| 生成 token 不是规范切分 | 无法强制；缓存在分叉点之前命中 |
| 模板按设计改写旧历史（例如新 user 轮剥掉旧 thinking） | 照做，这是模型的训练格式；代价是重算上一轮 |

**两个缓存断点覆盖一轮的全部内容：**

1. **prompt 末断点。** 多轮形态的请求把 `prefix_boundary` 设在最后一条消息之后，即渲染后的 prompt 去掉模板为开启回复而追加的部分（角色头、空的 thinking 块）。下一轮会用真实回复替换这几个 token，断点若落在其中，整段历史都无法命中。引擎按页向下取整后在那里发布快照。下一轮只重算这一轮的生成内容与新输入。
2. **decode 末快照。** 请求声明“结束时保留”（`FinishedState`，frontdoor 对带工具或工具历史的请求设置）时，后端在释放状态前于精确位置发布包含生成 token 的快照（SPI `finish_state`）。混合模型的 recurrent 状态只存在于当前位置，所以快照要么恰好在当前位置，要么不发布。前缀缓存的“只接受整块”是策略属性：`BlockHash` 仍要求整块，`SnapshotScan` 允许精确长度。不支持的后端按普通释放处理并在能力中声明。

断点只是“可以复用”的提示，复用仍走兼容性检查、身份匹配、LRU 与预算。

**数值性质。** prompt 末断点复用的是 prefill 算出的状态，与冷启动逐位一致；decode 末快照复用的是 decode kernel 算出的状态，冷启动时由 prefill kernel 重算，两者累加顺序不同。因此 decode 末快照上的续接是确定可复现的，但不保证与冷启动逐 token 相同（其他引擎的前缀缓存也有同样性质），质量按准确率门槛验收。

## 21.4 观测与测试

- SSE 的 `sequence_number`、后台回放的事件序号与存储日志序号是同一个序号空间；终态事件在终态快照写入之后发出。
- 单元测试在 `crates/service/agentic/tests/`，使用 mock `Upstream` 与 mock `ToolExecutor`；HTTP 测试留在 frontdoor。
- agent 回放基准 [tools/bench/agent-replay.py](../../tools/bench/agent-replay.py) 回放录制的多轮 trace（mock 工具，固定延迟），报告排队 + prefill、decode、工具等待、前缀复用与重复 prefill 占比。每次改动确认非 agentic 路由（Chat、decisions）不回退。

单一 SSE 生命周期的服务端循环、后台流式回放、会话保留与上下文策略见[演进方向](../zh/appendix/roadmap.md)。
