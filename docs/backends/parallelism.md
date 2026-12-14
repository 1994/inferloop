# 第 14 章 多卡并行

多卡被拆成成本完全不同的路线，都不改变 runtime / scheduler / state 的分层。

## 14.1 数据并行（DP）

每张卡一个进程、一个 Engine、一个监听端口，进程之间不共享状态：

```text
CUDA_VISIBLE_DEVICES=0 infer model --device 0 --listen 127.0.0.1:8001
CUDA_VISIBLE_DEVICES=1 infer model --device 0 --listen 127.0.0.1:8002
```

`--device` 的选择与硬件身份写进启动日志、调优身份、`/health` 与 `/native/v1/runtime`，网关据此区分实例。路由规则：

- 按 prompt 前缀指纹（系统提示与首个 user 轮次）做一致性哈希，让同一会话落到同一副本；过载时按显式负载信号（`ready`、队列深度）降级。
- `previous_response_id`、流式重连与取消必须保持同一副本，不满足时返回明确错误。
- 不做跨副本前缀缓存；计费、配额与 `max_num_seqs` 保持每实例语义。

## 14.2 张量并行（TP）

`RankGroup<B>` 实现 `BackendProvider`，每个 rank 是一个已线程化的后端：

```text
Engine<RankGroup<ThreadedBackend<CudaBackend>>>
  ├─ rank 0: ThreadedBackend<CudaBackend>（自己的 owner 线程与 stream）
  └─ rank 1: ThreadedBackend<CudaBackend>
```

先线程化每个 rank、再分组，否则多卡会串行编码。group 对 Engine 暴露与单卡相同的语义：

| 方法 | 聚合规则 |
|---|---|
| `capabilities()` | 交集；异构卡显式 Unsupported |
| `execution_profile()` | 并发取最小、延迟取最大 |
| 状态预留 / 空闲 / 容量字节 | 取最大 / 最小 / 最小 |
| `submit` | 向所有 rank 广播；全部编码成功才允许任何一张卡执行，失败回滚且不留未确认的设备工作 |
| `poll` | 所有 rank 的 fence 都确认才返回完成 |
| `identity()` | 包含 TP 度数、各 rank 设备身份与分片计划 |

集合通信进入 `DataflowGraph`：IR 增加 AllReduce / AllGather / ReduceScatter / Send / Recv 节点，单卡注册 no-op kernel，所以单卡与 TP 共用同一份图构造代码。`ExecutionProgram` 不携带 rank，各 rank 只在权重绑定、KV 布局与 kernel 参数上不同。图捕获、宽窄档与 tuning 决策必须是 `(设备身份, 模型, 配置, TP 度数)` 的纯函数，否则各 rank 会捕获到不同的图。权重在加载期按 shard view（切轴、偏移、长度）只读取本 rank 的切片，驻留与预检按分片计算。

主机侧的组协议（`crates/testing/cpu/support` 的 rank group 替身）已覆盖；设备集合通信与分片加载需要多卡实机。PP、PD 分离不在当前范围。
