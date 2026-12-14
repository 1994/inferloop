# 第 22 章 Omni 与实时语音

Omni 模型（例如 Qwen3-Omni）由多个阶段组成：thinker（理解与文本生成）、talker（逐帧生成语音码本）、code2wav（流式解码为波形）。外部框架通常每个阶段一个引擎、用进程间连接串起来，阶段间的 hidden 要序列化搬运，各阶段也无法按播放截止时间统一调度。inferloop 把多阶段放进同一个进程：阶段之间的数据留在设备上，由同一个调度器统一安排。

## 22.1 Pipeline IR

provider 用 `infer_ir::Pipeline` 描述多阶段模型：

```rust
pub struct Pipeline { stages: Box<[Stage]>, links: Box<[Link]> }   // stages 按拓扑序
pub struct Stage { id: StageId, kind: StageKind, model: ModelIr }
pub enum StageKind {
    Autoregressive,                     // 分页 KV，prompt prefill 后逐 token / 逐帧 decode
    Streaming { carried_bytes: u64 },   // 因果、固定大小的携带状态，只输出已定稿的部分
}
pub struct Link { from: (StageId, Tap), to: StageId, capacity_rows: usize }
pub enum Tap { TokenEmbedding, Hidden { layer: usize }, Frames { groups: usize } }
```

`ModelProvider::pipeline` 默认返回只含一个 `Autoregressive` 阶段的流水线，所以普通 provider 不需要任何改动。编码器（音频塔、视觉塔）不单独成阶段，属于 thinker 的 prompt prefill；“边说边编码”由预填请求加前缀复用实现。

| 层 | 职责 |
|---|---|
| provider | 导入各阶段配置；声明流水线、各阶段图、权重前缀与链路 |
| `model/recipes` | 音频塔、talker 单步（含 code predictor）、code2wav 流式步的纯 IR 配方 |
| `model/input` | log-mel、音频占位符数量与位置；talker 输入计划（每行来自 thinker 的 hidden、embedding 或特殊 token） |
| compiler | 每个阶段图单独降级 |
| state | 每个阶段 lane 有逻辑状态；一个前缀条目可以包含多个阶段的状态，整体淘汰 |
| scheduler | 跨程序按截止时间排序：语音阶段的截止时间来自播放时钟，链路满或空时延后 |
| runtime | 一个请求对应一个流水线实例；各阶段 lane 的准入一次全部预留（避免部分准入后死锁）；取消向所有 lane 扇出 |
| backend | 绑定多个 program；链路是设备上按 credit 管理的环形缓冲 |
| `infer-realtime` | 会话状态机、VAD、预填策略、打断与截断、对话记录；不依赖 HTTP 与后端 |
| frontdoor | `/v1/omni/sessions` 与 chat completions 的 `input_audio` |

## 22.2 全双工会话接口

`GET /v1/omni/sessions` 升级为 WebSocket，一条连接就是一个会话：

- **音频走二进制帧。** 上行 16 kHz 单声道 PCM16（与音频塔一致，无需重采样）；下行 24 kHz PCM16，帧头 8 字节（回复编号 `u32` + 帧序号 `u32`），客户端凭回复编号丢弃过期音频。
- **控制走文本帧**，事件是 typed enum。客户端：`session.configure`、`input.commit`、`input.text`、`response.cancel`、`playback.position`；服务端：`session.ready`、`speech.started`、`speech.stopped`、`response.started`、`transcript.delta`、`response.done`、`error`。

```text
Listening ──(VAD 检测到说话结束或客户端 commit)──► Responding ──(response.done)──► Listening
    ▲                                                   │
    └────────────(VAD 检测到开始说话：打断)── Interrupted ◄┘
```

- **监听**：音频进入缓冲，每收满一个窗口发一个 `Extend` 请求预填，回复时只需计算尾部。
- **打断**：取消请求并扇出到所有阶段；talker 每帧恰好消费一个文本 token，所以客户端报告的播放位置能确定地映射到文本位置，对话记录按此截断，下一轮按截断后的记录重算，前缀复用接住截断点之前的部分。
- **VAD**：能量阈值加挂起时长；关闭 `turn_detection` 时由客户端提交。

验收要点：任意切块方式下流式输出等于整段解码；取消与失败时所有 lane 全部回收；纯文本模型在引入多 program 后不回退。Metal 上新算子显式 Unsupported。
