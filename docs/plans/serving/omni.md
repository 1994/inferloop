# Omni 模型与全双工语音接口方案

状态：方案，未实施。源码基点 `81570854`，日期 2026 年 12 月 10 日。验证模型为 Qwen3-Omni-30B-A3B-Instruct（目前最小的开源 Qwen3-Omni）。排期见[路线图](../README.md) OM。

## 目标

把 omni 模型作为引擎的一等能力接入，不另起一套 omni 引擎，最终对外提供全双工语音会话接口。

1. **平台能力，不是 omni 特例。** 多阶段模型（thinker → talker → 声码器）用通用的阶段流水线描述。provider 声明阶段和连接，compiler、state、scheduler、runtime、backend 各按现有职责处理。单阶段模型的执行路径保持不变，并用测量证明。
2. **流式到底。** 用户还在说话时，音频就逐窗编码并预填进 thinker；回复的文本一出来，talker 隔一个 token 就跟上；声码器逐帧增量解码，流式输出与整段解码的结果一致。
3. **全双工，独立接口。** omni 有自己的会话接口（[4.7](#47-全双工会话接口)），不塞进 chat completions，也不受 OpenAI Realtime 协议约束：一条 WebSocket 会话上同时收发音频；支持服务端语音活动检测（VAD）、打断（barge-in）、按实际播放位置截断回复，并保留对话状态。
4. **性能可证。** 对外的性能口径是“用户提交 → 首个 PCM 帧”的延迟、实时率（RTF）和实时会话并发数；在同一台机器上与 vllm-omni 对比（见[风险](#风险与未决项)）。

非目标：首期不做用户语音的转写事件、不做视频里的音频（`use_audio_in_video`）、不做多卡阶段放置，也不在 Mac 上跑完整模型（Metal 只用随机小模型验证算子与接线）。OpenAI Realtime 兼容层不在首期范围，需要时作为独立接口之上的适配器加入。

## 1. 验证模型与资产

| 资产 | 位置（45） | 用途 |
|---|---|---|
| `cybermotaz/Qwen3-Omni-30B-A3B-Instruct-NVFP4` | `~/models/Qwen3-Omni-30B-A3B-Instruct-NVFP4` | 实际运行。thinker 用 modelopt NVFP4（group 16；音频塔、`lm_head` 与路由门控不量化），约 20.4 GB；talker 6.65 GB 与 code2wav 0.43 GB 保持 BF16。按 `thinker/`、`talker/`、`code2wav/` 分目录存放 |
| `Qwen/Qwen3-Omni-30B-A3B-Instruct` 分片 1、13–15 | `~/models/Qwen3-Omni-30B-A3B-Instruct` | 组件级 BF16 参考：音频塔、视觉塔、talker、code2wav 各自用 HF 在 GPU 上单独运行。完整 BF16 共 70 GB，放不进 32 GB 显存，也放不进 62 GB 内存 |
| `tiny-random/qwen3-omni` | `~/models/qwen3-omni-tiny-random` | 全链路逐值对照。结构与真实模型一致，参数为随机值，HF 可在 CPU 上用 FP32 跑通全部阶段；Metal 也用它验证 |

HF 参考使用 45 上的 `~/venvs/vllm-nightly`（transformers 5.24.1，自带 `qwen3_omni_moe`）。模型、日志和生成的参考数据都不进仓库。

32 GB 显存预算：权重约 27.5 GB，CUDA 上下文和工作区约 1 GB，剩下约 3 GB 给 KV。thinker 的 KV 为 48 层 × 4 个 KV 头 × 128 × 2 × 2 B，约 96 KiB/token；talker 约 20 KiB/token。所以单卡能放的是“少量会话、每个会话上万 token 的上下文”。把 talker 专家量化成 FP8（可省约 3 GB）属于数值契约变更，需要单独决定，首期不做。

## 2. 模型数据流（以 HF 参考实现为准）

```text
PCM 16 kHz → log-mel(128, hop 160) ─┐
图像/视频 → patch ──────────────────┤
                                    ▼
  音频塔 AuT：每 100 帧 mel 独立做 3 层 stride-2 conv（每秒 13 个 token），
  32 层 Transformer，在 800 帧（8 s，104 个 token）的窗口内双向注意力
                                    ▼
  thinker：qwen3_moe，48 层，hidden 2048，128 选 8 个专家，交错 mRoPE [24,20,20]，
  视觉 deepstack 注入第 8/16/24 层 ──► 文本 token
       │ 第 0 层 embedding（每个 token）     │ 第 24 层 hidden（只取 user 段的多模态位置）
       ▼                                    ▼
  talker：qwen3_moe，20 层，hidden 1024，128 选 6 个专家 + 共享专家，codec 词表 3072
       │ 每帧：码本 0 由 talker 采样；
       │ code predictor（5 层 dense）再自回归 15 步，得到其余 15 个码本
       ▼ 16 码本/帧，12.5 帧/s
  code2wav：8 层滑窗(72)因果 Transformer → 因果转置卷积上采样 ×4 → 4 级 SnakeBeta 卷积解码 ×480
       ▼ 24 kHz PCM（每帧 1920 个采样点）
```

有四个事实决定了下面的设计：

- **talker 解码时只消费 thinker 的 token embedding。** 第 `t` 个 talker 步消费第 `t` 个生成文本 token 的 `text_projection(embed)`（`trailing_text_hidden`），文本用完后改用 `tts_pad`。所以 talker 可以与 thinker 逐 token 流水推进，滞后一个 token 即可。第 24 层 hidden 只在 prefill 时用于 user 段的多模态位置。
- **code predictor 是帧内循环。** 每帧从零开始一条最长 17 个位置的微型序列（talker 末层 hidden、码本 0 的 embedding，然后 14 步），每一步用各自的 embedding 表和 head，帧结束就丢弃 KV。它在结构上和固定深度、全部接受的推测草稿链一样。
- **音频塔按窗口局部计算。** 卷积按 1 s 分块独立进行，注意力只在 8 s 窗口内。窗口一旦收满 800 帧，它的输出就不会再变，可以提前编码并预填。
- **code2wav 完全因果。** 卷积只做左填充；转置卷积裁掉的尾部样本等后续帧到来后再补齐；注意力是滑窗因果的。只要保留卷积尾巴、滑窗 KV 和转置卷积的重叠样本，增量解码就与整段解码在数学上等价。HF 的 `chunked_decode`（左上下文 25 帧，块长 300 帧）在块边界处只是近似。

## 3. 为什么放进引擎

vLLM 和 SGLang 的内核围绕“单个自回归模型、token 进 token 出、一套 paged KV、一个调度循环”构建，omni 拆出去做成每阶段一个 engine，用进程间连接串起来。这样做的代价是：阶段之间的 hidden 要序列化和跨进程搬运；各阶段各自调度，互相看不到对方，无法按播放截止时间统一安排；流式和打断要靠外部胶水在多个 engine 之间同步状态。

本引擎是单进程、无 GIL 的，provider、compiler、state、scheduler、runtime、backend 的边界已经分开，多阶段需要的每一项能力都有确定的归属层（[第 4.2 节](#42-各层职责)）。阶段之间的数据留在设备上，由同一个调度器按截止时间统一调度。这是拆分方案在结构上做不到的。

## 4. 设计

### 4.1 阶段流水线（Pipeline）

在 `infer-ir` 增加流水线描述，由 provider 生成：

```rust
/// A model executed as several programs joined by device-resident streams.
pub struct Pipeline {
    stages: Box<[Stage]>,   // 拓扑序；stages[0] 是接收请求输入的阶段
    links: Box<[Link]>,
}
pub struct Stage {
    id: StageId,
    kind: StageKind,
    model: ModelIr,        // 本阶段的几何、精度与权重前缀
}
pub enum StageKind {
    /// Paged KV, prompt prefill then one-token (or one-frame) decode steps.
    Autoregressive,
    /// Causal, fixed-size carried state; consumes appended rows, emits only finalized output.
    Streaming { carried_bytes: u64 },
}
pub struct Link {
    from: (StageId, Tap),
    to: StageId,
    capacity_rows: usize,  // 设备环形缓冲的容量；满了就让生产者延后
}
pub enum Tap {
    TokenEmbedding,                 // 已提交 token 的第 0 层 embedding 行
    Hidden { layer: usize },        // 指定层的 hidden 行；只取输入计划选中的位置
    Frames { groups: usize },       // 每帧若干码本
}
```

`ModelProvider` 增加 `pipeline(&self, model: &ModelIr) -> Result<Pipeline>` 和 `stage_graph(&self, stage: &Stage) -> Result<DataflowGraph>`。默认的 `pipeline` 返回只含一个 `Autoregressive` 阶段、图取自现有 `graph()` 的流水线，所以现有 provider 一行都不用改。

**编码器不单独成阶段。** 音频塔和视觉塔属于 thinker 的 prompt prefill（沿用现有 `MediaPlan` 路径）。“边说边编码”由预填请求（[4.6](#46-会话预填与多轮复用)）加 prefix 复用实现：每次预填只编码新收满的窗口。单独成阶段不会带来额外收益，反而多一次跨阶段搬运和一套调度。改变的是编码器的定义方式：音频塔由 provider 以 `DataflowGraph` 给出，经 compiler 降级执行，不再在每个 backend 里手写一套塔。

**code predictor 不单独成阶段。** 它没有跨帧状态，拆出去每帧要多 15 次调度往返。它属于 talker 的单步图（[4.4](#44-talker-单步图)）。

### 4.2 各层职责

| 层 | 新增职责 | 不做的事 |
|---|---|---|
| provider（`model/package/providers/qwen/omni*`） | 导入三份配置；声明流水线、各阶段图、权重前缀和链路；兼容官方单包（`thinker.`/`talker.`/`code2wav.` 前缀）和分目录包两种布局 | 不碰调度和设备 |
| `model/recipes` | 音频塔、talker 单步（含 code predictor 展开）、code2wav 流式步的纯 IR 配方 | 不依赖 compiler 与 backend |
| `model/input` | log-mel（Whisper 语义）；音频占位符数量（`_get_feat_extract_output_lengths`）；音频的 mRoPE 位置；**talker 输入计划**：根据 thinker prompt 的角色与多模态掩码，算出 talker prompt 每一行的来源（第 24 层 hidden、embedding 或 codec 特殊 token） | 不加载权重 |
| `service/media` | WAV/PCM 解码与重采样到 16 kHz；PCM16 编码输出 | 不做模型相关预处理 |
| compiler | 每个阶段图单独降级；新算子：conv1d（因果、空洞、分组）、转置 conv1d、conv2d stride 2、SnakeBeta、LayerNorm、帧内采样 | 不认识 omni |
| state | 每个阶段 lane 各有逻辑状态；流式阶段持有固定大小的携带状态；**一个 prefix 条目可以包含多个阶段的状态**，按条目整体淘汰 | 不管物理内存 |
| scheduler | 按 program 分组打包（已有）；跨程序按截止时间排序（EDF）：语音阶段的截止时间来自播放时钟，文本请求沿用 TPOT SLO；链路满或空时延后 | 不认识模型名 |
| runtime | 一个请求对应一条流水线实例；各阶段 lane 的准入一次全部预留（不会部分准入后死锁）；取消向所有 lane 扇出；终止阶段完成时请求才完成 | 不从 `ModelIr` 重建拓扑 |
| backend | 绑定多个 program；链路是设备上的环形缓冲，按 credit 管理；流式阶段的携带状态由 backend 分配 | 不含模型特有分支 |
| 服务层（新 crate `infer-realtime`） | 会话状态机、VAD、预填策略、打断与截断、对话记录 | 不依赖 HTTP 与 backend |
| frontdoor | omni 会话接口 `/v1/omni/sessions`（WebSocket，二进制音频帧加 typed 控制事件）；chat completions 只增加 `input_audio`（音频理解、文本输出） | 不含会话策略 |

### 4.3 请求与链路

一个语音请求在准入时为每个阶段建立一条 lane：thinker 一份 paged KV，talker 一份 paged KV，code2wav 一份携带状态。准入报价是三者之和加上链路缓冲；三者任何一个预留失败，全部回滚。

各条链路的数据都不出设备：

- thinker 每提交一个 token，其第 0 层 embedding 行写入 thinker→talker 链路。prefill 时，输入计划选中的多模态位置把第 24 层 hidden 也写入链路。
- talker 每步读取一行，写出一帧（16 个码本）到 talker→code2wav 链路。
- code2wav 每步读取 `k` 帧，产出 PCM，经现有的输出交付路径（带 credit）送到 frontdoor。

链路满时，生产者以 `DeferReason::LinkCapacity` 延后；链路空时，消费者不进入就绪集合。runtime 只传递计数和 handle，不搬运数据。

单阶段流水线不建立链路，runtime 和 scheduler 走现有路径。纯文本请求的 TTFT/TPOT 要在 Qwen3.5-2B 和 Qwen4-35B-A3B 上做 A/B 对比，证明不回退。

### 4.4 talker 单步图

一个 talker 解码步就是一张图，按 batch 档位 capture：

1. 输入：上一帧 16 个码本 embedding 之和，加上本步的文本行（链路中的 `text_projection(embed)`，没有文本时用 `tts_pad`）；
2. talker 20 层，`codec_head`，在设备上采样码本 0（temperature 0.9、top-k 50、repetition penalty 1.05，屏蔽词表末尾 1024 个特殊 token 中除 EOS 以外的部分）；
3. code predictor 展开 15 步：每步有自己的 embedding 表和 head，KV 是步内 scratch（17 个位置），不经过 state 管理；采样用 top-k 50、top-p 0.8；
4. 输出 16 个码本，并直接算出下一步要用的 embedding 和。

采样复用 `infer-sampling`，种子按请求加帧号确定，同一请求可以完整重放。贪心模式下要与 HF 逐码本一致，这是 tiny-random 对照的验收口径。

### 4.5 code2wav 流式步

携带状态包括：8 层滑窗 KV（72 帧 × 1024 × 2，BF16）、每个因果卷积的左尾巴、每个转置卷积尚未补齐的尾部样本。每步消费 `k` 帧，输出已经确定的 `k × 1920` 个样本。验收契约是：对同一组码本，任意切块方式的流式输出拼接后等于一次性整段解码（在声明的 BF16 容差内）。`k` 取多少由首包延迟和吞吐共同决定，在加载时测量，不做成配置项。

### 4.6 会话预填与多轮复用

现状：带媒体的请求完全不做 prefix 复用（`runtime/src/pipeline/scheduling/resources.rs` 的 `reuse_prefix` 遇到 `record.media.is_some()` 直接返回）。不会错误命中，但只要对话历史里有一段音频，每一轮都要从头重算。

改动有两项：

1. **媒体感知的 prefix 身份。** 每个媒体项的内容摘要并入 token 指纹（占位符位置携带摘要），prefix 索引按“token + 媒体摘要”匹配。同长度的不同音频不能命中，测试先写这一条。
2. **`Workload::Extend`。** 只做 prefill，到末尾发布 prefix，不读出、不采样。服务层在用户说话期间，每收满一个 8 s 窗口就发一个 Extend 请求，请求内容是截至该窗口的完整对话记录。prefix 复用让每次只计算新窗口。用户一提交，只剩不足 8 s 的尾部音频和模板后缀需要编码和预填。

这与 agentic 方案的原则一致：语义无状态（对话记录是唯一事实来源，任何一轮都能完整重算），实现有状态（KV 只是缓存）。语音请求的 prefix 条目同时包含 thinker 和 talker 两个阶段的状态，按条目整体淘汰。原因是 talker prefill 需要 thinker 第 24 层的 hidden，而 thinker 命中缓存时不会重新算出这些 hidden。只剩 thinker 状态的半个条目没有用处。所以 Extend 在流水线模型上同时预填 talker 的 user 段：talker prompt 只包含各轮 user 段加上本轮的 assistant 前导，system 和历史 assistant 回复都不进入 talker，因此 talker 的 prefix 只随 user 内容增长。

#### OM2 实现要点

- **身份键。** `MediaPlan` 在构造时生成与 prompt 等长的 `identity`：文本位置就是 token id；媒体位置是 `2^31 | (mix(种子, 段内偏移) & (2^31-1))`，种子由媒体项的 `content_digest` 导出。构造时拒绝 ≥ 2^31 的 token id，所以身份键不会与真实 token 混淆。runtime 的 prefix 查找、anchor、prefix flight，以及后端的 history 和快照键，对媒体请求一律使用 `identity`。媒体之前的文本前缀仍与纯文本请求共享。
- **后端续算。** 媒体序列的 `history` 存身份键。`run_media` 可以从任意复用位置继续，只编码与未计算区间重叠的媒体项；`reusable_prefix` 不再排除媒体请求，分块快照和结束快照都按身份键发布。
- **分段音频。** Whisper 的 log-mel 对整段取 `max - 8` 截断，STFT 边界帧也依赖整段，所以同一段话变长后，前面的特征会变，不能拿来复用。会话层因此把用户语音表示为分段音频：一个音频项（一个 span）由若干段组成，每段单独算 log-mel。除最后一段外，每段都是 800 帧（8 s），正好对齐编码塔的注意力窗口，token 数可以逐段相加。段 s 的身份种子是 `H(种子_{s-1}, 段摘要)`，话变长时前面各段的键不变。这就是“对话记录是唯一事实来源”的精确含义：重算时按同样方式分段，结果完全一致。chat completions 的 `input_audio` 只有一段。
- **`Workload::Extend`。** 只做 prefill，完成时以 `FinishedState::PublishPrefix` 结束，发布到 prompt 末尾的快照，不读出也不采样。
- **拆分。** OM2a：身份键、续算、带媒体的多轮复用。OM2b：分段音频和 `Workload::Extend`。

### 4.7 全双工会话接口

omni 使用独立接口 `GET /v1/omni/sessions`（升级为 WebSocket）。一条连接就是一个会话，两个方向同时收发：

- **音频走二进制帧。** 上行是 16 kHz 单声道 PCM16，与音频塔的输入采样率一致，服务端无需重采样；下行是 24 kHz 单声道 PCM16，即 code2wav 的原生采样率。下行帧带 8 字节头：回复编号 `u32` 加帧序号 `u32`。客户端收到取消或新回复后，凭回复编号丢弃过期音频，不必等服务端排空。不用 JSON 里的 base64：省掉约 33% 的带宽和每帧的编解码。
- **控制走文本帧**，事件都是 typed serde enum，遵守 frontdoor 禁用 `json!` 的规则：
  - 客户端：`session.configure`（音色、VAD 参数、生成参数、`turn_detection` 开关）、`input.commit`（关闭 VAD 时由客户端提交一轮）、`input.text`（文字输入）、`response.cancel`、`playback.position`（已播放到的毫秒数，用于截断）；
  - 服务端：`session.ready`、`speech.started`、`speech.stopped`、`response.started`、`transcript.delta`（回复的文字）、`response.done`（附结束原因）、`error`。

事件集合以这条接口的实际消费者为准，不照搬 Realtime 的完整事件树。有客户需要 OpenAI Realtime 兼容时，在同一个会话核心上加一个适配器，会话语义不重复实现。

会话核心在 `infer-realtime`，与 HTTP 解耦，可以不经网络直接测试。它的状态机：

```text
Listening ──(VAD 检测到说话结束或客户端 commit)──► Responding ──(response.done)──► Listening
    ▲                                                   │
    └──────(VAD 检测到开始说话：打断)── Interrupted ◄─────┘
```

- **监听**：音频追加进缓冲；每收满一个窗口就发一个 Extend 请求。
- **回复**：发一个带音频输出的 Generate 请求，文本和音频增量交错推送。
- **打断**：取消请求，取消会扇出到三个阶段；客户端用 `playback.position` 报告实际播放到的位置。talker 每帧恰好消费一个文本 token，所以“播放到第 `f` 帧”能确定地映射到“说到第 `f − 前导长度` 个文本 token”。对话记录按这个位置截断，下一轮按截断后的记录重算，prefix 复用会接住截断点之前的部分。
- **VAD**：首期用能量阈值加挂起时长；`turn_detection` 关闭时由客户端负责提交。语义 VAD 留到有实测需求时再做。

### 4.8 输出交付

thinker lane 的文本 token 沿用现有交付路径。code2wav lane 产出 `WorkloadOutput::Audio`（PCM 采样，附 credit），经同一套背压送到 frontdoor 编码。慢读者只会让自己的链路缓冲变满、自己的阶段延后，不影响其他请求。

### 4.9 编码器：前端走描述符，主体走图

编码器分成三段：前端把媒体特征下采样成行，主体是若干 Transformer 层，输出头把行投影到 thinker 的宽度。

- **前端走描述符。** 卷积下采样前端会同时在频率和时间方向收缩，改变行数，不是逐行运算，没法用“每个 token 一次调用”的图表达。它的描述（`ConvStem`）放在 `infer-ir`，provider 声明、各 backend 读取：各层的输入输出通道、kernel、stride、padding，激活函数，分块帧数，以及可选的正弦位置编码和展平后的投影宽度。每个 backend 实现一次（im2col 加 GEMM 加激活）。这与 attention 用通用描述符、不用图的做法一致。Whisper 系、Qwen2-Audio、AuT 的前端都落在这个描述里。分块规则：每 `chunk_frames` 帧独立卷积；当总帧数不少于一个块时，尾块补零到整块，与 HF 处理单条音频的行为一致。
- **主体和输出头走图。** provider 给出 `DataflowGraph`，节点都是逐行运算，注意力为 `bidirectional: true`。每个注意力窗口（AuT 为 800 帧，即 104 个 token）作为一条序列做变长打包，块对角注意力就是序列内的完整双向注意力。新增三个通用算子：带 bias 的 LayerNorm、erf GELU、Bias（行加常量向量）。
- **CUDA 执行。** 一个无 KV 状态的“编码器图程序”，复用现有 kernel 契约：Linear 加 Bias 走 `dense_bias`（cuBLASLt），LayerNorm 和 GELU 走视觉契约里的 kernel，注意力走编码器契约的变长双向 FlashAttention（head_dim 64/256/512）。首版逐节点发射；是否 capture 成 CUDA graph 由测量决定。
- **输出。** 得到 `[tokens, thinker_hidden]` 的行，沿用 `MediaPlan` 路径放到占位符位置。
- **迁移。** 现有三个手写编码器（EmbeddingGemma 文本编码器、Gemma 视觉塔、Qwen3-VL 视觉塔）按 OM-V 迁到同一个程序上，迁完删除手写版本。

## 5. 自审：否决与推迟的方案

| 方案 | 结论 | 理由 |
|---|---|---|
| 每个阶段一个独立 engine，用 IPC 连接（vllm-omni 的做法） | 否决 | hidden 要跨进程搬运；各阶段调度互不知情，无法统一按截止时间调度；打断和流式要外部胶水同步 |
| 在 backend 里把 talker 硬编码成类似推测解码的组合步 | 否决 | 每个 backend 都要重复实现，模型细节下沉到 backend |
| thinker 与 talker 融成一张图 | 否决 | 两者 batch 成员和节奏不同：talker 按 12.5 Hz 的播放节奏走，thinker 尽快生成；KV 也是两套 |
| 编码器或 code predictor 单独成阶段 | 否决 | 见 4.1 |
| 视觉塔保留在 backend 专用程序 | 过渡期保留 | 音频塔首先走图降级路径；视觉塔迁移单列为 OM-V。触发条件是 OM1 证明图降级的编码器性能不低于手写塔；在此之前，两套机制并存是已知的技术债 |
| 阶段分到不同 CUDA stream 并行执行 | 推迟 | 首期由一个调度器串行发射。触发条件：profile 显示设备在 talker 或 code2wav 小核之间有可观的空闲，或者语音截止时间错过率不达标 |
| 服务端语音转写 | 推迟 | 需要额外跑一次 thinker；有客户需求再做 |
| 全双工接口采用 OpenAI Realtime 协议 | 否决作为主接口 | Realtime 用 JSON 里的 base64 传音频，事件树为它自己的产品形态设计；omni 接口按全双工的实际需要设计（二进制帧、带回复编号的下行帧、按播放位置截断）。兼容层可以作为适配器后加 |
| 音频输出走 chat completions SSE | 否决 | 语音回复属于会话接口；chat completions 只承担音频理解（音频进、文本出） |
| 音频塔在 CUDA backend 里手写（与现有三个编码器一样） | 否决 | 每个新编码器都要在每个 backend 各写一遍；改为补齐通用图编码器执行器（OM1b），音频塔只是 provider 的一份配方 |
| 卷积前端也写成图 | 否决 | 需要引入改变行数的序列算子，并让图的语义从“每个 token 一次调用”扩展到二维特征图，代价远大于一个通用前端描述符；见 4.9 |
| 打断时保留状态到截断点（取消但发布 prefix） | 推迟 | 首期重算被打断的回复尾部，只有几百个 token。触发条件：实测打断后下一轮的 TTFT 主要耗在这次重算上 |
| talker 专家量化到 FP8 | 推迟 | 属于数值契约变更，需要用户决定 |

## 6. 分阶段与验收

每一步一个 PR，PR 描述里附性能影响和证据。

| 编号 | 内容 | 验收 |
|---|---|---|
| OM0 | provider 与包布局：`Qwen3OmniMoeForConditionalGeneration` 导入；thinker 走 qwen3_moe 加交错 mRoPE 加 Qwen3-VL 视觉塔（deepstack 第 8/16/24 层）；兼容分目录 NVFP4 包；文本和图像输入、文本输出 | tiny-random 的 thinker logits 与 HF FP32 逐值对照；NVFP4 真实模型文本问答和看图问答正确；纯文本模型不回退 |
| OM1a | 音频输入准备：log-mel（Whisper 语义，CPU）、音频占位符数量、音频的 mRoPE 位置（与文本相同的一维位置）、WAV/PCM 解码 | log-mel 与 HF `WhisperFeatureExtractor` 逐值对照（固定参考数据入库）；占位符数量与 HF 处理器一致 |
| OM1b | 通用编码器（CUDA，见 4.9）：IR 增加 LayerNorm（带 bias）、erf GELU、Bias 与 `DataflowGraph::input`；无 KV 的编码器图程序（变长序列打包，序列内完整双向注意力）；`ConvStem` 前端描述符及其 CUDA 实现 | 每个新算子对照 `reference-ops` 标量参考（含尾部和空序列）；一个合成的小编码器图与 CPU 参考逐值一致 |
| OM1c | 音频塔配方（`model/recipes`）接入 thinker 的媒体 prefill；chat completions 支持 `input_audio` | 音频塔与 HF 对照（tiny-random 用 FP32，真实模型用 BF16 组件）；若干 LibriSpeech 片段的 ASR 结果合理；记录编码器耗时 |
| OM2 | 媒体感知 prefix 身份与 `Workload::Extend` | 同长度不同音频不命中（测试先失败再修复）；带音频的多轮对话复用 prefix；Extend 之后的提交只计算尾部 |
| OM3 | `Pipeline` IR、多 program runtime/scheduler/state、链路；talker 单步图（含 code predictor） | tiny-random 贪心模式下码本序列与 HF 一致；取消和失败时三个 lane 全部回收；2B 和 35B-A3B 纯文本 A/B 不回退 |
| OM4 | code2wav 流式阶段；`/v1/omni/sessions` 先交付按轮次的语音回复（客户端提交、服务端流式回音频） | 任意切块方式下流式输出等于整段解码；真实模型的语音可懂（用本引擎的 thinker 做 ASR 回读）；测量首包延迟和 RTF |
| OM5 | 全双工：服务端 VAD、说话期间的 Extend 预填、打断与按播放位置截断 | 脚本化的双工客户端：说话 → 收到语音回复；打断后音频在规定时间内停止；截断后下一轮上下文正确；测量 N 个并发会话下的实时率 |
| OM6 | 性能：talker 和 code2wav 跨会话合批、按 batch 档位 capture、EDF 参数（由测量推导）、与 vllm-omni 同机对比 | 每个 case 单独报告；不能用总体加速掩盖某个负载变慢 |
| OM-V | 视觉塔迁到 OM1b 的图编码器执行器并删除手写塔 | Qwen3-VL-2B 视觉编码耗时不回退，输出一致 |

性能目标（待 OM4/OM6 实测确认）：单会话下，“提交 → 首个 PCM 帧”的引擎侧 P50 ≤ 150 ms，RTF ≤ 0.1；在 5090 上尽量提高实时会话并发数（目标 ≥ 16）。

Metal：新算子在 kernel-api 中声明覆盖情况，Metal 未实现的返回明确的 Unsupported；只用 tiny-random 验证接线。完整模型放不进 16 GB 的 Mac。

## 风险与未决项

- **显存很紧**：只留约 3 GB 给 KV，长会话的数量有限。准入报价必须覆盖三个 lane 和链路缓冲，不能超发。
- **社区量化的质量**：thinker 的 NVFP4 来自第三方。OM0 要用同一组问题对照官方 BF16 的组件输出和公开基准成绩，偏差明显就换包或另行决定。
- **vllm-omni 基线能否在 sm_120 上跑 NVFP4 未知**：跑不了就改为组件级对比（编码器、talker 每帧、code2wav），并如实说明。
- **采样语义**：talker 的重复惩罚作用在 codec 历史上，code predictor 的采样参数与 talker 不同，都要逐项对齐 HF；对齐前不报告质量结论。
- **说话期间逐窗预填的特征与整段处理不完全一致**：log-mel 的动态范围按整段音频的最大值截断（最大值减 8 个数量级），后面更响的音频会抬高截断线，改变前面窗口里比峰值低 80 dB 以上的频点。OM5 要在两种做法里选一种并测量影响：接受这点差异（这些频点基本是静音），或者改为按窗口固定截断线。
- **对话记录中的说话人和音色**：`speaker_id`（chelsie/ethan/aiden）是 talker prompt 的一部分，换音色会使 talker 的 prefix 失效，但不影响 thinker 的 prefix。
