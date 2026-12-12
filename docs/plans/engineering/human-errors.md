# 面向人的错误报告

状态：**H0 已完成（#441）；H1–H4 一次实现（2026-12-11 决定：独立 crate、英文报告、一个 PR 做完）**。起因：H200 上加载 Qwen3.8-27B FP8 在权重绑定阶段失败，启动日志只有几条
warning 就退出，必须读代码才能定位原因。

## 1. 事故还原：为什么看不懂

一次失败经过了四层，每层都丢掉一部分信息：

| 层 | 现在的行为 | 丢掉了什么 |
|---|---|---|
| 存储 `SafetensorsFile::bytes` | `Capacity: "raw tensor exceeds staging budget"` | 哪个 tensor、多大、上限多少 |
| 加载阶段 `LoadProgress::fail` | 把阶段名拼进字符串前缀 | 结构：阶段、对象、数值都成了一句话 |
| 调优子进程 `tuning_worker` | 子进程失败只记 `WARN "CUDA preparation failed; serving retains validated cache or conservative defaults"`，原因只剩 `exited with exit status: 1` | 失败的性质：确定性的模型/配置错误被说成"可以继续"，父进程再加载一遍 27B、再失败一次 |
| CLI `backend/cuda.rs::load` | 见 `ErrorCode::Capacity` 就当成显存不够：关掉 MTP、换 canonical attention 重载一遍，并 WARN "free device memory or lower --gpu-memory-utilization" | 失败的类别：host staging 超限与显存无关，重试白做，提示把人引向错误方向 |
| CLI `dispatch::run` | stderr 最后一行 `{"code":"Capacity","message":"..."}` | 这行 JSON 夹在 info/warn 日志后面，看起来不像致命错误；没有"该做什么" |

根因不只是文案：`infer_core::Error` 只有 `code + message`，上下文靠字符串拼接，没有一个地方能回答"这类失败对人意味着什么、
下一步做什么"。

更深一层：**决策和文案都建立在同一份贫乏的信息上**。`ErrorCode` 只有 7 个值，`Capacity` 同时表示"请求排队满了"
（HTTP 429）、"显存不够"和"host staging 超限"；于是重试、回退、提示、HTTP 状态码要么按 code 一刀切，要么去
`message.contains("out of memory")` / `contains("tileiras")` 里猜。猜错一次，人看到的就是一串互相矛盾的 warning。

## 1.1 系统化原则

1. **事实先于文案**：失败的类别和数值是类型化数据（`Fault`），文案是它的一个视图。决策（重试、回退、提示、状态码）
   和文案读同一份事实，不读 `message`。新增的 `message.contains` 判断由 `tools/check/policy.py` 拒绝，现有的只减不增（H3 清零）。
2. **穷尽匹配是维护机制**：`Fault` 不加 `#[non_exhaustive]`。`infer-explain` 的文案、CLI 的重试判断都对它穷尽 `match`，
   新增一种失败时，编译器列出每个必须表态的地方。
3. **横切，而不是侵入**（2026-12-11 用户要求："加在平台层，横向切入，不然每加一个逻辑都要改"）：
   - 上下文由平台对象自动提供：加载阶段（`Phase`、`LoadProgress`）、逐权重绑定循环、各后端加载入口进入一个
     *step*（TRACE 级 `tracing` span）。之后任何 `Error` 在创建时自动捕获当时正在运行的 step 链，报告读出
     "while"。新加的逻辑只要运行在平台的 step 里，就不用写任何错误处理代码。
   - 分类在边界上完成：驱动边界（cuTile、AOT）、存储平台（safetensors、包索引）、预算规划、工具预检。新增的
     kernel、模型 provider 或流程经过这些平台，自动得到类型化的 fault。
   - 出口唯一：CLI 失败、主线程 panic、调优子进程都经同一个渲染器。
   新增逻辑需要改动的只有一种情况：出现一种**新的失败类别**，此时在 `Fault` 加一个变体、在 `infer-explain`
   写一段文案，编译器列出其余必须表态的地方。
4. **一个出口**：进程级失败只经过一个渲染器；子进程只上报结构化错误，由父进程渲染，不各说各话。
5. **人读输出有回归测试**：每个 `Fault` 有 golden 报告测试；CLI 用坏掉的 fixture（缺 tensor、超限、非法参数）端到端断言报告内容。

## 2. 目标与非目标

目标：

- 进程因错误退出时，stderr 末尾一定有一个人能直接读懂的报告：**什么失败了、在做什么时失败、关键数值、可能原因、下一步**。
- 所有面向人的文案集中在 `crates/diagnostics` 下一处维护；新增一种已知失败时，编译器强制补上文案。
- 机器可读输出保留：报告之后仍有一行 JSON，字段兼容现有 `{"code","message"}`。
- 确定性失败（模型、配置、容量）只失败一次，不被调优子进程吞掉再重来。

非目标：

- 不迁移全部 ~4700 处 `Error::*` 构造。未迁移的错误走按 `ErrorCode` 的通用文案，按需逐步迁移。
- 不引入 `anyhow`/`eyre` 等第二套错误框架（AGENTS.md 明确禁止）。
- 不改变 HTTP 状态码映射；HTTP 部分只在 H4 收口为 wire DTO。

## 3. 设计

### 3.1 `infer_core::Error`：仍是唯一错误类型，加一个可选的结构化细节

```rust
pub struct Error {
    pub code: ErrorCode,
    pub message: String,
    detail: Option<Box<Detail>>,   // 只多一个指针
}

struct Detail {
    context: Vec<String>,          // 外层边界用 with_context 加的步骤
    fault: Option<Fault>,          // 已分类的失败
    trace: Option<SpanTrace>,      // 创建时正在运行的 step，读取或序列化时解析成文字
}
```

- `Error::new` / `Error::from_fault` 创建时调用 `SpanTrace::capture()`：不在任何 step 里、或进程没装 step layer 时
  不分配；在 step 里时分配一个 `Box`。step 的文字在 span 创建时格式化一次，错误被读出时 span 已经退出也仍可解析。
- `infer_core::enter_step(description)` 是平台对象进入 step 的唯一入口；`infer_core::step_layer()` 由进程装在
  subscriber 上（CLI 的 `logging::init`）。日志 layer 有自己的过滤器，TRACE 级的 step 默认不出现在日志里。
- `Error::from_fault(Fault)`：`code` 与 `message` 都由 fault 推出。不做成 `From` impl：第二个到 `Error` 的转换
  会让闭包与 async 块里的 `?` 推断失败。
- 序列化把 step 解析成 `detail.context` 文字，所以调优子进程的错误到父进程后 step 仍在；没有 detail 的错误保持
  原来的 `{"code","message"}`。
- 不再提供 `Result::context`：平台 step 取代了逐调用点的上下文；`with_context` 只留给少数外层边界（CLI 预算、
  打开设备、调优子进程）。

### 3.2 `Fault`：已知失败的类型化清单（在 `infer-core`）

放在 core，因为存储、后端、runtime、CLI 都要能构造它，而它们都不该依赖 diagnostics。每个变体只带人需要的事实，
且都有真实的产生点与消费方：

| 变体 | code | 产生点 | 消费方 |
|---|---|---|---|
| `HostStagingExceeded { tensor, bytes, limit }` | Capacity | safetensors / 包读取与 CUDA host 拷贝超限 | 报告；不触发显存重试 |
| `DeviceMemoryShort { what, needed, available }` | Capacity | CLI 显存预算（payload、权重后无状态空间）、MoE expert bank | 报告；保守重载 |
| `DeviceOutOfMemory { requested, driver }` | Capacity | cuTile 与 AOT 驱动边界按 `CUresult` 分类；分配时带上字节数 | 报告；保守重载 |
| `DeviceUnavailable { device, reason }` | Backend | CLI 打开设备 | 报告；调优子进程直接失败 |
| `ToolMissing { tool, found_at }` | Backend | `tileiras` 预检 | 报告给出可执行的 `export PATH=...` |
| `TensorMissing { tensor }` | InvalidInput | safetensors、包索引与锚点查找、权重绑定 | 报告；调优子进程直接失败 |

`Fault` 不加 `#[non_exhaustive]`；`code()`、`kind()`、`is_device_memory()` 与 `infer-explain` 都穷尽匹配。
没有消费方的候选（checkpoint 损坏、不支持的权重、非法参数、调优子进程崩溃）不收录：前三者的现有消息已带对象名，
等到出现真实事故再加；子进程崩溃只是一条 WARN，不需要类型。

两个转换边界负责分类，而不是 4700 个构造点：cuda-kernels 的 `backend_error` 与 cuda 的 `device_error` 按类型
`downcast`，引擎错误原样透传（不再被压平成字符串而丢掉 fault 与步骤），驱动 OOM 变成 `DeviceOutOfMemory`。

### 3.3 文案目录：`crates/diagnostics/explain`（新 crate `infer-explain`）

只依赖 `infer-core`，只做一件事：`Error → Report`。

```rust
pub struct Report {
    pub headline: String,          // 一句话：什么失败了
    pub context: Vec<String>,      // 在做什么时失败
    pub facts: Vec<(&'static str, String)>, // 关键数值，已转为人可读单位
    pub cause: String,             // 可能原因
    pub next: Vec<String>,         // 下一步，可以照着做
}
pub fn explain(error: &Error) -> Report;
impl Display for Report { /* 多行文本 */ }
```

- `explain` 对 `Fault` 做穷尽 `match`：新增变体却没写文案，编译失败。这就是"所有面向人的异常信息在一处维护"的落点。
- 没有 fault 的旧错误按 `ErrorCode` 给通用的原因和下一步（例如 `Invariant` → "这是 inferloop 的 bug，请带上下面的 JSON 报告"）。
- 字节数统一转成 GiB/MiB；`human_bytes` 从 CLI 挪到这里，CLI 日志复用。

为什么单独一个 crate：`infer-diagnose` 依赖 runtime，frontdoor 不能为了文案引入它；`infer-observe` 管运行期遥测记录，
不是展示层。若希望少一个 crate，可放进 `infer-observe` 的 `explain` 模块，接口不变（见第 6 节问题 1）。

### 3.4 出口：进程失败时的 stderr 契约

`dispatch::run` 失败时依次写：

```
error: weight model.language_model.embed_tokens.weight does not fit the host staging limit
  while: load /models/Qwen3.8-27B-FP8 › bind 851 backbone weights
  tensor: model.language_model.embed_tokens.weight
  size:   2.4 GiB
  limit:  2.0 GiB per weight copied through host memory
  cause:  this weight is copied to host memory before upload, and the copy is larger than the per-weight limit.
  next:   this is an inferloop limitation for this checkpoint; report it with the JSON line below.
{"code":"Capacity","message":"...","detail":{...}}
```

- 报告总是输出（交互终端、nohup 日志、CI 都需要人读）；JSON 固定是最后一行，脚本取最后一行解析。
  `crates/service/cli/tests/integration.rs` 改为解析最后一行。
- 报告用 `error:` 开头，和前面的 `INFO`/`WARN` 日志在视觉上区分；终端支持时加颜色，规则与现有 `with_ansi` 一致。

### 3.5 调优子进程：确定性失败直接失败

- 子进程（worker 模式）失败时只写 JSON 一行，不写人读报告；父进程逐行转发子进程 stderr，扣下能解析为 `Error`
  的那一行，由自己渲染一次。
- 子进程报告了**分类过且与显存无关**的 fault（缺 tensor、host staging、缺工具、设备不可用）：服务进程必然重遇，
  父进程直接以该错误失败，context 加上 "prepare CUDA tuning in an isolated process"，不再加载第二遍。
- 显存类 fault 可能只是调优测量本身的问题，未分类的错误无法判断；这两类与崩溃、超时一样保留回退，
  WARN 改为"CUDA tuning preparation did not finish; serving continues with the validated cache or conservative defaults"
  并带上原因。

### 3.6 panic

主线程 panic 在默认输出之后走同一个失败出口（`Invariant`，带位置与 payload）。worker 线程的 panic 可能被
`catch_unwind` 接住并恢复，因此只有结束进程的主线程 panic 才出报告。

## 4. 分步

| 步 | 内容 | 验收 |
|---|---|---|
| H0 | 修 H200 事故本身：连续 tensor 从 mmap 流式上传，不受 host staging 上限约束（#441） | 复现测试修复前失败、修复后通过 |
| H1 | `Detail`/`Fault`/平台 step（`enter_step` + `step_layer`）；`infer-explain`；CLI 出口契约；加载阶段、逐权重绑定与各后端加载入口是 step | 报告 golden；`Error` 尺寸断言；CLI 集成测试读最后一行 JSON |
| H2 | 调优子进程按 3.5 处理 | 探针子进程：类型化失败原样到达父进程且判定直接失败；超时、非零退出被隔离 |
| H3 | 3.2 表中的产生点；CUDA 重载由 `Fault::is_device_memory` 决定；`message.contains` 清零并由 `policy.py` 禁止；panic 经同一出口 | 每个 fault 的报告测试；CLI 对坏 checkpoint（改名一个 tensor）端到端断言报告与 JSON |
| H4 | HTTP 与原生 SSE 错误体为 `ErrorBody { code, message, kind }`，步骤与事实留在服务端 | 有 fault 时带 `kind`、无 detail；普通错误保持原形状 |

性能：只影响错误路径与 step 边界。`Error` 多一个指针；`Error::new` 多一次当前 span 的线程局部查询，不在 step 里时不分配。step 只放在平台边界（阶段、逐权重、加载入口），每个 step 创建时格式化一次描述；不放进逐 token、逐 kernel 的循环。

## 5. 自查与否决的方案

- **只改文案字符串**：H200 这次就能看懂，但下一次仍要读代码；文案散在 4700 处，无法维护。否决。
- **给 `ErrorCode` 加更多变体**：code 是 HTTP 状态与指标的稳定标签，细化它会改变 wire 契约，且承载不了数值。否决。
- **`Fault` 放在 diagnostics**：存储、后端要构造它，就会反向依赖 diagnostics，形成层次倒置。改为：事实（`Fault`）在 core，
  文案（`explain`）在 diagnostics。
- **逐调用点 `.context(...)`**：每加一段逻辑都要记得写，正是要避免的侵入式做法。改为平台对象进入 step，错误自动捕获。
- **自己维护 thread-local 步骤栈**：跨 `.await` 会错位，且与现有 `tracing` 重复。用 `tracing` span 加 `tracing-error` 的 `SpanTrace`。
- **用 `tracing::error!` 打印致命错误**：会被 `INFER_LOG` 过滤，且和 JSON 重复。致命报告不走日志过滤。
- **按是否 TTY 切换人读/JSON**：nohup 和 CI 日志也是人在读，H200 正是这种场景。否决，两种都输出。
- **context 用 `Vec<&'static str>`**：阶段描述里有数量与路径（"bind 851 backbone weights"），需要 `String`；只在错误路径分配。

## 6. 已决问题

1. `infer-explain` 独立 crate（2026-12-11 确认）：依赖只有 core，CLI 与 frontdoor 都能用。
2. 报告用英文，与现有日志一致；文案集中在 `explain`，以后需要多语言时只改这一处。
3. `Error::from_fault` 不做成 `From<Fault>`：第二个到 `Error` 的转换让闭包与 async 块里的 `?` 推断失败（CI 上
   CUDA 与 agentic 测试各一处），显式构造避免波及 workspace 的其它分支。
