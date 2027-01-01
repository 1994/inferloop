# 第 2 章 构建与运行

[English](../getting-started.md) | 简体中文

本章说明如何构建、启动和调试 inferloop。模型包格式见[模型加载与执行](models/execution.md)，完整检查与门禁见[质量门禁](engineering/quality-gates.md)。

## 2.1 构建

直接用 Cargo 构建时，feature 由调用方负责：

```sh
cargo build --locked --release -p infer-cli                    # macOS / Metal
cargo build --locked --release -p infer-cli --features cuda    # Linux / CUDA（Windows 为预览）
```

Linux CUDA 还需要 [CUDA 环境](../../crates/backend/cuda/README.md)。希望按本机平台自动选择后端并探测宿主环境时，使用仓库入口：

```sh
make check-env                       # 检查宿主编译器、CUDA Toolkit / CMake / Ninja(或 Make) / g++ / Python / macOS SDK 与可选项
make local-build                     # 构建本机 release CLI（多架构 CUDA 或 Metal，不依赖 Zig）
make local-build CUDA_ARCH=native    # Linux/CUDA 快速单架构构建（自动探测本机 SM，如 sm_90a）
make local-build CUDA_ARCH=sm_90a    # 显式指定目标 SM
make check-hopper                    # 编译并运行 sm_90a 的 attention 与投影核验
```

这两个入口由零依赖的 Rust 构建工具 [infer-build](../../tools/build/Cargo.toml) 驱动：在 Linux 上启用 CUDA（要求 CUDA Toolkit 12.4+、CMake 3.20+、Ninja 或 Make、宿主 C++ 编译器与 Python 3，Blackwell 与可选 `cuda-tile` 需要 CUDA 13.2+），自动探测 `CUDA_HOME`、`CUDA_NVCC`、`CONDA_PREFIX`、bindgen 所需的 C 标准头与 `LIBCLANG_PATH`（非标准路径只需指定 `CUDA_HOME=/path/to/cuda`，构建脚本会同步探测 `include/` 与 `targets/*/include/`）；直接调用 Cargo 时也可通过 `INFER_CUDA_ARCH=native cargo build --release -p infer-cli --features cuda` 启用单架构构建。需要生成跨发行版可移植二进制（固定 glibc 基线或 Linux `x86_64`→`aarch64` 交叉编译）时，使用 `make build TARGET=x86_64-unknown-linux-gnu.2.28 CUDA_ARCH=sm_90a` 联合 `cargo-zigbuild`。在 macOS 上使用 Metal 并通过 `xcrun` 校验 `SDKROOT`。Cargo 本身不会按运行时 GPU 自动启用 feature；`auto` 只在已编译且可用的 GPU 中选择，不回退到 CPU。没有 GPU 的协议、单元与数值参考检查由 `make test` 运行。跨平台打包见[构建与打包](engineering/build-and-packaging.md)。

### Windows（预览）

**尚未在 Windows GPU 上运行过任何模型，因此 Windows 上的 GPU 推理未经验证。** 托管 CI 只在 Windows 上编译 kernel 与后端，并运行不需要 GPU 的测试。

原生 Windows 只支持 `x86_64-pc-windows-msvc` 与 CUDA，不需要 WSL。构建需要 Visual Studio 2022 的 C++ 工具、CUDA Toolkit 12.4+、CMake、Ninja 与 Python 3。`nvcc` 在 Windows 上只接受 `cl.exe` 作宿主编译器，并从 `PATH` 查找它，因此在「x64 Native Tools Command Prompt」中运行仓库入口的等价命令：

```bat
cargo run --locked -p infer-build -- check-env
cargo run --locked -p infer-build -- build --cuda-arch native
target\release\infer.exe C:\models\Qwen3.5-2B
```

没有安装完整 Toolkit 时，`python tools/cuda/windows_toolkit.py <目录>` 下载固定版本的编译器与头文件，再把 `CUDA_PATH` 设为该目录。可执行文件静态链接 C 运行时，不需要 Visual C++ 可再发行组件。

运行限制：

- 显卡驱动须处于 WDDM 或 MCDM 模式。引擎依赖按 stream 排序的显存池，TCC 模式不提供，启动时明确报错。
- cuBLAS 从 `CUDA_PATH`、激活的 Python 环境或 `PATH` 查找，`pip install nvidia-cublas` 提供 Windows 版本。
- 不支持 CPU 放置与 NUMA、权重映射预读和 cuTile 源码构建。
- 调优缓存位于 `%LOCALAPPDATA%`；设置了 `XDG_CACHE_HOME` 时以它为准。

## 2.2 默认启动

```sh
infer /path/to/model
```

默认在 `127.0.0.1:8080` 启动 HTTP 服务，无需指定后端、子命令或配置文件。同名子命令优先解析为命令；模型目录若叫 `serve` 或 `doctor`，写成 `./serve` 或 `./doctor`。

零参数启动时，引擎按设备与模型推导默认值：

- 后端按已编译且可用的 CUDA → Metal 选择。
- 显存预算由设备容量、当前可用显存与利用率计算；Metal 使用设备建议的 working set。
- workspace 由已绑定模型图的编译结果确定，输入上限受模型上下文限制；提供物理 KV 池的后端同步逻辑页预算。
- CUDA 的投影 tile、attention 等由加载期自动调优选择；已验证的配置会自动启用低精度 attention 与 MTP 推测解码，显式 `--num-speculative-tokens 0` 关闭推测。

`--listen`、`--backend` 等参数可以覆盖默认选择；`--config` 显式提供 runtime 预算。自动参数保证按契约完成配置与容量校验，最优性能仍取决于目标硬件与实际负载，调优机制见 [CUDA 性能与调优](../performance/cuda-tuning.md)。

## 2.3 CLI

```sh
infer [options] <model_path>
infer [--backend auto|metal|cuda] <command> [options]
```

| 全局选项 | 默认值 | 说明 |
|---|---:|---|
| `--backend` | `auto` | 按 CUDA → Metal 选择，无可用 GPU 时报错 |
| `--device` | `0` | 所选后端可见设备的序号；CUDA 的可见集合受 `CUDA_VISIBLE_DEVICES` 约束 |
| `--gpu-memory-utilization` | 自动 | 引擎可使用的显存比例（含权重）；独立显卡默认用整张卡、只留设备预留；与主机共用内存的设备默认 0.9（Metal 按系统推荐值计） |
| `--num-gpu-blocks-override` | 自动 | 物理 KV block 数；仅 Metal，CUDA 会拒绝 |
| `--block-size` | 自动 | 每个 KV block / 逻辑页的 token 数 |
| `--max-num-batched-tokens` | 自动 | 单次 prefill 的最大 token 行数 |
| `--upload-staging-mib` | 自动 | 权重上传暂存上限，不计入驻留；仅 Metal，CUDA 会拒绝 |

加载模型的命令还接受 `--host-memory-mib`（写在命令名之后），用于覆盖主机内存预算。

常用命令：

```sh
# 检查包内权重绑定
infer inspect-package --package examples/qwen-hybrid-tiny --host-memory-mib 32768

# 执行请求文件
infer --backend metal run --package examples/qwen-hybrid-tiny \
  --requests examples/requests.json --config examples/runtime.json

# 对照 golden 验证数值
infer --backend metal --kv-cache-dtype f32 verify --package examples/qwen-hybrid-tiny \
  --golden examples/qwen-hybrid-tiny/golden.json --atol 0.000002 --rtol 0.00002

# 启动服务与诊断控制面
infer --backend metal serve --package examples/qwen-hybrid-tiny --listen 127.0.0.1:8080
infer --backend metal agent --package examples/qwen-hybrid-tiny --probe-memory-mib 4
```

请求格式见 [examples/requests.json](../../examples/requests.json)，调度与配额见 [examples/scheduling.json](../../examples/scheduling.json)，诊断会话见 [examples/agent.jsonl](../../examples/agent.jsonl)。`doctor` 输出后端目录与可用性。

## 2.4 原生 HTTP 接口

服务启动后提供原生接口；模型包含 `tokenizer.json` 时另外启用文本接口与 [OpenAI 兼容接口](serving/openai-api.md)。

| 路径 | 用途 |
|---|---|
| `GET /health` | ready、fault 与 pending release；引擎隔离时返回 503 |
| `GET /native/v1/runtime` | runtime 状态与生效配置 |
| `GET /native/v1/observability` | 指标、资源、session 与 trace 完整性 |
| `GET /native/v1/events` | 按 after / limit / request 游标查询事件 |
| `GET /native/v1/diagnostics` | 故障与准入证据 |
| `GET /native/v1/timeline` | Chrome Trace / Perfetto JSON |
| `GET /native/v1/traces/otlp` | OTLP JSON |
| `GET /native/v1/device/timelines` | 采样 step 的原始设备时间线：阶段区间、节点段、按原因拆分的 GPU 空闲时间与主机区间 |
| `POST /native/v1/requests` | CanonicalRequest → 完成结果 |
| `POST /native/v1/stream` | `token` / `finished` / `error` SSE |
| `POST /native/v1/text` | prompt / messages 与多种工作负载 |
| `DELETE /native/v1/requests/{id}` | 取消请求 |

设备时间线是所有设备时间视图的唯一数据源：后端按 dataflow 节点上报，运行时只保留最近采样 step 的原始记录（固定容量，被挤掉的条数单独计数），不内置特定监控系统的格式。Perfetto、OTLP 或看板都在这些记录之上各自转换。

请求体上限 2 MiB，准备与输出队列有界。断连或输出背压会取消对应请求，在途资源按 reader / fence 生命周期回收。领域错误返回 `code` / `message` JSON：schema 错误 422、业务输入 400、未实现 501、重复 ID 409、容量或配额 429；未知字段一律拒绝。同一引擎内已接受的 `RequestId` 不复用。

## 2.5 Checkpoint、回放与测量

```sh
infer --backend metal run --package examples/qwen-hybrid-tiny \
  --requests examples/requests.json --config examples/runtime.json \
  --journal artifacts/journal.json --snapshot artifacts/checkpoint.json

infer --backend metal replay --package examples/qwen-hybrid-tiny \
  --snapshot artifacts/checkpoint.json

infer --backend metal diagnose --package examples/qwen-hybrid-tiny \
  --output artifacts/diagnose.json

infer --backend metal benchmark --package examples/qwen-hybrid-tiny \
  --requests 8 --input-tokens 6 --output-tokens 5 --output artifacts/benchmark.json
```

- `run --op-trace <path>` 额外导出算子编码记录。
- checkpoint 要求 quiescent 状态；restore 校验 schema、权重 / program / provider 身份与物理数据，协议见[请求生命周期](../architecture/request-lifecycle.md)。
- 动作历史有容量上限。一旦有动作被丢弃，导出 journal 会报错，应改用 checkpoint 恢复；丢弃数量见运行时 inspection。
- `benchmark` 是 closed 测量；`compare` 用正确性、goodput 与 P99 约束评估候选。正式的性能对比遵守[性能测量方法](performance/methodology.md)。

## 2.6 仓库约定

- 提交 `crates/`、`tools/`、`docs/`、`examples/`、CI 与根配置；`Cargo.lock`、微型模型权重、tokenizer 与 golden 是必要资产。
- 完整模型、本机环境、`target/`、Python 缓存和 `artifacts/` 由 [.gitignore](../../.gitignore) 排除。
- `make clean-artifacts` 删除可重建的生成输出，保留证据与模型资产；先用 `python3 tools/check/clean-artifacts.py --dry-run` 预览。
