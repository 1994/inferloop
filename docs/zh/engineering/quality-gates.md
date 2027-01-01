# 第 26 章 质量门禁

[English](../../engineering/quality-gates.md) | 简体中文

所有检查共用统一入口，CI 与本地运行同一脚本（`tools/check/gate.sh`），任一步失败即退出。按改动类型选择必须运行的门禁：

| 改动 | 必须运行 |
|---|---|
| Rust | `cargo fmt --all --check` 与 `make check-rust` |
| 仅文档 | 本地链接、`git diff --check`、`python3 tools/check/layout.py` |
| 工具 / 依赖 / MSRV / Linux | 对应的 `make check-tools`、`check-security`、`check-msrv` 或 `check-linux` |
| CUDA | `make test-cuda-hosted`；设备行为用 `make test-cuda`；cuTile 源码用 `make check-cuda-tile` |
| Metal | 设备行为用 `make test-metal` |
| Attention 数值与性能 | `make check-attention`（需要参考资产与硬件） |

不要用 `--all-features`，它会把 CUDA Toolkit 需求带进主机检查。

## 26.1 检查项

| 范围 | 要求 |
|---|---|
| 目录与依赖 | crate 分组、路径注册、小型 facade、禁止实现层反向依赖服务或具体 backend、本地文档链接有效 |
| Rust lint | `cargo fmt --check`；Clippy all / pedantic / nursery 全部 `-D warnings`；`clippy::absolute_paths` 要求三段及以上的项路径先用 `use` 引入（阈值 2，见 `clippy.toml`） |
| 长度与复杂度 | `too_many_lines` ≤ 100、`cognitive_complexity` ≤ 25，不允许调高阈值 |
| 数值常量 | `crates/*/*/src` 生产代码里的数字字面量必须写成带 `///` 说明的具名常量；白名单 `0`/`1`/`2`、数组下标、`const`/`static` 定义、字符串与字符字面量、注释、`#[cfg(test)]`/`#[cutile::module]` 段以及测试文件除外 |
| 错误路径 | 生产代码禁止 `unwrap` / `expect` / `panic` / `todo` / `unimplemented` / `dbg` 与忽略 `Result` |
| unsafe | 默认 `deny`；仅经局部安全证明的 OS/设备 FFI、CUDA PDL 与隔离的 benchmark allocator 开放，并说明安全条件 |
| Feature 隔离 | 默认 CLI / IR / workspace 与 CUDA feature 分别构建；CUDA 在打包和硬件门禁单独启用，生产依赖图不含 CPU 执行器 |
| API JSON | `crates/service/frontdoor/src/http` 禁止 `json!`；响应与 SSE 代码禁止 `serde_json::Value`，只允许 `tools/check/policy.py` 列出的 wire 请求 DTO 与协议不透明输入 |
| 编译与文档 | release 构建、unit / integration / doctest、独立 golden、Rustdoc 警告失败 |
| CPU | release 协议、KV primitives、Engine tick 分配门禁，范围见 26.4 |
| MSRV | Rust 1.101 检查 workspace（不含 CUDA）与隔离的 CPU benchmark |
| 依赖 | frozen lockfile；advisory / yanked、license / source allowlist、重复与通配版本、闲置声明 |
| 凭证 | Gitleaks 扫描源码；在 Git 仓库中另扫历史 |
| 工具 | Ruff 检查与格式化、actionlint、workspace lint 继承 |
| CUDA 静态检查 | 禁止未标注 FP64 与无原因诊断抑制；CMake fatbin 目标与 Rust 嵌入清单一致；`kernels/common/` 守卫与命名空间完整；只降不升基线约束共享辅助函数覆盖、跨文件重复 `__device__` 辅助函数、文件 ≤ 600 行、函数 ≤ 150 行 |
| Metal 静态检查 | `shaders.rs`/`registry.rs` 与 `.metal` 文件列表及共享头顺序一致；禁止 `double` 与无原因诊断抑制；禁止覆盖共享辅助函数、跨文件重复定义或绕过 `common.metal` 解码 BF16；文件 ≤ 600 行、函数 ≤ 150 行、行宽 ≤ 100 列且每行至多一条语句 |
| Linux | 原生 affinity / cpuset / 失败恢复与 owner 启动；Mac 上交叉编译检查 |
| Windows | workspace 测试；MSVC 与 `nvcc` 编译 kernel，CUDA 后端与 CLI 的 Clippy 与 CPU 侧测试，不含设备执行 |
| Metal | 真实 CLI / Agent / HTTP / SSE、golden、页压力、checkpoint、固定到达负载与资源排空 |

## 26.2 执行入口

```sh
make check            # 全部（macOS 上包含 Metal 实机）
make check-rust       # 目录、lint、测试、文档、release、CPU 分配与 golden
                      # = check-rust-lint + test + check-rust-release，CI 中三者并行
make check-tools      # Ruff 与 actionlint
make check-security   # cargo-deny、cargo-audit、Gitleaks
make check-msrv       # Rust 1.101
make bench            # 隔离的 CPU 分配计数（别名 check-cpu），见 26.4
make test-metal       # Metal 实机验收（仅 macOS，别名 check-metal）
make test-cuda-hosted # CUDA 编译、lint 与 CPU 侧测试：需 Toolkit 头文件，不需 GPU
make check-cuda-tile  # 可选 cuTile 源码的编译与 lint，按需运行，不参与其他门禁
make test-cuda        # CUDA 实机 kernel 验收（需 Toolkit 与 GPU，别名 check-cuda）
make check-attention  # 自研 Attention 对 Candle 基线：数值与性能不达标均非零退出
make check-linux      # Linux 原生放置测试
make check-linux-numa # Linux NUMA 硬件验收，见 Linux 指南

# Windows，在 Git Bash 中运行，不需要 Make；workspace 测试会建符号链接，需开发者模式或管理员
./tools/check/gate.sh test-windows   # workspace 测试与打包测试
./tools/check/gate.sh cuda-windows   # CUDA 编译、lint 与 CPU 侧测试：需 MSVC 与 Toolkit，不需 GPU
```

`check-rust` 对无 feature 的 CUDA crate 只检查编译隔离，报告 `compiled`，不声称执行了 CUDA 测试。
`test-cuda-hosted` 用 CUDA Toolkit 编译、lint 默认 fatbin 构建并运行 CPU 侧测试，不需要 GPU，
是合并门禁中唯一编译 CUDA 门控的 `#[cfg(test)]` 模块的入口；`test-cuda` 追加设备验收（`cuda-kernels`
示例）。缺少 GPU 或 syscall 权限时，硬件门禁明确失败，不会跳过。

cuTile 源码是可选构建，默认不编译，因此不卡合并。修改它，或修改它与默认构建共用的运行时接口时，
运行 `make check-cuda-tile`；该入口额外需要 libclang，也是唯一编译 `cuda-tile` 门控代码与测试的入口。

## 26.3 迭代与发布分级

**日常迭代**使用 `make check-iteration`：一个真实 native 新进程配对（每边一次 C16 与短请求预热、一次计时）加 64 题质量抽检，总预算十分钟；运行锁忙时立即退出，不排队、不重试、不扩样。任一性能指标退化超过 10% 即失败。两边执行几何、报价与实际分配完全相同时允许小于一个 KV 物理块的显存波动。成功只表示迭代筛查通过（`iteration_accepted: true`），不签发质量或发布证书。

```sh
make check-iteration PYTHON=/path/to/python ITERATION_ARGS='\
  --model /path/to/model --baseline-executable /path/to/base/infer \
  --executable /path/to/candidate/infer --suite /path/to/full-suite.json \
  --baseline /path/to/full-baseline/report.json --tuning-seed /path/to/tuning.json \
  --workload /path/to/c16.json --short-workload /path/to/short1.json \
  --output artifacts/iteration-unique'
```

**大版本发布**使用 `make check-release`：先按冻结的 checklist 校验所有正式进程配对（五对以上、长上下文、长短混跑、受限显存），全部通过才启动完整质量采集。缺失、失败、重复或来源不同的样本不能放行。统计与证据规则见[性能测量方法](../performance/methodology.md)。

## 26.4 CPU 控制面分配门禁

`make bench` 运行隔离的 release benchmark（`tools/bench/cpu`），测量 CPU 控制面，不执行真实 GPU kernel。以下范围要求 alloc / realloc / dealloc 全部为零：

| 范围 | 内容 |
|---|---|
| 协议 cycle | 不同请求数、批大小、候选窗口与上下文的组合；真实 queue、ready projection、policy、validation、BatchArena 与 SPSC，设备完成由合成 fence 提供 |
| KV / 资源原语 | map / arena / credit / ResourcePool、逻辑增长与 reset、物理 append / fork / COW / pin / release |
| Engine tick | [Engine harness](../../../tools/bench/cpu/src/engine/mod.rs) 调用生产 `Engine::tick_into`，含 prefill、采样、反馈、完成与取消 |

计数不覆盖请求解析、冷提交、线程化 worker、原生驱动、Full readout、前缀发布、HTTP / JSON 与遥测导出，局部门禁通过不能描述为全进程零分配。报告中的 cycle/s 是 CPU 协议吞吐，不是模型 tokens/s；普通 CI 只强制分配与正确性，不强制依赖硬件的微秒阈值。

## 26.5 通用 Attention 门禁

生产构建使用预编译的 fatbin kernel，cuTile 为可选源码；Candle 0.11.0 仅作为独立 benchmark 基线。
`make check-attention` 不切换实现，不允许用精度优势掩盖性能差距，也不因基线速度快就放宽自研精度。

通用语义位于 `infer-kernel-api::attention`：Q/KV 长度和 head 数、独立 QK/V 维度、scale、dtype、
causal query offset、滑动窗口与分段 mask。CUDA `DenseAttentionPlan` 接受调用方的 buffer/graph，
不管理模型、RoPE、内存池或调度。当前 dense provider 支持 F32、padded head ≤256；
其他 dtype/宽度显式拒绝。paged KV、量化 KV、MLA、稀疏/线性 attention 不能冒充已覆盖的 dense SDPA。

- 数值矩阵：31 个用例，覆盖 head 32/64/72/128、短序列、尾块、长序列、MHA/GQA/MQA、
  cross attention、causal prefill/decode、负 query offset 的全遮蔽行、滑动窗口，以及 RoPE/分帧回归。
  显式 F64 matmul/mask/softmax/matmul oracle；全遮蔽行定义为零，不使用自动选择的 SDPA reference。
- 自研正确性：输出有限、长度与 padding 正确，
  `max_abs_error <= 1e-6 + 1e-4 * max_abs_reference`。独立测试还覆盖 QK/V 维度不同。
- Candle 基线正确性：FP16 使用 atol=2e-4/rtol=2e-3，BF16 使用 atol=2e-3/rtol=2e-2；
  记录各自实际误差。这是不同精度下的性能目标，不宣称两边采用相同计算精度。
- 性能：同机 release 二进制，5 轮交替顺序、100 次图 warmup、每轮 60 个 event 样本；
  每次图执行含 8 次算子调用，按调用平均，以摊薄主机提交开销。
  每个形状的配对中位数与 P95 相对 Candle 均不得慢超过 5%，至少 4 轮满足中位数容差；
  跨形状几何平均延迟不得高于 Candle，轮间中位数漂移超过 10% 判为需重测。
- 两种计时：完整流程计入 dtype/layout 转换与恢复 F32 输出，RoPE 回归案例还计入 RoPE；
  dense SDPA 另比较预先准备好输入的核心调用，不能靠 Candle 转换开销隐藏自研内核落后。
  Candle 核心调用仍使用其公开 Rust wrapper，含其图内分配节点，不冒充裸 CUDA launch。
  upload/JIT 在计时外；普通 SDPA 原生路径已是核心调用，两个计时共用样本。
- 证据：校验 fixture SHA256、设备 UUID、驱动、Toolkit、运行 ID、精度标签、完整形状与轮次；
  记录二进制 SHA256、manifest 与原始日志，结束时再次校验输入和二进制未变化。
  缺失、重复、NaN、构建/执行失败为 `invalid`，数值失败为 `reject`，性能差距或噪声为 `review`；
  只有 `pass` 返回零。任何一组形状落后都不能被其他形状的平均加速覆盖。

CPU 门禁判定测试已进入 `check-rust`。Candle 在 `tools/bench/attention` 独立 workspace，
锁定依赖，不进入生产依赖图。报告在 `artifacts/attention-gate/results-*`，每次独立保存；
`INFER_ATTENTION_GATE_OUT` 可改目录，`ATTENTION_PYTHON` 可指定已安装 torch/safetensors 的 Python。
基准不按 GPU 型号选择算子；每台设备独立生成证据，单机结果不外推为所有硬件通过。

## 26.6 工具链与例外

工具版本固定在 `rust-toolchain.toml`（Rust）、`Cargo.toml`（MSRV）、`Makefile` 与 CI 工作流中，以那里为准；完整门禁另需 Python 3.12+、`uv` 与 Go（用 `go run` 执行 actionlint 与 Gitleaks）。

- 依赖审计的例外（advisory、许可证、重复版本）记录在 [deny.toml](../../../deny.toml)，每项写明原因与移除条件。
- `tools/check/policy.py` 另外校验 workspace lint 继承、闲置依赖与 API 响应的 typed JSON 规则。
- 库代码不读进程环境：`policy.py` 拒绝 `#[cfg(test)]` 之外的 `var` / `var_os`。CLI 把开发变量映射成显式配置，工具链发现读工具链自己定义的变量；其余读取登记在只减不增的例外清单里。
- 防回流棘轮（`tools/check/layout.py`）：后端与 engine 生产代码里模型或家族名的出现次数只减不增；`resident::block_draft` 只能经草稿入口与登记的文件引用；CUDA capture 的融合分发函数只尝试登记过的手写匹配器，resident 里也不新增读取图或节点切片的匹配函数（经 `FusedRun::at` 识别的除外；融合契约见[后端概览](../../backends/overview.md)）。各清单随迁移缩小，降低时在同一改动里更新基线。
- 上游依赖的 future-incompatibility 警告作为迁移项保留，不用全局 `RUSTFLAGS` 隐藏。
- 测试代码允许 `unwrap` / `expect` / `panic` 用于断言，helper 仍返回 `Result`。
- 可选的官方 tokenizer parity 测试通过 `INFER_QWEN_TEXT_PACKAGE` 指向外部包，普通 CI 使用仓库内微型资产。

## 26.7 验收口径

能力声明需要分别提供执行、正确性、benchmark、profiling、observability 与诊断证据。编译成功、微型 golden 或单个 kernel 通过只证明相应范围。性能未达门槛时保留失败结论，不放宽误差、不删除慢形状。hosted CI 上传的包保留 `gpu_inference_accepted: false`。
