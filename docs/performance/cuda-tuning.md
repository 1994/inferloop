# 第 28 章 CUDA 性能与调优

调优的结果必须落成**自动默认行为**：用户不需要、也不应该配置任何调优开关。通过独立数值、完整模型质量与服务性能验收的优化进入默认路径；设备与形状的合法 tile 由加载期测量自动选择；尚未通过验收的候选只存在于内部测试或诊断程序中。

## 28.1 加载期自动完成的工作

| 项 | 机制 | 确认方式（日志） |
|---|---|---|
| 设备身份 | `DeviceProfile`：型号、架构、SM 数、显存、显存时钟与位宽、L2、驱动版本与构建号；是所有调优键的一部分 | 换硬件或驱动自动重新测量 |
| 调优预热 | 服务启动前在独立子进程中调优（超时 600 s，也会捕获 slot pool 以测到池宽度的形状），写准备戳；戳匹配时下次跳过 | `CUDA tuning preparation complete` |
| 调优缓存 | `$XDG_CACHE_HOME/infer-cuda/tuning.json`（默认 `~/.cache/infer-cuda/`），每条带配对计时证据；`baselines/tuning.json` 随包分发 | — |
| NVFP4 / FP8 投影 | `tuning/resident_gemm.rs`、`tuning/fp8_gemm.rs`：按 `(M, N, K)` 搜索 tile 与主循环；channel FP8 在走张量核心的行数上默认用 cuBLASLt 为本机选出的算法 | `resident GEMM selected … source=measured` |
| BF16 池化 / prompt 投影 | `tuning/pool_dense.rs`：按实际行数比较 GEMV 与各 tile 的 tensor-core kernel，候选须与基线逐位相同 | `pooled dense choice …` |
| 融合 SwiGLU tile | `tuning/resident_gemm/swiglu`：完整 codes / scales 逐位校验 | — |
| attention、递推、norm | `tuning/attention`、`tuning/recurrent`、`tuning/gated_norm` 各自按形状实测 | `preparing hardware attention choices` |
| 显存预算 | `min(显存总量 × gpu_memory_utilization, 空闲 − 1 GiB)`，比例默认为 1，与主机共用内存的设备为 0.9 | `device budget …` |
| 槽位与 KV | 扣除固定开销后按实际请求长度报价；`serve` 启动时按零需求捕获实体池 | `planned pooled CUDA serving storage …` |
| prompt 宽度 | 按 arena 预算在若干档宽度中选择 | `prompt width rung width=…` |

测量规则：所有调优族与资格认定都经同一个成对计时框架（`device/paired_timing.rs`：固定预热与采样窗口、冷 / 暖 L2、样本有效性与中位数）计时，搜索协议也只有一个（`tuning/search.rs`：按固定 AB 顺序成对测量，独立确认按 BA 反序并使用新的 capture）；冷、暖 L2 两轮中非基线配置都要优于基线至少 2%。其它生产代码不得自开成对计时窗口，由 `tools/check/policy.py` 检查。计时范围是预分配的“激活量化 + GEMM”图回放，不含加载、分配与首次 JIT。每份实际权重与 scale 仍需通过所选配置的完整 finite / bitwise 验收，验收记录关联仍存活的权重 owner。单个候选失败不终止其余候选；搜索超时或证据不全时回退，不把未测配置当成调优证据缓存。

GEMM 新搜索在每次模型加载共享约 30 秒软预算，attention、recurrent、norm、greedy 各有独立预算；已开始的 JIT 与测量不可中断，所以它们不是启动耗时的硬上限。缓存命中时的身份解析与当前权重的数值验收不消耗搜索预算。`--no-autotune` 只禁止新搜索，仍复用有效缓存并完成数值验收。

**新硬件上必须没有这些日志：** `resident projection search budget exhausted: missing shapes`（列出未完成的形状，它们使用保守默认）、`conservative fallback`。槽数与 KV token 数应与显存相符。

## 28.2 推导而不是常数

能由设备与模型属性推导的量用公式计算：

- **默认并发** = min(N_mem, N_knee)。N_mem 用完整 serving 报价（目标 / 草稿池、worker、slot home、workspace、KV、驱动 headroom）求最大可资助宽度；N_knee 用实际线性图的权重 / scale 字节、参数量、计算格式与设备 SM / 时钟 / 带宽估算计算与带宽的拐点。同精度时 N_knee 退化为 `(峰值算力 / 带宽) × (权重字节 / 参数量) / (2 × 每序列验证行数)`，只用 dense 吞吐与实际 F32 累加格式。小模型或压缩权重的拐点来得很早，那时一步还远不到一毫秒，让请求排队没有意义，所以只要按峰值算力估算的一步仍短于 8 ms 就继续加宽。SM 数、时钟与带宽来自驱动，不按显卡型号匹配。显式 CLI 并发上限绕过 roofline，但仍受显存与协议容量限制。
- **词表 embedding 的位置** 由报价决定：显存资助的槽数低于目标、而让出 embedding 能资助更多时，建执行器之前就把它移到锁页主机内存；否则留在显存。主机无法锁页时保持原位并减少槽数。日志为 `token embedding moved to host RAM to fund more slots`。
- **KV 报价** 按实际 prompt 加最大输出长度逐页取整；空闲池每槽只保底一个 prompt 块；池槽位容量等于模型上下文，草稿 KV 与目标一样按页租用。
- **GDN value 切分** 读取设备 SM / warp 数与节点的头数、维度、槽数，在每个分块不宽于一个 warp 的约束内选择最接近一条 SM wave 的合法网格。
- **稠密投影识别** 从图声明的输入与权重维度识别同层、同输入的投影对，不匹配固定模型维度。

仍是常数、换硬件时需要复查的项（例如 pooled attention 的每组槽数与切分上限、prompt GEMM 的行数分档）以代码注释为准；不合适时改写成推导或交给调优器，不要只换一个数字。

## 28.3 新硬件检查表

1. **编译** `cargo build --locked --release -p infer-cli --features cuda`。注意 `make check-rust` 会把 `target/release/infer` 重编为不带 CUDA 的版本。
2. **架构相关 kernel。** FA4 prompt attention、oxide attention 与 recurrent prefill、FP16 FA4 等按架构开放（见 `launch/attention_mma/catalog.rs` 等），其他架构回退通用路径；确认回退正确并记录需要补充的制品。NVFP4 W4A4 依赖 FP4 tensor core。
3. **冷启动调优。** 用隔离的缓存（开发诊断可设 `INFER_CUDA_TUNING_TABLE=<新文件>`）零参数启动一次，确认每个形状都是 `measured`。
4. **正确性。** `make test-cuda-hosted`；相关的 ignored GPU 测试先 `cargo test --no-run` 编出二进制，再用 `tools/bench/safe-run.sh --memory-gib 24 <二进制> <过滤> --ignored` 单独运行。
5. **性能基线。** `tools/bench/fixed-work-serving.py` 分别跑零参数默认与跨引擎对齐的配置，BAAB 交替；用 `--profile` 跑一次，再用 `tools/bench/graph-profile-summary.py` 得到每张图、每类算子的 GPU 时间。
6. **逐形状对照参照引擎。** 对占比最高的投影形状测参照实现；计时包含激活量化，并在多份权重副本间轮换使总量超过 L2，否则小 M 形状会得出高于显存带宽的错误结论。
7. **迭代与发布** 按[质量门禁](../zh/engineering/quality-gates.md#263-迭代与发布分级)。
8. **复查 28.2 中的常数。**

## 28.4 新模型检查表

1. **模型图。** 量化格式在支持范围内（NVFP4 W4A4、FP8 按通道 / 按块、BF16、GGUF 分组整数）；MTP head 能否被自动选中；recurrent 状态精度与参考一致。
2. **按图结构匹配的融合是否生效。** gate / up + SwiGLU + FP4 量化融合要求 gate 与 up 读同一输入、激活缩放相同、输出只被 SiLU 与乘法读取；norm 与 FP8 行最大值融合、同输入的量化复用同理。用 profile 的节点数与算子耗时对比预期，结构稍有不同就可能不再命中。
3. **显存规划。** 每序列固定状态与每 token KV 字节由图推出；槽数偏少时先找能压缩的固定开销，不调高显存占比。
4. **质量与性能** 同新硬件检查表第 5–7 步。

## 28.5 自动执行 profile

不传 `--cuda-attention-profile` 时，设备与几何都支持就用目标 attention `bf16`，与是否投机、投机多深无关；再不传 `--num-speculative-tokens`，则 package 支持时自动选 MTP 深度 2。显式给出 attention profile 会关闭自动 MTP。加载时容量不足，先去掉自动 MTP，再把自动选的 `bf16` 换成 canonical，各重新加载一次并在日志中给出原因。显式数值走 loader 校验，不静默降级。`--draft-model PATH` 使用独立的 DFlash2 草稿。

- `canonical`：F32 精确 attention。
- `bf16`：目标图的 prefill 使用 BF16 QKV / F32 累加的张量核 kernel，不支持的几何按节点资格回退；它通过了任务质量非劣检验才成为默认。调参使用独立 schema 与缓存段，不与 canonical 条目混用；加载期 tuning、workspace 定价与准入共用同一 eligibility 判断。

## 28.6 诊断工具

| 工具 | 用途 |
|---|---|
| `tools/bench/fixed-work-serving.py` | 固定输出量计时；两种引擎都忽略 EOS，记录 token 摘要，`--profile` 采逐节点事件 |
| `tools/bench/graph-profile-summary.py` | 按图（prefill、slot_verify、slot_decode…）与算子类型汇总事件 |
| `tools/bench/cuda-baseline.sh` | 投影基线（含分配、清零与提交成本，不是裸 kernel 时间） |
| `tools/bench/safe-run.sh` | 带主机内存上限、GPU 互斥与时长保护运行 GPU 进程 |
| `--device-timing node`、`--device-timing-sample-every 1` | 每个采样 step 为每个节点单独计时，从 `/native/v1/device/timelines` 读取；默认每 16 个 step 采 1 次，长上下文 TTFT 归因时设 `--device-timing-sample-every 1` 覆盖每个 prefill chunk；只用于定位瓶颈 |
| `INFER_CUDA_PREFILL_PROFILE`、`INFER_CUDA_EXECUTION_PROFILE`、`INFER_CUDA_PROFILE_GRAPH_ONLY` | 逐节点 CUDA 事件与逐 chunk host/device 阶段记录（含 `step_id`、`device_sampled`、每 chunk 耗时拆解与 `op_class_ns`，由 `--profile` 设置） |
| `INFER_CUDA_TUNING_TABLE` | 隔离的调优缓存路径 |

这些只用于开发诊断。三个 profile 变量由 `infer` 命令行读取并映射成 `LoadOptions` 里的 `DiagnosticsConfig`，backend 的 profile 路径不读进程环境，所以同一进程里的两个模型可以写到不同文件。调优表路径同理：`infer` 读取 `INFER_CUDA_TUNING_TABLE`（未设置时为用户缓存目录下的 `infer-cuda/tuning.json`），经 `LoadOptions::tuning_table` 交给模型的 tuning session，所有调优族都从这里读写；不传则只用随附基线，不读写本机表。进程内的调优记忆仍按族全局共享。kernel 身份缓存（`infer-cuda/kernel-identities`）也由 `infer` 在同一缓存根下推导，经 `CudaDevice::enable_identity_cache` 传入；调优键里的 JIT 身份（编译器指纹、选项和 cuTile 检查开关）由一个 `JitIdentity` 统一构造（门控 norm 族沿用自己较早的键），cuTile 检查开关只在编译器所在的 toolchain 模块读取。预编译 kernel 的身份以一个 fatbin 摘要开头：构建脚本为每个 fatbin 记录摘要，每个调优族只取它的 kernel 所在的那几个 fatbin。某个 fatbin 变化后，用到它的族的记录失配，在下一次准备时重新测量；不相关的族沿用原记录。缓存命中本来就会对当前权重重做数值验收，所以旧记录只影响速度，摘要保证的是测量结果对应正在运行的二进制。`tuning::scope::ScenarioKey` 把一条调优记录的键分成四部分：设备范围（硬件 profile、driver 版本和 build）、kernel 身份、协议和形状。协议是族自己的数值契约与搜索协议，后面接上共享的测量策略（确认阈值、预热、测量窗口和重复次数），所以调整测量策略会让用这个键的族全部重新测量。driver 报不出 build 时，记录只在进程内复用，不写入表。生产程序不读取任何选择算法的环境变量；算法对照开关（精确前缀 attention、vendor FP8 搜索、tiled attention 等）只存在于内部 CUDA 测试程序。

已知现象：NVFP4 模型的 logits 随批宽变化，比较 token 摘要时不要把它当作回归。
