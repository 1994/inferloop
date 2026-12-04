# Inkling 2 decode 性能：问题记录与修复方案

状态：问题已测量，方案待实现。模型与阶段见 [Inkling 2 接入](../engineering/inkling2.md)。

## 1. 现状

测量环境：RTX 5090（32 GB，驱动 620.73，CUDA 13.5），Inkling-2-Mini，单请求，temperature 0。

- **inferloop**：`e9dbb9f7`（#345 之后）。分别跑 HF modelopt NVFP4/MXFP8 制品和 `Inkling-2-Mini-Q8_0.gguf`。
- **llama.cpp**：`~/code/llama.cpp-inkling`（`b80ec40`）的 `llama-server -ngl 99 -c 4096 -np 1`，同一个 Q8_0 文件。
- **vLLM**：`0.35.0rc1.dev159+gf78f6b8ce` nightly（torch 2.14 cu132），参数为
  `vllm serve <HF 制品> --max-model-len 4096 --reasoning-parser inkling`，同一个 HF 制品。
  - 是否让 FlashInfer/DeepGEMM 可以 JIT，结果相同。
  - recipe 推荐的 dspark 投机解码在 32 GB 上加载即 OOM，所以没有测投机解码。

所有引擎用同一个客户端 `stream_bench.py` 测：
- 流式 chat 请求；
- TTFT 取第一个带内容或推理文本的 delta；
- TPOT 取之后 delta 间隔的均值；
- 3 次取中位数。

两点口径说明：
- 推理模型的第一个可见 delta 出现在 role 与 content 两个标记 token 之后，所以 TTFT 含约两步 decode，四个引擎都一样。
- 512 token 一行的实际输出长度因模型提前结束推理而不同。

原始数据：`/home/r/benchmarks/inference.rs/inkling2-compare-2026-12-03/`（`stream_bench.py`、`results.jsonl`、各引擎日志）。

| 指标 | inferloop HF NVFP4 | inferloop GGUF Q8_0 | llama.cpp Q8_0 | vLLM NVFP4 |
|---|---|---|---|---|
| TTFT，24 token prompt | 88 ms | 112 ms | 47 ms | 30 ms |
| TTFT，50 token prompt | 91 ms | 112 ms | 47 ms | 32 ms |
| TPOT，64 token 输出 | 16.6 ms | 21.5 ms | 9.0 ms | 6.0 ms |
| TPOT，50 token prompt / 512 token 输出 | 29.4 ms | 33.7 ms | 8.9 ms | 6.3 ms |

对比结论：
- **vLLM 与我们读同一个 NVFP4 制品**：decode 快 2.8 倍，长输出快 4.7 倍。
- **llama.cpp 读字节数两倍的 Q8_0**：也比我们快 2.4–3.8 倍。
- **另外两家的 TPOT 不随输出长度变化**，我们的随上下文增长而变慢。

vLLM 的日志显示它在 5090 上为这个模型选择了以下后端：
- 全局与滑窗 attention：`FLASH_ATTN`。
- relative bias：Triton kernel `_rel_attention_kernel`，decode 时用 `_rel_decode_combine_kernel` 分块合并，也就是 split-K。
- 卷积状态：`INKLING_SCONV_SWA`。
- 整个模型：piecewise 加 full CUDA graph。

## 2. 时间去向

一次 408 token 的 decode（`nsys --cuda-graph-trace=node`），按 token 平均：

| kernel | 每 token 次数 | 单次均值 | 每 token 时间 | 占比 |
|---|---|---|---|---|
| `inkling_attention_f16` | 48 | 277 µs | 13.3 ms | 46% |
| `expert_q8_0` | 96 | 80 µs | 7.6 ms | 27% |
| `gemv_zero_entry`（Q8_0 稠密投影） | 302 | 6.6 µs | 2.0 ms | 7% |
| `inkling_depth_mix` | 208 | 9.2 µs | 1.9 ms | 7% |
| `dense_entry` | 385 | 3.2 µs | 1.2 ms | 4% |
| 其余（norm、softcap、clip、conv、route、拼接等） | 约 1700 | ≤ 2.5 µs | 约 3 ms | 9% |

每 token 约 2700 个 graph 节点。GPU kernel 时间合计约 28.6 ms/token，和墙钟一致：瓶颈在
kernel 本身，不在 launch 或 host。

## 3. 原因

**P1：decode attention 没有并行。** `inkling_attention_*` 每个 (行, head) 只有一个 warp：decode
时 24 个 warp 占 24 个 SM，其余 SM 空闲；warp 沿上下文逐位置串行，每个位置一次 warp 归约和两次
`expf`。单次耗时与上下文长度成正比（上下文约 200 时 277 µs）。理论下限：每层 KV 读量约
`8 × 128 × 2 × 2 B × L`，上下文 400 时约 0.8 MB，单次 10 µs 量级。

**P2：expert GEMV 带宽利用率低。** 每 token 的 expert 权重读量约 3.25 GB（48 次层应用 × 8 个
expert × gate/up 2304×2304 与 down 2304×1152 的 Q8_0 字节）。7.6 ms 只合约 430 GB/s，为 5090
峰值的四分之一。当前每个输出一个 warp、逐字节读 Q8_0 块，没有向量化读取和多行复用。NVFP4 路径
（`expert_nvfp4`）结构相同。

**P3：小算子多且不融合。** block-residual 的 depth mix、unit norm、softcap、head clip、
subtract、concat 各自一个 kernel；depth mix 每次重读全部来源行。合计约 5 ms/token。

**P4：Q8_0 稠密投影。** 注意力与门控投影走 grouped-int GEMV（`gemv_zero_entry`），单次 6.6 µs，
与 [GGUF grouped-int](gguf-grouped-int.md) 的 P3 余项相同。

## 4. 方案

| 编号 | 内容 | 验收 |
|---|---|---|
| D1 | decode attention 改成 split-K（flash-decoding）：每个 head 的上下文按块分给多个 warp/block，各自产出 (max, sum, acc)，再合并；relative bias 的 profile 每个 block 算一次；一个 warp 同时处理多个位置。prefill 规则沿用同一 kernel 的分块形式 | `inkling_tests` 的 attention 对照通过；单次在上下文 400 时 ≤ 20 µs；408 token decode 的平均 TPOT 不随上下文线性增长 |
| D2 | expert GEMV：向量化读取（Q8_0 按 34 字节块对齐读取、NVFP4 `uint4`），一个 warp 处理多行、多 lane 共享输入；按设备带宽选块形状 | `packed_tests` 通过；gate/up 单次 ≥ 1.2 TB/s 有效带宽 |
| D3 | 融合 block-residual 小算子：depth mix 与其后的 unit norm 合并，softcap/subtract/concat 并入相邻 kernel；按 graph 节点数和 kernel 时间验收 | tiny 模型对照不变；每 token 节点数和小算子时间各降一半 |
| D4 | Q8_0 稠密 GEMV 跟随 grouped-int P3 余项 | 见该方案 |

D1 进度（2026-12-04）：attention 改为每个 (row, head) 一个 256 线程 block，16 组 × 16 lane
各扫一段上下文、shared memory 合并（含 sink），relative bias 的 profile 只算窗口内距离。
HF NVFP4 decode 中 attention 从每 token 13.3 ms 降到 1.5 ms（F32 cache 单次均值 31.6 µs，上下文
24–536）；TPOT 64 token 16.6 → 11.8 ms，512 token 29.4 → 12.8 ms；GGUF 21.5 → 16.8 / 33.7 → 17.9 ms。
单次 ≤ 20 µs 尚未达到：每组仍沿位置串行（表查找 → key 读取的依赖链），后续加跨 block 切分或
组内双缓冲。新的时间大头：`dense_entry` 3.5 ms、`inkling_depth_mix` 1.9 ms、`expert_nvfp4`
1.5 ms、`expert_mxfp8` 0.7 ms（每 token）。

prompt 阶段：短 prompt 的 TTFT 仍比 vLLM 慢约 3 倍。其中约两步是 decode（标记 token），其余来自 prefill
的 per-chunk 固定开销，D1–D3 之后重新测量再定方案。

验收方式：
- 用 `stream_bench.py` 与 llama.cpp、vLLM 交替运行，同一制品、同一请求，报告 TTFT 与 TPOT（64、512 token 输出）。
- 每一项单独成 PR，附 greedy 80/80 对照。

目标：
- NVFP4 制品 decode 不慢于 vLLM；
- Q8_0 文件 decode 不慢于 llama.cpp；
- TPOT 不随上下文线性增长。

进度（2026-12-05）：#350 depth mix 单次归约、行归约按行宽取 block；#351 MXFP8 / Q8_0 decode expert
向量化读取（GGUF expert 每 token 7.6 → 2.3 ms）；message gate 融合（每 token kernel 约 2700 → 2480）。
同一客户端 TPOT（64 token 输出）：HF 16.6 → 9.5 ms，GGUF 21.5 → 9.7 ms（llama.cpp 9.0、vLLM 6.0）。
剩余大头（HF，每 token）：BF16 稠密投影 3.5 ms（下限约 2.2 ms）、`expert_nvfp4` 1.55 ms、attention 1.5 ms、
`depth_mix` 1.1 ms、其余小算子约 1.5 ms。
