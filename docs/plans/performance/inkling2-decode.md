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
| D5 | 单行 BF16 稠密投影：手写 GEMV（低寄存器、按 SM 数切分），同一输入的投影一次 launch | greedy 80/80；HF 每 token 稠密投影 ≤ 3.0 ms；其他模型不回退 |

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

D5 进度（2026-12-05）：稠密投影。cuTile 单行 GEMV 每线程 255 个寄存器，每个 SM 只驻留一个 CTA，
`wq` 192 个 CTA 落在 170 个 SM 上形成第二波，只有 1.27 TB/s；`wr`（384 行）只有 24 个 CTA，0.55 TB/s。
新增手写 `dense-gemv`：一个 warp 一行、16 字节读取，40 个寄存器；行数不足以铺满设备时 2 或 4 个 warp
分一行，按设备 SM 数和驻留 CTA 数推导；一次 launch 读同一输入的至多 8 个权重。recipe 把同一输入的
投影排在相邻位置（sliding 层 q/r/sink/gate/k/v 六个共 8600 行，36.2 → 25.8 µs），单路 decode
capture 把相邻同输入的 BF16 投影合成一次 launch。HF 每 token 稠密投影 3.5 → 2.9 ms；TPOT 64 token
9.5 → 8.8 ms、512 token 9.76 → 9.08 ms，TTFT 约快 1.3 ms；GGUF（Q8_0 权重不走这条路径）与
Qwen3.5-2B 持平。剩余：GGUF 的 Q8_0 同输入投影、`depth_mix`（单 block 5.2 µs × 207）、
`sigmoid_route`（单 block 5.2 µs）、`expert_nvfp4`。

D3 进度（2026-12-05）：depth mix 每个线程把各 source 的 8 个值留在寄存器里，source 只读一次；
单 query 的 depth mix 若唯一读者是紧随其后的整行 RMS norm，单路 decode capture 把两者合成一次
launch（不再写出 mix）。sigmoid routing 改为每个 expert 一个线程，按“胜过自己的 expert 个数”直接得
名次，不再做 8 轮串行 argmax。HF 每 token：depth mix 5.4 → 3.9 µs/次（1.12 → 0.80 ms），norm launch
154 → 110 次，routing 5.3 → 2.0 µs/次。

D5/D3 续（2026-12-05）：GGUF 服务走 slot 池 capture（`slotted=true`），此前的同输入投影合并与
depth mix + norm 融合都只在单路 capture 里生效。slot 池 capture 现在也先尝试同样的融合段：池宽为 1 时
合并投影，depth mix + norm 按池内所有行一次 launch。`dense-gemv` 增加按字节编码的 grouped-int 段
（`Q8_0`：16 行 tile、256 值 span，每 warp 一个 tile，一次读入整个 span 的 code、输入与 factor），
同一次 launch 可混合 BF16 与编码段（GGUF 的 24 行 sink 仍是 BF16）；含编码段的 launch 用单独的
entry，纯 BF16 launch 保持 40 个寄存器。单独的 `Q8_0` 投影也走这条路径（`wo` 8.2 → 7.5 µs）。
GGUF 每 token 稠密投影（不含 LM head）2.57 → 1.77 ms。

D2 续（2026-12-05）：NVFP4 expert GEMV 受解码指令数限制（每个 E2M1 值约 12 条整数指令，SM 发射接近上限），
多行共享输入、更宽读取都不再提速。改为字节置换查表：E2M1 的 float 位模式低 16 位全为 0，高两字节各用一次
`prmt` 同时查 4 个 code，再并入符号位，解码精确且每值约 3 条指令。`expert_nvfp4` 17.9 → 15.6 µs/次
（每 token 1.57 → 1.37 ms），HF TPOT 8.17 → 7.98 ms。

D3 续（2026-12-05）：expert 的 softcap SwiGLU 原是 split（两次 launch）、两次 softcap、sigmoid、两次乘法共
7 个小 kernel。IR 新增 `SoftcapGlu { gate_cap, up_cap, run }`，直接按 gate/up 的存储顺序（`run` 个 gate 后接
`run` 个 up；交错为 1）读 w13 的输出，一个 kernel、同样的运算顺序；参考实现由原 softcap、sigmoid 组合而来。
每 token 少约 290 次 launch：HF TPOT 7.95 → 7.73 ms，GGUF 8.13 → 7.94 ms，TTFT 约快 2 ms。

启动间隙（2026-12-05）：每 token 约 1800 个 kernel，间隙约 0.75 ms。手写 kernel（`inkling-ops`、`expert-ops`、
`dense-gemv`）改为 PDL 启动：每个入口先 `griddepcontrol.wait` 再放行后继，只重叠启动延迟。图内微基准每条边
约省 0.21 µs；只有手写 → 手写的边受益，实测 HF −0.05 ms、GGUF −0.1 ms，Qwen3.5-2B 在噪声内。把剩余的
cuTile 小 kernel（norm、unary/binary、append、combine）换成手写后，收益随之增加。

D3 续（2026-12-05）：decode 的 depth mix 每行只有一个 CTA，整行落在一个 SM 上。≤ 16 行时改为每行一个 8-CTA
cluster：每个 CTA 把各 source 的 1/8 行留在寄存器里，部分平方和与 query 点积经分布式共享内存按 rank 顺序相加，
所有 CTA 得到相同的权重（融合 norm 时还有相同的 RMS），各写自己的一段；prompt chunk 仍每行一个 CTA。
TPOT HF 7.68 → 7.47 ms，GGUF 7.82 → 7.59 ms。

D1 续（2026-12-05）：decode attention 每个 (row, head) 一个 CTA，只有 24 个 CTA。改为每个 (row, head) 一个
8-CTA cluster（每 CTA 256 线程、16 组）：128 组分摊上下文，相对偏置在组内归约时并入分数（不再先建共享
profile），各 CTA 先合并自己的组，再经分布式共享内存与 sink 按 rank 顺序合并，各写输出的一段；prompt chunk
不变。TPOT HF 7.50 → 7.30 ms（512 token 7.75 → 7.41），GGUF 7.62 → 7.47 ms（7.80 → 7.56）。

D5 续（2026-12-05）：按 token 的独占时间重新分解（PDL 后 kernel 时长含等待）：cuTile 单个投影 1.66 ms、
message gate 一组 5 个 kernel 约 0.7 ms、整行 norm 110 次。`dense-gemv` 现在 (1) 接管 ≥ 256 行的单个 BF16
投影（`wo`、gated 层的 `wk`/`wv`）；(2) 读入时做整行 RMS norm（含 scale 与 offset）：`Norm` 的输出若只被
紧随的投影读取，就与这些投影合为一次 launch，每个 CTA 自行求 RMS。Inkling 的这类 norm 后面不是投影（q/k/v
三个 norm 相邻，mlp norm 还喂给 expert），所以只有 Qwen 等模型受益；message gate 的 UnitNorm + down 融合
实测更慢（5.2 µs 对 3.7 µs，64 行投影的每个 CTA 都要重做 4608 值的归约），没有采用。

D3 续（2026-12-05）：attention 之前的小算子。recipe 把 k、v 两个短卷积相邻排列，再排 q、k、relative 三个
head clip；后端把相邻、互不读取的同类节点合成一次 launch：`inkling_head_clip` 一次最多 3 段，
`inkling_short_conv` 一次最多 2 段（只在 capture 持有状态的单路 capture 里合并卷积；slot capture 的每路
状态不在它手里，只合并 clip）。每层少 3 次 launch：HF TPOT 7.15 → 6.99 ms，GGUF 7.38 → 7.31 ms。

D3 续（2026-12-05）：多 query 的 depth mix（循环层的 message 一次 4 个及以上 query、global 层 q/k/v 三个）原来
每个 query 一次 launch、各读一遍 source。decode 的 cluster kernel 现在一次读 source、最多算 4 个 query 的
mix（更多 query 按 4 个一组），prompt chunk 仍逐个 query。HF TPOT 6.99 → 6.88 ms，GGUF 7.30 → 7.24 ms。

## 5. 阶段小结（2026-12-05）

同一客户端（`stream_bench.py`）、RTX 5090、64 token 输出的 TPOT：

| 制品 | 起点（#346） | 现在（#371） | 对照 |
|---|---|---|---|
| HF NVFP4 | 16.6 ms（512 token 29.4） | 6.88 ms（512 token 7.05） | vLLM 6.0 ms |
| GGUF `Q8_0` | 21.5 ms | 7.24 ms | llama.cpp 9.0 ms |

TTFT：HF 72 → 63 ms，GGUF 84 → 75 ms。TPOT 不再随上下文线性增长。

PR：#349 attention 分组；#350 depth mix 单次归约；#351 MXFP8/`Q8_0` expert 向量读取；#352 message gate
融合；#354 attention 1024 线程；#355 `dense-gemv` 同输入投影合并；#357 depth mix 寄存器化 + 融合 norm、
routing 名次化；#358 slot capture 融合段 + `Q8_0` 编码段；#363 NVFP4 字节置换解码；#364 `SoftcapGlu`；
#365 手写 kernel PDL；#367 depth mix cluster；#368 attention cluster；#369 单个大投影与 norm 融合输入；
#370 attention 前 clip/卷积合批；#371 多 query depth mix。

剩余（HF 每 token 独占时间，约 6.9 ms）：NVFP4 expert 约 1.35 ms（接近 FP4 解码上限，再进一步要 sm_120a
的硬件 FP4 转换，与可移植目标方案 #347 一起做）；稠密投影约 2.3 ms 加 LM head 0.64 ms（已接近带宽）；
depth mix 约 0.5 ms；启动间隙约 0.6 ms；其余小算子（unit norm、norm、routing、message gate update 等）。

下一阶段（短 prompt TTFT、FP4 硬件解码、剩余 decode）见 [inkling2-next.md](inkling2-next.md)。
