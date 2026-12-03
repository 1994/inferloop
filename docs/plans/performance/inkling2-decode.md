# Inkling 2 decode 性能：问题记录与修复方案

状态：问题已测量，方案待实现。模型与阶段见 [Inkling 2 接入](../engineering/inkling2.md)。

## 1. 现状

测量环境：RTX 5090，Inkling-2-Mini，同一个 `Inkling-2-Mini-Q8_0.gguf`；llama.cpp 为
`~/code/llama.cpp-inkling`（`b80ec40`）的 `llama-server -ngl 99 -c 4096`，两边走同一 HTTP 接口。
原始数据：`/home/r/benchmarks/inference.rs/inkling2-decode-2026-12-03/`（`decode_prof.sh`、
`llama_cmp.sh`、`dec.nsys-rep`、`kernels.csv`、`requests.log`）。

| 指标 | inferloop | llama.cpp |
|---|---|---|
| 22 token prompt | TTFT 69 ms | prompt 68 ms |
| 48 token prompt | TTFT 144 ms | prompt 84 ms |
| decode，64 token 输出 | TPOT 约 23 ms（最大值） | 8.9 ms/token（均值） |
| decode，408 token 输出 | 平均约 30 ms/token，最大 40 ms | — |

prompt 阶段在 #345 后已接近持平；decode 差 2.5 倍以上，并随上下文增长继续变慢。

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

验收方式：同一 Q8_0 文件、同一请求，与 llama.cpp 交替运行，报告 TPOT 均值与最大值（64、512 token
输出）；HF NVFP4/MXFP8 制品另报。每一项单独成 PR，附 greedy 80/80 对照。目标：decode 不慢于
llama.cpp。
