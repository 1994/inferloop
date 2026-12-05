# Inkling 2 下一阶段：短 prompt TTFT、FP4 硬件解码与剩余 decode

接续 [decode 方案](inkling2-decode.md)（#346，D1–D5 已完成，小结见其第 5 节）。本文给出下一阶段三条线的
背景、时间去向、原因、方案和验收，按此直接开工。

## 1. 背景

同一客户端（`stream_bench.py`）、RTX 5090、同一制品：

| 指标 | 起点（#346） | 现在（main，#371） | 对照 |
|---|---|---|---|
| HF NVFP4 TPOT（64 token） | 16.6 ms | 6.88 ms | vLLM 6.0 ms |
| HF NVFP4 TPOT（512 token） | 29.4 ms | 7.05 ms | — |
| GGUF `Q8_0` TPOT（64 token） | 21.5 ms | 7.24 ms | llama.cpp 9.0 ms |
| HF TTFT（短 prompt，约 30 token） | 72 ms | 63 ms（服务端 59 ms） | vLLM 32 ms |
| GGUF TTFT（短 prompt） | 84 ms | 75 ms | — |

GGUF 的 decode 已经快过 llama.cpp。剩下两个差距：短 prompt 的 TTFT 约为 vLLM 的两倍，HF decode 还差约 0.9 ms。

测量方法（后续沿用）：

- 端到端：`stream_bench.py` 交替运行 main 与候选（`/tmp/abm.sh A B DIR`，3 轮，64/512 token 输出）。
- decode 时间去向：nsys 按 token 窗口（LM head 之间）算各 kernel 的**独占时间**（PDL 之后 kernel 时长含等待前驱
  的时间，单看时长会误判），脚本 `/tmp/excl.py`。
- TTFT 时间去向：nsys 只取最后一个请求的 kernel 段（预热两次后发一个 `max_tokens=1` 的短 prompt），脚本
  `/tmp/ttft_prof.sh`。

## 2. 短 prompt TTFT

### 2.1 时间去向

HF NVFP4，prompt 约 30 token（走 128 行的窄 prompt 图），一次请求的 GPU 段 52.6 ms，10278 个 kernel，其中间隙
8.0 ms。按独占时间：

| kernel | 时间 | launch 数 | 说明 |
|---|---|---|---|
| `dense_entry`（cuTile 多行投影） | 15.6 ms | 689 | 128 行，含 LM head |
| `expert_major_nvfp4` | 12.7 ms | 88 | 每次约 144 µs |
| `combine_entry` | 5.3 ms | 6144 | 每行一次 launch |
| `inkling_short_conv` | 3.4 ms | 192 | 每次约 17.5 µs |
| `inkling_head_clip` | 2.7 ms | 2176 | 带 log gain 的 clip 每行一次 |
| `expert_major_mxfp8` | 1.6 ms | 8 | |
| `inkling_depth_mix` | 0.8 ms | 208 | |
| 其余 | 约 2.5 ms | | unit norm、norm、attention、append 等 |
| 间隙 | 8.0 ms | | 10278 个 kernel |

### 2.2 原因

1. **按行 launch。** prompt capture 用 `dispatch32`（`resident/batch.rs`）决定一个节点是整块记录还是逐行记录。
   `MoeCombine` 落在 `_ => false`，带 `log_scale` 的 `HeadClip` 也不在整块列表里，于是 128 行各一次 launch，
   而 30 token 的 prompt 只有 30 行是真的。仅这两项就是 8300 次 launch、约 8 ms kernel 时间，外加大部分间隙。
2. **短卷积按通道串行。** prompt 规则（rule 1）一个线程一个通道，沿 128 行顺序走。但输出只依赖输入
   （`out[r] = Σ w·x[r−lag] + x[r]`，开头三行取历史），可以每个 (row, channel) 一个线程并行算，最后由真实的最后
   三行写回历史。
3. **prompt 稠密投影效率低。** 128 行 BF16 投影读一遍全部稠密权重（48 次层应用约 2.85 GB），按带宽下限约
   1.8 ms，按 BF16 tensor core 算力约 3–4 ms；实测 15.6 ms。cuTile rows kernel 在这个形状上没有吃满 tensor core；
   prompt 图最窄是 128 行，30 token 也按 128 行算。
4. **expert-major 接近下限，不是目标。** 30 token × 8 个 expert 约命中 128 个 expert 中的 85%，每次层应用要读
   约 85% 的 expert 权重（w13 约 382 MB、w2 约 191 MB），44 次 NVFP4 层应用合计约 21 GB，按 1.7 TB/s 约 12 ms，
   与实测 12.7 ms 相当。
5. **间隙**主要随 1、2 的 launch 数下降。

### 2.3 方案

| 编号 | 内容 | 预期 | 验收 |
|---|---|---|---|
| T1 | `MoeCombine` 整块记录：combine kernel 一次处理所有行（路由表本就逐行，padding 行路由为 −1），`dispatch32` 把它列入整块 | −5 ms kernel、约 −3 ms 间隙 | `cuda-moe-check` 的 prefill32 路径；TTFT |
| T2 | 带 log gain 的 `HeadClip` 整块记录：kernel 已按 `metadata` 逐行取位置（rule 1），只需放进整块列表并传入 prompt 的位置 | −2.5 ms | `head_clips_read_each_rows_position` 已覆盖跨行变化的 gain |
| T3 | 短卷积 prompt 规则改为 (row, channel) 并行；历史由最后三个真实行写回 | −3 ms | `short_conv` 测试的 Prefill 用例（含 padding 行） |
| T4 | prompt 稠密投影：先在 32/64/128 行上比较 cuTile rows、现有 vendor 路径（cuBLASLt）与按 tile 重排的 cuTile；同时评估给短 prompt 加 32 行 prompt 图（常量 `PREFILL_LANES` 已有，受 arena 预算约束） | 15.6 → ≤ 6 ms | 投影数值对照；TTFT |
| T5 | 间隙随 T1–T3 下降后重测，剩余部分再看是否需要把 prompt 图的小算子也接入 PDL | — | — |

目标：短 prompt TTFT ≤ 35 ms（HF），GGUF 同步下降；中等 prompt 不回退。

注意：prompt capture 与 Qwen 等模型共用，T1、T4 改动共享路径，必须同时测 Qwen3.5-2B 的 TTFT 与 TPOT。

## 3. NVFP4 的硬件 FP4 解码（D6）

### 3.1 背景与依据

`expert_nvfp4` 现在每 token 1.37 ms，约 1.2–1.3 TB/s，瓶颈是解码指令（#363 已把每值从约 12 条整数指令降到
约 3 条）。Blackwell 有 E2M1 → F16 的硬件转换 `cvt.rn.f16x2.e2m1x2`（一次两个值）。实测（nvcc 13.5，2026-12-05）：

- `-arch=sm_120`：ptxas 报 `Feature 'cvt.f16x2.e2m1x2' not supported on .target 'sm_120'`；
- `-arch=sm_120a`、`-arch=sm_120f`：通过。

也就是说必须用架构专属（`a`）或家族（`f`）目标编译。现在所有手写 kernel 都是 `-arch=compute_120` 的 PTX。

### 3.2 方案

- 与[可移植 CUDA 目标方案](../engineering/portable-cuda-targets.md)（#347）一起做：制品按家族编译，`expert-ops`
  增加 `compute_120f` 档；运行时按设备能力选档，不支持的设备退回现有 `compute_120` 的字节置换解码。
- kernel：每 16 字节 code 用 `cvt.rn.f16x2.e2m1x2` 解出 F16 对，再转 F32 与 F32 激活做 FMA，累加仍是 F32，
  不改数值契约（E2M1 → F16 是精确的）。
- 同一档也可用于稠密 NVFP4 投影的解码路径（若有）。

预期：`expert_nvfp4` 1.37 → 约 1.0 ms（1.58 GB/token，1.6 TB/s 下限约 0.98 ms），HF TPOT −0.3 ms。
验收：`packed_expert_banks_match_the_dequantized_reference`、greedy 80/80、A/B。

## 4. 剩余 decode（D7、D8）

### 4.1 时间去向（HF，main，nsys 下每 token 7.08 ms）

| kernel | 时间 | 次数/token |
|---|---|---|
| `expert_nvfp4` | 1.37 ms | 88 |
| `dense_gemv_s1` / `s4` / `s2`（含 LM head 约 0.64 ms） | 2.69 ms | 249 |
| `inkling_depth_mix_cluster` | 0.49 ms | 120 |
| `inkling_attention_f32_cluster` | 0.40 ms | 48 |
| `dense_entry`（router、message gate down 等 cuTile 小投影） | 0.30 ms | 144 |
| `inkling_short_conv` | 0.20 ms | 144 |
| `inkling_unit_norm` | 0.19 ms | 144 |
| `norm_entry` | 0.19 ms | 109 |
| `expert_mxfp8` | 0.18 ms | 8 |
| routing、binary、head clip、gated update、append、glu、combine、unary | 约 0.50 ms | |
| 间隙 | 0.57 ms | 1579 个 kernel |

稠密投影已接近带宽（8600 行组约 1.54 TB/s，LM head 约 1.6 TB/s），不再是主要目标。

### 4.2 方案

| 编号 | 内容 | 预期 |
|---|---|---|
| D7a | message gate 的 `UnitNorm`（两组、单行两个 block，每次约 1.3 µs × 96）改用每行一个 cluster，两组的 RMS 经分布式共享内存交换；或与其后的 `down` 投影换个融合方式（每个 CTA 只算自己需要的那一组）。#369 已测过朴素融合更慢，需先做 microbenchmark | −0.1 ms |
| D7b | gated/global 层的 `Norm`（109 次/token）：这些 norm 后面紧跟的是另一个 norm 或同时喂给 expert，无法并入投影；改为把 message gate 的 `GatedUpdate` 与其后的 `Norm` 合成一次（update 的输出只被 norm 读时） | −0.1 ms |
| D7c | depth mix cluster 每次约 4 µs：sources 的 RMS 在多个 depth mix 之间重复计算，可在 source 产生时顺带写出其逆 RMS，depth mix 直接读 | −0.15 ms |
| D8 | 把 decode 链上剩余的 cuTile 小 kernel（`norm_entry`、`binary_entry`、`unary_entry`、`append_entry`、`combine_entry`、router/down 的 `dense_entry`）换成手写 kernel，以扩大 PDL 覆盖（#365：每条手写 → 手写的边约省 0.21 µs） | 间隙 −0.2 ms |

D7、D8 每项收益约 0.1–0.2 ms，排在 TTFT 与 D6 之后。

## 5. 顺序

1. T1、T2、T3（改动小、收益确定，短 prompt TTFT 约 −13 ms）。
2. T4（需要先做 microbenchmark 定方案）。
3. D6（随 #347 一起，单独 PR）。
4. D7、D8（按收益逐项）。

每项单独 PR，附同一客户端的 A/B（含 Qwen3.5-2B，涉及共享路径时必测）、greedy 80/80、`cuda-moe-check
examples/inkling2-tiny`。
