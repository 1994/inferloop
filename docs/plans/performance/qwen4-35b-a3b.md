# Qwen4-35B-A3B 推理与 DFlash2 推测解码性能报告

- **对应 PR**：[#378](https://github.com/1994/inferloop/pull/378)（NVFP4 接入与 PLE host-mmap 卸载）、[#379](https://github.com/1994/inferloop/pull/379)（双架构 `dense-gemv` / `expert-ops` 融合与 Split-K MMA）、[#380](https://github.com/1994/inferloop/pull/380)（Round 3：宿主机 step-gap 消除、128-bit 向量化 MMA、分组 FP16 TC MoE、`ExactLmHeadIndex`）、**Round 4（本轮）**（128B 合并 `uint4` 256-col NVFP4 TC MoE、单启动确定性 Last-Block Split-K MMA、辅助流异步 `CapturedCommit`、融合 `expert_route_and_compact`、零 spill 手写 GDN verify 与内联 staging、16-warp `dflash_select_walk`）
- **测试日期**：2026-12-07
- **测试模型**：
  - `Qwen4-35B-A3B-NVFP4`（40 层混合 Gated-DeltaNet + Full Attention + Hyper-Connections + 256 选 8 稀疏 MoE，NVFP4 专家权重 + 20.5B Engram/PLE host-mmap 卸载）
  - `Qwen4-35B-A3B-Dflash2`（5 层独立 `DFlash2` 块草稿模型，`block_size=8`，共享目标模型 `embed_tokens` 与 `lm_head`）
  - `Qwen4-35B-A3B-UD-Q4_K_S`（分片 GGUF 量化权重回归对照）

---

## 1. 测试环境与口径

| 维度 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090（32 GiB GDDR7，1,792 GB/s，170 SMs，96 MiB L2，`sm_120`） |
| 驱动 / 工具链 | Linux x86_64，CUDA 13.2，Rust `1.99.1`，`cargo build --release --bin infer --features cuda` |
| 通用启动参数 | `infer --backend cuda serve --package <MODEL> --served-model-name qwen4 --kv-cache-dtype f16 --limit-mm-per-prompt '{"image":0,"video":0}' --gpu-memory-utilization 0.95`（DFlash2 模式附加 `--draft-model <DRAFT>`） |
| 采样口径 | `temperature=0.0`、`stream=true`；每组配置先运行 1 次短 warmup（32 tok），每个测试提示词先预热 1 轮再连续采集 **3 次**，报告中位数与 `[min, max]`；同步通过 `INFER_CUDA_EXECUTION_PROFILE` 记录稳态步级 `execution_wall_us` 与分阶段 `phase_wall_us` |
| 测试负载 | `math`（192 tok，步骤化乘法推理）、`rust`（192 tok，无锁环形队列 Rust 代码生成）、`count`（160 tok，1–80 逗号计数，高接受率上界） |

> **说明**：所有 `infer` 内核均编译为双架构 `sm_90`（含 PDL）+ `sm_80`（Ampere/Ada 便携）PTX，零模型名分支、零环境变量调参旋钮、零非确定性浮点原子归约。

---

## 2. 核心性能演进总览（RTX 5090）

从初始接入（PR #378）到本轮优化完成，四轮实测端到端演进如下（吞吐单位均为 `tok/s`，单步耗时单位 `ms`）：

| 阶段 | 关键优化 | Solo NVFP4 Decode | DFlash2 `math` Decode | DFlash2 `rust` Decode | DFlash2 `count` Decode | DFlash2 整步 Wall |
|---|---|---:|---:|---:|---:|---:|
| **PR #378 基线** | NVFP4 MoE + PLE host-mmap + DFlash2 初步接入 | ~155 | ~210 | ~118 | ~411 | ~16.8 ms |
| **PR #379** | 融合 `expert_swiglu_nvfp4` / `expert_down_combine_nvfp4`、`dense_mma_rows8_sk`、融合 `hc_up_gate`、零复制 PLE 上传 | 187.90 | 280.60 | 151.10 | 600.40 | 12.54 ms |
| **PR #380（Round 3）** | 宿主机 step-gap 消除 + 128-bit `uint4` MMA + 80-reg 分组 FP16 TC MoE + 单次路由压缩 + `ExactLmHeadIndex` + 融合 `dflash_lmhead_topk_int8` | 208.83（峰 210.11） | 384.39 | 196.70 | 827.21（峰 839.65） | 9.03 ms |
| **本轮优化（Round 4）** | 128B `uint4` 256-col NVFP4 TC MoE + 单启动 Last-Block Split-K MMA + 辅助流重叠 `CapturedCommit` + 融合 `expert_route_and_compact` + 零 spill 手写 GDN verify/内联 staging + `dflash_select_walk` | **4.28 ms** 干净单步（见注 1） | **503.01** | **255.67** | **926.46**（峰 928.38） | **7.77 ms**（`p10` 7.52 ms） |
| **相对 Round 3 提升** | — | 干净 GPU 步 `-43 us` | **+30.9%** | **+30.0%** | **+12.0%** | **-14.0% (-1.26 ms)** |
| **相对 PR #378 提升** | — | — | **+139.5% (2.40×)** | **+116.7% (2.17×)** | **+125.4% (2.25×)** | **-53.8% (-9.03 ms)** |

> **注 1（宿主桌面合成器抢占说明）**：Round 4 采样期间测试机存在活跃 Wayland 桌面合成器周期性 GPU 抢占（经 `nsys --cuda-graph-trace=node` 证实每 ~25 ms 引入 172–284 us 单节点/节点间抢占停顿，同时影响未改动的 GGUF 与 Solo 路径）。`nsys` 实测非抢占干净单步 GPU 图耗时：Solo NVFP4 为 **`4,275.8 us`**（优于 Round 3 的 `4,319 us`），GGUF 为 **`4,319 us`**（持平 Round 3 的 `4,332 us`）；带桌面抢占的本轮会话 3 次采样实测中位数同步完整记录于下表。

---

## 3. 分场景 3 次采样详细实测（Round 4 终版）

### 3.1 Solo NVFP4（`Qwen4-35B-A3B-NVFP4`）

| 场景 | 输出 Tokens | Decode 中位数 (`[min, max]`) | E2E 中位数 | TTFT 中位数 | Max TPOT 中位数 |
|---|---:|---:|---:|---:|---:|
| `math` | 192 | **199.66 tok/s** (`[199.22, 199.86]`) | **189.45 tok/s** | 57.18 ms | 5.40 ms |
| `rust` | 192 | **199.17 tok/s** (`[198.66, 199.74]`) | **188.93 tok/s** | 56.65 ms | 5.46 ms |
| `count` | 160 | **198.11 tok/s** (`[197.96, 199.02]`) | **186.43 tok/s** | 56.21 ms | 5.57 ms |

- 非抢占干净单步 GPU 图耗时（`nsys`）：**`4,275.8 us`**（较 Round 3 的 `4,319 us` 降低 `43 us`）。
- 会话 `execution_wall_us`（含桌面合成器周期抢占）：`4,633 us` 中位数（`p10 = 4,438 us`，`p90 = 4,698 us`，其中 `slot_decode` 中位数 `4,601 us`，`p10 = 4,407 us`）。
- 启动加载期构建 `ExactLmHeadIndex`（`248,320 × 2,048` 每行 offset-INT8 + F64 残差范数，占用 `487 MiB`）仅耗时 **`25 ms`**。

### 3.2 DFlash2 NVFP4（`Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`）

| 场景 | 输出 Tokens | Decode 中位数 (`[min, max]`) | E2E 中位数 | TTFT 中位数 | Max TPOT 中位数 |
|---|---:|---:|---:|---:|---:|
| `math` | 192 | **503.01 tok/s** (`[495.58, 503.48]`) | **390.48 tok/s** | 111.99 ms | 8.65 ms |
| `rust` | 192 | **255.67 tok/s** (`[254.72, 256.63]`) | **223.39 tok/s** | 111.53 ms | 8.82 ms |
| `count` | 160 | **926.46 tok/s** (`[920.14, 928.38]`) | **563.74 tok/s** | 112.20 ms | 8.62 ms |

稳态步级耗时拆解（`INFER_CUDA_EXECUTION_PROFILE`，`n = 632` 步中位数）：

| 阶段 | PR #379 | Round 3（PR #380） | Round 4 终版 | 相对 Round 3 降幅 |
|---|---:|---:|---:|---:|
| `draft_propose`（5 层 DFlash2 + `lm_head` top-16 + `dflash_select_walk`） | 1,898 us | 973 us | **982 us**（`p10 = 946 us`） | +9 us（`select_walk` 34.6 → 13.1 us） |
| `verify`（40 层 8-lane 目标验证 + 精确 `lm_head`） | 8,804 us | 7,628 us | **6,599 us**（`p10 = 6,318 us`） | **-1,029 us (-13.5%)** |
| `slot_decode`（verify + aux-commit + propose） | ~12,150 us | 8,694 us | **7,686 us**（`p10 = 7,396 us`） | **-1,008 us (-11.6%)** |
| `execution_wall_us`（整步端到端） | 12,540 us | 9,032 us | **7,770 us**（`p10 = 7,519 us`） | **-1,262 us (-14.0%)** |

### 3.3 GGUF `UD-Q4_K_S` 回归校验（`Qwen4-35B-A3B-UD-Q4_K_S`）

本轮优化不触及 GGUF 量化权重计算核心，干净单步耗时持平 Round 3（无内核退化）：

| 场景 | 输出 Tokens | Decode 中位数 (`[min, max]`) | E2E 中位数 | TTFT 中位数 | Max TPOT 中位数 |
|---|---:|---:|---:|---:|---:|
| `math` | 192 | **203.26 tok/s** (`[201.51, 203.57]`) | **189.35 tok/s** | 74.06 ms | 5.45 ms |
| `rust` | 192 | **201.28 tok/s** (`[200.84, 202.36]`) | **187.76 tok/s** | 73.47 ms | 5.50 ms |
| `count` | 160 | **202.68 tok/s** (`[199.10, 203.13]`) | **186.67 tok/s** | 73.04 ms | 5.31 ms |

- 稳态单步 `slot_decode`：`p10 = 4,330 us`（非抢占最低 `4,319 us`，与 Round 3 中位数 `4,332 us` 一致）；会话中位数 `4,501 us`（`execution_wall_us` 中位数 `4,563 us`、`p10 = 4,361 us`，受同机桌面合成器抢占影响）。

---

## 4. 关键技术优化拆解

### 4.1 Round 4（本轮新增）

1. **128B 合并 `uint4` 256-col NVFP4 TC MoE + 并行 2-Warp 路由压缩（`verify` 大幅降耗，有效带宽 ~1,575 GB/s）**
   - `expert_compact_routes` 改写为 64-thread 2-warp 并行归约（`24 regs, 0 B spill`）：40 层耗时从 `698 us` 压至 `107 us`（`-591 us`）。
   - `expert_grouped_swiglu_nvfp4_256` 与 `expert_grouped_down_nvfp4_256` 直接 E2M1 → FP16 解码（`e4m3_to_h2` + `decode4_e2m1_f162`）+ 128B 合并 `uint4` 加载与 warp-shuffle 转置，全程 `0 B spill`；`SwiGLU` 40 层总耗时由 `1,984 us` 降至 `1,079–1,128 us`。
2. **单启动确定性 Last-Block Split-K BF16 MMA + 1-Warp-Per-Stream HC Up-Gate（消除每步 247 次 `dense_mma_reduce` 启动）**
   - `dense_mma_rows8_sk_lb` / `dense_mma_rows16_sk_lb` 在 `scratch` 尾部预留自复位原子计数器，经 `__threadfence()` 与 L2 一致 `__ldcg` 按固定 `0..split_k-1` 顺序完成确定性归约，消除全部 `247` 次独立 reduce 启动（`-214 us` excl）。
   - `project_mma_hc_up_gate_rows` 对 `streams == 4 && columns % 32 == 0` 启用单 warp 负责单流快路径（`__syncthreads()` 由 8 次减至 1 次）。
3. **辅助 CUDA 流异步重叠 `CapturedCommit`（隐藏 30 层 recurrent commit）**
   - 在 `Device` 与 `cuda-kernels` 合同层新增轻量无计时事件 `SyncEvent` 与 `Device::with_new_stream()` / `wait_event()`。
   - `CapturedCommit` 将 30 层 `conv_commit` + `delta_commit`（`~273 us/step`）捕获并提交至辅助 CUDA 流，与 `DFlash2::ingest_verified` + `propose` 并行重叠；主计算流在下次读取或导出状态前通过 `cuStreamWaitEvent` 零宿主阻塞同步。
4. **融合路由压缩 + 零 Spill 手写 GDN Verify/内联 Staging + 16-Warp `dflash_select_walk`**
   - `expert_route_and_compact` 将 `MoeRoute` softmax+top-k 与唯一专家桶压缩融合至单 CTA，彻底消除全部 40 次独立 `expert_compact_routes` 启动（`-107 us`）；同步提供零 spill `expert_route_topk`。
   - 手写零 spill `gdn_conv_verify_lanes`（`39 regs`）与双缓冲 `gdn_delta_verify_lanes_bf16/f32`（`72 regs`），并在 verify 阶段直接内联写出 commit 所需的 staged 缓冲，彻底消除全部 120 次 `cuMemcpyDtoDAsync` staging 节点（`-141.5 us`）并将 GDN verify 大幅提速。
   - `dflash_select_walk` 用 16-warp 并行格点搜索替代单线程扫描，将 `select_walk` 由 `34.6 us` 压至 `13.1 us`。

### 4.2 Round 3（PR #380 既有基线）

1. **宿主机步间空洞消除（Solo `-200 us/tok`，DFlash2 `-545 us/step`）**
   - `View::refresh_after_step` 在稳态 decode 步跳过每步两次 `cuMemGetInfo` 与 `execution_profile()` 字符串克隆，仅在 prefix 或显存预算变化时重查。
   - `Device::fence()` 先执行非阻塞 `cuStreamQuery`，流已完成时直接跳过 `cuLaunchHostFunc` 异步往返。
   - `runtime` 针对 GPU 已裁决的 plain-greedy token 直接内联提交，省去 `generated` 向量克隆与 `OutputWorker` 线程往返，下一步 decode 在同一 scheduler tick 内派发。
   - `OutputCredit::drop` 仅在满载释放时唤醒调度器，消除冗余 `notify()`。
2. **128-bit `uint4`/`float4` 向量化零 Shuffle BF16 MMA（`verify -539 us`，`draft_propose -520 us`）**
   - `dense_gemv.cu` 中 `project_mma_rows` 与 `project_mma_hc_up_gate_rows` 在 `columns % 128 == 0` 时启用 128-bit 合并加载的双 MMA `K_STEP = 128` 循环，并针对 `columns == 256` 跨流寄存器预加载 `lo`。
3. **80-Register 零 Spill 专家分组 FP16 Tensor Core NVFP4 MoE + 单次路由压缩（`verify -800 us`）**
   - `expert_compact_routes` 与 `RouteCompaction::ReuseScratch` 复用路由表；`expert_combine_routes` 保持固定 rank 顺序确定性加权归约，无浮点 `atomicAdd`。
4. **`ExactLmHeadIndex` 100% 精确 BF16 剪枝与融合 `DFlash2` Top-K（Solo `-325 us/tok`，`verify -440 us`，`draft_propose -400 us`）**
   - 加载期用 `25 ms` 将 BF16 `lm_head` 量化为每行对称 offset-INT8 并记录 F64 精确残差范数（仅占用 `487 MiB`，且要求至少保留 `4 GiB` 剩余显存才启用），通过 Cauchy-Schwarz 严格上下界剪枝 >99.9% 词表行，保证 **100% 比特精确的 BF16 argmax**；`DFlash2` 草稿复用同一份共享 INT8 索引并直接输出 `[rows, 16]` 候选。

---

## 5. 正确性与数值精度校验

- **PTX 制品与跨代校验**：`python3 tools/cuda/kernels.py verify` 全部 `19/19` 通过（`dense-gemv`、`expert-ops` 均含 `sm_90` + `sm_80` 双架构，`hyper-ops` 含 `sm_90` + `sm_75` 双架构），本轮新增全部 10 个内核经 `ptxas -v` 验证均为 `0 B` 栈帧、`0 B` spill。
- **GPU 算子单测（RTX 5090）**：
  - `resident::dense_group::tests`（4/4 通过，覆盖 `dense_mma_rows8_sk_lb` / `rows16_sk_lb` 与 1-warp-per-stream `hc_up_gate`）、`resident::exact_lm_head::tests`（4/4 通过）。
  - `resident::moe::packed_tests::nvfp4_fused_swiglu_and_down_combine_match_reference`（1/1 通过，覆盖 `expert_route_and_compact` + `expert_grouped_{swiglu,down}_nvfp4_256`）。
  - `resident::recurrent_prefill::integration_tests`（5/5 通过，覆盖 `gdn_conv_verify_lanes` + `gdn_delta_verify_lanes_bf16` 及内联 staging）、`resident::slot_batch::draft_tests`（6/6 通过）、`resident::dflash2`（3/3 通过）。
- **端到端 Greedy 一致性（Solo NVFP4 vs DFlash2 NVFP4）**：`math`（319/319 chars）与 `count`（160/160 chars）**100% 逐字完全一致**；`rust` 前 161 chars 完全一致，后续受 `M=1` F32 GEMV 与 `M=8` BF16 MMA / FP16 TC 间既有 1-ULP 浮点平局分岔影响（与 `main` 基线一致）。
- **工程门禁**：`make test-cuda-hosted`、`make test-kernels-aot`、`cargo fmt --all --check`、`python3 tools/check/policy.py`、`python3 tools/check/layout.py`、`make check-rust`、`make check-tools` 全绿。

---

## 6. 剩余空间与后续方向

与单卡 `sm_120a` 专用极致实现相比，当前在保持双架构通用性与 BF16 无损主干的前提下，仍有以下清晰优化空间：

1. **融合小算子（`verify` 约 `~1.0 ms` 潜力）**：将 `grouped_rms_norm`（84 次）、`norm`（50 次）与后续 `dense_mma_rows8` 融合，以及将 `moe_route` / `sigmoid` / `stream_scatter_add` 等逐元素链进一步合并。
2. **可选权重降精度主干**：当前 GDN / QSA / Hyper-Connection 主干权重保持无损 BF16（`~10.5 GiB` 读流量）；若引入可选 FP8/FP6 静态权重路径，可将 `verify` 与 `Solo` 带宽下限进一步压低，但需按质量门禁独立评估精度与接受率。
3. **原生 Blackwell `sm_120a` FP4/FP8 MMA（可选 sidecar 档）**：在保持 `sm_80`/`sm_90` 便携路径不变的前提下，为 Blackwell 引入原生 `tcgen05` / block-scaled FP4 MMA 核以进一步压低 NVFP4 MoE 算力与解码开销。
