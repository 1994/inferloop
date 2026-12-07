# Qwen4-35B-A3B 推理与 DFlash2 推测解码性能报告

- **对应 PR**：[#378](https://github.com/1994/inferloop/pull/378)（NVFP4 接入与 PLE host-mmap 卸载）、[#379](https://github.com/1994/inferloop/pull/379)（双架构 `dense-gemv` / `expert-ops` 融合与 Split-K MMA）、本轮优化（宿主机 step-gap 消除、128-bit 向量化 MMA、80-reg 专家分组 FP16 Tensor Core MoE、`ExactLmHeadIndex` 100% 精确 BF16 剪枝与融合 `DFlash2` top-k）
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

从初始接入（PR #378）到本轮优化完成，三轮实测端到端演进如下（吞吐单位均为 `tok/s`，单步耗时单位 `ms`）：

| 阶段 | 关键优化 | Solo NVFP4 Decode | DFlash2 `math` Decode | DFlash2 `rust` Decode | DFlash2 `count` Decode | DFlash2 整步 Wall |
|---|---|---:|---:|---:|---:|---:|
| **PR #378 基线** | NVFP4 MoE + PLE host-mmap + DFlash2 初步接入 | ~155 | ~210 | ~118 | ~411 | ~16.8 ms |
| **PR #379** | 融合 `expert_swiglu_nvfp4` / `expert_down_combine_nvfp4`、`dense_mma_rows8_sk`、融合 `hc_up_gate`、零复制 PLE 上传 | 187.90 | 280.60 | 151.10 | 600.40 | 12.54 ms |
| **本轮优化（Round 3）** | 宿主机 step-gap 消除 + 128-bit `uint4` MMA + 80-reg 分组 FP16 TC MoE + 单次路由压缩 + `ExactLmHeadIndex`（100% 精确 BF16 剪枝）+ 融合 `dflash_lmhead_topk_int8` | **208.83**（峰 210.11） | **384.39** | **196.70** | **827.21**（峰 839.65） | **9.03 ms** |
| **相对 PR #379 提升** | — | **+11.1%** | **+37.0%** | **+30.2%** | **+37.8%** | **-28.0% (-3.51 ms)** |
| **相对 PR #378 提升** | — | **+34.7%** | **+83.0%** | **+66.7%** | **+101.3% (2.01×)** | **-46.3%** |

---

## 3. 分场景 3 次采样详细实测（本轮终版）

### 3.1 Solo NVFP4（`Qwen4-35B-A3B-NVFP4`）

| 场景 | 输出 Tokens | Decode 中位数 (`[min, max]`) | E2E 中位数 | TTFT 中位数 | Max TPOT 中位数 |
|---|---:|---:|---:|---:|---:|
| `math` | 192 | **208.83 tok/s** (`[207.49, 209.23]`) | **197.61 tok/s** | 57.01 ms | 5.21 ms |
| `rust` | 192 | **208.82 tok/s** (`[206.88, 210.11]`) | **197.77 tok/s** | 56.16 ms | 5.18 ms |
| `count` | 160 | **207.61 tok/s** (`[206.77, 208.78]`) | **194.46 tok/s** | 55.77 ms | 5.47 ms |

- 稳态单步 `execution_wall_us`：**`4,347 us` 中位数**（`p10 = 4,341 us`，`p90 = 4,365 us`，其中 `slot_decode = 4,319 us`）。
- 宿主机步间开销（`wall - slot_decode`）已压至 **`~28 us`**。
- 启动加载期构建 `ExactLmHeadIndex`（`248,320 × 2,048` 每行 offset-INT8 + F64 残差范数，占用 `487 MiB`）仅耗时 **`25 ms`**。

### 3.2 DFlash2 NVFP4（`Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`）

| 场景 | 输出 Tokens | Decode 中位数 (`[min, max]`) | E2E 中位数 | TTFT 中位数 | 相对 Solo Decode 加速 |
|---|---:|---:|---:|---:|---:|
| `math` | 192 | **384.39 tok/s** (`[382.12, 384.93]`) | **315.32 tok/s** | 110.93 ms | **1.84×** |
| `rust` | 192 | **196.70 tok/s** (`[196.24, 196.84]`) | **177.40 tok/s** | 110.07 ms | 0.94×（低接受率长代码） |
| `count` | 160 | **827.21 tok/s** (`[823.00, 839.65]`) | **528.47 tok/s** | 110.14 ms | **3.98×** |

稳态步级耗时拆解（`INFER_CUDA_EXECUTION_PROFILE`，中位数）：

| 阶段 | PR #379 | 本轮终版 | 绝对降幅 | 降幅比例 |
|---|---:|---:|---:|---:|
| `draft_propose`（5 层 DFlash2 + `lm_head` top-16 + lattice walk） | 1,898 us | **973 us** | **-925 us** | **-48.7%** |
| `verify`（40 层 8-lane 目标验证 + 精确 `lm_head`） | 8,804 us | **7,628 us** | **-1,176 us** | **-13.4%** |
| `slot_decode`（verify + commit + propose） | ~12,150 us | **8,694 us** | **-3,456 us** | **-28.4%** |
| `execution_wall_us`（整步端到端） | 12,540 us | **9,032 us**（`p10 = 8,810 us`） | **-3,508 us** | **-28.0%** |

### 3.3 GGUF `UD-Q4_K_S` 回归校验（`Qwen4-35B-A3B-UD-Q4_K_S`）

本轮优化同步惠及 GGUF 解码路径，无任何性能退化：

| 场景 | 输出 Tokens | Decode 中位数 (`[min, max]`) | E2E 中位数 | TTFT 中位数 | Max TPOT 中位数 |
|---|---:|---:|---:|---:|---:|
| `math` | 192 | **207.84 tok/s** (`[206.72, 207.93]`) | **193.60 tok/s** | 72.74 ms | 5.54 ms |
| `rust` | 192 | **210.59 tok/s** (`[209.22, 211.01]`) | **196.20 tok/s** | 71.73 ms | 5.14 ms |
| `count` | 160 | **209.24 tok/s** (`[205.01, 209.72]`) | **192.10 tok/s** | 72.28 ms | 5.16 ms |

- 稳态单步 `execution_wall_us`：**`4,332 us` 中位数**（`p10 = 4,320 us`，`p90 = 4,350 us`）。

---

## 4. 关键技术优化拆解

1. **宿主机步间空洞消除（Solo `-200 us/tok`，DFlash2 `-545 us/step`）**
   - `View::refresh_after_step` 在稳态 decode 步跳过每步两次 `cuMemGetInfo` 与 `execution_profile()` 字符串克隆，仅在 prefix 或显存预算变化时重查。
   - `Device::fence()` 先执行非阻塞 `cuStreamQuery`，流已完成时直接跳过 `cuLaunchHostFunc` 异步往返。
   - `runtime` 针对 GPU 已裁决的 plain-greedy token 直接内联提交，省去 `generated` 向量克隆与 `OutputWorker` 线程往返，下一步 decode 在同一 scheduler tick 内派发。
   - `OutputCredit::drop` 仅在满载释放时唤醒调度器，消除冗余 `notify()`。
2. **128-bit `uint4`/`float4` 向量化零 Shuffle BF16 MMA（`verify -539 us`，`draft_propose -520 us`）**
   - `dense_gemv.cu` 中 `project_mma_rows` 与 `project_mma_hc_up_gate_rows` 在 `columns % 128 == 0` 时启用 128-bit 合并加载的双 MMA `K_STEP = 128` 循环，并针对 `columns == 256` 跨流寄存器预加载 `lo`。
3. **80-Register 零 Spill 专家分组 FP16 Tensor Core NVFP4 MoE + 单次路由压缩（`verify -800 us`）**
   - `expert_compact_routes` 用单 CTA `__shared__` warp-ballot（`0 B` 栈帧、`40 regs`）将 8×8 路由压缩为确定性唯一活跃专家桶，并在同一 MoE 层的 `SwiGLU` 与 `Down+Combine` 间通过 `RouteCompaction::ReuseScratch` 复用路由表（省去每步 40 次重复压缩启动）。
   - `expert_grouped_swiglu_nvfp4` 与 `expert_grouped_down_nvfp4` 采用 32B 合并 `uint2` 加载 + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`，配合 `__launch_bounds__(128, 6)` 压至 `80 regs / 0 B spill`（24 warps/SM）。
   - `expert_combine_routes` 保持固定 rank 顺序确定性加权归约，无浮点 `atomicAdd`。
4. **`ExactLmHeadIndex` 100% 精确 BF16 剪枝与融合 `DFlash2` Top-K（Solo `-325 us/tok`，`verify -440 us`，`draft_propose -400 us`）**
   - 加载期用 `25 ms` 将 BF16 `lm_head` 量化为每行对称 offset-INT8（`u = q + 128`，利用 `PRMT(0x64646464) - 1152.0` 仅 2 条指令精确解包为 FP16）并记录 F64 精确残差范数（仅占用 `487 MiB`，且要求至少保留 `4 GiB` 剩余显存才启用）。
   - 目标 `plain_greedy` 解码（`SlotDecodeGraph` `B=1..8` 与 `SlotVerifyGraph` `B=8`）通过 `lmhead_prepare_x` 计算精确 L2 范数与激活 FP16 误差范数，在 INT8 扫描阶段用严格 Cauchy-Schwarz 上下界剪枝掉 >99.9% 词表行，仅对幸存候选（溢出时自动回退全词表）运行精确 BF16 → F32 点积，实现 **100% 比特精确的 BF16 argmax**（含最小 ID 平局裁决与非有限值拒绝）。
   - `DFlash2` 草稿复用同一份共享 INT8 索引（`0` 额外显存），通过 `dflash_lmhead_topk_int8`（512 CTAs）+ 寄存器驻留 `dflash_top_finish` 直接输出 `[rows, 16]` 候选，完全消除 `8 MiB` logits 写回与 `cuTile` `top_partial` 启动。

---

## 5. 正确性与数值精度校验

- **PTX 制品与跨代校验**：`python3 tools/cuda/kernels.py verify` 全部 `19/19` 通过（`dense-gemv` + `expert-ops` 均含 `sm_90` 与 `sm_80` 双架构），新增 7 个内核经 `ptxas -v` 验证均为 `0 B` 栈帧、`0 B` spill。
- **GPU 算子单测（RTX 5090）**：
  - `resident::exact_lm_head::tests`（4/4 通过）：覆盖 `B=1/8`、`K=256/384`、最小 ID 平局、零输入、NaN 拒绝、超 `8192` 溢出全量回退、极端离群激活（`5000×`）与同图多次重放一致性、以及 `dflash_lmhead_topk_int8` 独立 F64 参考对照。
  - `resident::dense_group::tests`（4/4 通过）、`resident::moe::packed_tests::nvfp4_fused_swiglu_and_down_combine_match_reference`（1/1 通过，含 `RouteCompaction::ReuseScratch`）、`resident::dflash2::budget_tests`（1/1 通过）。
- **端到端 Solo Greedy 一致性**：对比 `temperature=0.0`（`ExactLmHeadIndex` 路径）与 `temperature=1e-6, top_k=1`（全量 BF16 `lm_head` 路径），`math`（491 chars）、`rust`（863 chars）、`count`（160 chars）三项输出 **100% 逐字完全一致**。
- **工程门禁**：`make test-cuda-hosted`（含 `cli-cuda` 36/36）、`make test-kernels-aot`（`cuda-aot` 13/13、`cuda-aot-host` 214/214）、`cargo fmt --all --check`、`make check-rust`、`make check-tools`、`python3 tools/check/layout.py` 全绿。

---

## 6. 剩余空间与后续方向

与单卡 `sm_120a` 专用极致实现相比，当前在保持双架构通用性与 BF16 无损主干的前提下，仍有以下清晰优化空间：

1. **融合小算子（`verify` 约 `~1.0 ms` 潜力）**：将 `grouped_rms_norm`（84 次）、`norm`（50 次）与后续 `dense_mma_rows8` 融合，以及将 `moe_route` / `sigmoid` / `stream_scatter_add` 等逐元素链进一步合并。
2. **可选权重降精度主干**：当前 GDN / QSA / Hyper-Connection 主干权重保持无损 BF16（`~10.5 GiB` 读流量）；若引入可选 FP8/FP6 静态权重路径，可将 `verify` 与 `Solo` 带宽下限进一步压低，但需按质量门禁独立评估精度与接受率。
3. **原生 Blackwell `sm_120a` FP4/FP8 MMA（可选 sidecar 档）**：在保持 `sm_80`/`sm_90` 便携路径不变的前提下，为 Blackwell 引入原生 `tcgen05` / block-scaled FP4 MMA 核以进一步压低 NVFP4 MoE 算力与解码开销。
