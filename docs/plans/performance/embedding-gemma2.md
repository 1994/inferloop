# EmbeddingGemma 2 推理与高并发服务性能报告

- **对应 PR**：[#353](https://github.com/1994/inferloop/pull/353)（commit `83c7debf`）、[#356](https://github.com/1994/inferloop/pull/356)（commit `1bb1b8ef`，平台化、全内核 Autotune 与高并发优化）
- **测试日期**：2026-12-04
- **测试模型**：`google/embeddinggemma-2`（HF SafeTensors BF16，含 16 层 Gemma4 ViT）、`unsloth/embeddinggemma-2-GGUF`（`BF16` / `Q8_0` / `UD-Q4_K_XL` 及 `mmproj-BF16.gguf`）

---

## 1. 测试环境与口径

| 维度 | CUDA 节点（RTX 5090） | Metal 节点（Apple Silicon） |
|---|---|---|
| 硬件 | NVIDIA GeForce RTX 5090（32 GiB，`sm_120`，170 SMs） | Apple Silicon（Metal） |
| 构建配置 | `make local-build`（`--release --features cuda`，默认全内核 load-time autotune 开启） | `cargo build --release`（默认 Metal 后端） |
| 对比基线 | **vLLM**（`--runner pooling --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.85`）；**PyTorch SDPA**（进程内 `transformers AutoModel`, `torch.bfloat16`） | PyTorch BF16 基准向量 |
| 测量口径 | 同构精确 `64 / 256 / 512` token prompt；单客户端批测 `warmup=5` + `15–25` 次取 p50；多客户端并发压测统计吞吐（QPS / tok/s）与 `p50 / p95 / p99`；测试前确认 GPU 空闲 | 默认启动参数（无需额外 flag），验证长文本、批隔离、Matryoshka-128 base64 与吞吐 |

所有 `infer` 测试均使用默认 `infer serve --backend cuda`（开启全内核 load-time autotune）：首次在某台新 GPU 上加载耗时约 `7 s` 测量并验证全部 18 个算子几何形状，写入 `~/.cache/infer-cuda/tuning.json`；后续每次启动 `1 ms` 命中缓存（总模型加载耗时 `215–249 ms`）。

---

## 2. 核心性能演进概览

从初版接入到完成全内核硬件自适应 Autotune 与高并发平台优化的实测跃迁（RTX 5090，HF BF16）：

| 阶段 | 关键瓶颈 / 改动 | 峰值文本吞吐（HTTP） | 峰值 `64×1` 并发 QPS | 图文 `224×224` 吞吐 |
|---|---|---:|---:|---:|
| 初版（优化前） | 零 KV 编码器走 prefix-cache 导致 `bs=64` 拆成 9 个串行步；`BR=16` 注意力与未融合逐元素算子 | ~240k tok/s（低于 vLLM） | 未测 | 逐图临时分配 + 中途 sync |
| PR #353 终版 | 跳过编码器 prefix 查询 + 单步整批打包；XOR-swizzled `ldmatrix.x4` FlashAttention-2 + 融合 `post_norm_res_rmsnorm` + 行共享 RoPE + `uint4` GeLU | **370.7k tok/s**（文本）/ **384.1k tok/s**（token ID） | 受 64 槽位与 per-request `inspect()` 限制 | `~56 img/s`（单并发 `13.50 ms`） |
| PR #356 通用 PTX 版 | 跨架构 `sm_80+` PTX + 常驻 `VisionWorkspace` + 多图 varlen ViT + `SubmitBatch` + `ServedModel` 缓存 + 双缓冲流水线 | **381.6k tok/s**（`256×32`）；`256×256` 达 **364.7k tok/s** | **3,781.9 QPS**（超 vLLM +57.1%） | **114.9 img/s**（conc=8，单并发 `13.16 ms`） |
| **PR #356 全内核 Autotune 终版** | **全部 25 个内核纳入 `tuning::encoder`（Attention Wide/Compact、Norm Block256/Block128Vec/Paired256Vec、QKV Row/Head、Vision RoPE Warps1/4/8、1D Block128/256/512）+ 硬件推导并发上限** | **384.5k tok/s**（单请求 `256×32`）；**387.0k tok/s**（并发 `256×8`）；`256×256` 达 **373.6k tok/s** | **3,876.4 QPS**（超 vLLM **+61.1%**，p99 降 **2.26×**） | **122.8 img/s**（conc=8，单并发 **`80.6 img/s` / `12.28 ms`**） |

---

## 3. 全内核硬件自适应 Autotune 实测结果（RTX 5090）

在全新 `INFER_CUDA_TUNING_TABLE` 下冷启动实测：全部 **18 个算子形状**经 CUDA Graph 录制 + 冷/热 L2 成对 AB 搜索 + 逆序 BA 确认 + 完整输出校验（位级精确 / Norm 容差上界），总耗时 **`7,042 ms`**（0 回退 / 0 拒绝）；二次启动 **`1 ms`** 全命中缓存：

| 算子家族 | 几何形状 | 基线方案 | RTX 5090 自动选优结果 | Cold 加速 | Warm 加速 | 校验方式 |
|---|---|---|---|---:|---:|---|
| **Vision QKV + 2D RoPE** | `heads=12, d=64` | `Warps1` (32t) | **`Warps8` (256t)** | **1.63× (+63.3%)** | **2.25× (+125.3%)** | 逐比特一致 |
| **Vision Post-Norm-Residual** | `dim=768` | `Block256` | **`Block128Vec` (64-bit `uint2`)** | **1.63× (+63.3%)** | **1.47× (+47.3%)** | 容差上界校验 |
| **Vision Post-Norm + Next RMSNorm** | `dim=768` | `Block256` | **`Block128Vec` (64-bit `uint2`)** | **1.57× (+57.1%)** | **1.47× (+46.9%)** | 容差上界校验 |
| **Vision RMSNorm** | `dim=768` | `Block256` | **`Paired256Vec` (2 行/CTA `uint2`)** | **1.43× (+42.7%)** | **1.40× (+40.0%)** | 容差上界校验 |
| **Vision Attention (`d64`)** | `q=12, kv=12, d=64` | `Wide` (`BR=64`) | **`Compact` (`BR=32`, 8 KiB smem)** | **1.24× (+24.3%)** | **1.24× (+23.9%)** | 逐比特一致 |
| **Text Post-Norm + Next RMSNorm** | `dim=512` | `Block256` | **`Paired256Vec` (2 行/CTA `uint2`)** | **1.04× (+4.1%)** | **1.20× (+20.4%)** | 容差上界校验 |
| **Text RMSNorm** | `dim=512` | `Block256` | **`Block128Vec` (64-bit `uint2`)** | **1.07× (+7.0%)** | **1.15× (+14.6%)** | 容差上界校验 |
| **Sequence Pooling** | `hidden=512` | `Threads256` | **`Threads128`** | **1.03× (+2.7%)** | **1.09× (+8.7%)** | 逐比特一致 |
| **Text Attention (`d256` / `d512`)** | `d=256 (w=512)` / `d=512` | `Wide` | `Wide`（RTX 5090 实测最优） | `1.00×` | `1.00×` | 逐比特一致 |
| **Text QKV + RoPE** | `d=256` / `d=512` | `RowBlock` | `RowBlock`（实测最优） | `1.00×` | `1.00×` | 逐比特一致 |
| **1D Elementwise**（5 个算子） | `gelu/ple/embed/pos/scatter` | `Threads256` | `Threads256`（实测最优） | `1.00×` | `1.00×` | 逐比特一致 |
| **并发上限推导** | `sm_120, 170 SMs, 27.4 GiB` | 无硬编码 | `activation=57,352 B/tok → memory_bound=501, sm_bound=256 → selected=256` | — | — | 单元测试 + 实机日志 |

在不同 GPU 上（如 A100 `164 KiB` smem / H100 `228 KiB` smem / RTX 3090·4090 `100 KiB` smem / 8 GiB 小显存卡），首次加载会自动按本机真实硬件重新测出该卡最优的 Attention tile、Norm 向量化宽度、Warp 打包数、Block 线程数与显存安全并发上限，无需任何手动调参或环境变量。

---

## 4. 单客户端批处理吞吐与延迟

### 4.1 同构 `64 / 256 / 512` token 对比矩阵（`infer` vs `vLLM` vs `PyTorch SDPA`）

在完全相同的 `64 / 256 / 512` token 输入上，`infer` 在 **12 / 12 全部矩阵档位**全面领先 **vLLM（+11% ~ +148%）** 与 **进程内 PyTorch SDPA（+33% ~ +591%）**：

| 形状 (`L×B`) | 总 Tokens | `infer` HF BF16（文本 HTTP） | `infer` HF BF16（token ID） | `infer` GGUF UD-Q4_K_XL（文本） | `vLLM` BF16（文本 HTTP） | `PyTorch` SDPA（进程内） | `infer` vs `vLLM` | `infer` vs `PyTorch` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64×1` | 64 | **1.60 ms (39.9k/s)** | **1.51 ms (42.3k/s)** | 1.59 ms (40.4k/s) | 3.97 ms (16.1k/s) | 11.06 ms (5.8k/s) | **2.48× (+148%)** | **6.91×** |
| `64×8` | 512 | **3.10 ms (165.3k/s)** | **2.82 ms (181.7k/s)** | 3.01 ms (170.2k/s) | 7.56 ms (67.8k/s) | 11.16 ms (45.9k/s) | **2.44× (+144%)** | **3.60×** |
| `64×32` | 2,048 | **7.79 ms (263.0k/s)** | **7.33 ms (279.6k/s)** | 7.71 ms (265.7k/s) | 13.88 ms (147.5k/s) | 11.67 ms (175.4k/s) | **1.78× (+78%)** | **1.50×** |
| `64×64` | 4,096 | **13.89 ms (294.9k/s)** | **13.67 ms (299.5k/s)** | 14.42 ms (284.0k/s) | 22.78 ms (179.8k/s) | 18.41 ms (222.4k/s) | **1.64× (+64%)** | **1.33×** |
| `256×1` | 256 | **2.73 ms (93.6k/s)** | **2.63 ms (97.5k/s)** | 3.01 ms (84.9k/s) | 3.64 ms (70.2k/s) | 10.87 ms (23.6k/s) | **1.33× (+33%)** | **3.98×** |
| `256×8` | 2,048 | **6.59 ms (310.9k/s)** | **6.50 ms (314.9k/s)** | 6.98 ms (293.5k/s) | 11.35 ms (180.4k/s) | 11.58 ms (176.9k/s) | **1.72× (+72%)** | **1.76×** |
| `256×32` | 8,192 | **21.31 ms (384.5k/s)** | **21.33 ms (384.1k/s)** | 21.91 ms (373.9k/s) | 35.08 ms (233.5k/s) | 35.85 ms (228.5k/s) | **1.65× (+65%)** | **1.68×** |
| `256×64` | 16,384 | **43.56 ms (376.2k/s)** | **45.62 ms (359.2k/s)** | 47.19 ms (347.2k/s) | 66.33 ms (247.0k/s) | 72.83 ms (225.0k/s) | **1.52× (+52%)** | **1.67×** |
| `512×1` | 512 | **4.38 ms (116.9k/s)** | **4.01 ms (127.6k/s)** | 4.42 ms (115.8k/s) | 4.84 ms (105.8k/s) | 11.80 ms (43.4k/s) | **1.11× (+11%)** | **2.69×** |
| `512×8` | 4,096 | **12.62 ms (324.5k/s)** | **11.84 ms (345.9k/s)** | 12.12 ms (338.0k/s) | 20.49 ms (199.9k/s) | 22.99 ms (178.1k/s) | **1.62× (+62%)** | **1.82×** |
| `512×32` | 16,384 | **51.97 ms (315.3k/s)** | **50.08 ms (327.1k/s)** | 51.94 ms (315.4k/s) | 70.07 ms (233.8k/s) | 86.15 ms (190.2k/s) | **1.35× (+35%)** | **1.66×** |
| `512×64` | 32,768 | **102.25 ms (320.5k/s)** | **99.61 ms (329.0k/s)** | 102.03 ms (321.2k/s) | 136.32 ms (240.4k/s) | 194.36 ms (168.6k/s) | **1.33× (+33%)** | **1.90×** |

### 4.2 超大单请求线性扩展（全内核 Autotune + 硬件推导并发 + 双缓冲流水线）

| 形状 | 总 Tokens | Autotune 前 (`54205ab2`) | **Autotune 后（终版）** | 提升 |
|---|---:|---:|---:|---:|
| `256×32` | 8,192 | `21.47 ms` (381.6k tok/s) | **`21.31 ms` (384.5k tok/s)** | +0.8% |
| `256×64` | 16,384 | `44.82 ms` (365.5k tok/s) | **`43.56 ms` (376.2k tok/s)** | **+2.9%** |
| `256×128` | 32,768 | `88.26 ms` (371.3k tok/s) | **`86.60 ms` (378.4k tok/s)** | **+1.9%** |
| `256×256` | 65,536 | `179.71 ms` (364.7k tok/s) | **`175.42 ms` (373.6k tok/s)** | **+2.4%** |

### 4.3 启动时间与显存占用

| 引擎 / 配置 | 首次冷启动（含 Autotune） | 常规启动（命中缓存） | 常驻显存（VRAM） | 并发槽位 |
|---|---:|---:|---:|---:|
| `infer` HF BF16（含视觉塔） | `~7.3 s`（测 18 形状） | **`249 ms` 加载**（autotune `1 ms`） | **841 MiB** | 256（硬件推导） |
| `infer` HF BF16（`--limit-mm-per-prompt '{"image":0,"video":0}'`） | `~5.1 s`（测文本形状） | **`215 ms` 加载** | **521 MiB**（省 320 MiB） | 256（硬件推导） |
| `infer` GGUF UD-Q4_K_XL（文本） | 共享同构缓存 | **`~2.7 s`** | **521 MiB** | 256（硬件推导） |
| `vLLM` BF16（pooling） | `30.18–51.01 s` | `30.18–51.01 s` | ~27 GiB（`0.85` 预占） | 动态 |

---

## 5. 高并发多客户端在线服务压测（QPS 与 p50/p95/p99 尾延迟）

使用多并发持久 HTTP 连接持续压测（总计 2,720 请求，**`0` 错误**），对比 `infer`（PR #356 全内核 Autotune）与 `vLLM`：

| 负载 | 并发客户端数 | `infer` QPS | `vLLM` QPS | 吞吐领先 | `infer` tok/s | `vLLM` tok/s | `infer` p50 / p95 / p99 | `vLLM` p50 / p95 / p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64×1` | 16 | **2,254.5 req/s** | 1,346.0 req/s | **+67.5%** | **144.3k/s** | 86.1k/s | **6.12 / 11.05 / 11.59 ms** | 11.74 / 14.43 / 14.77 ms |
| `64×1` | 32 | **3,318.3 req/s** | 2,034.4 req/s | **+63.1%** | **212.4k/s** | 130.2k/s | **8.92 / 13.75 / 14.97 ms** | 14.53 / 20.56 / 39.50 ms |
| `64×1` | 64 | **3,876.4 req/s** | 2,406.8 req/s | **+61.1%** | **248.1k/s** | 154.0k/s | **15.18 / 25.09 / 29.00 ms** | 24.43 / 32.84 / 65.67 ms |
| `256×8` | 16 | **188.9 req/s** | 163.9 req/s | **+15.2%** | **387.0k/s** | 335.8k/s | **83.79 / 86.69 / 86.99 ms** | 96.11 / 97.86 / 98.12 ms |
| `256×8` | 32 | **183.2 req/s** | 163.4 req/s | **+12.1%** | **375.2k/s** | 334.7k/s | **174.08 / 177.84 / 178.56 ms** | 193.78 / 196.91 / 197.62 ms |

---

## 6. 多模态图文并发合批性能与全架构 GPU 兼容性

### 6.1 图文并发合批（`224×224` PNG + 文本，全内核 Autotune + 常驻 `VisionWorkspace` + Varlen ViT）

| 并发客户端数 | 成功 / 错误 | Autotune 前 (`img/s`) | **Autotune 后 (`img/s`)** | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 / 0 | `75.3 img/s` (`13.16 ms`) | **`80.6 img/s` (+7.0%)** | **`12.28 ms`** | `12.41 ms` | `12.41 ms` |
| 4 | 32 / 0 | `104.1 img/s` (`35.07 ms`) | **`110.2 img/s` (+5.9%)** | **`32.24 ms`** | `57.98 ms` | `58.70 ms` |
| 8 | 64 / 0 | `114.9 img/s` (`66.15 ms`) | **`122.8 img/s` (+6.9%)** | **`61.56 ms`** | `80.66 ms` | `81.62 ms` |
| 16 | 64 / 0 | `111.0 img/s` (`136.60 ms`) | **`117.8 img/s` (+6.1%)** | **`120.55 ms`** | `162.80 ms` | `163.12 ms` |

### 6.2 主流 CUDA GPU 跨代兼容验证（全部 25 个内核入口，`encoder-ops-sm80.ptx`）

`ptxas -v` 已逐架构验证全部 **25 个内核入口 × 6 代主流 CUDA 架构 = 150 次编译**（静态共享内存均 ≤ 48 KiB，**零寄存器 spill**）：

| GPU 架构 | 代表型号 | `ptxas` 校验 | Spill 字节 | 最大静态 smem | 运行时选择 |
|---|---|---|---:|---:|---|
| `sm_80` (Ampere) | A100 / A30 | 25/25 通过 | **0 B** | 48 KiB | Driver JIT 原生 `sm_80` SASS + Load-time Autotune |
| `sm_86` (Ampere) | RTX 3090 / A10 | 25/25 通过 | **0 B** | 48 KiB | Driver JIT 原生 `sm_86` SASS + Load-time Autotune |
| `sm_89` (Ada) | RTX 4090 / L40S / L4 | 25/25 通过 | **0 B** | 48 KiB | Driver JIT 原生 `sm_89` SASS + Load-time Autotune |
| `sm_90` (Hopper) | H100 / H200 | 25/25 通过 | **0 B** | 48 KiB | Driver JIT 原生 `sm_90` SASS + Load-time Autotune |
| `sm_100` (Blackwell) | B200 | 25/25 通过 | **0 B** | 48 KiB | Driver JIT 原生 `sm_100` SASS + Load-time Autotune |
| `sm_120` (Blackwell) | RTX 5090 / 5080 | 25/25 通过 + 真机实测 | **0 B** | 48 KiB | Driver JIT 原生 `sm_120` SASS + Load-time Autotune |

---

## 7. 数值精度验证（CUDA 全内核 Autotune 生效态 & Metal，对比 PyTorch BF16）

### 7.1 文本嵌入（含 1,212-token 长滑窗边界、Matryoshka-128 base64、token ID 输入）

| 后端 & 模型 | 4 条基准 Cosine vs PyTorch BF16 | L2 Norm | 备注 |
|---|---:|---:|---|
| CUDA HF BF16 (`google/embeddinggemma-2`) | **`0.999937 – 0.999969`** | `1.000000` | Matryoshka-128 `cos=0.999980` |
| CUDA GGUF `BF16` | **`0.999937 – 0.999969`** | `1.000000` | 与 HF BF16 逐比特一致（`max_diff=0.00000000`） |
| CUDA GGUF `Q8_0` | **`0.999854 – 0.999943`** | `1.000000` | — |
| CUDA GGUF `UD-Q4_K_XL` | **`0.992667 – 0.996829`** | `1.000000` | — |
| Metal GGUF `Q8_0`（Apple Silicon） | **`0.999861 – 0.999950`** | `1.000000` | `bs=8` 吞吐 `4,257 tok/s`，单/批隔离 `cos=1.00000000` |
| Metal GGUF `UD-Q4_K_XL`（Apple Silicon） | **`0.992756 – 0.996824`** | `1.000000` | 默认开箱即用 1,212-token（`4,149 tok/s`） |

### 7.2 图文多模态嵌入（全内核 Autotune 生效态，GGUF + `mmproj-BF16.gguf` 自动发现）

| 模型组合 | `image_only_224` | `image_text_224` | `image_text_384x192` | `red_image` | `blue_image` | Token 匹配 |
|---|---:|---:|---:|---:|---:|---|
| CUDA HF BF16 | **`0.999960`** | **`0.999929`** | **`0.999962`** | **`0.999987`** | **`0.999992`** | 5/5 精确一致 |
| CUDA GGUF `BF16` + `mmproj-BF16`（Autotune） | **`0.999984`** | **`0.999927`** | **`0.999947`** | **`0.999988`** | **`0.999992`** | 5/5 精确一致 |
| CUDA GGUF `UD-Q4_K_XL` + `mmproj-BF16`（Autotune） | **`0.997885`** | **`0.995024`** | **`0.997149`** | **`0.998064`** | **`0.998184`** | 5/5 精确一致 |

- 跨模态检索验证：`cos(red_text, red_img) = 0.7176 > cos(red_text, blue_img) = 0.6116`；`cos(blue_text, blue_img) = 0.7046 > cos(blue_text, red_img) = 0.6274`。
- 无 `mmproj` 的纯文本 GGUF 收到 `image_url` 时显式返回 HTTP `501`（无静默回退）。

---

## 8. 架构与平台沉淀

1. **全算子硬件自适应与 Autotune 体系**（[`crates/backend/cuda/src/tuning/encoder.rs`](../../../crates/backend/cuda/src/tuning/encoder.rs)、[`crates/backend/cuda-kernels/kernels/encoder-ops/encoder_ops.cu`](../../../crates/backend/cuda-kernels/kernels/encoder-ops/encoder_ops.cu)）：
   - 全部 15 类（25 个入口）编码器与视觉塔内核统一接入共享 `tuning::search` 协议与 `~/.cache/infer-cuda/tuning.json` 持久化缓存；
   - 按 `(DeviceProfile, driver_version, driver_build, PTX SHA-256, Shape)` 隔离，修改 PTX 自动失效旧缓存，支持 `--no-autotune`；
   - 运行期零查表/零锁开销（`EncoderWeights` / `EncoderLayer` / `EncoderVisionWeights` 直接持有预解析的 `Copy` 选型）。
2. **设备 + 模型属性推导并发上限**（[`crates/backend/cuda/src/loading/concurrency.rs`](../../../crates/backend/cuda/src/loading/concurrency.rs)）：
   - 移除硬编码并发常数，由 `state_budget`、`multiprocessors` 与 `EncoderWeights::activation_bytes_per_token()` 自动推导安全并发上限。
3. **常驻 `VisionWorkspace` + Varlen ViT 合批 + Frontdoor 原子批入队**（[`crates/backend/cuda/src/resident/encoder_vision.rs`](../../../crates/backend/cuda/src/resident/encoder_vision.rs)、[`crates/service/frontdoor/src/http/openai/embeddings/mod.rs`](../../../crates/service/frontdoor/src/http/openai/embeddings/mod.rs)）：
   - 稳态零显存分配、零中途 `synchronize()`、`Command::SubmitBatch` 原子入队、启动期缓存 `ServedModel`、Metal 编码器默认 `prefill_chunk_tokens >= 2048`，后续接入新文本/多模态 Embedding 模型可直接复用。
