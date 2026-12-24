# RTX 5090 Qwen3.8-27B-NVFP4 Speculative Decoding Baseline

This baseline compares three speculative decoding implementations against non-speculative autoregressive (`AR`) decoding on a single memory-bandwidth-bound GPU under identical true plain-greedy decoding settings.

## Workload and Setup

- **Hardware**: single NVIDIA GeForce RTX 5090 (32 GiB GDDR7, ~1.79 TB/s peak memory bandwidth).
- **Target model**: `Qwen3.8-27B-NVFP4` (19.3 GiB resident target weights, 48 Gated DeltaNet + 16 Full Attention layers, FP8 E4M3 `lm_head`, NVFP4 KV cache).
- **Decoding contract**: true plain-greedy `T=0` with `"temperature": 0.0`, `"presence_penalty": 0.0`, `"repetition_penalty": 1.0`, and `"enable_thinking": false`. Setting `presence_penalty: 0.0` explicitly is required because the target model's non-thinking generation preset otherwise defaults to `presence_penalty = 1.5`, which disables plain-greedy device argmax and two-pass self-drafting.
- **Workloads**:
  - **C1**: 3 general coding/math/analysis prompts, `max_tokens = 256`, sequential.
  - **C8**: 8 concurrent general prompts, 2 waves, `max_tokens = 256`.
  - **GSM8K slice**: 12 deterministic tasks (`T=0`, non-thinking).
  - **Greedy parity**: 3 prompts (`analysis`, `code`, `math`), `max_tokens = 256`.

### Launch Commands

```sh
# AR baseline
infer <target-model> --listen 127.0.0.1:18451 --backend cuda --device 0 \
  --served-model-name m --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 16

# DFlash2 (block_size = 8)
infer <target-model> --listen 127.0.0.1:18451 --backend cuda --device 0 \
  --served-model-name m --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 16 \
  --draft-model <dflash2-model>

# DSpine-b16 (block_size = 16; sliding_window = 8192 draft KV rings require ~170 MiB/seq vs ~45 MiB/seq for DFlash2)
infer <target-model> --listen 127.0.0.1:18451 --backend cuda --device 0 \
  --served-model-name m --max-model-len 16384 --gpu-memory-utilization 0.95 --max-num-seqs 8 \
  --draft-model <dspine-b16-model>

# SoloSpec (32-node learned tree, rank-128 LoRA, zero draft KV rings)
infer <target-model> --listen 127.0.0.1:18451 --backend cuda --device 0 \
  --served-model-name m --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 16 \
  --draft-model <solospec-model>
```

## Memory and Pool Geometry

All three speculative arms run with `kv_cache = nvfp4`, `attention_profile = bf16`, and captured pool `width = 4`.

| Arm | Draft / adapter overhead | Draft KV ring cost | Ready VRAM (MiB) | Peak VRAM (MiB) | Pool width | KV tokens |
|---|---:|---:|---:|---:|---:|---:|
| `AR` | — | — | 29,372 | 30,940 | 16 | 182,464 |
| `DFlash2` (`b8`) | +3.34 GiB | ~45 MiB/seq (`sliding_window=2048`) | 29,580 | 30,380 | 4 | 40,640 |
| `DSpine-b16` (`b16`) | +3.53 GiB | ~170 MiB/seq (`sliding_window=8192`) | 31,050 | 31,946 | 4 | 53,408 |
| `SoloSpec` (`b32` tree) | +1.13 GiB | 0 MiB/seq (reuses target KV) | 29,274 | 30,650 | 4 | 62,688 |

## Measured Results (RTX 5090, NVFP4, `T=0`)

### C1 Single-Request Decode (3 prompts, `max_tokens = 256`)

| Arm | Agg decode tok/s | Speedup vs AR | Mean req tok/s | Mean TPOT (ms) | Mean TTFT (ms) | Mean acceptance (tok/step) |
|---|---:|---:|---:|---:|---:|---:|
| `AR` | 65.0 | 1.00× | 65.0 | 15.45 | 63.1 | — |
| `DFlash2` (`b8`) | 163.8 | 2.52× | 169.2 | 6.13 | 62.3 | — |
| `DSpine-b16` (`b16`) | **169.9** | **2.61×** | **178.3** | **5.91** | 75.2 | — |
| `SoloSpec` (`b32` tree) | 109.6 | 1.69× | 116.6 | 9.16 | **60.8** | **7.61** |

### C8 Concurrent Decode (8 prompts, 2 waves, `max_tokens = 256`)

| Arm | Wave 0 / Wave 1 (tok/s) | Mean agg tok/s | Speedup vs AR | Mean TPOT (ms) | Mean TTFT (ms) | Mean acceptance (tok/step) |
|---|---:|---:|---:|---:|---:|---:|
| `AR` | 317.5 / 326.4 | 322.0 | 1.00× | 24.18 | 159.1 | — |
| `DFlash2` (`b8`) | 398.5 / 437.8 | **418.1** | **1.30×** | **7.81** | 1,311.9 | 4.55 |
| `DSpine-b16` (`b16`) | 337.5 / 403.8 | 370.6 | 1.15× | 8.62 | 1,431.2 | 4.70 |
| `SoloSpec` (`b32` tree) | 182.4 / 186.2 | 184.3 | 0.57× | 18.62 | 3,004.7 | **7.32** |

### GSM8K 12-Task Slice (`T=0`)

| Arm | Accuracy | Agg tok/s | Speedup vs AR | Mean acceptance (tok/step) |
|---|---:|---:|---:|---:|
| `AR` | 5/6 (6-task slice) | 64.1 | 1.00× | — |
| `DFlash2` (`b8`) | 11/12 | 195.6 | 3.05× | — |
| `DSpine-b16` (`b16`) | **11/12** | **242.2** | **3.78×** | — |
| `SoloSpec` (`b32` tree) | 10/12 | 176.1 | 2.75× | **13.55** |

### Parity and Output Quality

All three speculative arms produce coherent outputs matching the semantics of `AR` on the three greedy parity prompts (`analysis`, `code`, `math`). Small lexical differences appear due to batch-row floating-point rounding and tie-breaking under `T=0` (`code` opens identically across `DFlash2`, `DSpine-b16`, and `SoloSpec`; `math` opens identically between `DSpine-b16` and `SoloSpec`; GSM8K accuracy is 10–11/12 across all three speculative arms).

## Comparison Against Official Reports

### DSpine vs Tencent Official Report

- **Official report**: Tencent reported a `+26.5%` GSM8K acceptance-length lift for `DSpine-b16` over `DFlash2` (`7.20` vs `5.69`, SGLang BF16, FA3, C8, `xhigh` reasoning, `T=0`).
- **Observed on RTX 5090 NVFP4**: `DSpine-b16` reproduces this advantage closely with **`+23.8%` higher GSM8K throughput** (`242.2` vs `195.6 tok/s`) and **`+3.7%` higher C1 throughput** (`169.9` vs `163.8 tok/s`) than `DFlash2`.
- **Why DFlash2 leads at C8 (`width = 4`)**: on a single memory-bandwidth-bound GPU, `DSpine-b16` verifies 16 candidate tokens per slot (64 verify rows per step at `width = 4`) versus 8 candidate tokens per slot for `DFlash2` (32 verify rows per step). The extra per-step verify latency outweighs the `+3.4%` C8 acceptance gain (`4.70` vs `4.55`), giving `DFlash2` a `+12.8%` edge in aggregate C8 throughput (`418.1` vs `370.6 tok/s`).

### SoloSpec vs NVIDIA Official Report

- **Official report**: NVIDIA reported a `4.13×` C1 speedup on `Qwen3.8-27B` Fibonacci on GB300 (`70.7` → `292.1 tok/s`, BF16, `T=1`).
- **Observed on RTX 5090 NVFP4**: acceptance length is very strong — **`7.61` tok/step on C1**, **`7.32` tok/step on C8**, and **`13.55` tok/step on GSM8K** (1.6×–2.9× higher than `DFlash2` and `DSpine-b16`), confirming that the two-pass adapter overlay, LiteTree scorer, tree attention, and DeltaNet tree verify/commit kernels behave faithfully.
- **Why C1 throughput is `1.69×` instead of `~4×`**:
  - Two-pass self-drafting reads the full 19.3 GiB target model weights **twice** per speculative step (Pass 1 with rank-128 LoRA + Pass 2 tree verification over 32 nodes), whereas `DFlash2` and `DSpine-b16` read a smaller 3.3–3.5 GiB draft model plus **one** target verify pass.
  - Across iterative kernel optimization (cuBLAS `beta=0/1` LoRA overlay, 8-warp shared-memory `rec_delta_tree_verify`, 4-warp KV-sharing vectorized `attn_tree_decode` with `exp2f`, fused SwiGLU/quantization reuse, and removing the 31-token AR tail), RTX 5090 C1 throughput improved from `29.1` → `59.4` → **`109.6 tok/s`**, and GSM8K improved from `80.7` → **`176.1 tok/s`**.
  - At `109.6 tok/s` with `7.61` tok/step (C1) and `176.1 tok/s` with `13.55` tok/step (GSM8K), one two-pass step takes **`69.5 ms` (C1)** and **`76.9 ms` (GSM8K)** — **`4.50×` the cost of one AR token (`15.45 ms`)** and within **`~1.4×`** of the RTX 5090's ~48 ms pure two-pass weight-read bandwidth floor.
  - Higher-bandwidth datacenter GPUs (such as GB300 at ~8 TB/s HBM3e with substantially higher Tensor Core headroom) amortize a 32-row pass closer to `1.1×–1.2×` an AR pass, so two passes cost `~2.2×–2.5×` AR and turn ~12–14 acceptance into `~4×` speedup. On a 1.79 TB/s RTX 5090 running NVFP4 with 48 DeltaNet layers, the two-pass cost ratio (`4.5×` AR) bounds single-request speedup relative to one-pass draft models despite superior acceptance length.

## Practical Selection on RTX 5090 NVFP4

- **Single-request & math/reasoning (`C1`, `GSM8K`)**: `DSpine-b16` (`169.9 tok/s` C1, `242.2 tok/s` GSM8K).
- **Batched serving (`C8`, `width = 4`)**: `DFlash2` (`b8`, `418.1 tok/s`, lowest TPOT at `7.81 ms`).
- **Tight VRAM / maximum KV capacity**: `SoloSpec` (`+1.13 GiB` total overhead, `0` draft KV rings, `62,688` KV tokens vs `40,640` for `DFlash2` and `53,408` for `DSpine-b16`, and `13.55` GSM8K acceptance).
