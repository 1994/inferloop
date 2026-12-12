# inferloop

[![Quality](https://github.com/1994/inferloop/actions/workflows/ci.yml/badge.svg)](https://github.com/1994/inferloop/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**A high-performance GPU inference engine written in Rust that serves Safetensors and GGUF models from one native binary, behind an OpenAI-compatible API.**

Point `infer` at a Hugging Face model directory or a `.gguf` file and it starts an HTTP/SSE server immediately. There is no Python in the serving path, no offline weight conversion step, and no required config file. Memory budgets, paged KV capacity, batch widths, and kernel selections are derived from the hardware and model automatically.

> **Status:** active development. CUDA (Linux) and Metal (macOS) are the execution backends; there is no CPU execution backend. Supported families cover Qwen4 / Qwen4-MoE, Qwen3.x / Qwen3.5 / Qwen3-VL, Inkling 2, EmbeddingGemma 2, and dense Llama / Mistral. See [limits](#limits).

## Quick start

```sh
git clone https://github.com/1994/inferloop.git
cd inferloop
make local-build                                     # release CLI for this host's GPU backend

target/release/infer /models/Qwen4-35B-A3B-NVFP4     # a Safetensors folder
target/release/infer /models/Qwen4-35B-A3B.gguf      # or a GGUF file (CUDA)
```

Serve with `DFlash2` block speculative decoding on CUDA:

```sh
target/release/infer --backend cuda serve \
  --package /models/Qwen4-35B-A3B-NVFP4 \
  --draft-model /models/Qwen4-35B-A3B-Dflash2 \
  --kv-cache-dtype f16 \
  --served-model-name qwen4
```

Send a request to `http://127.0.0.1:8080`:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

The `model` field must match the ID returned by `GET /v1/models` (customizable via `--served-model-name`).

## Models and formats

| Architecture | Safetensors | GGUF | Speculation |
|---|---|---|---|
| **Qwen4 / Qwen4-MoE** (hybrid Gated-DeltaNet + attention, hyper-connections, Engram/PLE host-mmap offload) | ✓ (CUDA: BF16, FP8, NVFP4) | ✓ (CUDA: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`) | `DFlash2` (`--draft-model`) |
| **Qwen3, Qwen3-MoE** | ✓ (CUDA & Metal) | — | MTP (when shipped) |
| **Qwen3-Next, Qwen3.5 / Qwen3.5-MoE** (hybrid attention, incl. vision) | ✓ (CUDA) | — | MTP (`--num-speculative-tokens auto`) |
| **Qwen3-VL** | ✓ (CUDA) | ✓ (CUDA, with sibling `mmproj-*.gguf` for vision) | — |
| **Inkling 2** (looped block-residual MoE; text) | ✓ (CUDA: BF16, modelopt NVFP4 / MXFP8) | ✓ (CUDA) | — |
| **EmbeddingGemma 2** (bidirectional encoder; text & image+text embeddings) | ✓ (text; image+text on CUDA) | ✓ (text on CUDA & Metal; image+text on CUDA with sibling `mmproj-*.gguf`) | — |
| **Llama, Mistral** (dense) | ✓ (CUDA & Metal) | — | — |

| Weight storage | CUDA | Metal |
|---|---|---|
| Safetensors F32 / BF16 / F16 | ✓ | ✓ |
| Safetensors FP8 (per-channel & block), NVFP4, MXFP8 | ✓ | — |
| GGUF `F32`/`F16`/`BF16`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, `Q4_K`/`Q5_K`/`Q6_K`, `IQ4_NL`/`IQ4_XS` (MoE banks) | ✓ | ✓ (EmbeddingGemma 2 text) |
| Engram / Per-Layer Embeddings (PLE) | Host-mmap offload with async pinned H2D staging (0 VRAM for PLE tables) | — |

- **Safetensors:** weights are memory-mapped and loaded directly. Tokenizer and chat template are read from the same directory.
- **GGUF:** decoder quantized weights remain quantized in VRAM and execute on custom grouped-integer and fused MoE CUDA kernels; encoder GGUF weights bind into resident BF16 storage at load. Tokenizer and chat template are reconstructed from GGUF metadata.
- **KV cache:** `f32`, `f16`, or `fp8` via `--kv-cache-dtype`. GGUF models default to `f16`; Safetensors models follow the checkpoint unless overridden.

Unsupported architectures fail explicitly at load. Validate a checkpoint before serving with `infer inspect-package --package <path>`.

## API

| Route | Capabilities |
|---|---|
| `POST /v1/chat/completions` | Chat completions with SSE streaming, tool calls, strict JSON schema structured outputs, reasoning parsing, images and video (CUDA) |
| `POST /v1/completions` | Text completion |
| `POST /v1/responses` | OpenAI Responses text and function-tool subset; optional persistence with `--storage responses=memory`, `sqlite:PATH`, or `postgres://...` |
| `POST /v1/embeddings` | Single/batched text & token embeddings and multimodal `messages` (`image_url` + `text`) with Matryoshka `dimensions` and `float`/`base64` encoding |
| `POST /v1/decisions` | Predicate / choice / score decisions answered by the served model |
| `GET /v1/models` | Served model identity |
| `/native/v1/*` | Native generate, embed, rerank, and decision endpoints plus runtime inspection and device timelines |

Unsupported request fields are rejected with typed errors rather than silently ignored. See the [OpenAI API guide](docs/guides/openai-api.md) and [vision guide](docs/guides/vision.md).

## Engine highlights

- **Continuous batching & paged KV.** Requests share a slot pool with paged KV caches and block-level copy-on-write prefix reuse.
- **CUDA Graph execution & dual-arch PTX.** Steady-state decode, speculative verification, and `DFlash2` draft proposals execute as captured CUDA graphs over portable `sm_80` (Ampere/Ada) and `sm_90+` (Hopper/Blackwell with Programmatic Dependent Launch) PTX kernels.
- **Fused MoE & exact output-head pruning.** Packed NVFP4 and GGUF MoE layers use fused SwiGLU, fused down+combine, and expert-grouped FP16 Tensor Core kernels with deterministic reduction order. Large BF16 output heads build a load-time INT8 Cauchy-Schwarz pruning index (`~25 ms`) that delivers **100% bit-exact BF16 greedy argmax** at half the output-head bandwidth and accelerates `DFlash2` top-k candidate selection without materializing full logits.
- **Speculative decoding.** Supports checkpoint-native MTP heads (`--num-speculative-tokens auto`) and standalone `DFlash2` block drafts (`--draft-model`) with per-slot recurrent state rollback for hybrid attention + Gated-DeltaNet models.
- **Zero-VRAM PLE offload.** Massive Per-Layer Embedding (Engram/PLE) tables (e.g., 20.5B parameters in Qwen4-35B-A3B) stay memory-mapped in host RAM and stream only active token rows per step, allowing 35B MoE + 20B PLE checkpoints + `DFlash2` to run comfortably inside 32 GiB VRAM.
- **Load-time autotuning.** Kernel tiling and operator variants are measured on the actual GPU at load and cached per hardware, driver, and model—never configured through environment variables.
- **Bounded & observable.** Bounded admission, queues, and host memory with cancellation, backpressure, structured tracing, Chrome Trace / Perfetto, OTLP, and per-step device timing.

## Performance

All published numbers come from repeated release runs on documented hardware, commands, and workloads with raw timing breakdowns recorded in dedicated performance reports:

- **[Qwen4-35B-A3B Performance Report](docs/plans/performance/qwen4-35b-a3b.md)** — RTX 5090 release benchmarks for `Qwen4-35B-A3B-NVFP4 + DFlash2` (**`503.0 tok/s`** math, **`255.7 tok/s`** Rust code, up to **`926.5 tok/s`** median / **`928.4 tok/s`** peak on high-acceptance workloads, **`7.77 ms`** full step / `7.52 ms` p10 with `6.60 ms` 40-layer verification and `0.98 ms` draft propose), `Qwen4-35B-A3B-NVFP4` Solo (`4.28 ms` clean GPU step), and `Qwen4-35B-A3B-UD-Q4_K_S` GGUF (`4.32 ms` clean step).
- **[EmbeddingGemma 2 Performance Report](docs/plans/performance/embedding-gemma2.md)** — RTX 5090 and Apple Silicon benchmarks across single-request batching, high-concurrency serving (up to `387k tok/s` and `3,876 QPS`), multimodal image+text embeddings, and cross-generation `sm_80`–`sm_120` verification.
- **[Performance Baseline Contract](docs/plans/performance/baseline.md)** · **[GGUF Grouped-Int Plan](docs/plans/performance/gguf-grouped-int.md)** · **[Roadmap](docs/plans/README.md)**.

## Common options

| Option | Effect |
|---|---|
| `--served-model-name NAME` | Model ID clients send |
| `--listen HOST:PORT` | Bind address (default `127.0.0.1:8080`) |
| `--max-model-len TOKENS` | Context per sequence (prompt + output); defaults to the model limit |
| `--max-num-seqs N` | Cap on concurrent sequences |
| `--gpu-memory-utilization F` | Fraction of device memory the engine may use |
| `--kv-cache-dtype f32\|f16\|fp8` | KV cache storage dtype |
| `--num-speculative-tokens N\|auto` | MTP draft depth; `0` disables MTP |
| `--draft-model PATH` | Separate `DFlash2` draft package (CUDA) |
| `--limit-mm-per-prompt JSON` | Media items per prompt, e.g. `{"image":1}`; all zero skips loading the vision tower |
| `--backend auto\|cuda\|metal` | Backend selection; `auto` fails explicitly if no supported GPU is present |

Run `infer --help` for the full CLI reference and `infer doctor` to inspect detected GPUs and toolchains.

## Requirements

| Component | Requirement |
|---|---|
| Linux / CUDA | NVIDIA GPU (Ampere `sm_80` or newer) + driver, and the cuTile JIT toolchain (`tileiras`) to run; CUDA Toolkit headers, C compiler, and `libclang` to build |
| macOS / Metal | Metal-capable Apple Silicon / Apple GPU |
| Rust | `1.99.1`, pinned by `rust-toolchain.toml` (MSRV `1.90`) |
| Build helper | `make local-build` / `make check-env` require only Rust and the host GPU SDK (no Python or Zig); Python 3.12+ is only needed for `make check*` and packaging archives |
| Video input | `ffmpeg` and `ffprobe` on the host |

Hosts without a supported GPU can still build, lint, and run host reference tests, but cannot execute models.

## Release packages

`make build-linux-cuda` and `make build-macos-metal` build self-contained release archives for Linux CUDA (`x86_64`, `AArch64`) and macOS Metal (`x86_64`, Apple Silicon) containing `bin/infer`, run instructions, `SHA256SUMS`, and a verification manifest:

```sh
./bin/infer --backend cuda serve --package /path/to/model
```

See the [packaging guide](docs/guides/packaging.md).

## Architecture

```text
Service   CLI, native HTTP/SSE, OpenAI-compatible routes, diagnostic agent
Runtime   admission, scheduling, state/KV lifecycle, completion, observability
Model     Safetensors and GGUF packages, provider registry, execution graph, compiler
Backend   CUDA (cuTile / CUDA C++ PTX) and Metal (MSL) kernels
```

Model providers own topology, weight semantics, and draft graphs. The compiler lowers graphs through a shared IR and kernel contract, keeping model names and GPU marketing names out of the scheduler and device executors. GGUF checkpoints are adapted into the same package interface so the execution stack stays unified. Details: [code layout](docs/architecture/layout.md), [backend contracts](docs/architecture/backends.md), [runtime](docs/architecture/runtime.md).

## Limits

- Model coverage is limited to the architectures listed above.
- Decoder GGUF runs on CUDA only (Qwen4-MoE, Qwen3-VL, Inkling 2); EmbeddingGemma 2 GGUF text runs on both CUDA and Metal (and CUDA image+text with a sibling `mmproj-*.gguf`). `Q2_K`, `Q3_K`, most `IQ` variants beyond `IQ4_NL`/`IQ4_XS` expert banks, and quantized (`Q8_0`/`Q4_0`) KV caches are not supported.
- Inkling 2 serves text on CUDA only; its vision tower and MTP draft are not wired yet, and its custom operator PTX currently targets `sm_120`.
- Media requests do not use prefix reuse or speculative decoding, and each prompt carries one media modality.
- CUDA execution still depends on the cuTile JIT toolchain for operators not yet covered by precompiled PTX; ahead-of-time coverage continues to expand.
- No CPU execution backend.

## Documentation

Start at the [documentation index](docs/README.md). Most in-depth architecture and performance documents are written in Chinese.

- [Development](docs/guides/development.md) · [Quality gates](docs/guides/quality-gates.md)
- [Model execution](docs/guides/model-execution.md) · [Adding a model](docs/guides/adding-a-model.md)
- [OpenAI-compatible API](docs/guides/openai-api.md) · [Vision](docs/guides/vision.md)
- [CUDA performance](docs/guides/cuda-performance.md) · [Tuning for new hardware and models](docs/guides/tuning-new-hardware-and-models.md)
- [Qwen4-35B-A3B benchmark report](docs/plans/performance/qwen4-35b-a3b.md) · [EmbeddingGemma 2 benchmark report](docs/plans/performance/embedding-gemma2.md)
- [Roadmap](docs/plans/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

[Apache License 2.0](LICENSE).
