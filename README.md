# inferloop

[![Quality](https://github.com/1994/inferloop/actions/workflows/ci.yml/badge.svg)](https://github.com/1994/inferloop/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**A GPU inference server written in Rust. One native binary serves Safetensors and GGUF models behind an OpenAI-compatible API, on NVIDIA GPUs and Apple silicon.**

Point `infer` at a Hugging Face model directory or a `.gguf` file and it serves. There is no Python in the serving path, no conversion step and no config file. Memory budget, KV capacity, batch widths, KV precision, speculation depth and kernel choice follow from the device and the checkpoint, so the defaults are meant to be the fast settings.

## Quick start

Download `infer` for Linux and CUDA from the [releases](https://github.com/1994/inferloop/releases), or build it for this host's GPU:

```sh
git clone https://github.com/1994/inferloop.git
cd inferloop
make local-build
```

Serve a Safetensors directory or a GGUF file:

```sh
target/release/infer /models/Qwen3.5-2B
target/release/infer /models/Qwen3.5-35B-A3B-Q4_K_M.gguf
```

Add a `DFlash2` draft model for block speculative decoding (CUDA):

```sh
target/release/infer /models/Qwen4-35B-A3B-NVFP4 \
  --draft-model /models/Qwen4-35B-A3B-Dflash2 \
  --served-model-name qwen4
```

Send a request:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

`model` must match the ID that `GET /v1/models` returns; `--served-model-name` sets it.

## Performance

Output tokens per second on one RTX 5090, version 0.1.0, default settings, greedy:

| Model | Users | inferloop | Compared with |
|---|---:|---:|---:|
| Qwen3.8-27B NVFP4 + DFlash2 | 16 | 713 | SGLang 496 |
| Qwen4-35B-A3B NVFP4 + DFlash2 | 1 | 517 | SGLang 419 |
| Qwen4-35B-A3B NVFP4 + DFlash2 | 16 | 1558 | SGLang 1554 |
| Qwen3.5-2B BF16 | 32 | 3868 | SGLang 3954 to 4197 |
| Qwen3.5-35B-A3B Q4_K_M | 16 | 818 | llama.cpp 667 |
| Qwen3.5-2B Q4_K_M | 8 | 1658 | llama.cpp 1763 |
| Qwen3.5-2B Q4_K_M | 16 | 2329 | llama.cpp 2017 |

[All results](docs/performance/results.md) cover long chats, images, embeddings and Apple silicon, with latencies and the cases where inferloop is behind. How they are measured is in the [methodology](docs/performance/methodology.md).

## Models and formats

| Model family | Safetensors | GGUF | Speculation |
|---|---|---|---|
| **Qwen4, Qwen4-MoE** (Gated DeltaNet + attention, per-layer embeddings) | CUDA | CUDA | `DFlash2` draft model |
| **Qwen3.5, Qwen3.5-MoE, Qwen3-Next** (Gated DeltaNet + attention; images and video) | CUDA | CUDA, Metal | built-in MTP head, `DFlash2` |
| **Qwen3, Qwen3-MoE** | CUDA, Metal | no | MTP when shipped |
| **Qwen3-VL** (images and video) | CUDA | CUDA, with the sibling `mmproj-*.gguf` | no |
| **Inkling 2** (looped block-residual MoE; text) | CUDA | CUDA, Metal | no |
| **EmbeddingGemma 2** (text and image embeddings) | CUDA; Metal text | CUDA; Metal text | no |
| **Llama, Mistral** (dense) | CUDA, Metal | no | no |

| Weights | CUDA | Metal |
|---|---|---|
| Safetensors F32, F16, BF16 | yes | yes |
| Safetensors FP8, NVFP4, MXFP8 | yes | no |
| GGUF `Q4_0` to `Q8_0`, `Q4_K` to `Q6_K`, `IQ4` | yes | yes |
| GGUF `IQ1` to `IQ3`, `Q2_0`, MXFP4, NVFP4 | no | yes |
| MLX quantized | no | yes |

- Quantized weights stay quantized in device memory. Tokenizer and chat template come from the model directory or the GGUF metadata.
- **KV cache precision follows the weights** on CUDA: NVFP4 checkpoints keep 4-bit KV, FP8 checkpoints FP8 KV, and all others what the checkpoint declares or BF16. Metal defaults to F16. `--kv-cache-dtype` overrides it.
- Per-layer embedding tables stay memory-mapped on the host and only the rows of active tokens are sent to the device, so Qwen4-35B-A3B with its 20B-parameter tables and a draft model fits a 32 GB card.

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

Unsupported request fields are rejected with typed errors rather than silently ignored. See the [OpenAI API guide](docs/serving/openai-api.md) and [vision guide](docs/models/multimodal.md).

## How it works

- **Continuous batching over paged KV.** Requests share a pool of slots; common prefixes, including those with images, are reused through copy-on-write pages.
- **Captured GPU graphs.** Decode steps, prompt chunks, verification and drafts replay as CUDA graphs, so a step costs the host one launch.
- **Kernels chosen by measurement.** Where several kernels fit an operator, loading measures them on the actual GPU and caches the winner per device, driver and model. There are no tuning environment variables.
- **Speculation that has to pay.** Draft depth is chosen from the measured cost and acceptance of each depth; when drafting does not help, it stops.
- **Bounded and observable.** Admission, queues and host memory are bounded, cancellation reaches the device, and traces, OTLP and per-step device timings are built in.

## Common options

None of these is needed for good performance.

| Option | Effect |
|---|---|
| `--served-model-name NAME` | Model ID clients send |
| `--listen HOST:PORT` | Bind address (default `127.0.0.1:8080`) |
| `--max-model-len TOKENS` | Context per sequence (prompt + output); defaults to the model limit |
| `--max-num-seqs N` | Cap on concurrent sequences |
| `--gpu-memory-utilization F` | Fraction of device memory the engine may use; by default all of a discrete GPU except a small reserve, and 0.9 of shared memory |
| `--kv-cache-dtype f32\|f16\|bf16\|fp8\|nvfp4` | KV cache storage dtype |
| `--quantize-projections off\|fp8\|nvfp4` | Re-encode large floating-point projections as FP8 or NVFP4 while loading: faster, lossy, off by default (CUDA) |
| `--num-speculative-tokens N\|auto` | MTP draft depth; `0` disables MTP |
| `--draft-model PATH` | Separate `DFlash2` draft package (CUDA) |
| `--limit-mm-per-prompt JSON` | Media items per prompt, e.g. `{"image":4}`; by default any number of images and one video. All zero skips loading the vision tower |
| `--backend auto\|cuda\|metal` | Backend selection; `auto` fails explicitly if no supported GPU is present |

Run `infer --help` for the full CLI reference and `infer doctor` to inspect detected GPUs and toolchains.

## Requirements

| Component | Requirement |
|---|---|
| Linux / CUDA | NVIDIA GPU (Ampere `sm_80` or newer) + driver to run; CUDA Toolkit and a C++ compiler to build |
| macOS / Metal | Metal-capable Apple Silicon / Apple GPU |
| Rust | `1.101.0`, pinned by `rust-toolchain.toml` (MSRV `1.101`) |
| Build helper | `make local-build` / `make check-env` require only Rust and the host GPU SDK (no Python or Zig); Python 3.12+ is only needed for `make check*` and packaging archives |
| Video input | `ffmpeg` and `ffprobe` on the host |

Hosts without a supported GPU can still build, lint, and run host reference tests, but cannot execute models.

## Release packages

`make build-linux-cuda` and `make build-macos-metal` build self-contained release archives for Linux CUDA (`x86_64`, `AArch64`) and macOS Metal (`x86_64`, Apple Silicon) containing `bin/infer`, run instructions, `SHA256SUMS`, and a verification manifest:

```sh
./bin/infer --backend cuda serve --package /path/to/model
```

See the [packaging guide](docs/engineering/build-and-packaging.md).

## Architecture

```text
Service   CLI, native HTTP/SSE, OpenAI-compatible routes, diagnostic agent
Runtime   admission, scheduling, state/KV lifecycle, completion, observability
Model     Safetensors and GGUF packages, provider registry, execution graph, compiler
Backend   CUDA (cuTile / CUDA C++ PTX) and Metal (MSL) kernels
```

Model providers own topology, weight semantics, and draft graphs. The compiler lowers graphs through a shared IR and kernel contract, keeping model names and GPU marketing names out of the scheduler and device executors. GGUF checkpoints are adapted into the same package interface so the execution stack stays unified. Details: [code layout](docs/architecture/layout.md), [backend contracts](docs/backends/overview.md), [runtime](docs/architecture/runtime.md).

## Limits

- Only the model families above load; anything else is refused with an error.
- Vision and speculative decoding need CUDA.
- Qwen4 GGUF, FP8 and NVFP4 Safetensors need CUDA; the low-bit GGUF formats marked above need Metal.
- Inkling 2 serves text only.
- One GPU per model. NVIDIA Hopper (`sm_90`) kernels are built and tested by CI for compilation, but the published measurements are from Blackwell.
- No CPU execution backend.

## Documentation

Start at the [documentation index](docs/README.md). The documentation is organized as a book and written in Chinese.

- [Development](docs/getting-started.md) · [Quality gates](docs/engineering/quality-gates.md)
- [Model execution](docs/models/execution.md) · [Adding a model](docs/models/adding-a-model.md)
- [OpenAI-compatible API](docs/serving/openai-api.md) · [Vision](docs/models/multimodal.md)
- [Performance methodology](docs/performance/methodology.md) · [CUDA tuning](docs/performance/cuda-tuning.md) · [Tuning findings](docs/performance/findings.md)
- [Roadmap](docs/appendix/roadmap.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

[Apache License 2.0](LICENSE).
