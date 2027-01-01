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

Output tokens per second on one RTX 5090, version 0.1.0, greedy:

| Model and workload | Users | inferloop | Compared with |
|---|---:|---:|---:|
| Qwen3.8-27B NVFP4, `DFlash2` on both (A) | 16 | 708 | SGLang 496 |
| Qwen4-35B-A3B NVFP4, `DFlash2` on both (A) | 1 | 524 | SGLang 419 |
| Qwen4-35B-A3B NVFP4, `DFlash2` on both (A) | 16 | 1554 | SGLang 1554 |
| Qwen3.5-2B BF16 (A) | 32 | 3856 | SGLang 3954 to 4197 |
| Qwen3.5-35B-A3B fine-tune, Q4_K_M (B) | 16 | 818 | llama.cpp 667 |
| Qwen3.5-2B Q4_K_M, with its MTP head (B) | 8 | 1922 | llama.cpp without MTP 1768 |
| Qwen3.5-2B Q4_K_M, with its MTP head (B) | 16 | 2355 | llama.cpp without MTP 2044 |
| Qwen3-VL-2B, photos, two questions each | 8 | 1578 | SGLang 1101 |

A: one prompt of about 1.8K tokens, 256 tokens out. B: chats of two turns about a 1.4K-token article, 128 tokens an answer. The two are not comparable with each other.

[All results](docs/performance/results.md) cover long chats, images, embeddings and Apple silicon, with latencies and the cases where inferloop is behind. How they are measured is in the [methodology](docs/performance/methodology.md).

## Models and formats

| Model family | Safetensors | GGUF | Speculation |
|---|---|---|---|
| **Qwen4, Qwen4-MoE** (Gated DeltaNet + attention, per-layer embeddings) | yes | yes | `DFlash2` draft model |
| **Qwen3.5, Qwen3.5-MoE** (Gated DeltaNet + attention; images and video), including Qwen3.8 | yes | yes | built-in MTP head of dense models, `DFlash2` |
| **Qwen3-Next** | yes | no | no |
| **Qwen3, Qwen3-MoE** | yes | no | built-in MTP head of dense models |
| **Qwen3-VL** (images and video) | yes | yes, with the sibling `mmproj-*.gguf` | no |
| **Inkling 2** (looped block-residual MoE; text) | yes | yes | no |
| **EmbeddingGemma 2** (text and image embeddings; images on CUDA) | yes | yes | no |

| Weights | CUDA | Metal |
|---|---|---|
| Safetensors F32, F16, BF16 | yes | yes |
| Safetensors FP8, NVFP4 | yes | no |
| Safetensors MXFP8 | experts only | no |
| GGUF `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K` to `Q6_K`, `IQ4_NL`, `IQ4_XS` | yes | yes |
| GGUF `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `Q2_0`, MXFP4, NVFP4 | no | yes |
| MLX quantized (Qwen3, Qwen3-MoE, Qwen3.5) | no | yes |

- Quantized weights stay quantized in device memory. Tokenizer and chat template come from the model directory or the GGUF metadata.
- **KV cache precision follows the weights** on CUDA devices with FP8 tensor cores (Ada and newer): NVFP4 checkpoints keep 4-bit KV and FP8 checkpoints FP8 KV. Everything else uses what the checkpoint declares, or BF16 on CUDA and F16 on Metal. `--kv-cache-dtype` overrides it.
- Per-layer embedding tables that do not fit the device stay memory-mapped on the host, and only the rows of active tokens are sent over, so Qwen4-35B-A3B with its 20B-parameter tables and a draft model fits a 32 GB card.

Unsupported architectures fail explicitly at load. Validate a checkpoint before serving with `infer inspect-package --package <path>`.

## API

| Route | Capabilities |
|---|---|
| `POST /v1/chat/completions` | Chat completions with SSE streaming, tool calls (with `strict` JSON schemas), reasoning parsing and the `chat_template_kwargs.enable_thinking` switch, images and video |
| `POST /v1/completions` | Text completion |
| `POST /v1/responses` | OpenAI Responses text and function-tool subset; optional persistence with `--storage responses=memory`, `responses=sqlite:PATH` or `responses=postgres://...` |
| `POST /v1/embeddings` | Single/batched text & token embeddings and multimodal `messages` (`image_url` + `text`) with Matryoshka `dimensions` and `float`/`base64` encoding |
| `POST /v1/decisions` | Predicate / choice / score decisions answered by the served model |
| `GET /v1/models` | Served model identity |
| `/native/v1/*` | Native generate, embed, rerank, and decision endpoints plus runtime inspection and device timelines |

Unsupported request fields are rejected with typed errors rather than silently ignored. See the [OpenAI API guide](docs/serving/openai-api.md) and [vision guide](docs/models/multimodal.md).

## How it works

- **Continuous batching over paged KV.** Requests share a pool of slots; common prefixes, including those with images, are reused through copy-on-write pages.
- **Captured GPU graphs.** Decode steps, prompt chunks, verification and drafts replay as CUDA graphs, so the host launches whole steps rather than single kernels.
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
| `--num-speculative-tokens N\|auto` | Longest MTP draft; `0` disables MTP. Automatic on CUDA, off by default on Metal |
| `--draft-model PATH` | Separate `DFlash2` draft package, or `DSpine` on CUDA |
| `--limit-mm-per-prompt JSON` | Media items per prompt, e.g. `{"image":4}`; by default any number of images and one video. All zero skips loading the vision tower (CUDA) |
| `--backend auto\|cuda\|metal` | Backend selection; `auto` fails explicitly if no supported GPU is present |

Run `infer --help` for the full CLI reference and `infer doctor` to inspect detected GPUs and toolchains.

## Requirements

| Component | Requirement |
|---|---|
| Linux / CUDA | NVIDIA GPU (Ampere `sm_80` or newer) + driver + cuBLAS to run; CUDA Toolkit 12.4+, CMake 3.20+, Ninja or Make, a C++ compiler and Python 3 to build |
| Windows / CUDA (preview) | 64-bit Windows 10 or newer, otherwise as on Linux; Visual Studio 2022 C++ tools to build. CI compiles it and runs the tests that need no GPU; running models on a Windows GPU is not yet verified |
| macOS / Metal | Metal-capable Apple Silicon / Apple GPU |
| Rust | `1.101.0`, pinned by `rust-toolchain.toml` (MSRV `1.101`) |
| Checks and packaging | Python 3.12+, and Zig for release archives |
| Video input | `ffmpeg` and `ffprobe` on the host |

cuBLAS comes with a CUDA Toolkit, or from `pip install nvidia-cublas` (`nvidia-cublas-cu12` if the driver supports only CUDA 12) in the Python environment that is active when `infer` starts. Without it, chat models run slower, and models with image, video or audio encoders, embedding models and speech output do not load. `--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'` loads a chat model without its encoders. nvJPEG (`nvidia-nvjpeg`) is optional and decodes JPEG on the GPU.

Hosts without a supported GPU can still build, lint, and run host reference tests, but cannot execute models.

## Release packages

`make package-linux-cuda` and `make package-macos-metal` build self-contained release archives for Linux CUDA (`x86_64`, `AArch64`) and macOS Metal (`x86_64`, Apple Silicon) containing `bin/infer`, run instructions, `SHA256SUMS`, and a verification manifest:

```sh
./bin/infer --backend cuda serve --package /path/to/model
```

On Windows, `python tools/package/package.py package` builds the x86_64 CUDA archive with `bin/infer.exe`.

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

- Only the model families above, and an early Qwen3-Omni pipeline, load; anything else is refused with an error.
- Images and speculative decoding on Metal are tested on small synthetic checkpoints only.
- No structured output through `response_format`, no `stop`, no authentication.
- Inkling 2 serves text only.
- One GPU per model. NVIDIA Hopper (`sm_90`) kernels are built and tested by CI for compilation, but the published measurements are from Blackwell.
- Windows has no release download yet and needs a GPU in WDDM or MCDM driver mode, not TCC. CPU placement is Linux only.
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
