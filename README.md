# inferloop

[![CI](https://github.com/1994/inferloop/actions/workflows/ci.yml/badge.svg)](https://github.com/1994/inferloop/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/1994/inferloop)](https://github.com/1994/inferloop/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust 1.101+](https://img.shields.io/badge/Rust-1.101%2B-orange.svg)](rust-toolchain.toml)

**One fast, self-tuning GPU server for the models you would run in SGLang and the GGUF files you would run in llama.cpp.**

inferloop is a native inference engine written in Rust. Point one binary at a Hugging Face directory or a `.gguf` file, and it serves an OpenAI-compatible API on NVIDIA GPUs or Apple silicon.

- **One engine for both formats.** NVFP4, FP8 and BF16 Safetensors and quantized GGUF run through the same scheduler, paged KV cache and API. Most engines are built around one or the other.
- **Speculative decoding that has to pay.** A model's own MTP head, or a `DFlash2` draft model, is used at the depth that measures fastest on your GPU, also with many users in the batch. When drafting does not help, it stops.
- **Nothing to tune, little to install.** A download of about 46 MB, with no Python in the serving path. Loading measures competing kernels on your GPU and sizes memory, KV and batches from the device and the model.

| One RTX 5090, output tokens per second | Users | inferloop | Other engine | |
|---|---:|---:|---:|---|
| Qwen3.8-27B NVFP4, `DFlash2` on both | 16 | **708** | 496 SGLang | 43% ahead |
| Qwen4-35B-A3B NVFP4, `DFlash2` on both | 1 | **524** | 419 SGLang | 25% ahead |
| Qwen3.5-35B-A3B fine-tune, GGUF Q4_K_M | 16 | **818** | 667 llama.cpp | 23% ahead |
| Qwen3-VL-2B, questions about photos | 8 | **1578** | 1101 SGLang | 43% ahead |
| Qwen4-35B-A3B NVFP4, `DFlash2` on both | 16 | 1554 | 1554 SGLang | tie |
| Qwen3.5-2B BF16 | 32 | 3856 | **3954 to 4197** SGLang | 2 to 8% behind |

<sub>Version 0.1.0 under Linux, greedy, default settings; workloads differ between rows. [Conditions and where inferloop is slower](#performance) · [all results](docs/performance/results.md)</sub>

**Choose something else** if you need several GPUs for one model, a model family that is not [listed below](#models-and-formats), JSON output through `response_format`, AMD or Intel GPUs, or CPU inference. vLLM, SGLang and llama.cpp cover far more models and hardware.

[Install](#install) · [Quick start](#quick-start) · [Platforms](#platforms) · [Models](#models-and-formats) · [API](#api) · [Limits](#limits) · [Add a model](docs/models/adding-a-model.md) · [Documentation](docs/README.md) · [中文文档](docs/zh/README.md)

## Install

### Linux

Needs an NVIDIA GPU (Ampere or newer) and a driver that supports CUDA 13.2 or newer; for an older driver, [build from source](#from-source) with a CUDA Toolkit that matches it. The archives cover `x86_64` and `aarch64` with glibc 2.28 or newer.

```sh
VERSION=0.2.0
NAME=infer-$VERSION-$(uname -m)-unknown-linux-gnu.2.28-cuda
URL=https://github.com/1994/inferloop/releases/download/v$VERSION
curl -fL --remote-name-all "$URL/$NAME.tar.gz" "$URL/$NAME.SHA256SUMS"
sha256sum -c "$NAME.SHA256SUMS"
tar -xzf "$NAME.tar.gz"
export PATH="$PWD/$NAME/bin:$PATH"
```

`infer` also uses cuBLAS. If no CUDA Toolkit is installed, get it with pip and keep that Python environment active when `infer` starts:

```sh
python3 -m venv infer-env && . infer-env/bin/activate
pip install nvidia-cublas
```

Without cuBLAS, chat models run slower, and EmbeddingGemma, speech output and models with image, video or audio encoders do not load. `--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'` loads a chat model without its encoders.

### Windows (preview)

> [!WARNING]
> No model has been run on a Windows GPU yet. CI builds the archive on Windows and runs the tests that need no GPU, so correctness and speed are unverified. Reports are welcome.

Needs 64-bit Windows 10 or newer and an `x86_64` CPU, with the GPU in WDDM or MCDM driver mode, not TCC. The GPU, driver and cuBLAS requirements are those of Linux. WSL is not needed. In PowerShell:

```powershell
$Version = "0.2.0"
$Name = "infer-$Version-x86_64-pc-windows-msvc-cuda"
$Url = "https://github.com/1994/inferloop/releases/download/v$Version"
curl.exe -fL --remote-name-all "$Url/$Name.tar.gz" "$Url/$Name.SHA256SUMS"
(Get-FileHash "$Name.tar.gz").Hash -eq (Get-Content "$Name.SHA256SUMS").Split(" ")[0]   # True
tar -xzf "$Name.tar.gz"

python -m venv infer-env
infer-env\Scripts\pip install nvidia-cublas
$env:VIRTUAL_ENV = "$PWD\infer-env"      # where infer looks for cuBLAS
& "$Name\bin\infer.exe" C:\models\Qwen3.5-2B
```

### macOS (Apple silicon)

Needs a Mac with an M1 or newer. Nothing else has to be installed:

```sh
VERSION=0.2.0
NAME=infer-$VERSION-aarch64-apple-darwin-metal
URL=https://github.com/1994/inferloop/releases/download/v$VERSION
curl -fL --remote-name-all "$URL/$NAME.tar.gz" "$URL/$NAME.SHA256SUMS"
shasum -a 256 -c "$NAME.SHA256SUMS"
tar -xzf "$NAME.tar.gz"
export PATH="$PWD/$NAME/bin:$PATH"
```

The binary is not notarized by Apple. macOS blocks it if you download the archive with a browser instead of `curl`; after checking the checksum, allow it with `xattr -d com.apple.quarantine "$NAME/bin/infer"`.

Intel Macs are not supported: the Metal kernels need an Apple GPU.

### From source

The same commands build the Metal version on a Mac and the CUDA version on Linux:

```sh
git clone https://github.com/1994/inferloop.git
cd inferloop
make local-build                 # writes target/release/infer
```

The [build guide](docs/getting-started.md) covers the tools each platform needs, and building on Windows.

## Quick start

Serve a Safetensors directory or a GGUF file:

```sh
infer /models/Qwen3.5-2B --served-model-name qwen
infer /models/Qwen3.5-35B-A3B-Q4_K_M.gguf --served-model-name qwen
```

Call it with any OpenAI client, or with `curl`:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

`model` must match the ID that `GET /v1/models` returns; `--served-model-name` sets it. On CUDA, the first start with a model measures the kernels on your GPU and can take a few minutes. Later starts reuse the result.

Add a `DFlash2` draft model for block speculative decoding:

```sh
infer /models/Qwen4-35B-A3B-NVFP4 --draft-model /models/Qwen4-35B-A3B-Dflash2
```

`infer diagnose` shows what the engine found and which kernels it can use (shortened):

```text
[Environment]
  Backend       cuda
  Driver        CUDA 13.5
  Device        [0] NVIDIA GeForce RTX 5090 · sm_120 · 170 SMs · 31.4 GiB · 1792 GB/s
[Vendor Libraries]
  ✓ cublas      libcublas.so.13
[Kernel Compatibility (Current Host)] (19/19 active)
  ✓ dense_bf16_gemm      bf16           → cublas_dense
  ✓ fp8_channel_gemm     fp8-channel    → cublasLt_fp8
```

`infer inspect-package --package <path>` checks a checkpoint without loading it on a GPU.

## Platforms

| Platform | Backend | Download | Status |
|---|---|---|---|
| Linux `x86_64` | CUDA | yes | Supported; measured on Blackwell (`sm_120`) |
| Linux `aarch64` | CUDA | yes | Cross-compiled in CI; not run on a device |
| Windows `x86_64` | CUDA | yes | Preview; built and tested in CI without a GPU |
| macOS, Apple silicon | Metal | yes | Supported; measured on an M4 |
| macOS, Intel | none | no | Not supported; the kernels need an Apple GPU |

CUDA needs an Ampere (`sm_80`) GPU or newer. Kernels for Hopper (`sm_90`) are compiled in CI but have not passed the device test suite on a real Hopper GPU. nvJPEG (`nvidia-nvjpeg`) is optional and decodes JPEG on the GPU. Video input needs `ffmpeg` and `ffprobe` on the host.

| To build | Needs |
|---|---|
| All platforms | Rust `1.101.0`, pinned by `rust-toolchain.toml` |
| Linux / CUDA | CUDA Toolkit 12.4+, CMake 3.20+, Ninja or Make, a C++ compiler, Python 3 |
| Windows / CUDA | CUDA Toolkit 12.4+, CMake 3.20+, Ninja, Visual Studio 2022 C++ tools, Python 3 |
| macOS / Metal | Xcode or its command line tools |

A host without a supported GPU can build and run the host tests, but cannot execute models. [Release archives](docs/engineering/build-and-packaging.md) are built with `tools/package`.

## Models and formats

| Model family | Safetensors | GGUF | Speculation |
|---|---|---|---|
| **Qwen4, Qwen4-MoE** (Gated DeltaNet + attention, per-layer embeddings) | yes | yes | `DFlash2` draft model |
| **Qwen3.5, Qwen3.5-MoE** (Gated DeltaNet + attention; images and video), including Qwen3.8 | yes | text only | built-in MTP head of dense models, `DFlash2` |
| **Qwen3-Next** | yes | no | no |
| **Qwen3, Qwen3-MoE** | yes | no | built-in MTP head of dense models |
| **Qwen3-VL** (images and video) | yes | yes, with the sibling `mmproj-*.gguf` | no |
| **Inkling 2** (looped block-residual MoE; text) | yes | yes | no |
| **EmbeddingGemma 2** (text and image embeddings; images on CUDA) | yes | yes, images with the sibling `mmproj-*.gguf` | no |

| Weights | CUDA | Metal |
|---|---|---|
| Safetensors F32, F16, BF16 | yes | yes |
| Safetensors FP8, NVFP4 | yes | no |
| Safetensors MXFP8 | experts only | no |
| GGUF `Q8_0`, `Q4_K` to `Q6_K`, `IQ4_NL`, `IQ4_XS` | yes | yes |
| GGUF `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1` | not for MoE experts | yes |
| GGUF `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `Q2_0`, MXFP4, NVFP4 | no | yes |
| MLX quantized (Qwen3, Qwen3-MoE, Qwen3.5) | no | yes |

- Quantized weights stay quantized in device memory. Tokenizer and chat template come from the model directory or the GGUF metadata.
- **KV cache precision follows the weights** on CUDA devices with FP8 tensor cores (Ada and newer): NVFP4 checkpoints keep 4-bit KV and FP8 checkpoints FP8 KV. Everything else uses what the checkpoint declares, or BF16 on CUDA and F16 on Metal. `--kv-cache-dtype` overrides it.
- Per-layer embedding tables that do not fit the device stay memory-mapped on the host, and only the rows of active tokens are sent over, so Qwen4-35B-A3B with its 20B-parameter tables and a draft model fits a 32 GB card.

Unsupported architectures fail explicitly at load.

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

Run `infer --help` for the full CLI reference.

## Performance

The table at the top uses three workloads, which cannot be compared with each other:

- **NVFP4 and BF16 rows:** one prompt of about 1.8K tokens, 256 tokens out, no prefix reuse, median of three rounds. The 27B rounds with 16 users varied from 563 to 734 tokens per second.
- **GGUF row:** chats of two turns about an article of 1.4K tokens, 128 tokens an answer, new prompts.
- **Photo row:** ten images with two questions about each.

Differences within 5% are a tie. inferloop is slower, or makes a trade-off, in these cases:

- With 32 users on a 2B BF16 model, throughput is 2 to 8% below SGLang.
- When 16 or 32 users send new prompts to a 2B GGUF model at once, the first token comes later than in llama.cpp (691 ms against 382 ms with 32 users), while total throughput is higher.
- While it works through another user's long prompt, output can pause longer than in SGLang (median longest pause about 0.37 s against 0.03 s on 27B).
- Indexing with EmbeddingGemma 2 is about 9% slower than vLLM.

[All results](docs/performance/results.md) add long chats, embeddings, Apple silicon and latencies. The [methodology](docs/performance/methodology.md) explains the rules, and [benchmarks/releases/0.1.0](benchmarks/releases/0.1.0/README.md) records engine versions, settings and the per-run GGUF data. Version 0.2.0 changes no Linux GPU kernel, and these numbers were not measured again for it. Nothing has been measured on Windows.

## Architecture

```mermaid
flowchart LR
  client([Client]) -->|HTTP, SSE| service
  subgraph process [one process]
    service[Service<br/>OpenAI and native API] --> runtime[Runtime<br/>admission, scheduler,<br/>paged KV, prefixes]
    package[(Safetensors<br/>or GGUF)] --> provider[Model provider<br/>topology, weights, draft]
    provider --> compiler[Compiler<br/>shared graph IR]
    compiler --> backend
    runtime --> backend[Backend<br/>CUDA or Metal graphs]
  end
  backend --> gpu([GPU])
```

- **Model providers own the topology.** The scheduler, compiler and backends never see a model name, so [most new models need one file and no kernel](docs/models/adding-a-model.md).
- **Continuous batching over paged KV.** Requests share a pool of slots, and common prefixes, including those with images, are reused through copy-on-write pages.
- **Captured GPU graphs.** Decode steps, prompt chunks, verification and drafts replay as CUDA graphs, so the host launches whole steps rather than single kernels.
- **Bounded and observable.** Admission, queues and host memory are bounded, cancellation reaches the device, and traces, OTLP and per-step device timings are built in.

Read more in the [overview](docs/introduction.md) and the [documentation](docs/README.md).

## Limits

- Only the model families above, and an early Qwen3-Omni pipeline, load; anything else is refused with an error. Inkling 2 serves text only.
- One GPU per model, and no CPU execution backend.
- The API has no `stop`, `response_format`, `logprobs` or `n > 1`.
- There is no authentication, TLS or rate limiting. Keep the server on a trusted network or behind a gateway.
- Images and speculative decoding on Metal are tested on small synthetic checkpoints only.
- CPU placement is Linux only.
- Windows is a [preview](#windows-preview), and [some devices](#platforms) are compiled for but not tested.

## Contributing

Contributions are welcome, and adding a model is a good place to start:

- **[Adding a model](docs/models/adding-a-model.md)** walks from a checkpoint to a pull request, with a [minimal family](crates/model/providers/examples/acme-family.rs) to copy.
- [CONTRIBUTING](CONTRIBUTING.md) covers setup, workflow and the checks to run. Most of them need no GPU.
- Running inferloop on hardware we have not tested, above all a Windows GPU or Hopper, is valuable too. Please [open an issue](https://github.com/1994/inferloop/issues) with the output of `infer diagnose`.
- Report vulnerabilities through the [security policy](SECURITY.md), not in an issue.

## Documentation

- **Use it:** [Build and run](docs/getting-started.md) · [OpenAI-compatible API](docs/serving/openai-api.md) · [Images and video](docs/models/multimodal.md) · [Operations](docs/serving/operations.md)
- **Develop it:** [Adding a model](docs/models/adding-a-model.md) · [Loading and execution](docs/models/execution.md) · [Testing](docs/engineering/testing.md) · [Quality gates](docs/engineering/quality-gates.md) · [Build and packaging](docs/engineering/build-and-packaging.md)
- **Look ahead:** [Roadmap](docs/appendix/roadmap.md) · [Releases](https://github.com/1994/inferloop/releases)

The [full contents](docs/README.md) also list the chapters on internals, which are in Chinese. [中文文档](docs/zh/README.md)

## License

[Apache License 2.0](LICENSE). Third-party code is listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
