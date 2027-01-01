# 2. Build and run

English | [简体中文](zh/getting-started.md)

This chapter covers building, starting and debugging inferloop. To use a published binary instead, see [Install](../README.md#install). [Loading and execution](models/execution.md) describes the model package format, and [Quality gates](engineering/quality-gates.md) the full set of checks.

## 2.1 Build

With Cargo alone, you choose the feature:

```sh
cargo build --locked --release -p infer-cli                    # macOS / Metal
cargo build --locked --release -p infer-cli --features cuda    # Linux / CUDA (Windows: preview)
```

The repository entry points detect the host and choose the backend for you:

```sh
make check-env                       # check the host compiler, CUDA Toolkit, CMake, Ninja or Make, Python, macOS SDK and optional tools
make local-build                     # release CLI for this host (multi-architecture CUDA, or Metal); does not need Zig
make local-build CUDA_ARCH=native    # faster CUDA build for this GPU's architecture only
make local-build CUDA_ARCH=sm_90a    # one named architecture
make check-hopper                    # build and run the sm_90a attention and projection checks
```

They are driven by [infer-build](../tools/build/Cargo.toml), a Rust build tool without dependencies.

**Linux and CUDA**

- Needs CUDA Toolkit 12.4 or newer, CMake 3.20 or newer, Ninja or Make, a host C++ compiler and Python 3. Blackwell and the optional `cuda-tile` sources need CUDA 13.2 or newer.
- The build finds `CUDA_HOME`, `CUDA_NVCC`, `CONDA_PREFIX`, the C headers for bindgen and `LIBCLANG_PATH`. For a toolkit in an unusual place, set `CUDA_HOME=/path/to/cuda`; `include/` and `targets/*/include/` are found below it.
- Plain Cargo can also build for one architecture: `INFER_CUDA_ARCH=native cargo build --release -p infer-cli --features cuda`.
- For a binary that runs on other distributions (a fixed glibc baseline, or cross-compiling from `x86_64` to `aarch64`), use `make build TARGET=x86_64-unknown-linux-gnu.2.28 CUDA_ARCH=sm_90a`, which goes through `cargo-zigbuild`.
- The [CUDA backend README](../crates/backend/cuda/README.md) *(Chinese)* has further detail on the CUDA environment.

**macOS and Metal**

- Needs Xcode or its command line tools. `SDKROOT` is checked through `xcrun`.

Cargo does not enable a feature according to the GPU it finds. At run time `auto` chooses only among the GPU backends that are compiled in and available, and never falls back to the CPU. Hosts without a GPU can run the protocol, unit and numerical-reference checks with `make test`. [Build and packaging](engineering/build-and-packaging.md) covers cross-platform packages.

### Windows (preview)

**No model has been run on a Windows GPU yet, so GPU inference on Windows is unverified.** Hosted CI compiles the kernels and the backend on Windows and runs only the tests that need no GPU.

Native Windows support covers `x86_64-pc-windows-msvc` with CUDA only, and does not need WSL. A build needs the Visual Studio 2022 C++ tools, CUDA Toolkit 12.4 or newer, CMake, Ninja and Python 3. On Windows `nvcc` accepts only `cl.exe` as its host compiler and looks for it on `PATH`, so run the equivalents of the repository entry points in the "x64 Native Tools Command Prompt":

```bat
cargo run --locked -p infer-build -- check-env
cargo run --locked -p infer-build -- build --cuda-arch native
target\release\infer.exe C:\models\Qwen3.5-2B
```

Without a full toolkit, `python tools/cuda/windows_toolkit.py <directory>` downloads a pinned compiler and headers; then set `CUDA_PATH` to that directory. The executable links the C runtime statically and does not need the Visual C++ redistributable.

Limits at run time:

- The GPU driver must be in WDDM or MCDM mode. The engine relies on stream-ordered memory pools, which TCC mode does not provide, and reports an explicit error at startup.
- cuBLAS is looked up in `CUDA_PATH`, in the active Python environment and on `PATH`. `pip install nvidia-cublas` has a Windows build.
- CPU placement and NUMA, read-ahead of mapped weights and the cuTile sources are not supported.
- The tuning cache is under `%LOCALAPPDATA%`, or under `XDG_CACHE_HOME` when that is set.

## 2.2 Default startup

```sh
infer /path/to/model
```

This starts the HTTP service on `127.0.0.1:8080`, with no backend, subcommand or configuration file to name. A word that matches a subcommand is read as one; if a model directory is called `serve` or `doctor`, write `./serve` or `./doctor`.

With no options, the engine derives its defaults from the device and the model:

- The backend is the first of CUDA and Metal that is compiled in and available.
- The memory budget follows from device capacity, memory free now and the utilization target. Metal uses the device's recommended working set.
- The workspace size comes from compiling the bound model graph, and the input limit from the model's context. Backends that provide a physical KV pool keep the logical page budget in step with it.
- On CUDA, autotuning at load time chooses projection tiles, attention kernels and more. Verified configurations enable low-precision attention and MTP speculative decoding automatically; `--num-speculative-tokens 0` turns speculation off.

Options such as `--listen` and `--backend` override the default choice, and `--config` supplies an explicit runtime budget. Automatic settings are guaranteed to satisfy the configuration and capacity contracts. Whether they are optimal still depends on the hardware and the workload; [CUDA performance and tuning](performance/cuda-tuning.md) *(Chinese)* explains the mechanism.

## 2.3 CLI

```sh
infer [options] <model_path>
infer [--backend auto|metal|cuda] <command> [options]
```

| Global option | Default | Meaning |
|---|---:|---|
| `--backend` | `auto` | CUDA, then Metal; an error if no GPU is available |
| `--device` | `0` | Ordinal among the devices the backend can see; for CUDA, `CUDA_VISIBLE_DEVICES` limits that set |
| `--gpu-memory-utilization` | automatic | Fraction of device memory the engine may use, weights included. A discrete GPU is used whole except for a device reserve; a device that shares memory with the host defaults to 0.9 (on Metal, of the recommended working set) |
| `--num-gpu-blocks-override` | automatic | Number of physical KV blocks; Metal only, CUDA refuses it |
| `--block-size` | automatic | Tokens per KV block or logical page |
| `--max-num-batched-tokens` | automatic | Most token rows in one prefill |
| `--upload-staging-mib` | automatic | Limit on staging memory for weight uploads; not counted as resident. Metal only, CUDA refuses it |

The commands that load a model also take `--host-memory-mib`, after the command name, to override the host memory budget.

Common commands:

```sh
# Check the weight bindings of a package
infer inspect-package --package examples/qwen-hybrid-tiny --host-memory-mib 32768

# Run a request file
infer --backend metal run --package examples/qwen-hybrid-tiny \
  --requests examples/requests.json --config examples/runtime.json

# Verify numerics against a golden file, an F32 reference (the KV cache is F16 by default)
infer --backend metal --kv-cache-dtype f32 verify --package examples/qwen-hybrid-tiny \
  --golden examples/qwen-hybrid-tiny/golden.json --atol 0.000002 --rtol 0.00002

# Start the service, or the diagnostic interface
infer --backend metal serve --package examples/qwen-hybrid-tiny --listen 127.0.0.1:8080
infer --backend metal agent --package examples/qwen-hybrid-tiny --probe-memory-mib 4
```

For formats, see [examples/requests.json](../examples/requests.json) for requests, [examples/scheduling.json](../examples/scheduling.json) for scheduling and quotas, and [examples/agent.jsonl](../examples/agent.jsonl) for a diagnostic session. `doctor` prints which backends are compiled in and available; `diagnose` reports the GPU, the driver and the libraries found.

## 2.4 Native HTTP API

The service always offers the native API. A model with a `tokenizer.json` also gets the text routes and the [OpenAI-compatible API](serving/openai-api.md).

| Route | Purpose |
|---|---|
| `GET /health` | Ready state, faults and pending releases; 503 once the engine is isolated |
| `GET /native/v1/runtime` | Runtime state and effective configuration |
| `GET /native/v1/observability` | Metrics, resources, sessions and trace completeness |
| `GET /native/v1/events` | Events by `after` / `limit` / `request` cursor |
| `GET /native/v1/diagnostics` | Evidence for faults and admission decisions |
| `GET /native/v1/timeline` | Chrome Trace / Perfetto JSON |
| `GET /native/v1/traces/otlp` | OTLP JSON |
| `GET /native/v1/device/timelines` | Raw device timelines of sampled steps: phase intervals, node segments, GPU idle time by cause and host intervals |
| `POST /native/v1/requests` | A CanonicalRequest to its finished result |
| `POST /native/v1/stream` | SSE with `token`, `finished` and `error` events |
| `POST /native/v1/text` | `prompt` or `messages`, for several workloads |
| `DELETE /native/v1/requests/{id}` | Cancel a request |

The device timeline is the only source for every view of device time. The backend reports per dataflow node, and the runtime keeps only the raw records of recently sampled steps, in a fixed capacity that counts what it displaces. No monitoring system's format is built in; Perfetto, OTLP and dashboards each convert from these records.

A request body may hold up to 2 MiB, and the preparation and output queues are bounded. A disconnect or output backpressure cancels the request concerned, and resources in flight are reclaimed when their readers and fences finish. Domain errors return JSON with `code` and `message`: 422 for a schema error, 400 for invalid input, 501 for something not implemented, 409 for a duplicate ID and 429 for capacity or quota. Unknown fields are always rejected. An engine never reuses a `RequestId` it has accepted.

## 2.5 Checkpoints, replay and measurement

```sh
infer --backend metal run --package examples/qwen-hybrid-tiny \
  --requests examples/requests.json --config examples/runtime.json \
  --journal artifacts/journal.json --snapshot artifacts/checkpoint.json

infer --backend metal replay --package examples/qwen-hybrid-tiny \
  --snapshot artifacts/checkpoint.json

infer --backend metal diagnose --package examples/qwen-hybrid-tiny \
  --output artifacts/diagnose.json

infer --backend metal benchmark --package examples/qwen-hybrid-tiny \
  --requests 8 --input-tokens 6 --output-tokens 5 --output artifacts/benchmark.json
```

- `run --op-trace <path>` also exports the operator encoding record.
- A checkpoint needs a quiescent engine. Restoring one validates the schema, the identity of the weights, program and provider, and the physical data; see [Request lifecycle](architecture/request-lifecycle.md) *(Chinese)*.
- The action history is bounded. Once it has dropped actions, exporting a journal fails; restore a checkpoint instead. Runtime inspection reports the number dropped.
- `benchmark` is a closed-loop measurement, and `compare` evaluates candidates under constraints on correctness, goodput and P99. Formal performance comparisons follow the [methodology](performance/methodology.md).

## 2.6 What belongs in the repository

- Commit `crates/`, `tools/`, `docs/`, `examples/`, CI and the root configuration. `Cargo.lock`, the tiny model weights, the tokenizer and the golden files are required assets.
- Full models, local environments, `target/`, Python caches and `artifacts/` are excluded by [.gitignore](../.gitignore).
- `make clean-artifacts` deletes output that can be regenerated and keeps evidence and model assets. Preview it with `python3 tools/check/clean-artifacts.py --dry-run`.
