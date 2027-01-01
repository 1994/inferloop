# 26. Quality gates

English | [简体中文](../zh/engineering/quality-gates.md)

Every check has one entry point, and CI runs the same script as a local run (`tools/check/gate.sh`), which stops at the first failure. Choose the required gates by what you changed:

| Change | Required |
|---|---|
| Rust | `cargo fmt --all --check` and `make check-rust` |
| Documentation only | Local links, `git diff --check`, `python3 tools/check/layout.py` |
| Tools / dependencies / MSRV / Linux | The matching `make check-tools`, `check-security`, `check-msrv` or `check-linux` |
| CUDA | `make test-cuda-hosted`; `make test-cuda` for device behavior; `make check-cuda-tile` for cuTile sources |
| Metal | `make test-metal` for device behavior |
| Attention numerics and performance | `make check-attention`, with the reference assets and hardware |

Do not use `--all-features`; it brings the CUDA Toolkit into host checks.

## 26.1 Checks

| Scope | Requirement |
|---|---|
| Layout and dependencies | Crate groups, registered paths, small facades, no dependency from an implementation layer back to services or a concrete backend, and valid local documentation links |
| Rust lints | `cargo fmt --check`; Clippy all, pedantic and nursery with `-D warnings`; `clippy::absolute_paths` requires paths of three or more segments to be imported with `use` (threshold 2 in `clippy.toml`) |
| Length and complexity | `too_many_lines` ≤ 100 and `cognitive_complexity` ≤ 25; the thresholds may not be raised |
| Numeric constants | A number in production code under `crates/*/*/src` must be a named constant with a `///` explanation. Exempt: `0`, `1`, `2`, array indexes, `const` and `static` definitions, string and character literals, comments, `#[cfg(test)]` and `#[cutile::module]` sections, and test files |
| Error paths | No `unwrap`, `expect`, `panic`, `todo`, `unimplemented`, `dbg` or ignored `Result` in production code |
| unsafe | Denied by default. Open only to OS and device FFI with a local safety proof, CUDA PDL and the isolated benchmark allocator, each stating its safety conditions |
| Feature isolation | The default CLI, IR and workspace build separately from the CUDA feature. CUDA is enabled only in packaging and hardware gates, and the production dependency graph has no CPU executor |
| API JSON | `json!` is banned in `crates/service/frontdoor/src/http`. Response and SSE code may not use `serde_json::Value`; only the wire request DTOs and opaque protocol inputs listed in `tools/check/policy.py` may |
| Builds and documentation | Release build; unit, integration and doc tests; independent golden files; Rustdoc warnings fail |
| CPU | Release protocol, KV primitives and the allocation gate of the engine tick; see 26.4 |
| MSRV | Rust 1.101 checks the workspace (without CUDA) and the isolated CPU benchmark |
| Dependencies | Frozen lockfile; advisories and yanked crates; allowlists of licenses and sources; duplicate and wildcard versions; unused declarations |
| Credentials | Gitleaks scans the sources, and in a Git repository the history too |
| Tools | Ruff lint and format, actionlint, inheritance of workspace lints |
| CUDA static checks | No unmarked FP64 and no diagnostic suppression without a reason. CMake fatbin targets match the list embedded by Rust. Guards and namespaces in `kernels/common/` are complete. Baselines that may only shrink limit uncovered shared helpers and `__device__` helpers duplicated between files. Files ≤ 600 lines, functions ≤ 150 lines |
| Metal static checks | File lists and the order of shared headers agree between `shaders.rs`, `registry.rs` and the `.metal` files. No `double` and no suppression without a reason. Shared helpers may not be overridden, defined twice or bypassed (BF16 is decoded through `common.metal`). Files ≤ 600 lines, functions ≤ 150 lines, lines ≤ 100 columns with at most one statement |
| Linux | Native affinity, cpuset, recovery from failure and owner startup; cross-compile check on macOS |
| Windows | Workspace tests; kernels compiled with MSVC and `nvcc`; Clippy and CPU-side tests of the CUDA backend and CLI. No device execution |
| Metal | The real CLI, agent, HTTP and SSE, golden files, page pressure, checkpoints, fixed-arrival load and resource drain |

## 26.2 Entry points

```sh
make check            # everything (on macOS, including Metal on the device)
make check-rust       # layout, lints, tests, docs, release build, CPU allocation and golden files
                      # = check-rust-lint + test + check-rust-release, which CI runs in parallel
make check-tools      # Ruff and actionlint
make check-security   # cargo-deny, cargo-audit, Gitleaks
make check-msrv       # Rust 1.101
make bench            # isolated count of CPU allocations (alias check-cpu), see 26.4
make test-metal       # Metal acceptance on the device (macOS only, alias check-metal)
make test-cuda-hosted # CUDA compile, lint and CPU-side tests: needs toolkit headers, no GPU
make check-cuda-tile  # compile and lint the optional cuTile sources; on demand, part of no other gate
make test-cuda        # CUDA kernel acceptance on the device (needs the toolkit and a GPU, alias check-cuda)
make check-attention  # our attention against the Candle baseline; missing numerics or performance exits non-zero
make check-linux      # native placement tests on Linux
make check-linux-numa # Linux NUMA hardware acceptance, see the Operations chapter

# Windows, in Git Bash, without Make; workspace tests create symbolic links, which needs developer mode or an administrator
./tools/check/gate.sh test-windows   # workspace and packaging tests
./tools/check/gate.sh cuda-windows   # CUDA compile, lint and CPU-side tests: needs MSVC and the toolkit, no GPU
```

For the CUDA crate without its feature, `check-rust` checks only that compilation is isolated. It reports `compiled` and does not claim to have run CUDA tests. `test-cuda-hosted` compiles and lints the default fatbin build with a CUDA Toolkit and runs the CPU-side tests without a GPU. It is the only merge gate that compiles the `#[cfg(test)]` modules behind the CUDA feature. `test-cuda` adds device acceptance (the `cuda-kernels` example). Without a GPU or the needed syscall permissions, a hardware gate fails explicitly and never skips.

The cuTile sources are optional and not compiled by default, so they do not block a merge. Run `make check-cuda-tile` after changing them, or a runtime interface they share with the default build. It also needs libclang, and is the only entry point that compiles the code and tests behind `cuda-tile`.

## 26.3 Iteration and release levels

**Everyday iteration** uses `make check-iteration`: one pair of fresh native processes (on each side one C16 warmup, one short-request warmup and one timed run) plus a sample of 64 quality questions, within ten minutes in total. If the run lock is held it exits at once; it does not queue, retry or add samples. Any performance metric more than 10% worse is a failure. When execution geometry, quotes and actual allocations are identical on both sides, memory may vary by less than one physical KV block. Success means only that the change passed the screen (`iteration_accepted: true`); it does not certify quality or a release.

```sh
make check-iteration PYTHON=/path/to/python ITERATION_ARGS='\
  --model /path/to/model --baseline-executable /path/to/base/infer \
  --executable /path/to/candidate/infer --suite /path/to/full-suite.json \
  --baseline /path/to/full-baseline/report.json --tuning-seed /path/to/tuning.json \
  --workload /path/to/c16.json --short-workload /path/to/short1.json \
  --output artifacts/iteration-unique'
```

**A major release** uses `make check-release`. It first validates every formal process pair against a frozen checklist (five pairs or more, long contexts, mixed lengths and constrained memory), and starts the full quality run only when all pass. Samples that are missing, failed, duplicated or from another source cannot be accepted. [Measurement methodology](../performance/methodology.md) has the rules for statistics and evidence.

## 26.4 Allocation gate of the CPU control path

`make bench` runs an isolated release benchmark (`tools/bench/cpu`) that measures the CPU control path and no real GPU kernel. Allocations, reallocations and frees must all be zero in these scopes:

| Scope | Content |
|---|---|
| Protocol cycle | Combinations of request count, batch size, candidate window and context, with the real queue, ready projection, policy, validation, BatchArena and SPSC; a synthetic fence supplies device completion |
| KV and resource primitives | Map, arena, credit and ResourcePool; logical growth and reset; physical append, fork, COW, pin and release |
| Engine tick | The [engine harness](../../tools/bench/cpu/src/engine/mod.rs) calls the production `Engine::tick_into`, with prefill, sampling, feedback, completion and cancellation |

The count does not cover request parsing, cold submission, threaded workers, native drivers, Full readouts, prefix publication, HTTP and JSON, or telemetry export, so passing it does not make the whole process allocation-free. The cycles per second in the report are CPU protocol throughput, not model tokens per second. Ordinary CI enforces only allocations and correctness, not microsecond thresholds that depend on hardware.

## 26.5 Common attention gate

Production builds use precompiled fatbin kernels, and the cuTile sources are optional. Candle 0.11.0 serves only as an independent benchmark baseline. `make check-attention` does not switch implementations. Better precision may not hide a performance gap, and a fast baseline does not relax our precision.

Common semantics are in `infer-kernel-api::attention`: Q and KV lengths and head counts, separate QK and V dimensions, scale, dtype, causal query offset, sliding windows and segmented masks. CUDA's `DenseAttentionPlan` takes the caller's buffers and graph and does not manage models, RoPE, memory pools or scheduling. The current dense provider supports F32 and padded heads up to 256, and refuses other dtypes and widths explicitly. Paged KV, quantized KV, MLA, and sparse or linear attention may not be presented as covered by dense SDPA.

- **Numerics.** 31 cases cover heads of 32, 64, 72 and 128, short sequences, tails, long sequences, MHA, GQA and MQA, cross attention, causal prefill and decode, fully masked rows from a negative query offset, sliding windows, and RoPE and per-frame regressions. The oracle is an explicit F64 matmul, mask, softmax and matmul. Fully masked rows are defined as zero, and no automatically selected SDPA is used as reference.
- **Our correctness.** Output is finite, lengths and padding are right, and `max_abs_error <= 1e-6 + 1e-4 * max_abs_reference`. Separate tests cover different QK and V dimensions.
- **Correctness of the Candle baseline.** FP16 uses atol=2e-4 and rtol=2e-3, BF16 atol=2e-3 and rtol=2e-2, and each records its actual error. These are performance targets at different precisions; the two sides are not claimed to compute at the same precision.
- **Performance.** Release binaries on one machine, 5 rounds in alternating order, 100 graph warmups and 60 event samples per round. Each graph execution holds 8 operator calls, averaged per call to spread the cost of host submission. For every shape, neither the paired median nor P95 may be more than 5% slower than Candle, and at least 4 rounds must meet the median tolerance. The geometric mean of latency over all shapes may not exceed Candle's. A median drift above 10% between rounds means the run has to be repeated.
- **Two timings.** The full path includes dtype and layout conversion and restoring F32 output, and RoPE in the RoPE cases. Dense SDPA is also compared as a core call with inputs prepared beforehand, so Candle's conversion overhead cannot hide a slower kernel of ours. Candle's core call still goes through its public Rust wrapper, including allocation nodes in the graph, and is not presented as a bare CUDA launch. Upload and JIT are outside the timing. The native path of plain SDPA already is the core call, so its two timings share samples.
- **Evidence.** Fixture SHA256, device UUID, driver, toolkit, run ID, precision labels, full shapes and rounds are verified. Binary SHA256, manifest and raw logs are recorded, and inputs and binaries are verified unchanged at the end. Missing, duplicate or NaN data and failed builds or runs give `invalid`, failed numerics `reject`, and a performance gap or noise `review`. Only `pass` returns zero. An average speedup over other shapes never covers one slower shape.

The tests of the gate's own decisions run on the CPU as part of `check-rust`. Candle lives in the separate workspace `tools/bench/attention` with locked dependencies and is not in the production graph. Each run writes its own report under `artifacts/attention-gate/results-*`. `INFER_ATTENTION_GATE_OUT` changes the directory, and `ATTENTION_PYTHON` names a Python with torch and safetensors installed. The benchmark does not select operators by GPU model. Each device produces its own evidence, and a result on one machine is not extended to all hardware.

## 26.6 Toolchain and exceptions

Tool versions are fixed in `rust-toolchain.toml` (Rust), `Cargo.toml` (MSRV), the `Makefile` and the CI workflows, which are authoritative. The full gates also need Python 3.12 or newer, `uv`, and Go to run actionlint and Gitleaks through `go run`.

- Exceptions to the dependency audit (advisories, licenses, duplicate versions) are recorded in [deny.toml](../../deny.toml), each with its reason and the condition for removing it.
- `tools/check/policy.py` also checks inheritance of workspace lints, unused dependencies and the typed JSON rule for API responses.
- Library code does not read the process environment: `policy.py` refuses `var` and `var_os` outside `#[cfg(test)]`. The CLI maps development variables to explicit configuration, and toolchain discovery reads the variables the toolchain defines. Other reads are on a list of exceptions that may only shrink.
- Ratchets in `tools/check/layout.py` prevent regressions. The number of model and family names in backend and engine production code may only fall. `resident::block_draft` may be referenced only through the draft entry point and registered files. The fusion dispatch in CUDA capture tries only registered hand-written matchers, and resident gains no new function that matches by reading a graph or node slice, except through `FusedRun::at`; see [Backend contracts](../backends/overview.md) *(Chinese)* for fusion. Each list shrinks as code migrates, and the change that lowers a count updates its baseline.
- Future-incompatibility warnings from upstream dependencies stay visible as migration items and are not hidden by a global `RUSTFLAGS`.
- Test code may use `unwrap`, `expect` and `panic` for assertions; helpers still return `Result`.
- The optional parity test against the official tokenizer takes an external package from `INFER_QWEN_TEXT_PACKAGE`. Ordinary CI uses the tiny assets in the repository.

## 26.7 Terms of acceptance

A claim of capability needs separate evidence for execution, correctness, benchmarks, profiling, observability and diagnostics. A successful build, a tiny golden file or one passing kernel proves only its own scope. When performance misses its threshold, the failure stands: the error tolerance is not relaxed and slow shapes are not removed. Packages uploaded by hosted CI keep `gpu_inference_accepted: false`.
