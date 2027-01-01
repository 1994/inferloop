# 24. Build and packaging

English | [简体中文](../zh/engineering/build-and-packaging.md)

The platform contract lives in [`tools/build/src/plan/mod.rs`](../../tools/build/src/plan/mod.rs) and the root [`build.rs`](../../build.rs). The CLI's Cargo manifest registers `build.rs` as its build script. The local build tool `infer-build` reuses the same `Plan` directly in Rust, and the packaging entry point `tools/package/package.py` compiles `build.rs` into a host tool to obtain the same plan. There is no second platform matrix in Python.

`build.rs` is responsible for the target platform, the glibc parameter, the production feature set, the macOS SDK precondition and `OUT_DIR/infer-build.json`. It does not start Cargo recursively or make an archive before the binary is linked. The Makefile only passes parameters. `tools/package/package.py` runs the build command for the target, checks the build contract that Cargo reports back, assembles the archive and verifies the result.

## Tools and targets

```sh
make setup-build                     # install the cargo-zigbuild version fixed in the Makefile; check Zig
rustup target add aarch64-unknown-linux-gnu
# macOS cross targets:
rustup target add aarch64-apple-darwin x86_64-apple-darwin
```

Needs the repository's Rust version, Python 3.12 or newer, Git and Zig. `setup-build` does not replace the system's Zig; `CARGO_ZIGBUILD_ZIG_PATH` selects an installed version. For dependencies and ABI handling, see the [cargo-zigbuild documentation](https://github.com/rust-cross/cargo-zigbuild).

| TARGET | Platform | Production features |
|---|---|---|
| `x86_64-unknown-linux-gnu[.<glibc>]` | Linux x86_64 / CUDA | `--no-default-features --features cuda` |
| `aarch64-unknown-linux-gnu[.<glibc>]` | Linux AArch64 / CUDA | same |
| `x86_64-pc-windows-msvc` | Windows x86_64 / CUDA | same |
| `x86_64-apple-darwin` | macOS Intel / Metal; builds, but cannot run models | `--no-default-features` |
| `aarch64-apple-darwin` | macOS Apple silicon / Metal | same |

A Windows package can be built only on Windows, with MSVC and without Zig: run `python tools/package/package.py package`; Make is not needed. [Build and run](../getting-started.md#windows-preview) lists the requirements. The GNU ABI, ARM64 and cross-building from another system fail before Cargo starts.

Without `TARGET` the Rust host is used. Naming one **may cross operating systems and architectures**. A platform alias that conflicts with the target is an error; the target is never changed to suit the host. Linux defaults to a glibc baseline of 2.28, and 2.17, 2.28, 2.31, 2.34, 2.35, 2.36, 2.39 and 2.41 can be chosen. Unknown versions are refused, because Zig would fall back silently. There is no production packaging contract for musl or universal2.

## Packaging in one step

```sh
make package
make package-linux-cuda TARGET=x86_64-unknown-linux-gnu.2.28
make package-linux-cuda TARGET=aarch64-unknown-linux-gnu.2.28
SDKROOT=/path/to/MacOSX.sdk make package-macos-metal TARGET=aarch64-apple-darwin
make package-macos-metal TARGET=x86_64-apple-darwin

# One stage at a time; TARGET works here too
make build TARGET=aarch64-unknown-linux-gnu
make test-package TARGET=aarch64-unknown-linux-gnu
```

The stages are: preflight of the contract and SDK, target checks, release build, check of the ELF, Mach-O or PE architecture, archive, integrity check of the unpacked archive, and the local output directory.

The host suites (layout, policy, formatting, Clippy and workspace tests) belong to the Rust and tools jobs in CI, and `make package` does not repeat them. `make test-package` runs them explicitly for packaging, and `make test` is the repository's own test entry point.

- If the target is the host, the unpacked CLI is started with `--version` and `--help`.
- For a cross target, the CLI tests are **compiled for the target but not run**. File digests and the actual machine architecture are verified after archiving, and no foreign program is started on the host. The manifest records `cross-cli-tests-compiled-not-executed`, `smoke_executed: false`, the `source_checks` this package relies on (`make check-rust`, `make check-tools`), and `commit` and `dirty`.
- Run `verify-package` again on the target machine for the startup check. GPU inference needs the separate `accept` step below.

`CARGO_TARGET_DIR`, `CARGO_BUILD_JOBS` and the CUDA toolchain variables still apply. The tool reads the real binary path from Cargo's JSON artifacts instead of guessing the output directory. `--target` is always explicit, and `target-cpu=native` is never injected. Building an Apple silicon or Intel macOS target on macOS uses `cargo build` and Apple's linker, which avoids Zig mishandling the symbol-export options of a dependent dynamic library. Other targets use `cargo zigbuild` and keep the Linux glibc baseline.

## Local development builds

[`infer-build`](../../tools/build/Cargo.toml) runs `make local-build`, `make build`, `make check-env` and `make check-hopper` directly and shares one [`Plan`](../../tools/build/src/plan/mod.rs) with `build.rs`. A local build therefore has the same target, backend and features as the package for that target.

- `local-build` builds the multi-architecture release fatbins by default. `CUDA_ARCH=native`, which asks `nvidia-smi` for the local SM version, or `CUDA_ARCH=sm_90a` (also `90` or `9.0`) switches to a single-architecture `dev` preset that compiles much faster.
- Compiling the Linux CUDA fatbins needs CUDA Toolkit 12.4 or newer, CMake 3.20 or newer, Ninja (or Make, used automatically without it), a host C++ compiler and Python 3. If `nvcc` does not accept the default `g++`, the build looks for `g++-13`, `g++-12` and `clang++`, or takes `CUDAHOSTCXX`. CUDA 13.2 or newer is needed only for full Blackwell support and the optional `cuda-tile` sources. `make check-env` checks each of these.
- For a toolkit in an unusual place, set `CUDA_HOME=/path/to/cuda`. `infer-build`, `build.rs` and `CMakeLists.txt` all look for `include/` and `targets/*/include/` below it.
- Plain Cargo can skip the full set of architectures with `INFER_CUDA_ARCH=native` or `sm_90a`.
- For a fixed glibc baseline or a cross build from Linux `x86_64` to `aarch64`, use `make build TARGET=x86_64-unknown-linux-gnu.2.28 CUDA_ARCH=sm_90a` or `aarch64-unknown-linux-gnu.2.28`. `cargo-zigbuild` compiles and links the Rust and C host code against glibc, and the host `nvcc` compiles the `.fatbin` files, which do not depend on the CPU architecture.

[Build and run](../getting-started.md#21-build) describes how the environment is detected.

## What the SDKs and drivers must provide

Zig supplies cross-compiling and linking for C and C++, not the NVIDIA or Apple SDKs.

**CUDA.** A build needs a CUDA Toolkit; if necessary, `CUDA_TOOLKIT_TARGET_DIR` selects the target toolkit's `targets/` subtree. Running needs a driver and the cuBLAS dynamic library.

- The driver must support the CUDA version the kernels were compiled with. Published packages use CUDA 13.2. For an older driver, build from source with a matching toolkit.
- cuBLAS is found in the CUDA Toolkit directory or in the Python environment that is active at startup (`pip install nvidia-cublas`, or `nvidia-cublas-cu12` for a source build on a driver that supports only CUDA 12).
- Without cuBLAS, chat models use built-in kernels and run slower. Image, video and audio encoders, embedding models and speech output have no built-in matrix-multiply kernel, and loading them reports an explicit error.
- nvJPEG is optional; without it JPEGs are decoded on the CPU.
- The build machine's CUDA libraries are never copied into a package. See the [CUDA backend README](../../crates/backend/cuda/README.md) *(Chinese)* for settings.

**Metal.** Building for Metal on another system needs a valid `SDKROOT` with the Metal and Foundation frameworks, and fails before Cargo starts without one. A macOS host finds the SDK through the Xcode Command Line Tools. Linking against the SDK does not mean the target GPU has been validated.

## Output and verification

Output goes to `artifacts/packages/infer-<version>-<zig-target>-<backend>/` and consists of the `.tar.gz`, `SHA256SUMS` and an external `manifest.json`. The archive contains `bin/infer` (`bin/infer.exe` on Windows), its own instructions, LICENSE, the third-party notices, Cargo.lock and the manifest. CUDA archives also carry, in `licenses/`, the license of every third-party library compiled into the kernels.

Manifest schema 2 combines the target, architecture, backend, features and ABI request generated by `build.rs` with host information, the versions of Rust, Zig and cargo-zigbuild, the Git commit and dirty state, file digests and what was actually verified. The target comes from the Cargo target, never from the host's `platform.machine()`.

An existing output of the same name is never overwritten; use a new `DIST_DIR` to keep another build. Temporary files are cleaned up on failure, and a successful output directory is moved into place atomically. Nothing is uploaded.

```sh
make verify-package PACKAGE_FILE=/path/to/infer-....tar.gz
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
```

The verifier refuses path traversal, links, duplicate names, missing files, digest mismatches and a wrong machine architecture. The startup check for the same target runs outside the repository. A checksum is not a publisher's signature; run the startup check only on packages you trust.

On the **target machine**, validate GPU results against a golden file with the packaged binary. Metal is checked with an F32 KV cache, as golden files are F32 references:

```sh
make accept PACKAGE_FILE=/path/to/infer-....tar.gz \
  MODEL=/path/to/model GOLDEN=/path/to/golden.json
```

A foreign host, a missing model or golden file and an unsupported device are errors. On Linux, CUDA still runs under the memory limit and mutual exclusion of `safe-run.sh`, which needs a systemd user session. Metal and Windows run directly, without that protection. Packaging does not change `gpu_inference_accepted: false`, and a check that did not run is never reported as passed. The full Rust gate and attention performance remain separate: `make check-rust` and `make check-attention`.

## CI and releases

- [ci.yml](../../.github/workflows/ci.yml) runs on pull requests, the merge queue, version tags and manual dispatch. It covers the Rust checks on Linux and macOS, secret scanning and the CUDA header gates. On Windows it compiles the kernels, the CUDA backend and the CLI with MSVC and `nvcc` and runs the tests that need no GPU. The package matrix runs only for version tags and manual dispatch. The final `quality-gate` job combines all results and is the check that branch protection requires.
- [security.yml](../../.github/workflows/security.yml) runs cargo-deny and cargo-audit when dependencies change, weekly and on manual dispatch. [dependency-review.yml](../../.github/workflows/dependency-review.yml) blocks known vulnerabilities when a pull request changes a dependency manifest.
- Pushing a tag equal to the workspace version (`v<version>`) runs the full gates, then creates a GitHub Release with the Linux and Windows CUDA archives and the Apple silicon Metal archive, each with its checksum and manifest. `package.py release` checks that every package comes from the tagged commit before any is published. An existing Release of that name is never overwritten.
- The Windows archive is published as a preview. Until it passes golden acceptance on a Windows GPU, both its own instructions and the release notes must say that GPU execution is unverified.
- The Apple silicon archive has only the linker's ad-hoc signature. It is neither signed with a Developer ID nor notarized, so Gatekeeper blocks a copy downloaded with a browser; `curl` does not set the quarantine mark.
- The Intel macOS archive stays a CI artifact. The Metal backend compiles all its pipelines when it opens the device, and `simdgroup_matrix` needs GPU family Apple7 (M1) or newer, so no Intel Mac can load a model.
- The version in the README's install commands must equal the workspace version; `layout.py` checks it.
- Hosted CI proves nothing about correctness or performance on a real GPU, so manifests keep `gpu_inference_accepted: false`. Validate devices with `make accept`, `test-cuda` or `test-metal`, and the attention gate.
