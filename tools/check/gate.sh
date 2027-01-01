#!/bin/sh
# One fail-fast gate used locally and by CI. Never suppress failed checks.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"

# Full-workspace gate passes otherwise dump gigabytes of one-shot `target/debug/incremental`
# caches; callers can still opt back in with `CARGO_INCREMENTAL=1`.
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"

# Python installs on Windows have no `python3`; the name there is usually the Store's placeholder.
# Their text encoding is the system's code page, which cannot print what the tests do.
case "$(uname -s)" in
    MINGW* | MSYS*)
        python3() { python "$@"; }
        export PYTHONUTF8=1
        ;;
esac

# `check-rust` in one run; CI runs the three parts as parallel jobs.
rust_checks() {
    rust_lint_checks
    test_checks
    rust_release_checks
}

# Repository tools, formatting, lints, policy and rustdoc, plus the CPU completion gate.
rust_lint_checks() {
    python3 -m unittest discover -s tools/package -p 'test_*.py'
    python3 -m unittest discover -s tools/attention -p 'test_attention_gate.py'
    # Collect every bench module: the review found one of them was collected nowhere.
    python3 -m unittest discover -s tools/bench -p 'test_*.py'
    cargo fmt --manifest-path tools/bench/attention/Cargo.toml --check
    cargo fmt --manifest-path tools/bench/containers/Cargo.toml --check
    cargo clippy --locked --manifest-path tools/bench/containers/Cargo.toml --all-targets -- -D warnings
    # Collect every check module rather than naming one, for the same reason as tools/bench.
    python3 -m unittest discover -s tools/check -p 'test_*.py'
    python3 tools/check/layout.py
    python3 tools/check/policy.py
    # Every IR operator has a CPU reference; each backend's missing operators are listed.
    python3 tools/check/coverage.py
    # Every production backend declares every optional feature, consistently with its methods.
    python3 tools/check/features.py
    # The test-migration ratchet: test bodies only leave src/, and no new consumer of the CPU
    # test executors appears while E1 proceeds.
    python3 tools/check/test-inventory.py
    cargo fmt --all --check
    # Every registered golden records what produced it, so it can be regenerated rather than trusted.
    python3 tools/check/golden-provenance.py
    # All embedded device artifacts, CUDA/Metal static lint, and vendored FlashInfer headers share CPU-only gates.
    python3 tools/cuda/kernels.py verify
    python3 tools/cuda/check_cuda_lint.py
    python3 tools/check/metal_lint.py
    # Each workspace boundary states the dependency or toolchain isolation it exists for.
    python3 tools/check/workspaces.py
    # A signed baseline's numbers have to follow from the evidence it froze, not merely hash to it.
    python3 tools/bench/verify-baseline.py
    # Production dependency graphs, not just the host CLI's: each target resolves its own feature
    # set, and the plan asks for build edges, duplicates and lockfile identity to be recorded.
    python3 tools/check/release-dependencies.py
    # Hosted CI has no CUDA Toolkit for this job. Excluding the CUDA package alone is not
    # enough: --all-features also enables it through infer-cli/cuda. Every workspace crate has
    # `default = []`, so these two passes lint every target once without redundant clippy runs.
    cargo clippy --locked -p infer-backend-cuda --no-default-features --all-targets -- -D warnings
    cargo clippy --locked --workspace --exclude infer-backend-cuda --all-targets -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --exclude infer-backend-cuda --no-deps
}

rust_release_checks() {
    cargo build --locked --release -p infer-cli --no-default-features
    mkdir -p artifacts/cpu-completion
    cargo run --locked --release -p infer-cpu-bench > artifacts/cpu-completion/allocation.json
}

# The workspace test entries, the one place they are listed: `make test` runs these and nothing
# else, while `make check-rust` runs them after linting.
test_checks() {
    # Every test entry reports what it collected, ran, ignored and failed; an entry that only
    # compiles says `compiled` instead of leaving the reader to infer it from a long log.
    # The entire CUDA library is gated off here; this checks isolation, not test execution.
    # Its pure host cases run with the rest of the suite in cuda_hosted_checks.
    python3 tools/check/test-report.py --entry cuda-no-default -- \
        cargo check --locked -p infer-backend-cuda --no-default-features --all-targets
    # Every workspace crate declares `default = []`, so one workspace pass covers `infer-cli`,
    # `infer-ir` and all remaining host crates without duplicating runs.
    python3 tools/check/test-report.py --entry workspace -- \
        cargo test --locked --workspace --exclude infer-backend-cuda --lib --bins --tests
    # Only spawn `rustdoc --test` for crates whose `src/` actually contains doc-test code fences,
    # avoiding 30+ empty rustdoc invocations while still running any newly added doctest.
    doctest_crates=$(python3 - <<'PY'
import re, tomllib
from pathlib import Path

root = Path(".")
fence = re.compile(r"^\s*(?:///|//!).*\x60\x60\x60", re.MULTILINE)
names = []
for member in tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["members"]:
    if member == "crates/backend/cuda":
        continue
    src = root / member / "src"
    if src.is_dir() and any(fence.search(p.read_text(errors="ignore")) for p in src.rglob("*.rs")):
        names.append(tomllib.loads((root / member / "Cargo.toml").read_text())["package"]["name"])
print(" ".join(names))
PY
    )
    if [ -n "$doctest_crates" ]; then
        set --
        for crate in $doctest_crates; do
            set -- "$@" -p "$crate"
        done
        python3 tools/check/test-report.py --entry doctests -- \
            cargo test --locked --doc "$@"
    else
        echo "doctests: skipped, 0 crates with doc examples"
    fi
}

# Narrowed macOS/Metal test and lint gate for CI: covers the crates with macOS- or
# Metal-specific code (`infer-runtime` placement, `infer-backend-metal`, `infer-cli` Metal
# selection, `infer-build` macOS SDK discovery). Cross-platform workspace crates run on Linux.
test_macos_checks() {
    python3 tools/check/test-report.py --entry macos -- \
        cargo test --locked -p infer-runtime -p infer-backend-metal -p infer-cli -p infer-build --lib --bins --tests
    cargo clippy --locked -p infer-runtime -p infer-backend-metal -p infer-cli -p infer-build --all-targets -- -D warnings
}

# Windows host suite: everything `make test` covers except the doc tests, which hold no
# platform code, plus the production dependency graph only this host can resolve.
test_windows_checks() {
    python3 tools/check/release-dependencies.py
    python3 -m unittest discover -s tools/package -p 'test_*.py'
    python3 tools/check/test-report.py --entry windows -- \
        cargo test --locked --no-fail-fast --workspace --exclude infer-backend-cuda --lib --bins --tests
}

# The Windows half of `cuda_hosted_checks`: MSVC and `nvcc` compile the kernels, and the host code
# and its tests build against them. No device is opened.
cuda_windows_checks() {
    cargo clippy --locked --profile hosted-test -p infer-backend-cuda -p infer-cli -p infer-cuda-kernels \
        -p infer-build --features infer-backend-cuda/cuda,infer-cli/cuda --all-targets -- -D warnings
    cuda_hosted_test_checks
}

cpu_checks() {
    cargo fmt -p infer-cpu-bench --check
    cargo clippy --locked -p infer-cpu-bench --all-targets -- -D warnings
    mkdir -p artifacts/cpu-completion
    cargo run --locked --release -p infer-cpu-bench > artifacts/cpu-completion/allocation.json
}

tool_checks() {
    uv tool run --from ruff==0.15.7 ruff check tools
    uv tool run --from ruff==0.15.7 ruff format --check tools
    python3 tools/cuda/check_cuda_lint.py
    python3 tools/check/metal_lint.py
    go run github.com/rhysd/actionlint/cmd/actionlint@v1.7.7 -shellcheck= .github/workflows/*.yml
}

security_checks() {
    # The only accepted advisory is documented with its removal condition in deny.toml.
    cargo deny --locked check --deny warnings
    cargo audit --deny warnings --ignore RUSTSEC-2024-0436
    secrets_checks
}

# The secret scan alone: cheap enough for every change, unlike the dependency audits.
secrets_checks() {
    go run github.com/zricethezav/gitleaks/v8@v8.24.3 dir . --no-banner --redact=100 \
        --ignore-gitleaks-allow --exit-code 1
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        go run github.com/zricethezav/gitleaks/v8@v8.24.3 git . --no-banner --redact=100 \
            --ignore-gitleaks-allow --exit-code 1
    fi
}

# Headless CUDA half. Needs the Toolkit to compile the fatbins, but never opens a device,
# so it runs on a hosted runner. This is the only required check that compiles the cuda-gated
# `#[cfg(test)]` modules: without it a test-only break stays invisible to every other gate.
cuda_hosted_lint_checks() {
    cargo clippy --locked -p infer-backend-cuda -p infer-cli \
        --features infer-backend-cuda/cuda,infer-cli/cuda --all-targets -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --locked -p infer-backend-cuda --features cuda --no-deps
    cargo clippy --locked -p infer-cuda-kernels --features fatbin --all-targets -- -D warnings
}

# bindgen, which only the cuTile build uses, cannot find the host C standard headers by itself, and
# the path is host-specific.
cuda_bindgen_env() {
    include=$(gcc -print-file-name=include 2>/dev/null || true)
    if [ -n "$include" ] && [ -f "$include/stddef.h" ]; then
        case "${BINDGEN_EXTRA_CLANG_ARGS:-}" in
            *"$include"*) ;;
            *)
                BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:+$BINDGEN_EXTRA_CLANG_ARGS }-isystem $include"
                export BINDGEN_EXTRA_CLANG_ARGS
                ;;
        esac
    fi
}

# The opt-in cuTile kernel source, which no default build compiles. Run it when changing that
# source or the runtime interface it shares with the fatbin build; it gates no pull request.
cuda_tile_checks() {
    cuda_bindgen_env
    cargo clippy --locked -p infer-cuda-cutile --features tile --all-targets -- -D warnings
    cargo clippy --locked -p infer-backend-cuda --no-default-features --features cuda-tile --all-targets -- -D warnings
}

cuda_hosted_test_checks() {
    # Release optimization and assertions, reporting what it collected. The suite branches on
    # `cfg!(debug_assertions)` where the two differ; `hosted-test` keeps them and skips LTO.
    python3 tools/check/test-report.py --entry cuda -- \
        cargo test --locked --profile hosted-test -p infer-backend-cuda --features cuda
    python3 tools/check/test-report.py --entry cli-cuda -- \
        cargo test --locked --profile hosted-test -p infer-cli --features cuda
    # Compile the device example without running it: the kernels need a GPU on the next step.
    cargo build --locked --profile hosted-test -p infer-backend-cuda --features cuda --example cuda-kernels
}

cuda_hosted_checks() {
    python3 tools/cuda/kernels.py verify
    python3 tools/cuda/check_cuda_lint.py
    cuda_hosted_lint_checks
    cuda_hosted_test_checks
}

# Device acceptance. Requires a driver and a device the fatbins cover.
cuda_device_checks() {
    cargo run --locked --release -p infer-backend-cuda --features cuda --example cuda-kernels
}

# AOT kernel source. It builds without a CUDA toolkit or headers, so a plain hosted runner is
# enough; this is the check that keeps the no-toolkit property from regressing.
cuda_aot_checks() {
    cargo clippy --locked -p infer-cuda-kernels --features aot --all-targets -- -D warnings
    python3 tools/check/test-report.py --entry cuda-aot -- \
        cargo test --locked -p infer-cuda-kernels --features aot
    # The host over the AOT source alone, with no cuTile, cuda-core or toolkit. Tests that drive
    # cuTile kernels build under `cuda` only; the rest build and run here, without a GPU.
    cargo clippy --locked -p infer-backend-cuda --no-default-features --features cuda-aot \
        --all-targets -- -D warnings
    python3 tools/check/test-report.py --entry cuda-aot-host -- \
        cargo test --locked -p infer-backend-cuda --no-default-features --features cuda-aot
}

cuda_checks() {
    cuda_hosted_checks
    cuda_device_checks
}

metal_checks() {
    # Explicit backend selection makes missing GPU support fail instead of skipping.
    cargo build --locked --release -p infer-cli --no-default-features
    python3 tools/check/metal.py
    python3 tools/validation/cpu-open-loop.py
}

msrv_checks() {
    CARGO_TARGET_DIR=target/msrv cargo +1.101.0 check --locked -p infer-cli --no-default-features
    # `infer-cpu-bench` and `infer-build` are workspace members checked here under MSRV.
    CARGO_TARGET_DIR=target/msrv cargo +1.101.0 check --locked --workspace --exclude infer-backend-cuda --all-targets
}

linux_checks() {
    if [ "$(uname -s)" = Linux ]; then
        cargo clippy --locked -p infer-runtime --all-targets -- -D warnings
        cargo test --locked -p infer-runtime placement:: -- --test-threads=1
    else
        # Compile Linux-only FFI and tests on development hosts; runtime tests belong to Linux CI.
        CARGO_TARGET_DIR=target/linux-check cargo clippy --locked -p infer-runtime --all-targets --target x86_64-unknown-linux-gnu -- -D warnings
    fi
}

linux_numa_checks() {
    if [ "$(uname -s)" != Linux ]; then
        echo 'NUMA acceptance requires a Linux host with memory-policy syscalls enabled' >&2
        exit 1
    fi
    python3 tools/check/test-report.py --entry numa -- \
        cargo test --locked --release -p infer-runtime placement::native::tests::numa:: -- \
        --ignored --test-threads=1
}

case "${1:-all}" in
    all)
        linux_checks
        rust_checks
        tool_checks
        security_checks
        msrv_checks
        if [ "$(uname -s)" = Darwin ]; then metal_checks; fi
        ;;
    rust) rust_checks ;;
    rust-lint) rust_lint_checks ;;
    rust-release) rust_release_checks ;;
    test) test_checks ;;
    test-macos) test_macos_checks ;;
    test-windows) test_windows_checks ;;
    tools) tool_checks ;;
    security) security_checks ;;
    secrets) secrets_checks ;;
    metal) metal_checks ;;
    cuda) cuda_checks ;;
    cuda-hosted) cuda_hosted_checks ;;
    cuda-hosted-lint) cuda_hosted_lint_checks ;;
    cuda-hosted-test) cuda_hosted_test_checks ;;
    cuda-windows) cuda_windows_checks ;;
    cuda-aot) cuda_aot_checks ;;
    cuda-tile) cuda_tile_checks ;;
    cpu) cpu_checks ;;
    msrv) msrv_checks ;;
    linux) linux_checks ;;
    linux-numa) linux_numa_checks ;;
    attention) bash tools/bench/safe-run.sh --memory-gib 16 bash tools/bench/attention.sh ;;
    *) echo "usage: $0 [all|rust|rust-lint|rust-release|test|test-macos|test-windows|tools|security|metal|cuda|cuda-hosted|cuda-hosted-lint|cuda-hosted-test|cuda-windows|cuda-aot|cuda-tile|cpu|msrv|linux|linux-numa|attention]" >&2; exit 2 ;;
esac
