# Zig cross-platform builds. See docs/engineering/build-and-packaging.md for artifacts and GPU acceptance.
.DEFAULT_GOAL := help
PYTHON ?= python3
CARGO ?= cargo
TARGET ?=
CUDA_ARCH ?=
CUDA_ARCH_FLAG := $(if $(strip $(CUDA_ARCH)),--cuda-arch $(CUDA_ARCH),)
LOCAL_BUILD_ARGS ?=
CARGO_ZIGBUILD_VERSION := 0.23.4
DIST_DIR ?= artifacts/packages
PACKAGE_FILE ?=
MODEL ?=
GOLDEN ?=
ARCH ?= sm_89
KERNELS_OUT ?= target/kernels/aot
LIBRARY ?=
REV ?=

.PHONY: help build local-build check-env check-hopper test test-package package verify-package accept clean-artifacts
help:
	@echo 'Tests: make test  # the workspace test entries, nothing else'
	@echo 'Native developer build (no Zig required):'
	@echo '  make local-build                     # native release CLI with auto-discovered host SDK/CUDA'
	@echo '  make local-build CUDA_ARCH=native    # fast single-SM CUDA build for the local GPU (e.g. sm_90a)'
	@echo '  make check-env                       # verify host toolchain, CUDA/CMake/Ninja|Make/Python/g++, SDK, and optional Zig'
	@echo '  make check-hopper                    # build and run the sm_90a attention and projection checks'
	@echo 'Target & packaging pipelines (Linux/CUDA or macOS/Metal):'
	@echo '  make build TARGET=<rust-target>[.<glibc>]'
	@echo '  make test-package | package TARGET=<rust-target>[.<glibc>]'
	@echo '  make package-linux-cuda | package-macos-metal TARGET=<target>'
	@echo '  make setup-build  # install cargo-zigbuild for cross/package builds; requires Zig'
	@echo '  make verify-package PACKAGE_FILE=/path/to/archive.tar.gz'
	@echo '  make accept PACKAGE_FILE=... MODEL=... GOLDEN=...'
	@echo '  DIST_DIR=artifacts/packages overrides the artifact directory.'
	@echo 'CUDA artifacts: make check-cuda-artifacts | list-cuda-kernels | build-kernels-aot ARCH=sm_89'
	@echo 'Vendored headers: make check-vendored | check-vendored-latest | update-vendored LIBRARY=flashinfer|flash-attention-3|cutlass REV=<tag|commit>'
	@echo 'Iteration: check-iteration (performance + 64 tasks, <=10min); release: check-release'
	@echo 'Quality gates: check, check-rust, check-tools, check-security,'
	@echo '  test-cuda, test-cuda-hosted (CUDA compile/lint/tests, no GPU), test-kernels-aot, test-metal, bench'
	@echo '  check-cuda-tile (opt-in cuTile source, on demand)'
	@echo '  (aliases: check-cuda, check-metal, check-cpu),'
	@echo '  check-attention, check-msrv, check-linux, check-linux-numa, check-package'

# `test` is the repository's own test entries. The packaging pipeline's host suite is
# `test-package`, so the two cannot be confused by name.
test:
	./tools/check/gate.sh test

build:
	$(CARGO) run --locked --quiet -p infer-build -- build --platform auto --target "$(TARGET)" $(CUDA_ARCH_FLAG)

test-package package:
	$(PYTHON) tools/package/package.py $(patsubst test-package,test,$@) --platform auto --target "$(TARGET)" --out "$(DIST_DIR)"

# Cargo features are compile-time and cannot be selected by the CLI at runtime. `infer-build`
# shares `tools/build/src/plan/mod.rs` with root `build.rs` and auto-discovers host CUDA/SDK paths
# without requiring Zig. Pass CUDA_ARCH=native or CUDA_ARCH=sm_90a for fast single-SM CUDA builds.
local-build:
	$(CARGO) run --locked --quiet -p infer-build -- local-build $(CUDA_ARCH_FLAG) $(LOCAL_BUILD_ARGS)

check-env:
	$(CARGO) run --locked --quiet -p infer-build -- check-env

check-hopper:
	$(CARGO) run --locked --quiet -p infer-build -- local-build --cuda-arch sm_90a --package infer-backend-cuda --example hopper-attention-check $(LOCAL_BUILD_ARGS)
	"$${CARGO_TARGET_DIR:-target}/release/examples/hopper-attention-check"
	$(CARGO) run --locked --quiet -p infer-build -- local-build --cuda-arch sm_90a --package infer-backend-cuda --example hopper-projection-check $(LOCAL_BUILD_ARGS)
	"$${CARGO_TARGET_DIR:-target}/release/examples/hopper-projection-check"

# Recursive Make expansion is deliberately avoided: each package action sequences
# target checks -> Zig release -> archive -> integrity/native smoke -> publication.
define platform_targets
.PHONY: build-$(1) test-$(1) package-$(1)
build-$(1):
	$$(CARGO) run --locked --quiet -p infer-build -- build --platform $(1) --target "$$(TARGET)" $$(CUDA_ARCH_FLAG)

test-$(1) package-$(1):
	$$(PYTHON) tools/package/package.py $$(word 1,$$(subst -, ,$$@)) --platform $(1) --target "$$(TARGET)" --out "$$(DIST_DIR)"
endef
$(eval $(call platform_targets,linux-cuda))
$(eval $(call platform_targets,macos-metal))

verify-package:
	$(PYTHON) tools/package/package.py verify --archive "$(PACKAGE_FILE)"

accept:
	$(PYTHON) tools/package/package.py accept --archive "$(PACKAGE_FILE)" --model "$(MODEL)" --golden "$(GOLDEN)"

# Device and tool entries use the documented verbs; the check-* names remain as aliases while the
# rest of the tree migrates.
.PHONY: check test-cuda test-cuda-hosted test-kernels-aot test-metal bench check-rust check-rust-lint check-rust-release check-tools check-security check-metal check-cuda check-cuda-tile check-attention check-msrv check-cpu check-linux check-linux-numa check-package
check:
	./tools/check/gate.sh all

test-cuda:
	./tools/check/gate.sh cuda

# Header-only CUDA half: compiles, lints and tests the cuda-gated modules without a device.
test-cuda-hosted:
	./tools/check/gate.sh cuda-hosted

# AOT kernel source: no CUDA toolkit or headers required.
test-kernels-aot:
	./tools/check/gate.sh cuda-aot

# Opt-in cuTile kernel source; not part of any other gate.
check-cuda-tile:
	./tools/check/gate.sh cuda-tile

test-metal:
	./tools/check/gate.sh metal

bench:
	./tools/check/gate.sh cpu

# Aliases for the migration: same gates, older names.
check-cuda: test-cuda
check-metal: test-metal
check-cpu: bench

check-rust check-rust-lint check-rust-release check-tools check-security check-attention check-msrv check-linux check-linux-numa:
	./tools/check/gate.sh $(patsubst check-%,%,$@)

check-package:
	$(PYTHON) -m unittest discover -s tools/package -p 'test_*.py'

clean-artifacts:
	$(PYTHON) tools/check/clean-artifacts.py

.PHONY: setup-build
setup-build:
	cargo install --locked cargo-zigbuild --version $(CARGO_ZIGBUILD_VERSION)
	@command -v "$${CARGO_ZIGBUILD_ZIG_PATH:-zig}" >/dev/null 2>&1 || { \
		echo "zig not found; install Zig (e.g. 'brew install zig' or 'python3 -m pip install ziglang') or set CARGO_ZIGBUILD_ZIG_PATH. Note: 'make local-build' does not require Zig." >&2; \
		exit 1; \
	}
	"$${CARGO_ZIGBUILD_ZIG_PATH:-zig}" version

# Artifact integrity is portable and does not require a CUDA Toolkit or GPU.
.PHONY: check-cuda-artifacts check-cuda-lint check-metal-lint format-cuda list-cuda-kernels build-kernels-aot
check-cuda-artifacts:
	$(PYTHON) tools/cuda/kernels.py verify

check-cuda-lint:
	$(PYTHON) tools/cuda/check_cuda_lint.py
	$(PYTHON) -m unittest tools/check/test_cuda_artifacts.py

check-metal-lint:
	$(PYTHON) tools/check/metal_lint.py
	$(PYTHON) -m unittest tools/check/test_metal_lint.py

format-cuda:
	clang-format -i crates/backend/cuda-kernels/kernels/*/*.cu crates/backend/cuda-kernels/kernels/*/*.cuh 2>/dev/null || true

list-cuda-kernels:
	$(PYTHON) tools/cuda/kernels.py list

# Build one AOT artifact set (cubins + manifest). Produces a package sidecar, not a source file.
build-kernels-aot:
	$(PYTHON) tools/cuda/build_aot.py --arch $(ARCH) --out $(KERNELS_OUT)

# Vendored third-party CUDA C++ header lifecycle (FlashInfer, FlashAttention-3, CUTLASS).
.PHONY: check-vendored check-vendored-latest update-vendored
check-vendored:
	$(PYTHON) tools/cuda/sync_vendored.py --verify

check-vendored-latest:
	$(PYTHON) tools/cuda/sync_vendored.py --check-latest

update-vendored:
	$(PYTHON) tools/cuda/sync_vendored.py --library "$(LIBRARY)" --rev "$(REV)"

# Iteration snapshots use prebuilt binaries and never start formal release measurement.
ITERATION_ARGS ?=
RELEASE_ARGS ?=
.PHONY: check-iteration check-release
check-iteration:
	@test -n "$(ITERATION_ARGS)" || { echo 'Set ITERATION_ARGS; see docs/engineering/quality-gates.md'; exit 2; }
	bash tools/bench/safe-run.sh --memory-gib 24 --time-limit-seconds 600 $(PYTHON) tools/bench/iteration-gate.py $(ITERATION_ARGS)

# Full frozen process-pair evidence and the complete quality suite belong here.
check-release:
	@test -n "$(RELEASE_ARGS)" || { echo 'Set RELEASE_ARGS; see docs/engineering/quality-gates.md'; exit 2; }
	bash tools/bench/safe-run.sh --memory-gib 24 $(PYTHON) tools/bench/release-gate.py $(RELEASE_ARGS)
