"""Check lint inheritance, exceptions, deployment feature isolation, and magic numbers."""

import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TILE_KERNELS = ROOT / "crates/backend/cuda-cutile/src/tile"
API_ROOT = ROOT / "crates/service/frontdoor/src/http"
# Wire parsing and opaque protocol payloads are the only places a dynamically shaped JSON value
# is unavoidable. Every response object and SSE event must use a typed struct instead.
API_VALUE_ALLOWED = {
    "openai/request.rs": "OpenAI wire request DTOs",
    "openai/embeddings/request.rs": "Embeddings wire request DTOs",
    "openai/responses/request.rs": "Responses wire request DTOs and opaque tool schemas",
    "openai/decisions/request.rs": "Decisions wire request DTOs",
    "observability.rs": "observation payload owned by infer-observe",
}
ROOT_MANIFEST = tomllib.loads((ROOT / "Cargo.toml").read_text())
WORKSPACE = ROOT_MANIFEST["workspace"]

REQUIRED_CLIPPY_DENY_LINTS = (
    "unwrap_used",
    "expect_used",
    "panic",
    "todo",
    "unimplemented",
    "dbg_macro",
    "undocumented_unsafe_blocks",
    "allow_attributes_without_reason",
    "mem_forget",
    "multiple_unsafe_ops_per_block",
    "unused_result_ok",
    "get_unwrap",
    "rc_mutex",
    "too_many_lines",
    "cognitive_complexity",
)
REQUIRED_RUST_DENY_LINTS = (
    "warnings",
    "unsafe_code",
    "unfulfilled_lint_expectations",
    "raw_borrows_via_references",
    "let_underscore_drop_guard",
    "dead_code_pub_in_binary",
)
REQUIRED_RUSTDOC_DENY_LINTS = (
    "broken_intra_doc_links",
    "private_intra_doc_links",
    "invalid_html_tags",
    "bare_urls",
    "invalid_codeblock_attributes",
    "invalid_markdown_table",
    "unused_footnote_definition",
)


def check_workspace_lints(lints):
    clippy = lints.get("clippy", {})
    for group in ("all", "pedantic", "nursery"):
        require(
            isinstance(clippy.get(group), dict) and clippy[group].get("level") == "deny",
            f"Keep {group} denied",
        )
    for lint in REQUIRED_CLIPPY_DENY_LINTS:
        require(clippy.get(lint) == "deny", f"Keep {lint} denied")
    rust = lints.get("rust", {})
    for lint in REQUIRED_RUST_DENY_LINTS:
        require(rust.get(lint) == "deny", f"Keep rust::{lint} denied")
    rustdoc = lints.get("rustdoc", {})
    for lint in REQUIRED_RUSTDOC_DENY_LINTS:
        require(rustdoc.get(lint) == "deny", f"Keep rustdoc::{lint} denied")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def dependency_tables(manifest):
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        yield manifest.get(section, {})
    for target in manifest.get("target", {}).values():
        yield from dependency_tables(target)


def check_manifests():
    config = tomllib.loads((ROOT / "clippy.toml").read_text())
    require(
        config.get("too-many-lines-threshold", 100) <= 100,
        "Function length limit must stay at 100 or below",
    )
    require(
        config.get("cognitive-complexity-threshold", 25) <= 25,
        "Cognitive complexity limit must stay at 25 or below",
    )
    # Reference candidates keep independent resolution graphs and the same strict lints.
    for harness in ("attention", "containers"):
        benchmark = tomllib.loads((ROOT / f"tools/bench/{harness}/Cargo.toml").read_text())
        require(
            benchmark["lints"] == WORKSPACE["lints"],
            f"{harness} harness must keep all strict lint gates",
        )
    inherited = set()
    for member in WORKSPACE["members"]:
        manifest = tomllib.loads((ROOT / member / "Cargo.toml").read_text())
        require(manifest.get("lints") == {"workspace": True}, f"{member}: inherit workspace lints")
        require(
            "test-backends" not in manifest.get("features", {}).get("default", []),
            f"{member}: CPU test features must be opt-in",
        )
        for table in dependency_tables(manifest):
            inherited.update(
                name
                for name, value in table.items()
                if isinstance(value, dict) and value.get("workspace")
            )
    unused = set(WORKSPACE["dependencies"]) - inherited
    require(not unused, f"Unused workspace dependencies: {sorted(unused)}")
    # The other direction: a member declares category, target, optional and features, and takes the
    # version from the root table. Without this a member can quietly reintroduce a second version
    # source that no check notices.
    for member in WORKSPACE["members"]:
        manifest = tomllib.loads((ROOT / member / "Cargo.toml").read_text())
        for table in dependency_tables(manifest):
            for name, value in table.items():
                require(
                    name in WORKSPACE["dependencies"],
                    f"{member}: {name} is not declared in workspace.dependencies",
                )
                require(
                    not (isinstance(value, dict) and "version" in value),
                    f"{member}: {name} declares its own version; inherit the workspace entry",
                )
    check_workspace_lints(WORKSPACE["lints"])
    require(
        ROOT_MANIFEST.get("profile", {}).get("release", {}).get("trim-paths") == "object",
        'Keep [profile.release] trim-paths = "object" to strip local paths from release artifacts',
    )


def check_exceptions():
    pattern = re.compile(r"#!?\[(.*?)\]", re.DOTALL)
    forbidden = {
        "warnings",
        "clippy::all",
        "clippy::pedantic",
        "clippy::nursery",
        "clippy::too_many_lines",
        "clippy::cognitive_complexity",
    }
    unsafe_allowed = (
        # Host file mapping, Metal device boundary, placement affinity, and benchmarks.
        ROOT / "crates/model/package/src/storage/safetensors.rs",
        ROOT / "crates/backend/metal/src/device.rs",
        ROOT / "crates/engine/runtime/src/placement/mod.rs",
        ROOT / "crates/backend/cuda-kernels/examples/aot-pool-gemv.rs",
        ROOT / "tools/bench/attention/src/device.rs",
        ROOT / "tools/bench/cpu/src/main.rs",
        ROOT / "tools/bench/containers/src/main.rs",
        # Unified CUDA AOT driver/runtime/contract layer (all fatbin/PTX kernel modules above
        # this layer launch safely through LaunchSpec and Buffer contracts).
        ROOT / "crates/backend/cuda-kernels/src/aot/driver.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime/launch.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime/handles.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime/events.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime/operation.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime/readback.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime/transfer.rs",
        ROOT / "crates/backend/cuda-kernels/src/aot/runtime/staging.rs",
        ROOT / "crates/backend/cuda-kernels/src/contract/buffer.rs",
        ROOT / "crates/backend/cuda-kernels/src/contract/vision.rs",
        # CUDA device vendor C-API FFI, stream callbacks, pinned staging, and position taps.
        ROOT / "crates/backend/cuda/src/device/cublaslt.rs",
        ROOT / "crates/backend/cuda/src/device/vendor_fp8.rs",
        ROOT / "crates/backend/cuda/src/device/vendor_fp8/nvfp4.rs",
        ROOT / "crates/backend/cuda/src/device/image_preprocess/nvjpeg.rs",
        ROOT / "crates/backend/cuda/src/device/host_memory/windows.rs",
        ROOT / "crates/backend/cuda/src/device/image_preprocess/launch.rs",
        ROOT / "crates/backend/cuda/src/device/image_preprocess/direct.rs",
        ROOT / "crates/backend/cuda/src/device/image_preprocess/source.rs",
        # Legacy opt-in cuTile backend boundary (`cuda-tile` feature).
        TILE_KERNELS / "mod.rs",
        TILE_KERNELS / "runtime.rs",
        TILE_KERNELS / "runtime/transfer.rs",
        TILE_KERNELS / "runtime/staging.rs",
        TILE_KERNELS / "runtime/readback.rs",
        TILE_KERNELS / "runtime/launch.rs",
        TILE_KERNELS / "runtime/operation.rs",
        TILE_KERNELS / "runtime/info.rs",
        TILE_KERNELS / "runtime/events.rs",
        TILE_KERNELS / "runtime/pointer.rs",
        TILE_KERNELS / "runtime/handles.rs",
        TILE_KERNELS / "norm/contract.rs",
        TILE_KERNELS / "mlp/contract.rs",
        TILE_KERNELS / "moe/contract.rs",
        TILE_KERNELS / "mlp/pdl_kernels.rs",
        TILE_KERNELS / "mlp/pdl_consumers_kernels.rs",
        TILE_KERNELS / "projection/contract.rs",
        TILE_KERNELS / "projection/dense_gemv.rs",
        TILE_KERNELS / "vision/vision_position_kernels.rs",
        TILE_KERNELS / "block_residual.rs",
        TILE_KERNELS / "stream_residual.rs",
        TILE_KERNELS / "encoder.rs",
        TILE_KERNELS / "moe/packed.rs",
    )
    unsafe_allowed_set = set(unsafe_allowed)
    paths = [
        *(ROOT / "crates").rglob("*.rs"),
        *(ROOT / "tools/bench/cpu/src").rglob("*.rs"),
        *(ROOT / "tools/build/src").rglob("*.rs"),
        *(ROOT / "tools/bench/attention/src").rglob("*.rs"),
        *(ROOT / "tools/bench/containers/src").rglob("*.rs"),
    ]
    for path in paths:
        for attribute in pattern.finditer(path.read_text()):
            text = attribute[1]
            match = re.search(r"\b(?:allow|expect)\s*\((.*?)\)", text, re.DOTALL)
            if match is None:
                continue
            reason = re.search(r'reason\s*=\s*"([^"]+)"', text)
            require(reason is not None and len(reason[1]) >= 20, f"{path}: explain lint exceptions")
            lints = {part.strip() for part in match[1].split(",") if "reason" not in part}
            require(not lints & forbidden, f"{path}: strict lint checks cannot be waived")
            if "unsafe_code" in lints:
                require(
                    path in unsafe_allowed_set,
                    f"{path}: unsafe code belongs only at audited device, "
                    "file mapping or measurement boundaries",
                )
    for allowed in unsafe_allowed:
        require(
            allowed.exists() and "unsafe_code" in allowed.read_text(),
            f"{allowed}: stale unsafe_code allowlist entry; remove it from policy.py",
        )
    deny = tomllib.loads((ROOT / "deny.toml").read_text())
    for exception in deny["advisories"].get("ignore", []) + deny["bans"].get("skip", []):
        require(
            isinstance(exception, dict) and exception.get("reason"), "Explain dependency exceptions"
        )


UNSAFE_CONSTRUCT = re.compile(r"(?:\bunsafe\s*(?:\{|fn\b|trait\b|impl\b|extern\b)|#\[unsafe\s*\()")
KERNEL_LAUNCH_NEW = re.compile(r"\bKernelLaunch\s*::\s*new\b")

UNSAFE_LOW_LEVEL_LAYERS = (
    # Host file mapping, Metal device boundary, placement affinity, and benchmark harnesses.
    "crates/model/package/src/storage/safetensors.rs",
    "crates/backend/metal/src/device.rs",
    "crates/backend/metal/src/device/",
    "crates/engine/runtime/src/placement/native/",
    "crates/backend/cuda-kernels/examples/aot-pool-gemv.rs",
    "tools/bench/attention/src/device.rs",
    "tools/bench/cpu/src/allocator.rs",
    # Unified CUDA AOT driver/runtime/contract layer.
    "crates/backend/cuda-kernels/src/aot/driver.rs",
    "crates/backend/cuda-kernels/src/aot/driver/ordered.rs",
    "crates/backend/cuda-kernels/src/aot/driver/registered.rs",
    "crates/backend/cuda-kernels/src/aot/driver/tensor_map.rs",
    "crates/backend/cuda-kernels/src/aot/runtime.rs",
    "crates/backend/cuda-kernels/src/aot/runtime/",
    "crates/backend/cuda-kernels/src/contract/buffer.rs",
    "crates/backend/cuda-kernels/src/contract/vision.rs",
    # CUDA device vendor C-API FFI, stream callbacks, pinned staging, and position taps.
    "crates/backend/cuda/src/device/",
    # Legacy opt-in cuTile backend (`cuda-tile` feature).
    "crates/backend/cuda-cutile/src/tile/",
)


def in_low_level_unsafe_layer(rel: str) -> bool:
    """Return True only when `rel` belongs to an approved low-level OS/driver/device FFI layer."""
    return any(
        rel == entry or (entry.endswith("/") and rel.startswith(entry))
        for entry in UNSAFE_LOW_LEVEL_LAYERS
    )


# Per-file ratchet for actual `unsafe` blocks, fns, traits, impls, and extern blocks.
# Keep this table monotonically shrinking: new files must stay at 0, existing files cannot add
# new unsafe constructs (even in submodules inheriting `#![expect(unsafe_code)]`), and lowering a
# count requires updating this budget in the same commit. Only `UNSAFE_LOW_LEVEL_LAYERS` may appear.
UNSAFE_BUDGET = {
    # Host file mapping, Metal device boundary, placement affinity, and benchmarks.
    "crates/model/package/src/storage/safetensors.rs": 1,
    "crates/backend/metal/src/device.rs": 16,
    "crates/backend/metal/src/device/timestamps.rs": 5,
    "crates/engine/runtime/src/placement/native/affinity.rs": 2,
    "crates/engine/runtime/src/placement/native/macos.rs": 9,
    "crates/engine/runtime/src/placement/native/numa.rs": 2,
    "crates/engine/runtime/src/placement/native/tests/numa/memory.rs": 5,
    "crates/backend/cuda-kernels/examples/aot-pool-gemv.rs": 3,
    "tools/bench/attention/src/device.rs": 1,
    "tools/bench/cpu/src/allocator.rs": 9,
    # Unified CUDA AOT driver/runtime/contract layer.
    # Includes `cuLaunchHostFunc`, the only way to wake a fence owner on completion.
    "crates/backend/cuda-kernels/src/aot/driver.rs": 128,
    # Tracked by #684: stream-ordered pool memory and the bulk-copy stream, the only driver calls
    # that allocate, copy and free without waiting for the device. Remove this entry and the
    # file's other two entries if snapshots stop using them.
    "crates/backend/cuda-kernels/src/aot/driver/ordered.rs": 27,
    # Tracked by #684: `cuMemHostRegister`, the only way to lock host memory without stopping
    # launches while its pages are prepared. Remove this entry if parked prefixes stop growing
    # their host memory while serving.
    "crates/backend/cuda-kernels/src/aot/driver/registered.rs": 5,
    # Tracked by #728: `cuTensorMapEncodeTiled`, the only way to describe the copy the FA3 kernels
    # load queries with. Remove this entry and the file's other entries if no kernel takes one.
    "crates/backend/cuda-kernels/src/aot/driver/tensor_map.rs": 2,
    "crates/backend/cuda-kernels/src/aot/runtime.rs": 13,
    "crates/backend/cuda-kernels/src/aot/runtime/events.rs": 1,
    "crates/backend/cuda-kernels/src/aot/runtime/handles.rs": 2,
    "crates/backend/cuda-kernels/src/aot/runtime/launch.rs": 7,
    "crates/backend/cuda-kernels/src/aot/runtime/operation.rs": 3,
    "crates/backend/cuda-kernels/src/aot/runtime/readback.rs": 1,
    "crates/backend/cuda-kernels/src/aot/runtime/staging.rs": 1,
    "crates/backend/cuda-kernels/src/aot/runtime/tests/mod.rs": 3,
    "crates/backend/cuda-kernels/src/aot/runtime/transfer.rs": 1,
    "crates/backend/cuda-kernels/src/contract/buffer.rs": 3,
    "crates/backend/cuda-kernels/src/contract/vision.rs": 1,
    # CUDA device vendor C-API FFI, stream callbacks, pinned staging, and position taps.
    "crates/backend/cuda/src/device/cublaslt.rs": 14,
    # Tracked by #815: `GlobalMemoryStatusEx`, the only way Windows reports available memory.
    # Remove this entry and the file's other entry if the standard library reports it.
    "crates/backend/cuda/src/device/host_memory/windows.rs": 1,
    "crates/backend/cuda/src/device/image_preprocess/direct.rs": 2,
    "crates/backend/cuda/src/device/image_preprocess/launch.rs": 5,
    "crates/backend/cuda/src/device/image_preprocess/nvjpeg.rs": 24,
    "crates/backend/cuda/src/device/image_preprocess/source.rs": 1,
    "crates/backend/cuda/src/device/vendor_fp8.rs": 37,
    "crates/backend/cuda/src/device/vendor_fp8/nvfp4.rs": 3,
    # Legacy opt-in cuTile backend (`cuda-tile` feature).
    "crates/backend/cuda-cutile/src/tile/block_residual.rs": 2,
    "crates/backend/cuda-cutile/src/tile/encoder.rs": 1,
    "crates/backend/cuda-cutile/src/tile/stream_residual.rs": 4,
    "crates/backend/cuda-cutile/src/tile/mlp/contract.rs": 7,
    "crates/backend/cuda-cutile/src/tile/mlp/pdl_consumers_kernels.rs": 6,
    "crates/backend/cuda-cutile/src/tile/mlp/pdl_kernels.rs": 1,
    "crates/backend/cuda-cutile/src/tile/mod.rs": 1,
    "crates/backend/cuda-cutile/src/tile/moe/contract.rs": 2,
    "crates/backend/cuda-cutile/src/tile/moe/packed.rs": 2,
    "crates/backend/cuda-cutile/src/tile/norm/contract.rs": 2,
    "crates/backend/cuda-cutile/src/tile/projection/contract.rs": 5,
    "crates/backend/cuda-cutile/src/tile/projection/dense_gemv.rs": 2,
    "crates/backend/cuda-cutile/src/tile/runtime.rs": 17,
    # Includes the host-callback launch behind fence wakers.
    "crates/backend/cuda-cutile/src/tile/runtime/events.rs": 6,
    "crates/backend/cuda-cutile/src/tile/runtime/handles.rs": 3,
    "crates/backend/cuda-cutile/src/tile/runtime/info.rs": 4,
    "crates/backend/cuda-cutile/src/tile/runtime/launch.rs": 8,
    "crates/backend/cuda-cutile/src/tile/runtime/operation.rs": 6,
    "crates/backend/cuda-cutile/src/tile/runtime/pointer.rs": 9,
    "crates/backend/cuda-cutile/src/tile/runtime/readback.rs": 2,
    "crates/backend/cuda-cutile/src/tile/runtime/staging.rs": 2,
    "crates/backend/cuda-cutile/src/tile/runtime/transfer.rs": 3,
    "crates/backend/cuda-cutile/src/tile/vision/vision_position_kernels.rs": 3,
}

CUDA_KERNELS_UNSAFE_ALLOWED = (
    "crates/backend/cuda-kernels/src/aot/driver.rs",
    "crates/backend/cuda-kernels/src/aot/driver/ordered.rs",
    "crates/backend/cuda-kernels/src/aot/driver/registered.rs",
    "crates/backend/cuda-kernels/src/aot/driver/tensor_map.rs",
    "crates/backend/cuda-kernels/src/aot/runtime.rs",
    "crates/backend/cuda-kernels/src/aot/runtime/",
    "crates/backend/cuda-kernels/src/contract/buffer.rs",
    "crates/backend/cuda-kernels/src/contract/vision.rs",
)


def strip_rust_non_code(text: str) -> str:
    """Blank out Rust comments, string literals, and char literals while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    while i < n:
        if block_depth:
            if text.startswith("/*", i):
                block_depth += 1
                i += 2
            elif text.startswith("*/", i):
                block_depth -= 1
                i += 2
            else:
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        ch = text[i]
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                nl = text.find("\n", i + 2)
                if nl == -1:
                    break
                out.append("\n")
                i = nl + 1
                continue
            if nxt == "*":
                block_depth = 1
                i += 2
                continue
        if ch in ("r", "b", "c") and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            j = i + 1
            if ch in ("b", "c") and j < n and text[j] == "r":
                j += 1
            if (ch == "r" or j > i + 1) and j < n:
                k = j
                while k < n and text[k] == "#":
                    k += 1
                if k < n and text[k] == '"':
                    end_marker = '"' + ("#" * (k - j))
                    end = text.find(end_marker, k + 1)
                    if end == -1:
                        out.append("\n" * text.count("\n", k + 1))
                        break
                    out.append("\n" * text.count("\n", k + 1, end))
                    out.append('""')
                    i = end + len(end_marker)
                    continue
            if ch in ("b", "c") and i + 1 < n and text[i + 1] == '"':
                i += 1
                ch = '"'
        if ch == '"':
            i += 1
            while i < n:
                cur = text[i]
                if cur == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                elif cur == '"':
                    i += 1
                    break
                else:
                    if cur == "\n":
                        out.append("\n")
                    i += 1
            out.append('""')
            continue
        if ch == "'" and i + 2 < n:
            if text[i + 1] == "\\" and i + 3 < n:
                i += 4
                out.append("''")
                continue
            if text[i + 1] != "\\" and text[i + 2] == "'":
                i += 3
                out.append("''")
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def unsafe_source_paths(root: Path = ROOT) -> list[Path]:
    dirs = (
        root / "crates",
        root / "tools/bench/cpu/src",
        root / "tools/build/src",
        root / "tools/bench/attention/src",
        root / "tools/bench/containers/src",
    )
    paths: list[Path] = []
    for directory in dirs:
        if directory.is_dir():
            paths.extend(directory.rglob("*.rs"))
    return sorted(paths)


def check_unsafe_budget(root: Path = ROOT, budget: dict[str, int] | None = None):
    """Hold `unsafe` inside `UNSAFE_LOW_LEVEL_LAYERS` and at or below `UNSAFE_BUDGET`."""
    expected = UNSAFE_BUDGET if budget is None else budget
    for rel in sorted(expected):
        require(
            in_low_level_unsafe_layer(rel),
            f"{rel}: unsafe is restricted to low-level OS/driver/device FFI layers",
        )
    seen: set[str] = set()
    total = 0
    for path in unsafe_source_paths(root):
        rel = path.relative_to(root).as_posix()
        count = len(UNSAFE_CONSTRUCT.findall(strip_rust_non_code(path.read_text())))
        total += count
        if count > 0:
            if not in_low_level_unsafe_layer(rel):
                raise SystemExit(
                    f"{rel}: {count} unsafe construct(s) outside allowed low-level "
                    "OS/driver/device FFI layers"
                )
            if rel not in expected:
                raise SystemExit(
                    f"{rel}: {count} unsafe construct(s) outside UNSAFE_BUDGET; keep new code "
                    "safe and route low-level operations through the unified runtime/FFI layer"
                )
        if rel in expected:
            seen.add(rel)
            limit = expected[rel]
            if count > limit:
                raise SystemExit(
                    f"{rel}: unsafe count grew from {limit} to {count}; do not add new unsafe "
                    "constructs — extend the safe abstraction instead"
                )
            if count < limit:
                raise SystemExit(
                    f"{rel}: unsafe count fell from {limit} to {count}; lower or remove its "
                    "UNSAFE_BUDGET entry in tools/check/policy.py to lock in the reduction"
                )
    for rel in sorted(expected):
        require(
            rel in seen and (root / rel).is_file(),
            f"{rel}: stale UNSAFE_BUDGET entry; remove it from policy.py",
        )
    print(f"Unsafe budget: {total} unsafe construct(s) across {len(expected)} audited file(s)")


def check_cuda_unsafe_boundary(root: Path = ROOT):
    """Enforce that CUDA kernel modules stay safe and launch via `LaunchSpec`."""
    kernels_src = root / "crates/backend/cuda-kernels/src"
    if kernels_src.is_dir():
        for path in sorted(kernels_src.rglob("*.rs")):
            rel = path.relative_to(root).as_posix()
            code = strip_rust_non_code(path.read_text())
            allowed_unsafe = any(
                rel == entry or (entry.endswith("/") and rel.startswith(entry))
                for entry in CUDA_KERNELS_UNSAFE_ALLOWED
            )
            if UNSAFE_CONSTRUCT.search(code) and not allowed_unsafe:
                raise SystemExit(
                    f"{rel}: unsafe is forbidden in cuda-kernels kernel modules; keep unsafe "
                    "inside aot/driver.rs, aot/runtime/, and contract/{{buffer,vision}}.rs"
                )
            allowed_raw_launch = (
                rel == "crates/backend/cuda-kernels/src/aot/runtime/launch.rs"
                or rel.startswith("crates/backend/cuda-kernels/src/aot/runtime/tests/")
            )
            if KERNEL_LAUNCH_NEW.search(code) and not allowed_raw_launch:
                raise SystemExit(
                    f"{rel}: use safe runtime::LaunchSpec instead of KernelLaunch::new"
                )
    cuda_src = root / "crates/backend/cuda/src"
    if cuda_src.is_dir():
        for path in sorted(cuda_src.rglob("*.rs")):
            rel = path.relative_to(root).as_posix()
            code = strip_rust_non_code(path.read_text())
            if KERNEL_LAUNCH_NEW.search(code):
                raise SystemExit(
                    f"{rel}: crates/backend/cuda must launch kernels safely through "
                    "runtime::LaunchSpec instead of KernelLaunch::new"
                )
    print("CUDA unsafe boundary: kernel modules are safe and launch through LaunchSpec")


MAGIC_NUMBER = re.compile(
    r"(?<![\w\[])(?<![\w\)\]]\.)(?:0x[0-9a-fA-F_]+|0b[01_]+|0o[0-7_]+|\d[\d_]*(?:\.\d[\d_]*)?"
    r"(?:[eE][+-]?\d+)?)(?:f32|f64|i8|i16|i32|i64|i128|isize|u8|u16|u32|u64|u128|usize)?"
)
MAGIC_ARRAY_HEAD = re.compile(
    r"\[\s*(0x[0-9a-fA-F_]+|0b[01_]+|0o[0-7_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)"
    r"(?:f32|f64|i8|i16|i32|i64|i128|isize|u8|u16|u32|u64|u128|usize)?\b"
)
MAGIC_WHITELIST = {"0", "1", "2", "0.0", "1.0", "2.0"}
MAGIC_LITERAL_OPENERS = set("([{=,:;!&|+-*/<>")
MAGIC_SUFFIX = re.compile(r"(?:f32|f64|i8|i16|i32|i64|i128|isize|u8|u16|u32|u64|u128|usize)$")
MAGIC_CONST_ITEM = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+(?!fn\b)[A-Za-z_]")
MAGIC_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
MAGIC_CHAR = re.compile(r"b?'(?:\\.|[^'\\])'")
MAGIC_TEST_PARTS = {"tests", "examples", "benches"}
STRATEGY_SOURCE = ROOT / "crates/backend/cuda/src/strategy.rs"
HARDWARE_BRANCH = re.compile(r"NVIDIA|GeForce|RTX|\bsm_\d|(?:bf16|fp8-channel|nvfp4):\d+x\d+")


def magic_number_base(token):
    return MAGIC_SUFFIX.sub("", token).replace("_", "")


def magic_masked_lines(lines):
    """Blank out test/DSL blocks and block comments before scanning a file."""
    masked = list(lines)
    index = 0
    while index < len(lines):
        if "#[cfg(test)]" in lines[index] or "#[cutile::module]" in lines[index]:
            depth = 0
            started = False
            end = index
            while end < len(lines):
                for char in lines[end]:
                    if char == "{":
                        depth += 1
                        started = True
                    elif char == "}":
                        depth -= 1
                masked[end] = ""
                if started and depth == 0:
                    break
                if not started and "{" not in lines[end] and ";" in lines[end]:
                    break
                end += 1
            index = end + 1
        else:
            index += 1
    in_block_comment = False
    for lineno, line in enumerate(masked):
        if in_block_comment:
            end = line.find("*/")
            if end < 0:
                masked[lineno] = ""
                continue
            line = masked[lineno] = line[end + 2 :]
            in_block_comment = False
        # A `/*` inside a line comment (`//! nvidia/*`) opens nothing.
        start = line.split("//", 1)[0].find("/*")
        if start >= 0 and "*/" not in line[start + 2 :]:
            in_block_comment = True
            masked[lineno] = line[:start]
    return masked


def magic_number_lines(path):
    """Yield production-code lines with tests, DSL modules, and const items blanked out."""
    lines = magic_masked_lines(path.read_text().splitlines())
    in_const = False
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        if MAGIC_CONST_ITEM.match(stripped):
            in_const = True
        if in_const:
            if stripped.endswith(";"):
                in_const = False
            continue
        code = line.split("//", 1)[0]
        yield lineno, MAGIC_CHAR.sub("''", MAGIC_STRING.sub('""', code)), stripped


def magic_number_files():
    """Production Rust sources under every workspace crate's `src` directory."""
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        relative = path.relative_to(ROOT)
        if "src" not in relative.parts:
            continue
        name = path.name
        if name == "tests.rs" or name.endswith(("_tests.rs", "_check.rs")):
            continue
        if MAGIC_TEST_PARTS.intersection(relative.parts):
            continue
        # Dev-only crates under `crates/testing/` are test fixtures, not production code.
        if relative.parts[:2] == ("crates", "testing"):
            continue
        yield path


def magic_number_violations(relative, lineno, code, stripped):
    """Yield the magic-number violations found on one production source line."""
    for match in MAGIC_NUMBER.finditer(code):
        if magic_number_base(match[0]) not in MAGIC_WHITELIST:
            yield f"{relative}:{lineno}: {match[0]} in `{stripped[:80]}`"
    for match in MAGIC_ARRAY_HEAD.finditer(code):
        if magic_number_base(match[1]) in MAGIC_WHITELIST:
            continue
        before = code[: match.start()].rstrip()
        if before and before[-1] not in MAGIC_LITERAL_OPENERS:
            continue
        yield f"{relative}:{lineno}: {match[1]} in `{stripped[:80]}`"


def check_magic_numbers():
    """Production Rust code must name its numeric literals."""
    violations = []
    for path in magic_number_files():
        relative = path.relative_to(ROOT)
        for lineno, code, stripped in magic_number_lines(path):
            violations.extend(magic_number_violations(relative, lineno, code, stripped))
    require(
        not violations,
        "Name numeric literals instead of writing magic numbers:\n" + "\n".join(violations),
    )


def check_strategy_neutrality():
    """Tile choice is a measurement, so no policy may branch on a device name or model shape."""
    lines = magic_masked_lines(STRATEGY_SOURCE.read_text().splitlines())
    for lineno, line in enumerate(lines, 1):
        code = line.split("//", 1)[0]
        require(
            HARDWARE_BRANCH.search(code) is None,
            f"{STRATEGY_SOURCE.relative_to(ROOT)}:{lineno}: record this tile in the tuning table "
            "or measure it with autotune instead of branching on hardware or a model shape: "
            f"`{line.strip()[:80]}`",
        )
    print("Strategy: tile selection stays independent of device names and model shapes")


ALGORITHM_NAMES = re.compile(r"\b(mtp|dflash2?|replayssm)[A-Za-z0-9_]*", re.IGNORECASE)
COMMON_LAYERS = (
    "crates/foundation/ir/src",
    "crates/foundation/spi/src",
    "crates/foundation/speculation/src",
    "crates/engine/workloads/src",
)


# I1's removal list: the common layers still name MTP in these symbols. The rule is a ratchet, so
# the list may only shrink - the migration that removes a symbol also removes its entry, and a stale
# entry fails rather than lingering.
ALGORITHM_NAME_BASELINE = {}


def check_algorithm_neutrality(root=ROOT, baseline=None):
    """The common layers describe drafts in general, not one algorithm.

    I1's split puts the algorithm in its provider; the reason to hold the line is that a name in a
    common layer is how an executor grows a branch per algorithm. Comments and test modules may name
    them - the rule is about code that branches - and the symbols I1 has not removed yet are listed
    above so the coupling can only shrink.
    """
    baseline = dict(ALGORITHM_NAME_BASELINE if baseline is None else baseline)
    for relative in COMMON_LAYERS:
        for path in sorted((root / relative).rglob("*.rs")):
            location = str(path.relative_to(root))
            lines = magic_masked_lines(path.read_text().splitlines())
            for lineno, line in enumerate(lines, 1):
                code = line.split("//", 1)[0]
                match = ALGORITHM_NAMES.search(code)
                if match is None:
                    continue
                symbol = match.group(0)
                if symbol in baseline.get(location, set()):
                    continue
                snippet = line.strip()[:80]
                raise SystemExit(
                    f"{location}:{lineno}: {relative} must not name a speculation algorithm "
                    f"(`{symbol}`); keep it in the provider that implements it: `{snippet}`"
                )
    stale = {
        location: symbols - _symbols_in(root / location, symbols)
        for location, symbols in baseline.items()
    }
    stale = {location: symbols for location, symbols in stale.items() if symbols}
    require(not stale, f"Drop the entries I1 has already removed: {stale}")
    remaining = sum(len(symbols) for symbols in baseline.values())
    print(f"Speculation: common layers name no new algorithm ({remaining} listed for I1 to remove)")


def _symbols_in(path, symbols):
    """Which of `symbols` still appear in code in `path`."""
    found = set()
    if not path.is_file():
        return found
    for line in magic_masked_lines(path.read_text().splitlines()):
        code = line.split("//", 1)[0]
        for symbol in symbols:
            if ALGORITHM_NAMES.search(code) and symbol in code:
                found.add(symbol)
    return found


PRODUCTION_ROOTS = ("crates", "tools")


def is_test_source(path, root):
    """Whether a file is test source, where unwrapping a failed expectation is the point."""
    relative = path.relative_to(root)
    return "tests" in relative.parts or path.name.startswith("test_")


def check_production_unwraps(root=ROOT):
    """Library and tool sources propagate failures; only test sources may unwrap.

    An `unwrap` in production turns a recoverable condition into a panic that takes the process
    with it. The workspace has none left in production code, so this keeps it that way: the scan
    skips test sources and `#[cfg(test)]` blocks, and covers `build.rs` with the crates and tools.
    """
    paths = [path for name in PRODUCTION_ROOTS for path in (root / name).rglob("*.rs")]
    paths.append(root / "build.rs")
    for path in sorted(paths):
        if not path.is_file() or is_test_source(path, root):
            continue
        lines = magic_masked_lines(path.read_text().splitlines())
        for lineno, line in enumerate(lines, 1):
            code = line.split("//", 1)[0]
            if ".unwrap()" in code:
                location = path.relative_to(root)
                raise SystemExit(
                    f"{location}:{lineno}: production code must propagate this failure instead of "
                    f"unwrapping it: `{line.strip()[:80]}`"
                )
    print("Production: no unwrap outside test sources")


# A library reads its configuration from its caller, never from the process environment: a
# variable read deep in a crate cannot differ between two engines in one process and leaks
# between tests. The CLI binary maps developer variables into explicit configuration; toolchain
# discovery reads the variables the toolchains themselves define.
ENV_READ = re.compile(
    # A path through `env::`, including a braced import of the readers.
    r"\benv::(?:var|var_os|vars|vars_os)\b"
    r"|\benv::\{[^}]*\b(?:var|var_os|vars|vars_os)\b"
    # A bare call, also with a turbofish, that is not a method, a path segment or a definition.
    r"|(?<![\w.:])(?<!fn )(?:var|var_os|vars|vars_os)\s*(?:::<[^>]*>)?\s*\("
    # A reader passed as a function item, as in `filter_map(var_os)`.
    r"|(?<![\w.:])var_os\b(?!\s*[(:])"
)
ENV_READ_ALLOWED_ROOTS = ("crates/service/cli/",)
ENV_READ_TOOLCHAIN = {
    "crates/backend/cuda/src/device/toolkit_paths.rs",
    "crates/backend/cuda-cutile/src/tile/toolchain.rs",
}
# Shrink-only: each entry leaves in the change that removes its reads (tracked in #498).
ENV_READ_EXCEPTIONS: dict[str, str] = {}


def env_read_files(root=ROOT):
    """Production library sources that read the process environment, outside test code."""
    found = set()
    for path in sorted((root / "crates").rglob("*.rs")):
        relative = path.relative_to(root).as_posix()
        if is_test_source(path, root) or "/examples/" in relative or "/benches/" in relative:
            continue
        if path.name == "build.rs" or relative.startswith(ENV_READ_ALLOWED_ROOTS):
            continue
        # Blank comments and string literals first, then the test-only items.
        lines = magic_masked_lines(strip_rust_non_code(path.read_text()).splitlines())
        if any(ENV_READ.search(line) for line in lines):
            found.add(relative)
    return found


def check_env_reads(root=ROOT, exceptions=None):
    """Libraries take configuration from their caller; the exception list only shrinks."""
    exceptions = ENV_READ_EXCEPTIONS if exceptions is None else exceptions
    reading = env_read_files(root)
    found = reading - ENV_READ_TOOLCHAIN
    new = sorted(found - set(exceptions))
    stale = sorted(set(exceptions) - found)
    if root == ROOT:
        stale += sorted(ENV_READ_TOOLCHAIN - reading)
    require(
        not new,
        "production code reads the process environment; take the value from the caller "
        "(the CLI maps variables into configuration such as `DiagnosticsConfig`):\n  "
        + "\n  ".join(new),
    )
    require(
        not stale,
        "these files no longer read the environment; delete their ENV_READ_EXCEPTIONS "
        "entries:\n  " + "\n  ".join(stale),
    )
    print("Environment: libraries take configuration from their caller")


# Reading an error's text to decide what to do: a decision belongs on the typed `Fault`.
ERROR_TEXT_DECISION = re.compile(
    r"\.message\s*\.\s*(?:contains|starts_with|ends_with|find)\s*\("
    r"|\b(?:error|err|e)\.to_string\(\)\s*\.\s*(?:contains|starts_with|ends_with)\s*\("
)


def check_error_text_decisions(root=ROOT):
    """Production code decides on failures from their `Fault`, never from their message.

    Matching on message text is how a host staging limit was once retried as a device-memory
    shortage: the words matched, the meaning did not. Classify the failure where it happens (a
    `Fault` variant) and match on that; tests may still assert on text.
    """
    paths = [path for name in PRODUCTION_ROOTS for path in (root / name).rglob("*.rs")]
    for path in sorted(paths):
        if not path.is_file() or is_test_source(path, root):
            continue
        lines = magic_masked_lines(path.read_text().splitlines())
        for lineno, line in enumerate(lines, 1):
            code = line.split("//", 1)[0]
            if ERROR_TEXT_DECISION.search(code):
                location = path.relative_to(root)
                raise SystemExit(
                    f"{location}:{lineno}: decide on the error's `Fault`, not its text: "
                    f"`{line.strip()[:80]}`"
                )
    print("Errors: no decision reads an error message")


# Any mention in code: method call, path call, function item or alias, across line breaks.
PAIRED_TIMING = re.compile(r"\b(?:time_paired|do_bench_paired)\b")
PAIRED_TIMING_ROOT = "crates/backend/cuda/src"
# Production files that may open a paired timing window, with the reason.
PAIRED_TIMING_OWNERS = {
    # The one frame every tuner and qualification measures through.
    "crates/backend/cuda/src/device/paired_timing.rs": "shared paired graph frame",
    # A diagnostic launch-path baseline: it times closures that allocate and submit, not
    # captured graphs, and no selection reads it.
    "crates/backend/cuda/src/benchmark.rs": "diagnostic launch-path baseline",
}


def check_paired_timing(root=ROOT, owners=None):
    """Every CUDA tuning decision is timed by one frame, so its records compare like with like.

    Arm order, warmup and rep windows, L2 state, sample validity and the median are fixed in
    `device/paired_timing.rs`; a family that opened its own paired window would store samples whose
    meaning silently differs. Tests may time what they like.
    """
    owners = PAIRED_TIMING_OWNERS if owners is None else owners
    timing = set()
    for path in sorted((root / PAIRED_TIMING_ROOT).rglob("*.rs")):
        if is_test_source(path, root):
            continue
        rel = path.relative_to(root).as_posix()
        code = "\n".join(magic_masked_lines(strip_rust_non_code(path.read_text()).splitlines()))
        found = PAIRED_TIMING.search(code)
        if found is None:
            continue
        timing.add(rel)
        if rel not in owners:
            lineno = code.count("\n", 0, found.start()) + 1
            raise SystemExit(
                f"{rel}:{lineno}: time candidates through `tuning::measure` "
                "(`measure_graphs`, `measure_cold_warm`), not a private paired window"
            )
    stale = sorted(set(owners) - timing)
    require(not stale, f"Paired timing owners that no longer time anything: {stale}")
    print("Tuning: one paired timing frame measures every candidate")


DEVICE_IMPL = re.compile(r"\bimpl\s*(?:<[^{;]*>\s*)?(?:[\w:]+::)?Device\s+for\s+(\w+)")
DEVICE_SUITE = "infer_backend_conformance::device::suite"
# The suite imported (directly, or through a braced group naming `device`) and then called.
DEVICE_SUITE_USE = re.compile(r"\binfer_backend_conformance::(?:device\b|\{[^}]*\bdevice\b)")
DEVICE_SUITE_CALL = re.compile(r"\bsuite\s*\(")


def check_device_conformance(root=ROOT):
    """Every backend's `Device` passes the one shared device suite.

    The suite is where ordering, validation-before-submit, fence and retention rules are checked
    once; an implementation without it can drift from the contract with nothing failing.
    """
    crates = {}
    for path in sorted((root / "crates/backend").rglob("*.rs")):
        rel = path.relative_to(root)
        top = next((part for part in ("src", "tests") if part in rel.parts), None)
        if top is None:
            continue
        crate = Path(*rel.parts[: rel.parts.index(top)])
        code = strip_rust_non_code(path.read_text())
        entry = crates.setdefault(crate, {"impls": [], "suite": False})
        if is_test_source(path, root):
            entry["suite"] |= bool(DEVICE_SUITE_USE.search(code) and DEVICE_SUITE_CALL.search(code))
            continue
        for found in DEVICE_IMPL.finditer(code):
            lineno = code.count("\n", 0, found.start()) + 1
            entry["impls"].append(f"{rel.as_posix()}:{lineno}")
    for crate, entry in crates.items():
        require(
            not entry["impls"] or entry["suite"],
            f"{', '.join(entry['impls'])}: run `{DEVICE_SUITE}` against this `Device` "
            f"in a test of {crate.as_posix()}",
        )
    print("Devices: every backend `Device` passes the shared device suite")


EMBEDDED_PATH = re.compile(
    r"(?<![\w:$])((?:(?:crate|super|self|[a-z_][a-z0-9_]*)::){2,})([A-Za-z_]\w*)"
)
# Spans whose paths are not expressions or signatures: comments, literals, `use` items,
# attributes, and macro definitions (which must spell `$crate::...` paths out).
EMBEDDED_PATH_SKIPPED = (
    re.compile(r"(?s)/\*.*?\*/"),
    re.compile(r"//[^\n]*"),
    re.compile(r'(?s)r#*"(?:[^"\\]|\\.)*"#*'),
    re.compile(r'(?s)"(?:\\.|[^"\\])*"'),
    re.compile(r"'(?:\\.|[^'\\])'"),
    re.compile(r"(?ms)^\s*(?:pub(?:\([^)]*\))?\s+)?use\s[^;]*;"),
    re.compile(r"(?m)^\s*#!?\[[^\n]*\]\s*$"),
    re.compile(r"(?ms)macro_rules!\s*\w+\s*\{.*?^\}"),
    re.compile(r"\$crate[\w:]*"),
)


def masked_code(text):
    """`text` with everything but expression and signature code blanked, positions kept."""
    for pattern in EMBEDDED_PATH_SKIPPED:
        text = pattern.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), text)
    return text


def embedded_paths(text):
    """Yield `(line, path)` for paths of three or more segments written inside code."""
    code = masked_code(text)
    for match in EMBEDDED_PATH.finditer(code):
        module = match[1][:-2].rsplit("::", 1)[1]
        if module not in ("crate", "super", "self"):
            yield code.count("\n", 0, match.start()) + 1, match[0]


def check_embedded_paths(root=ROOT):
    """Production code imports item paths; three-segment paths stay out of expressions."""
    for path in sorted((root / "crates").glob("*/*/src/**/*.rs")):
        if is_test_source(path, root):
            continue
        for lineno, found in embedded_paths(path.read_text()):
            raise SystemExit(
                f"{path.relative_to(root)}:{lineno}: import the module instead of writing "
                f"`{found}` inline (AGENTS.md: paths of three or more segments)"
            )
    print("Paths: no three-segment path embedded in production expressions or signatures")


def check_typed_api_json():
    """API responses are typed; dynamic JSON is limited to annotated wire inputs.

    Building response objects with `json!` allocates an intermediate Value tree and loses the
    compile-time shape, which is both slower and easier to drift. The gate also keeps
    `serde_json::Value` out of response and stream code; the allow-list above is only for
    protocol-defined opaque input.
    """
    require(API_ROOT.is_dir(), f"API adapter root is missing: {API_ROOT}")
    for path in sorted(API_ROOT.rglob("*.rs")):
        # Unit tests next to the adapters build and inspect arbitrary JSON on purpose.
        if is_test_source(path, ROOT):
            continue
        relative = path.relative_to(API_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("//", 1)[0]
            if re.search(r"\bjson!\s*\(", code):
                raise SystemExit(
                    f"{path.relative_to(ROOT)}:{lineno}: API code must use typed serialization, "
                    "not the json! macro"
                )
            if relative not in API_VALUE_ALLOWED and re.search(r"\bValue\b", code):
                raise SystemExit(
                    f"{path.relative_to(ROOT)}:{lineno}: API response/event code must use typed "
                    "structs, not serde_json::Value (allowed only in wire request DTOs and "
                    "opaque protocol inputs listed in tools/check/policy.py)"
                )
    print("API: typed JSON only; no json! and no response-path Value")


def check_no_checked_in_gpu_binaries():
    """Forbid checked-in GPU binaries (.ptx, .cubin, .fatbin, .so) under crates/."""
    crates_root = ROOT / "crates"
    forbidden = [
        path.relative_to(ROOT).as_posix()
        for suffix in ("*.ptx", "*.cubin", "*.fatbin", "*.so")
        for path in crates_root.rglob(suffix)
    ]
    require(
        not forbidden,
        f"Checked-in GPU or shared binaries are forbidden under crates/: {sorted(forbidden)}",
    )
    print("Binaries: no checked-in .ptx, .cubin, .fatbin, or .so under crates/")


COLD_PATH_ROOT = "crates/backend/cuda/src"
COLD_PATH_CTOR = re.compile(
    r"\bColdPath\s*::\s*(loading|tuning|checkpoint|shutdown|diagnostics)\s*\("
)
COLD_PATH_LEGACY = re.compile(r"\bColdPath\s*::\s*legacy_step_boundary\s*\(")
COLD_PATH_RUNTIME_BYPASS = re.compile(
    r"\.runtime\(\)\s*\.\s*(?:synchronize|memory_info|drain_stream|release_unused)\s*\("
    r"|(?:^|[^\w.])rt\s*\.\s*synchronize\s*\("
)
COLD_PATH_RUNTIME_OWNERS = {
    "crates/backend/cuda/src/device.rs",
    "crates/backend/cuda/src/device/primitives.rs",
}
COLD_PATH_ALLOWED = {
    "loading": (
        "crates/backend/cuda/src/device.rs",
        "crates/backend/cuda/src/device/cold_path.rs",
        "crates/backend/cuda/src/device/primitives.rs",
        "crates/backend/cuda/src/loading/",
        "crates/backend/cuda/src/executor/capabilities.rs",
        "crates/backend/cuda/src/resident/encoder.rs",
        "crates/backend/cuda/src/resident/weights/exact_lm_head.rs",
    ),
    "tuning": (
        "crates/backend/cuda/src/device/cold_path.rs",
        "crates/backend/cuda/src/device/cublaslt.rs",
        "crates/backend/cuda/src/device/vendor_fp8.rs",
        "crates/backend/cuda/src/device/vendor_fp8/",
        "crates/backend/cuda/src/tuning/",
        "crates/backend/cuda/src/benchmark.rs",
    ),
    "checkpoint": (
        "crates/backend/cuda/src/device/cold_path.rs",
        "crates/backend/cuda/src/executor/checkpoint.rs",
    ),
    "shutdown": (
        "crates/backend/cuda/src/device/cold_path.rs",
        "crates/backend/cuda/src/device/primitives.rs",
        "crates/backend/cuda/src/executor/mod.rs",
        "crates/backend/cuda/src/executor/pool.rs",
        "crates/backend/cuda/src/executor/admission_pool.rs",
    ),
    "diagnostics": (
        "crates/backend/cuda/src/device/cold_path.rs",
        "crates/backend/cuda/src/executor/profiling.rs",
    ),
}
# Per-file ratchet for remaining step-path blocking calls using `ColdPath::legacy_step_boundary()`
# (tracked in #684). This table may only shrink; drive entries to zero as callers move to the
# device memory ledger or non-blocking stream transfers.
COLD_PATH_LEGACY_BUDGET = {
    "crates/backend/cuda/src/executor/execution/pool.rs": 3,
    "crates/backend/cuda/src/executor/execution/snapshot.rs": 2,
    "crates/backend/cuda/src/executor/prefix.rs": 1,
    "crates/backend/cuda/src/executor/prefix_state.rs": 1,
    "crates/backend/cuda/src/executor/ragged.rs": 1,
    "crates/backend/cuda/src/executor/state.rs": 6,
    "crates/backend/cuda/src/loading/tower.rs": 1,
    "crates/backend/cuda/src/loading/vision.rs": 1,
    "crates/backend/cuda/src/resident/block_draft/mod.rs": 1,
    "crates/backend/cuda/src/resident/narrow_kv.rs": 1,
    "crates/backend/cuda/src/resident/prompt_scratch.rs": 2,
    "crates/backend/cuda/src/resident/program.rs": 1,
    "crates/backend/cuda/src/resident/slot_batch.rs": 2,
}


def _cold_path_allowed(kind: str, rel: str) -> bool:
    return any(
        rel == entry or (entry.endswith("/") and rel.startswith(entry))
        for entry in COLD_PATH_ALLOWED[kind]
    )


def check_cold_path(root=ROOT, legacy_budget=None):
    """Enforce ColdPath constructor ownership, block runtime bypasses, and ratchet legacy calls."""
    budget = COLD_PATH_LEGACY_BUDGET if legacy_budget is None else legacy_budget
    scan_root = root / COLD_PATH_ROOT
    if not scan_root.is_dir():
        return
    counts = {}
    for path in sorted(scan_root.rglob("*.rs")):
        if is_test_source(path, root):
            continue
        rel = path.relative_to(root).as_posix()
        if rel == "crates/backend/cuda/src/device/cold_path.rs":
            continue
        code = "\n".join(magic_masked_lines(strip_rust_non_code(path.read_text()).splitlines()))
        for match in COLD_PATH_CTOR.finditer(code):
            kind = match[1]
            if not _cold_path_allowed(kind, rel):
                lineno = code.count("\n", 0, match.start()) + 1
                raise SystemExit(
                    f"{rel}:{lineno}: `ColdPath::{kind}()` is only allowed in cold boundary "
                    "modules listed in tools/check/policy.py"
                )
        if rel not in COLD_PATH_RUNTIME_OWNERS:
            bypass = COLD_PATH_RUNTIME_BYPASS.search(code)
            if bypass is not None:
                lineno = code.count("\n", 0, bypass.start()) + 1
                raise SystemExit(
                    f"{rel}:{lineno}: call blocking operations through `CudaDevice` with a "
                    "`ColdPath` token instead of bypassing via runtime directly"
                )
        legacy_hits = len(COLD_PATH_LEGACY.findall(code))
        if legacy_hits:
            counts[rel] = legacy_hits
    for rel, count in sorted(counts.items()):
        require(
            rel in budget,
            f"{rel}: {count} unbudgeted `ColdPath::legacy_step_boundary()` call(s); "
            "blocking calls on the serving path are forbidden (tracked in #684)",
        )
        require(
            count <= budget[rel],
            f"{rel}: {count} `ColdPath::legacy_step_boundary()` call(s) exceeds ratchet "
            f"budget {budget[rel]} (tracked in #684)",
        )
    for rel, allowed in sorted(budget.items()):
        actual = counts.get(rel, 0)
        require(
            actual == allowed,
            f"{rel}: `COLD_PATH_LEGACY_BUDGET` lists {allowed} but found {actual}; "
            "shrink or remove the ratchet entry in this change (tracked in #684)",
        )
    total = sum(counts.values())
    print(f"ColdPath: {total} legacy step-boundary call(s) across {len(counts)} file(s)")


def check_production_dependencies():
    tree = subprocess.run(
        [
            "cargo",
            "tree",
            "--locked",
            "-p",
            "infer-cli",
            "--no-default-features",
            "--edges",
            "normal",
            "--prefix",
            "none",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    require(
        not any(name in tree for name in ("infer-backend-host", "infer-backend-reference")),
        "Production CLI must not depend on CPU testing executors",
    )


if __name__ == "__main__":
    check_manifests()
    check_exceptions()
    check_unsafe_budget()
    check_cuda_unsafe_boundary()
    check_magic_numbers()
    check_strategy_neutrality()
    check_algorithm_neutrality()
    check_production_unwraps()
    check_env_reads()
    check_error_text_decisions()
    check_paired_timing()
    check_device_conformance()
    check_embedded_paths()
    check_typed_api_json()
    check_cold_path()
    check_no_checked_in_gpu_binaries()
    check_production_dependencies()
    print(
        "Lint inheritance, exception, magic number, strategy neutrality, typed API JSON, "
        "and GPU-only dependency checks passed"
    )
