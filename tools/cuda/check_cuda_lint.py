#!/usr/bin/env python3
"""Static CUDA C++ quality, FP64, hygiene, target-parity, and shrink-only ratchet gate."""

from __future__ import annotations

import argparse
import bisect
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNELS_ROOT = REPO / "crates/backend/cuda-kernels/kernels"
COMMON_INC = KERNELS_ROOT / "common"
KERNEL_API_INC = REPO / "crates/backend/kernel-api/include"
CMAKE_FILE = REPO / "crates/backend/cuda-kernels/CMakeLists.txt"
CRATES_RUST_SRC = REPO / "crates/backend/cuda-kernels/src"
CLANG_FORMAT = REPO / ".clang-format"
BASELINE_FILE = Path(__file__).with_name("cuda-lint-baseline.json")

BASELINE_SCHEMA = 1
MAX_CUDA_FILE_LINES = 600
MAX_CUDA_FN_LINES = 150

FP64_TYPE = re.compile(r"\bdouble\b")
FP64_LITERAL = re.compile(
    r"(?<![\w.])(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?(?![fF\d\w])"
    r"|(?<![\w.])\d+[eE][+-]?\d+(?![fF\d\w])"
)
FP64_MATH = re.compile(
    r"(?<![\w.:])(?:sqrt|rsqrt|exp|exp2|expm1|log|log2|log10|log1p|pow|erf|erfc|"
    r"tanh|sinh|cosh|sin|cos|tan|atan|atan2|ldexp|frexp|fma|fmax|fmin|fabs|"
    r"ceil|floor|round|trunc)\s*\("
)
SUPPRESS_PRAGMA = re.compile(
    r"#\s*pragma\s+(?:diag_suppress|nv_diag_suppress|GCC\s+diagnostic\s+ignored|"
    r"clang\s+diagnostic\s+ignored)\b"
)
REASON_COMMENT = re.compile(r"//\s*reason:\s*(.+)")
CMAKE_TARGET_RE = re.compile(r"infer_add_fatbin\s*\(\s*NAME\s+([A-Za-z0-9_-]+)")
RUST_FATBIN_RE = re.compile(
    r'include_bytes!\(\s*concat!\(\s*env!\("OUT_DIR"\),\s*"/([^"]+\.fatbin)"'
)
QUAL_RE = re.compile(r"\b(__device__|__global__)\b")
TRAILING_QUAL_RE = re.compile(r"(?:\s*\b(?:const|noexcept|override|final)\b)+\s*$")
FN_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*$")
PRAGMA_ONCE_RE = re.compile(r"^\s*#\s*pragma\s+once\b", re.MULTILINE)
IFNDEF_GUARD_RE = re.compile(r"^\s*#\s*ifndef\s+[A-Za-z_]\w*", re.MULTILINE)
INFER_CUDA_NS_RE = re.compile(r"\bnamespace\s+infer_cuda\b")
NUMERIC_CHUNK_RE = re.compile(r"_\d+\.cuh$")
CMAKE_FILE_WRITE_RE = re.compile(r"\bfile\s*\(\s*WRITE\b", re.IGNORECASE)
CMAKE_CUDA_TARGET_RE = re.compile(r"\.(?:cu|cuh|h)\b", re.IGNORECASE)
CMAKE_INLINE_CODE_RE = re.compile(r"\b(?:__global__|__device__)\b|#\s*include\b")
SKIP_FN_NAMES = {
    "if",
    "for",
    "while",
    "switch",
    "asm",
    "__align__",
    "__launch_bounds__",
    "sizeof",
    "alignof",
    "static_assert",
}


@dataclass(frozen=True)
class CudaFunction:
    """One parsed CUDA `__device__` or `__global__` function definition."""

    kind: str
    name: str
    start_line: int
    end_line: int

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1


def strip_comments_and_strings(text: str) -> str:
    """Blank out comments and string literals while keeping line structure intact."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i : i + 2] == "//":
            j = text.find("\n", i)
            if j == -1:
                out.append(" " * (n - i))
                break
            out.append(" " * (j - i) + "\n")
            i = j + 1
        elif text[i : i + 2] == "/*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif text[i] == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _find_declaration_body_brace(joined: str, start: int) -> int:
    """Return index of the opening `{` for a function definition, or -1 if declaration-only."""
    pdepth = 0
    n = len(joined)
    cur = start
    while cur < n:
        ch = joined[cur]
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth = max(0, pdepth - 1)
        elif ch == ";" and pdepth == 0:
            return -1
        elif ch == "{" and pdepth == 0:
            return cur
        cur += 1
    return -1


def _extract_function_name(header: str) -> str | None:
    """Extract the identifier immediately preceding the outermost parameter list."""
    hdr_r = TRAILING_QUAL_RE.sub("", header.rstrip())
    if not hdr_r.endswith(")"):
        return None
    depth = 0
    open_p = -1
    for idx in range(len(hdr_r) - 1, -1, -1):
        if hdr_r[idx] == ")":
            depth += 1
        elif hdr_r[idx] == "(":
            depth -= 1
            if depth == 0:
                open_p = idx
                break
    if open_p == -1:
        return None
    before_params = hdr_r[:open_p].rstrip()
    if before_params.endswith(">"):
        tdepth = 0
        for idx in range(len(before_params) - 1, -1, -1):
            if before_params[idx] == ">":
                tdepth += 1
            elif before_params[idx] == "<":
                tdepth -= 1
                if tdepth == 0:
                    before_params = before_params[:idx].rstrip()
                    break
    match = FN_NAME_RE.search(before_params)
    if match is None:
        return None
    name = match.group(1)
    if name in SKIP_FN_NAMES or name.startswith("operator"):
        return None
    return name


def _find_matching_brace(joined: str, open_brace: int) -> int:
    """Return index of the matching `}` for `open_brace`."""
    depth = 0
    n = len(joined)
    cur = open_brace
    while cur < n:
        if joined[cur] == "{":
            depth += 1
        elif joined[cur] == "}":
            depth -= 1
            if depth == 0:
                return cur
        cur += 1
    return n - 1


def parse_cuda_functions(text: str) -> list[CudaFunction]:
    """Parse `__device__` and `__global__` function definitions with inclusive line bounds."""
    stripped = strip_comments_and_strings(text)
    lines = stripped.splitlines()
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line) + 1
    joined = "\n".join(lines)

    results: list[CudaFunction] = []
    skip_until = 0
    for match in QUAL_RE.finditer(joined):
        pos = match.start()
        if pos < skip_until:
            continue
        line_begin = joined.rfind("\n", 0, pos) + 1
        if joined[line_begin:pos].lstrip().startswith("#"):
            continue
        open_brace = _find_declaration_body_brace(joined, pos)
        if open_brace == -1:
            continue
        header = joined[pos:open_brace]
        kind = "__global__" if "__global__" in header else match.group(1)
        name = _extract_function_name(header)
        if name is None:
            continue
        end_brace = _find_matching_brace(joined, open_brace)
        start_line = bisect.bisect_right(line_starts, pos)
        if start_line > 1 and lines[start_line - 2].strip().startswith("template"):
            start_line -= 1
        end_line = bisect.bisect_right(line_starts, end_brace)
        results.append(CudaFunction(kind=kind, name=name, start_line=start_line, end_line=end_line))
        skip_until = end_brace + 1
    return results


def check_fp64_and_pragmas(source: Path, rel: str) -> list[str]:
    """Inspect a CUDA source/header for accidental FP64 and unexplained diagnostic suppressions."""
    raw = source.read_text()
    stripped = strip_comments_and_strings(raw)
    errors: list[str] = []
    in_allow = False
    allow_next = False
    raw_lines = raw.splitlines()
    code_lines = stripped.splitlines()

    for lineno, (orig, code) in enumerate(zip(raw_lines, code_lines, strict=True), 1):
        if "infer-allow-fp64-begin:" in orig:
            in_allow = True
            continue
        if "infer-allow-fp64-end" in orig:
            in_allow = False
            continue
        if SUPPRESS_PRAGMA.search(orig):
            prev = raw_lines[lineno - 2] if lineno >= 2 else ""
            reason_m = REASON_COMMENT.search(orig) or REASON_COMMENT.search(prev)
            if reason_m is None or len(reason_m.group(1).strip()) < 20:
                errors.append(
                    f"{rel}:{lineno}: diagnostic suppression requires `// reason: <>=20 chars>`"
                )
        if "infer-allow-fp64:" in orig:
            if not code.strip():
                allow_next = True
            continue
        if in_allow or allow_next:
            allow_next = False
            continue
        if FP64_TYPE.search(code) or FP64_LITERAL.search(code) or FP64_MATH.search(code):
            errors.append(
                f"{rel}:{lineno}: accidental FP64 (type/literal/double math) outside "
                f"`infer-allow-fp64` block: `{orig.strip()[:90]}`"
            )
    if in_allow:
        errors.append(f"{rel}: unclosed `infer-allow-fp64-begin:` block")
    return errors


def check_cmake_rust_parity(
    cmake_file: Path = CMAKE_FILE, rust_src: Path = CRATES_RUST_SRC
) -> list[str]:
    """Ensure CMakeLists fatbin targets match the `.fatbin` files embedded by Rust."""
    if not cmake_file.is_file():
        return [f"Missing CMakeLists.txt at {cmake_file}"]
    cmake_targets = set(CMAKE_TARGET_RE.findall(cmake_file.read_text()))
    rust_fatbins: set[str] = set()
    for path in rust_src.rglob("*.rs"):
        for match in RUST_FATBIN_RE.findall(path.read_text()):
            rust_fatbins.add(match.removesuffix(".fatbin"))
    errors: list[str] = []
    missing_in_cmake = sorted(rust_fatbins - cmake_targets)
    missing_in_rust = sorted(cmake_targets - rust_fatbins)
    if missing_in_cmake:
        errors.append(f"Fatbins embedded in Rust missing from CMakeLists.txt: {missing_in_cmake}")
    if missing_in_rust:
        errors.append(f"CMakeLists.txt targets unused by Rust: {missing_in_rust}")
    return errors


def _scan_cmake_call_end(text: str, open_paren: int) -> int:
    """Return index of matching `)` for a CMake call (comments, quotes, `[=[...]=]`)."""
    depth = 0
    i = open_paren
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "#":
            nl = text.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "[":
            eq = i + 1
            while eq < n and text[eq] == "=":
                eq += 1
            if eq < n and text[eq] == "[":
                closer = "]" + ("=" * (eq - i - 1)) + "]"
                end = text.find(closer, eq + 1)
                i = n if end == -1 else end + len(closer)
                continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def check_cmake_no_inline_cuda(cmake_file: Path = CMAKE_FILE) -> list[str]:
    """Forbid `file(WRITE ...)` calls in CMakeLists.txt that generate CUDA/C++ source files."""
    if not cmake_file.is_file():
        return [f"Missing CMakeLists.txt at {cmake_file}"]
    text = cmake_file.read_text()
    errors: list[str] = []
    for match in CMAKE_FILE_WRITE_RE.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        if text[line_start : match.start()].lstrip().startswith("#"):
            continue
        open_paren = text.find("(", match.start())
        if open_paren == -1:
            continue
        close_paren = _scan_cmake_call_end(text, open_paren)
        args_text = text[open_paren + 1 : close_paren]
        stripped_args = args_text.lstrip()
        if not stripped_args.startswith("WRITE"):
            continue
        payload = stripped_args[len("WRITE") :].lstrip()
        target_end = payload.find("\n")
        first_line = payload if target_end == -1 else payload[:target_end]
        target_token = first_line.split(None, 1)[0] if first_line.split(None, 1) else ""
        lineno = text.count("\n", 0, match.start()) + 1
        if CMAKE_CUDA_TARGET_RE.search(target_token) or CMAKE_INLINE_CODE_RE.search(payload):
            errors.append(
                f"CMakeLists.txt:{lineno}: `file(WRITE ...)` must not embed CUDA/C++ source code; "
                "place it in a checked-in `.cu` file under `kernels/common/`"
            )
    return errors


def check_submodule_filenames(kernels_root: Path = KERNELS_ROOT) -> list[str]:
    """Reject mechanically numbered `.cuh` chunk filenames under `kernels/`."""
    errors: list[str] = []
    if not kernels_root.is_dir():
        return errors
    for header in sorted(kernels_root.rglob("*.cuh")):
        if NUMERIC_CHUNK_RE.search(header.name):
            rel = header.relative_to(kernels_root).as_posix()
            errors.append(
                f"{rel}: numeric chunk header filename is forbidden; "
                "name CUDA submodules by domain/operator instead"
            )
    return errors


def check_common_headers(
    common_root: Path = COMMON_INC,
    max_file_lines: int = MAX_CUDA_FILE_LINES,
    max_function_lines: int = MAX_CUDA_FN_LINES,
) -> tuple[set[str], list[str]]:
    """Validate shared CUDA headers under `kernels/common/` and collect their helper names."""
    errors: list[str] = []
    helper_owners: dict[str, list[str]] = defaultdict(list)
    if not common_root.is_dir():
        return set(), [f"Missing shared CUDA header directory at {common_root}"]
    headers = sorted(common_root.rglob("*.cuh"))
    if not headers:
        return set(), [f"No shared `.cuh` headers found under {common_root}"]

    for header in headers:
        rel = header.relative_to(common_root).as_posix()
        raw = header.read_text()
        stripped = strip_comments_and_strings(raw)
        line_count = len(raw.splitlines())
        if not (PRAGMA_ONCE_RE.search(stripped) or IFNDEF_GUARD_RE.search(stripped)):
            errors.append(f"common/{rel}: missing `#pragma once` or `#ifndef` include guard")
        if not INFER_CUDA_NS_RE.search(stripped):
            errors.append(f"common/{rel}: shared helpers must live in `namespace infer_cuda`")
        if line_count > max_file_lines:
            errors.append(
                f"common/{rel}: {line_count} lines exceeds shared-header limit {max_file_lines}"
            )
        seen_in_file: set[str] = set()
        for fn in parse_cuda_functions(raw):
            if fn.line_count > max_function_lines:
                errors.append(
                    f"common/{rel}:{fn.start_line}: `{fn.name}` is {fn.line_count} lines "
                    f"(limit {max_function_lines})"
                )
            if fn.kind == "__device__" and fn.name not in seen_in_file:
                seen_in_file.add(fn.name)
                helper_owners[fn.name].append(f"common/{rel}")

    for name, owners in sorted(helper_owners.items()):
        if len(owners) > 1:
            errors.append(
                f"Shared CUDA helper `{name}` defined in multiple common headers: {owners}"
            )

    for source in sorted(common_root.rglob("*.cu")):
        rel = source.relative_to(common_root).as_posix()
        raw = source.read_text()
        line_count = len(raw.splitlines())
        if line_count > max_file_lines:
            errors.append(
                f"common/{rel}: {line_count} lines exceeds shared-source limit {max_file_lines}"
            )
        errors.extend(
            f"common/{rel}:{fn.start_line}: `{fn.name}` is {fn.line_count} lines "
            f"(limit {max_function_lines})"
            for fn in parse_cuda_functions(raw)
            if fn.line_count > max_function_lines
        )

    check_headers_cu = common_root / "check_headers.cu"
    if not check_headers_cu.is_file():
        errors.append("common/check_headers.cu: missing shared-header compile check source")
    else:
        # Keep raw text for `#include "common/..."` because strip blanks string literals.
        smoke_raw = "\n".join(
            line
            for line in check_headers_cu.read_text().splitlines()
            if not line.lstrip().startswith("//")
        )
        for header in headers:
            rel = header.relative_to(common_root).as_posix()
            if f'"common/{rel}"' not in smoke_raw:
                errors.append(
                    f'common/check_headers.cu: missing `#include "common/{rel}"` compile check'
                )
    return set(helper_owners.keys()), errors


def collect_kernel_metrics(
    kernels_root: Path = KERNELS_ROOT,
    common_root: Path = COMMON_INC,
    shared_helpers: set[str] | None = None,
    max_file_lines: int = MAX_CUDA_FILE_LINES,
    max_function_lines: int = MAX_CUDA_FN_LINES,
) -> dict[str, object]:
    """Collect shadows, cross-file duplicates, and oversized files/functions outside `common/`."""
    shared = set() if shared_helpers is None else shared_helpers
    shadows: dict[str, set[str]] = defaultdict(set)
    helpers: dict[str, set[str]] = defaultdict(set)
    oversized_files: dict[str, int] = {}
    oversized_fns: dict[str, int] = {}

    kernel_files: list[Path] = []
    if kernels_root.is_dir():
        for ext in ("*.cu", "*.cuh"):
            kernel_files.extend(
                path for path in kernels_root.rglob(ext) if common_root not in path.parents
            )

    for path in sorted(kernel_files):
        rel = path.relative_to(kernels_root).as_posix()
        raw = path.read_text()
        line_count = len(raw.splitlines())
        if line_count > max_file_lines:
            oversized_files[rel] = line_count
        for fn in parse_cuda_functions(raw):
            if fn.line_count > max_function_lines:
                key = f"{rel}::{fn.name}"
                oversized_fns[key] = max(oversized_fns.get(key, 0), fn.line_count)
            if fn.kind == "__device__":
                if fn.name in shared:
                    shadows[fn.name].add(rel)
                else:
                    helpers[fn.name].add(rel)

    return {
        "schema": BASELINE_SCHEMA,
        "max_file_lines": max_file_lines,
        "max_function_lines": max_function_lines,
        "shared_helper_shadows": {k: sorted(v) for k, v in sorted(shadows.items())},
        "duplicate_device_helpers": {
            k: sorted(v) for k, v in sorted(helpers.items()) if len(v) >= 2
        },
        "file_line_limits": dict(sorted(oversized_files.items())),
        "function_line_limits": dict(sorted(oversized_fns.items())),
    }


def _check_map_of_files(
    label: str, live: dict[str, list[str]], base: dict[str, list[str]]
) -> list[str]:
    errors: list[str] = []
    for name in sorted(set(live) | set(base)):
        live_files = set(live.get(name, []))
        base_files = set(base.get(name, []))
        added = sorted(live_files - base_files)
        removed = sorted(base_files - live_files)
        if added:
            errors.append(f"{label} `{name}` added in unbaselined file(s): {added}")
        if removed:
            errors.append(
                f"{label} `{name}` removed from {removed}; "
                "shrink tools/cuda/cuda-lint-baseline.json"
            )
    return errors


def _check_map_of_limits(
    label: str, live: dict[str, int], base: dict[str, int], cap: int
) -> list[str]:
    errors: list[str] = []
    for key in sorted(set(live) | set(base)):
        if key not in base:
            errors.append(f"{label} `{key}` is {live[key]} lines (limit {cap})")
        elif key not in live:
            errors.append(
                f"{label} `{key}` is now within limit {cap}; remove from "
                "tools/cuda/cuda-lint-baseline.json"
            )
        elif live[key] > base[key]:
            errors.append(f"{label} `{key}` grew from {base[key]} to {live[key]} lines")
        elif live[key] < base[key]:
            errors.append(
                f"{label} `{key}` shrank from {base[key]} to {live[key]} lines; "
                "lower tools/cuda/cuda-lint-baseline.json"
            )
    return errors


def compare_ratchet(live: dict[str, object], baseline: dict[str, object]) -> list[str]:
    """Compare live CUDA kernel metrics strictly against the shrink-only baseline."""
    errors: list[str] = []
    if baseline.get("schema") != BASELINE_SCHEMA:
        return [f"Unsupported CUDA lint baseline schema: {baseline.get('schema')}"]
    if baseline.get("max_file_lines") != MAX_CUDA_FILE_LINES:
        errors.append(
            f"Baseline max_file_lines must stay {MAX_CUDA_FILE_LINES}, "
            f"found {baseline.get('max_file_lines')}"
        )
    if baseline.get("max_function_lines") != MAX_CUDA_FN_LINES:
        errors.append(
            f"Baseline max_function_lines must stay {MAX_CUDA_FN_LINES}, "
            f"found {baseline.get('max_function_lines')}"
        )
    errors.extend(
        _check_map_of_files(
            "Shared helper shadow",
            live["shared_helper_shadows"],  # type: ignore[arg-type]
            baseline.get("shared_helper_shadows", {}),  # type: ignore[arg-type]
        )
    )
    errors.extend(
        _check_map_of_files(
            "Duplicate __device__ helper",
            live["duplicate_device_helpers"],  # type: ignore[arg-type]
            baseline.get("duplicate_device_helpers", {}),  # type: ignore[arg-type]
        )
    )
    errors.extend(
        _check_map_of_limits(
            "CUDA file length",
            live["file_line_limits"],  # type: ignore[arg-type]
            baseline.get("file_line_limits", {}),  # type: ignore[arg-type]
            MAX_CUDA_FILE_LINES,
        )
    )
    errors.extend(
        _check_map_of_limits(
            "CUDA function length",
            live["function_line_limits"],  # type: ignore[arg-type]
            baseline.get("function_line_limits", {}),  # type: ignore[arg-type]
            MAX_CUDA_FN_LINES,
        )
    )
    return errors


def shrink_baseline(
    live: dict[str, object], baseline: dict[str, object]
) -> tuple[dict[str, object], list[str]]:
    """Tighten baseline entries to `live`, refusing any growth or new violation."""
    errors: list[str] = []
    if baseline.get("schema") != BASELINE_SCHEMA:
        return baseline, [f"Unsupported CUDA lint baseline schema: {baseline.get('schema')}"]
    for label, field in (
        ("Shared helper shadow", "shared_helper_shadows"),
        ("Duplicate __device__ helper", "duplicate_device_helpers"),
    ):
        live_map: dict[str, list[str]] = live[field]  # type: ignore[assignment]
        base_map: dict[str, list[str]] = baseline.get(field, {})  # type: ignore[assignment]
        for name, files in sorted(live_map.items()):
            added = sorted(set(files) - set(base_map.get(name, [])))
            if added:
                errors.append(f"{label} `{name}` cannot grow with new file(s): {added}")
    for label, field, cap in (
        ("CUDA file length", "file_line_limits", MAX_CUDA_FILE_LINES),
        ("CUDA function length", "function_line_limits", MAX_CUDA_FN_LINES),
    ):
        live_lim: dict[str, int] = live[field]  # type: ignore[assignment]
        base_lim: dict[str, int] = baseline.get(field, {})  # type: ignore[assignment]
        for key, value in sorted(live_lim.items()):
            if key not in base_lim:
                errors.append(f"{label} `{key}` is new ({value} lines > limit {cap})")
            elif value > base_lim[key]:
                errors.append(f"{label} `{key}` cannot grow from {base_lim[key]} to {value} lines")
    if errors:
        return baseline, errors
    return live, []


def cuda_source_files(
    kernels_root: Path = KERNELS_ROOT, include_root: Path = KERNEL_API_INC
) -> list[Path]:
    files: list[Path] = []
    for root in (kernels_root, include_root):
        if root.is_dir():
            for ext in ("*.cu", "*.cuh", "*.h"):
                files.extend(root.rglob(ext))
    return sorted(files)


def _check_format(sources: list[Path]) -> list[str]:
    clang_format = shutil.which("clang-format")
    if clang_format is None:
        return ["--check-format requested, but `clang-format` was not found in PATH"]
    cu_files = [
        str(p) for p in sources if p.suffix in {".cu", ".cuh"} and KERNELS_ROOT in p.parents
    ]
    if not cu_files:
        return []
    proc = subprocess.run(
        [clang_format, "--dry-run", "--Werror", *cu_files],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [f"clang-format check failed:\n{proc.stderr}{proc.stdout}"]
    return []


def run_checks(
    check_format: bool = False,
    do_shrink_baseline: bool = False,
    kernels_root: Path = KERNELS_ROOT,
    common_root: Path = COMMON_INC,
    baseline_file: Path = BASELINE_FILE,
) -> int:
    errors: list[str] = []
    if not CLANG_FORMAT.is_file():
        errors.append(f"Missing repository .clang-format at {CLANG_FORMAT}")

    sources = cuda_source_files(kernels_root=kernels_root)
    if not sources:
        errors.append("No CUDA source files discovered")
    for path in sources:
        rel = path.relative_to(REPO).as_posix() if REPO in path.parents else path.as_posix()
        errors.extend(check_fp64_and_pragmas(path, rel))

    errors.extend(check_cmake_rust_parity())
    errors.extend(check_cmake_no_inline_cuda())
    errors.extend(check_submodule_filenames(kernels_root=kernels_root))

    shared_helpers, common_errors = check_common_headers(common_root=common_root)
    errors.extend(common_errors)

    live = collect_kernel_metrics(
        kernels_root=kernels_root,
        common_root=common_root,
        shared_helpers=shared_helpers,
    )
    if not baseline_file.is_file():
        errors.append(f"Missing CUDA lint baseline at {baseline_file}")
    else:
        baseline = json.loads(baseline_file.read_text())
        if do_shrink_baseline:
            updated, shrink_errors = shrink_baseline(live, baseline)
            if shrink_errors:
                errors.extend(shrink_errors)
            else:
                baseline_file.write_text(json.dumps(updated, indent=2) + "\n")
                print(f"Shrank CUDA lint baseline at {baseline_file}")
        else:
            errors.extend(compare_ratchet(live, baseline))

    if check_format:
        errors.extend(_check_format(sources))

    if errors:
        for err in errors:
            sys.stderr.write(f"CUDA lint error: {err}\n")
        return 1
    print(
        f"CUDA lint passed ({len(sources)} source/header files, "
        f"{len(shared_helpers)} shared helpers, CMake/Rust parity & ratchet OK)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-format",
        action="store_true",
        help="Also run `clang-format --dry-run --Werror` on CUDA sources",
    )
    parser.add_argument(
        "--shrink-baseline",
        action="store_true",
        help="Tighten tools/cuda/cuda-lint-baseline.json after removing duplicates or splitting",
    )
    args = parser.parse_args(argv)
    return run_checks(
        check_format=args.check_format,
        do_shrink_baseline=args.shrink_baseline,
    )


if __name__ == "__main__":
    sys.exit(main())
