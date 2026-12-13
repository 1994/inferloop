#!/usr/bin/env python3
"""Static CUDA C++ quality, FP64, binary-hygiene, and target-parity gate."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNELS_ROOT = REPO / "crates/backend/cuda-kernels/kernels"
KERNEL_API_INC = REPO / "crates/backend/kernel-api/include"
CMAKE_FILE = REPO / "crates/backend/cuda-kernels/CMakeLists.txt"
CRATES_RUST_SRC = REPO / "crates/backend/cuda-kernels/src"
CLANG_FORMAT = REPO / ".clang-format"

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


def cuda_source_files(
    kernels_root: Path = KERNELS_ROOT, include_root: Path = KERNEL_API_INC
) -> list[Path]:
    files: list[Path] = []
    for root in (kernels_root, include_root):
        if root.is_dir():
            for ext in ("*.cu", "*.cuh", "*.h"):
                files.extend(root.rglob(ext))
    return sorted(files)


def run_checks(check_format: bool = False) -> int:
    errors: list[str] = []
    if not CLANG_FORMAT.is_file():
        errors.append(f"Missing repository .clang-format at {CLANG_FORMAT}")

    sources = cuda_source_files()
    if not sources:
        errors.append("No CUDA source files discovered")
    for path in sources:
        rel = path.relative_to(REPO).as_posix()
        errors.extend(check_fp64_and_pragmas(path, rel))

    errors.extend(check_cmake_rust_parity())

    if check_format:
        clang_format = shutil.which("clang-format")
        if clang_format is None:
            errors.append("--check-format requested, but `clang-format` was not found in PATH")
        else:
            cu_files = [
                str(p) for p in sources if p.suffix in {".cu", ".cuh"} and KERNELS_ROOT in p.parents
            ]
            if cu_files:
                proc = subprocess.run(
                    [clang_format, "--dry-run", "--Werror", *cu_files],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    errors.append(f"clang-format check failed:\n{proc.stderr}{proc.stdout}")

    if errors:
        for err in errors:
            sys.stderr.write(f"CUDA lint error: {err}\n")
        return 1
    print(f"CUDA lint passed ({len(sources)} source/header files, CMake/Rust parity OK)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-format",
        action="store_true",
        help="Also run `clang-format --dry-run --Werror` on CUDA sources",
    )
    args = parser.parse_args(argv)
    return run_checks(check_format=args.check_format)


if __name__ == "__main__":
    sys.exit(main())
