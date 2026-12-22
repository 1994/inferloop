#!/usr/bin/env python3
"""Static Metal MSL shader hygiene, parity, duplicate-helper, and readability gate."""

from __future__ import annotations

import bisect
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNELS_ROOT = REPO / "crates/backend/metal/src/kernels"
SHADERS_RS = REPO / "crates/backend/metal/src/shaders.rs"
REGISTRY_RS = REPO / "crates/backend/metal/src/registry.rs"
SHARED_FILES = ("common.metal", "storage.metal")

MAX_METAL_FILE_LINES = 600
MAX_METAL_FN_LINES = 150
MAX_METAL_LINE_LEN = 100

DOUBLE_TYPE_RE = re.compile(r"\bdouble\b")
SUPPRESS_PRAGMA_RE = re.compile(
    r"#\s*pragma\s+(?:clang\s+diagnostic\s+ignored|GCC\s+diagnostic\s+ignored)\b"
)
REASON_COMMENT_RE = re.compile(r"//\s*reason:\s*(.+)")
RAW_BF16_UNPACK_RE = re.compile(r"\bas_type\s*<\s*float\s*>\s*\(\s*uint\s*\([^)]*\)\s*<<\s*16")
INCLUDE_STR_RE = re.compile(r'include_str!\(\s*"kernels/([^"]+\.metal)"\s*\)')
REGISTRY_FAMILY_FN_RE = re.compile(r"const\s+fn\s+family\s*\([^)]*\)\s*->\s*&'static\s+str\s*\{")
QUOTED_NAME_RE = re.compile(r'"([a-z0-9_]+)"')
MSL_QUAL_RE = re.compile(r"\b(kernel|inline)\b")
TRAILING_QUAL_RE = re.compile(r"(?:\s*\b(?:const|noexcept)\b)+\s*$")
FN_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*$")
SKIP_FN_NAMES = {"if", "for", "while", "switch", "sizeof", "alignof", "static_assert"}


@dataclass(frozen=True)
class MetalFunction:
    """One parsed MSL `kernel` or `inline` function definition."""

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


def _find_body_brace(joined: str, start: int) -> int:
    pdepth = 0
    cur = start
    n = len(joined)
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


def _extract_fn_name(header: str) -> str | None:
    hdr = TRAILING_QUAL_RE.sub("", header.rstrip())
    if not hdr.endswith(")"):
        return None
    depth = 0
    open_p = -1
    for idx in range(len(hdr) - 1, -1, -1):
        if hdr[idx] == ")":
            depth += 1
        elif hdr[idx] == "(":
            depth -= 1
            if depth == 0:
                open_p = idx
                break
    if open_p == -1:
        return None
    before = hdr[:open_p].rstrip()
    if before.endswith(">"):
        tdepth = 0
        for idx in range(len(before) - 1, -1, -1):
            if before[idx] == ">":
                tdepth += 1
            elif before[idx] == "<":
                tdepth -= 1
                if tdepth == 0:
                    before = before[:idx].rstrip()
                    break
    match = FN_NAME_RE.search(before)
    if match is None:
        return None
    name = match.group(1)
    if name in SKIP_FN_NAMES or name.startswith("operator"):
        return None
    return name


def _find_matching_brace(joined: str, open_brace: int) -> int:
    depth = 0
    cur = open_brace
    n = len(joined)
    while cur < n:
        if joined[cur] == "{":
            depth += 1
        elif joined[cur] == "}":
            depth -= 1
            if depth == 0:
                return cur
        cur += 1
    return n - 1


def parse_metal_functions(text: str) -> list[MetalFunction]:
    """Parse MSL `kernel` and `inline` definitions with inclusive line bounds."""
    stripped = strip_comments_and_strings(text)
    lines = stripped.splitlines()
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line) + 1
    joined = "\n".join(lines)

    results: list[MetalFunction] = []
    skip_until = 0
    for match in MSL_QUAL_RE.finditer(joined):
        pos = match.start()
        if pos < skip_until:
            continue
        line_begin = joined.rfind("\n", 0, pos) + 1
        prefix = joined[line_begin:pos].lstrip()
        if prefix.startswith("#"):
            continue
        open_brace = _find_body_brace(joined, pos)
        if open_brace == -1:
            continue
        name = _extract_fn_name(joined[pos:open_brace])
        if name is None:
            continue
        end_brace = _find_matching_brace(joined, open_brace)
        start_line = bisect.bisect_right(line_starts, pos)
        if start_line > 1 and lines[start_line - 2].strip().startswith("template"):
            start_line -= 1
        end_line = bisect.bisect_right(line_starts, end_brace)
        results.append(
            MetalFunction(kind=match.group(1), name=name, start_line=start_line, end_line=end_line)
        )
        skip_until = end_brace + 1
    return results


def _has_multi_statement(code: str) -> bool:
    """Detect two or more statements on one code line outside `for (...)` and macro lines."""
    trimmed = code.strip()
    if not trimmed or trimmed.startswith("#") or trimmed.endswith("\\"):
        return False
    # Strip parenthesized `for (...)` headers before counting statement terminators.
    no_for = re.sub(r"\bfor\s*\([^)]*\)", "", trimmed)
    return no_for.count(";") >= 2


def check_shaders_parity(
    kernels_root: Path = KERNELS_ROOT,
    shaders_rs: Path = SHADERS_RS,
    registry_rs: Path = REGISTRY_RS,
) -> list[str]:
    """Ensure `shaders.rs`, `registry.rs`, and `src/kernels/*.metal` agree completely."""
    errors: list[str] = []
    disk_files = sorted(p.name for p in kernels_root.glob("*.metal"))
    if not shaders_rs.is_file():
        return [f"Missing shaders.rs at {shaders_rs}"]
    listed = INCLUDE_STR_RE.findall(shaders_rs.read_text())
    if len(listed) != len(set(listed)):
        dups = sorted({name for name in listed if listed.count(name) > 1})
        errors.append(f"shaders.rs includes duplicate Metal files: {dups}")
    missing_from_rs = sorted(set(disk_files) - set(listed))
    missing_from_disk = sorted(set(listed) - set(disk_files))
    if missing_from_rs:
        errors.append(f"Metal files not included in shaders.rs: {missing_from_rs}")
    if missing_from_disk:
        errors.append(f"shaders.rs references missing Metal files: {missing_from_disk}")
    if listed[: len(SHARED_FILES)] != list(SHARED_FILES):
        errors.append(
            f"shaders.rs must list shared files {list(SHARED_FILES)} before all family files; "
            f"got {listed[: len(SHARED_FILES)]}"
        )

    if registry_rs.is_file():
        reg_text = registry_rs.read_text()
        match = REGISTRY_FAMILY_FN_RE.search(reg_text)
        if match is not None:
            brace_open = match.end() - 1
            brace_end = _find_matching_brace(reg_text, brace_open)
            body = reg_text[brace_open : brace_end + 1]
            errors.extend(
                f"registry.rs family() references missing kernel file `{family}.metal`"
                for family in sorted(set(QUOTED_NAME_RE.findall(body)))
                if f"{family}.metal" not in disk_files
            )
    return errors


def check_metal_file(path: Path) -> tuple[list[MetalFunction], list[str]]:
    """Run per-file hygiene, FP64, pragma, length, width, and formatting checks."""
    raw = path.read_text()
    stripped = strip_comments_and_strings(raw)
    raw_lines = raw.splitlines()
    code_lines = stripped.splitlines()
    name = path.name
    errors: list[str] = []

    if len(raw_lines) > MAX_METAL_FILE_LINES:
        errors.append(f"{name}: {len(raw_lines)} lines exceeds limit {MAX_METAL_FILE_LINES}")

    in_macro = False
    for lineno, (orig, code) in enumerate(zip(raw_lines, code_lines, strict=True), 1):
        if len(orig) > MAX_METAL_LINE_LEN and "http://" not in orig and "https://" not in orig:
            errors.append(
                f"{name}:{lineno}: line length {len(orig)} exceeds {MAX_METAL_LINE_LEN} columns"
            )
        if SUPPRESS_PRAGMA_RE.search(orig):
            prev = raw_lines[lineno - 2] if lineno >= 2 else ""
            reason_m = REASON_COMMENT_RE.search(orig) or REASON_COMMENT_RE.search(prev)
            if reason_m is None or len(reason_m.group(1).strip()) < 20:
                errors.append(
                    f"{name}:{lineno}: diagnostic suppression requires `// reason: <>=20 chars>`"
                )
        if DOUBLE_TYPE_RE.search(code):
            errors.append(f"{name}:{lineno}: `double` is forbidden in Metal kernels")
        if name != "common.metal" and RAW_BF16_UNPACK_RE.search(code):
            errors.append(
                f"{name}:{lineno}: use shared `bf16_to_f32` / `bf16x4_to_f32x4` from common.metal"
            )
        starts_macro = code.lstrip().startswith("#")
        if not starts_macro and not in_macro and _has_multi_statement(code):
            errors.append(
                f"{name}:{lineno}: multiple statements on one line hurt reviewability; split them"
            )
        in_macro = (starts_macro or in_macro) and orig.rstrip().endswith("\\")

    functions = parse_metal_functions(raw)
    errors.extend(
        f"{name}:{fn.start_line}: `{fn.name}` is {fn.line_count} lines (limit {MAX_METAL_FN_LINES})"
        for fn in functions
        if fn.line_count > MAX_METAL_FN_LINES
    )
    return functions, errors


def check_helpers(
    kernels_root: Path = KERNELS_ROOT,
    file_functions: dict[str, list[MetalFunction]] | None = None,
) -> list[str]:
    """Forbid shadowing shared helpers and duplicate `kernel`/`inline` names across files."""
    errors: list[str] = []
    parsed = file_functions
    if parsed is None:
        parsed = {
            p.name: parse_metal_functions(p.read_text()) for p in kernels_root.glob("*.metal")
        }

    shared_helpers: set[str] = set()
    owners: dict[str, set[str]] = defaultdict(set)
    for fname in sorted(parsed):
        for fn in parsed[fname]:
            if fname in SHARED_FILES:
                shared_helpers.add(fn.name)
            owners[fn.name].add(fname)

    for fn_name, files in sorted(owners.items()):
        if len(files) >= 2:
            if fn_name in shared_helpers:
                shadows = sorted(f for f in files if f not in SHARED_FILES)
                if shadows:
                    errors.append(
                        f"Metal helper `{fn_name}` shadows shared definition in {shadows}"
                    )
                else:
                    errors.append(
                        f"Shared Metal helper `{fn_name}` defined in multiple files: "
                        f"{sorted(files)}"
                    )
            else:
                errors.append(f"Duplicate Metal function `{fn_name}` across files: {sorted(files)}")
    return errors


def run_checks(
    kernels_root: Path = KERNELS_ROOT,
    shaders_rs: Path = SHADERS_RS,
    registry_rs: Path = REGISTRY_RS,
) -> int:
    errors: list[str] = []
    if not kernels_root.is_dir():
        sys.stderr.write(f"Metal lint error: missing directory {kernels_root}\n")
        return 1
    files = sorted(kernels_root.glob("*.metal"))
    if not files:
        sys.stderr.write(f"Metal lint error: no `.metal` files under {kernels_root}\n")
        return 1

    errors.extend(check_shaders_parity(kernels_root, shaders_rs, registry_rs))
    file_functions: dict[str, list[MetalFunction]] = {}
    for path in files:
        fns, file_errors = check_metal_file(path)
        file_functions[path.name] = fns
        errors.extend(file_errors)
    errors.extend(check_helpers(kernels_root, file_functions))

    if errors:
        for err in errors:
            sys.stderr.write(f"Metal lint error: {err}\n")
        return 1
    total_fns = sum(len(v) for v in file_functions.values())
    print(
        f"Metal lint passed ({len(files)} shader files, {total_fns} functions, parity & hygiene OK)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(run_checks())
