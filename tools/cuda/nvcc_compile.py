#!/usr/bin/env python3
"""Compile one CUDA kernel translation unit to a fatbin and enforce strict ptxas gates.

Invoked by CMake/Ninja custom commands for every `.cu -> .fatbin` build target:
1. Executes `nvcc` (optionally wrapped in `sccache` / `ccache`) with `-MD -MF` dependency output.
2. Parses `ptxas -v` diagnostics for every `(function, arch)` pair into a JSON report.
3. Fails if any kernel spills registers to local memory above `--allow-spill-bytes` (default: 0).

The device front ends name internal-linkage symbols (anonymous namespaces, static locals) after
the translation unit's path. Left to nvcc that path is absolute, so the same source built in two
checkouts gives different fatbin bytes, and every identity derived from those bytes, such as
tuning records, changes with the checkout. The wrapper names the unit `<target>/<file>` instead.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

COMPILING_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
STACK_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+"
    r"(\d+)\s+bytes\s+spill\s+loads"
)
SPILL_WARN_RE = re.compile(
    r"Registers are spilled to local memory in function '([^']+)',\s+"
    r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
RESOURCE_RE = re.compile(
    r"Used\s+(\d+)\s+registers(?:,\s+used\s+(\d+)\s+barriers)?"
    r"(?:,\s+(\d+)\s+bytes\s+cumulative\s+stack\s+size)?(?:,\s+(\d+)\s+bytes\s+smem)?"
    r"(?:,\s+(\d+)\s+bytes\s+cmem\[0\])?"
)
FP64_WARN_RE = re.compile(r"Program is doing double precision computations\.", re.IGNORECASE)


def parse_ptxas_output(text: str) -> dict:
    """Parse `nvcc -Xptxas=-v` output into structured kernel stats and spill/FP64 lists."""
    entries: list[dict] = []
    warnings: list[str] = []
    fp64_warnings = 0
    current: dict | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if FP64_WARN_RE.search(line):
            fp64_warnings += 1
        comp = COMPILING_RE.search(line)
        if comp:
            current = {
                "function": comp.group(1),
                "arch": comp.group(2),
                "registers": 0,
                "barriers": 0,
                "smem_bytes": 0,
                "cmem_bytes": 0,
                "stack_frame_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
            }
            entries.append(current)
            continue

        spill_warn = SPILL_WARN_RE.search(line)
        if spill_warn:
            warnings.append(line)
            continue

        if current is None:
            continue

        stack_m = STACK_SPILL_RE.search(line)
        if stack_m:
            current["stack_frame_bytes"] = int(stack_m.group(1))
            current["spill_stores_bytes"] = int(stack_m.group(2))
            current["spill_loads_bytes"] = int(stack_m.group(3))
            continue

        res_m = RESOURCE_RE.search(line)
        if res_m:
            current["registers"] = int(res_m.group(1))
            if res_m.group(2) is not None:
                current["barriers"] = int(res_m.group(2))
            if res_m.group(4) is not None:
                current["smem_bytes"] = int(res_m.group(4))
            if res_m.group(5) is not None:
                current["cmem_bytes"] = int(res_m.group(5))

    return {
        "entries": entries,
        "spill_warnings": warnings,
        "fp64_warnings": fp64_warnings,
    }


def check_ptxas_report(parsed: dict, target: str, allow_spill_bytes: int) -> list[str]:
    """Return failure messages for any kernel violating the register-spill gate."""
    failures: list[str] = []
    for entry in parsed["entries"]:
        stores = entry["spill_stores_bytes"]
        loads = entry["spill_loads_bytes"]
        if stores > allow_spill_bytes or loads > allow_spill_bytes:
            failures.append(
                f"{target}: kernel `{entry['function']}` ({entry['arch']}) spilled "
                f"{stores}B stores / {loads}B loads (limit: {allow_spill_bytes}B)"
            )
    if not parsed["entries"] and parsed["spill_warnings"]:
        failures.extend(f"{target}: {warn}" for warn in parsed["spill_warnings"])
    return failures


def reproducible_source_args(target: str, source: Path) -> list[str]:
    """Front-end flags that name the unit by target and file name instead of its absolute path."""
    name = f"--orig_src_path_name={target}/{source.name}"
    return [f"-Xcudafe={name}", f"-Xcicc={name}"]


def run_compile(args: argparse.Namespace, nvcc_args: list[str]) -> int:
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    depfile_path = Path(args.depfile) if args.depfile else None
    if depfile_path is not None:
        depfile_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report) if args.report else None
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = []
    if args.launcher:
        cmd.append(args.launcher)
    cmd.append(args.nvcc)
    if depfile_path is not None:
        cmd.extend(["-MD", "-MF", str(depfile_path), "-MT", str(output_path)])
    cmd.extend(reproducible_source_args(args.target, args.source))
    cmd.extend(nvcc_args)
    cmd.extend([str(args.source), "-o", str(output_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    if proc.returncode != 0:
        sys.stderr.write(f"[nvcc_compile] FAILED compiling `{args.target}` ({args.source}):\n")
        if combined:
            sys.stderr.write(combined + ("\n" if not combined.endswith("\n") else ""))
        return proc.returncode

    parsed = parse_ptxas_output(combined)
    failures = check_ptxas_report(parsed, args.target, args.allow_spill_bytes)
    report = {
        "target": args.target,
        "source": str(args.source),
        "output": str(output_path),
        "allow_spill_bytes": args.allow_spill_bytes,
        "fp64_warnings": parsed["fp64_warnings"],
        "entry_count": len(parsed["entries"]),
        "entries": parsed["entries"],
        "failures": failures,
    }
    if report_path is not None:
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    if failures:
        sys.stderr.write(
            f"[nvcc_compile] FAILED ptxas zero-spill gate for `{args.target}`:\n"
            + "\n".join(f"  - {item}" for item in failures)
            + "\n"
        )
        output_path.unlink(missing_ok=True)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        sep = raw.index("--")
        ours, nvcc_args = raw[:sep], raw[sep + 1 :]
    else:
        ours, nvcc_args = raw, []

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--depfile", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--launcher", default="")
    parser.add_argument("--allow-spill-bytes", type=int, default=0)
    args = parser.parse_args(ours)
    return run_compile(args, nvcc_args)


if __name__ == "__main__":
    sys.exit(main())
