#!/usr/bin/env python3
"""One offline entry point for embedded CUDA artifacts; never executes device code."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "crates/backend/cuda-kernels/kernels"
CATALOG = Path(__file__).with_name("kernels.json")
# Portable PTX kernels must stay loadable under the CUDA 13.2 minimum toolkit/driver (PTX 9.2).
MAX_PORTABLE_PTX_VERSION = (9, 2)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalog():
    data = json.loads(CATALOG.read_text())
    require(data["schema"] == 1, "Unsupported kernel catalog schema")
    entries = data["kernels"]
    names = [e["name"] for e in entries]
    require(len(names) == len(set(names)), "Duplicate kernel registration")
    discovered = {p.parent.name for p in ROOT.glob("*/verify-artifact.py")}
    require(not discovered, "Legacy frozen artifact verify-artifact.py scripts are forbidden")
    require(not set(ROOT.rglob("*.ptx")), "Checked-in PTX artifacts are forbidden under kernels/")
    require(
        not set(ROOT.rglob("*.cubin")), "Checked-in cubin artifacts are forbidden under kernels/"
    )
    require(
        not set(ROOT.rglob("*.fatbin")), "Checked-in fatbin artifacts are forbidden under kernels/"
    )
    require(not set(ROOT.rglob("*.so")), "Checked-in .so artifacts are forbidden under kernels/")
    require(set(names) == discovered, "Kernel catalog and artifact directories differ")
    for entry in data["sidecar"]["kernels"]:
        require((REPO / entry["source"]).is_file(), f"Missing sidecar source: {entry['name']}")
    return data


def includes(entry):
    """Repository-relative path and digest of each header the entry's source includes."""
    return {path: sha(REPO / path) for path in entry.get("includes", [])}


def check_hash(path, expected):
    require(sha(path) == expected, f"Identity mismatch: {path}")


def verify(entry, generated=None):
    directory = ROOT / entry["name"]
    provenance = (
        json.loads((directory / "provenance.json").read_text())
        if (directory / "provenance.json").exists()
        else {}
    )
    ptx = directory / entry["ptx"]
    source = directory / entry["source"]
    verified_files = set()
    if "source_sha256" in provenance:
        check_hash(source, provenance["source_sha256"])
        check_hash(ptx, provenance["ptx_sha256"])
        verified_files.update((source, ptx))
    require({source, ptx} <= verified_files, "Missing source/PTX identity in provenance")
    # Headers a source includes are inputs too: the PTX must be regenerated when one changes.
    require(
        provenance.get("include_sha256", {}) == includes(entry),
        "Included header identity differs; regenerate the PTX",
    )
    require(
        entry["target"] != "sm_120",
        f"PTX kernel {entry['name']} targets sm_120; compile for the lowest required "
        "compute capability (sm_75/sm_80/sm_90) instead",
    )
    text = ptx.read_text()
    require(
        re.search(r"\.target\s+" + re.escape(entry["target"]) + r"\b", text),
        "Unexpected PTX target",
    )
    version_match = re.search(r"^\.version\s+(\d+)\.(\d+)\b", text, re.M)
    require(version_match is not None, "Missing PTX ISA version directive")
    ptx_version = (int(version_match.group(1)), int(version_match.group(2)))
    require(
        ptx_version <= MAX_PORTABLE_PTX_VERSION,
        f"PTX kernel {entry['name']} emits .version {ptx_version[0]}.{ptx_version[1]}; "
        "portable kernels must target PTX 9.2 or lower (CUDA 13.2+) for driver portability",
    )
    symbols = re.findall(r"\.visible\s+\.entry\s+(\w+)\(", text)
    require(sorted(symbols) == sorted(entry["symbols"]), "Unexpected PTX entry points")
    for symbol in entry["symbols"]:
        require(source.read_text().count(symbol + "(") == 1, "Unexpected device source entry")
    if "arguments" in provenance:
        require(provenance["arguments"] == entry["arguments"], "Compile contract differs")
    if generated is not None:
        require(ptx.read_bytes() == generated.read_bytes(), "Regenerated PTX is not byte-identical")
    return {
        "kernel": entry["name"],
        "ptx_sha256": sha(ptx),
        "regenerated": generated is not None,
        "abi": "not-applicable",
    }


def run(command, cwd, log, env=None):
    command = list(map(str, command))
    environment = {
        **(os.environ if env is None else env),
        "PYTHONOPTIMIZE": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MAX_JOBS": "1",
        "NVCC_THREADS": "1",
    }
    receipt = {"argv": command, "cwd": str(cwd)}
    log.with_suffix(".command.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with log.open("w") as output:
        result = subprocess.run(
            command, cwd=cwd, env=environment, stdout=output, stderr=subprocess.STDOUT
        )
    receipt["returncode"] = result.returncode
    log.with_suffix(".command.json").write_text(json.dumps(receipt, indent=2) + "\n")
    require(result.returncode == 0, f"Command failed ({result.returncode}); see {log}")


def rebuild(entry, args, version):
    verify(entry)
    directory = ROOT / entry["name"]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    record = {
        "inputs": {
            str(p.relative_to(REPO)): sha(p)
            for p in [
                CATALOG,
                Path(__file__),
                directory / entry["source"],
                *[REPO / path for path in entry.get("includes", [])],
                *[p for p in (directory / "provenance.json",) if p.exists()],
            ]
        },
        "kernel": entry["name"],
        "scope": entry["rebuild_scope"],
        "completed": False,
        "GPU_execution": False,
    }
    try:
        nvcc = args.cuda_root.resolve() / "bin/nvcc"
        compiler = subprocess.check_output([str(nvcc), "--version"], text=True)
        require(
            re.search(r"V" + re.escape(version) + r"(?:\s|$)", compiler),
            f"Expected nvcc {version}",
        )
        record["compiler"] = compiler
        generated = out / entry["ptx"]
        command = [
            nvcc,
            *entry["arguments"],
            source_path := directory / entry["source"],
            "-o",
            generated,
        ]
        record["source_sha256"] = sha(source_path)
        record["include_sha256"] = includes(entry)
        run(command, directory, out / "build.log")
        record["verification"] = verify(entry, generated)
        record["completed"] = True
    except Exception as error:
        record["error"] = str(error)
        raise
    finally:
        record["commands"] = [json.loads(p.read_text()) for p in sorted(out.glob("*.command.json"))]
        (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "verify", "rebuild"])
    parser.add_argument(
        "--kernel", action="append", help="Registered name; repeat to select several"
    )
    parser.add_argument("--generated", type=Path, help="Compare one freshly generated PTX")
    parser.add_argument(
        "--output", type=Path, help="New rebuild directory; never overwrites a receipt"
    )
    parser.add_argument(
        "--cuda-root", type=Path, default=Path(os.environ.get("CUDA_TOOLKIT_PATH", "/opt/cuda"))
    )
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--quack", type=Path)
    parser.add_argument("--tvm-ffi", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--sdk-site", type=Path)
    args = parser.parse_args()
    data = catalog()
    selected = data["kernels"]
    if args.kernel:
        require(set(args.kernel) <= {e["name"] for e in selected}, "Unknown kernel")
        selected = [e for e in selected if e["name"] in args.kernel]
    if args.generated:
        require(
            args.action == "verify" and len(selected) == 1,
            "--generated needs verify and one kernel",
        )
    if args.action == "rebuild":
        require(
            len(selected) == 1 and args.output is not None,
            "Rebuild needs one --kernel and --output",
        )
        version = selected[0].get("nvcc_version", data["nvcc_version"])
        print(json.dumps(rebuild(selected[0], args, version)))
    elif args.action == "verify":
        results = [verify(e, args.generated) for e in selected]
        print(json.dumps({"verified": len(results), "results": results}, indent=2))
    else:
        print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
