#!/usr/bin/env python3
"""Sync, upgrade, compile-check, and verify vendored third-party CUDA C++ headers.

Each library is a `Library` spec: where its upstream lives, which vendored directories its
includes resolve against, and which of those directories it owns. The header closure starts
from the includes of the library's wrapper `.cu` files under `kernels/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_ROOT = REPO_ROOT / "crates/backend/cuda-kernels/kernels"
THIRD_PARTY_ROOT = REPO_ROOT / "crates/backend/cuda-kernels/third_party"
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.MULTILINE)


@dataclass(frozen=True)
class Library:
    """One vendored header library and the wrappers that pull its closure."""

    name: str
    url: str
    # Wrapper sources under `kernels/` whose includes are the closure roots.
    wrapper_globs: tuple[str, ...]
    # Upstream paths a sparse checkout needs.
    sparse_paths: tuple[str, ...]
    # Vendored directories `#include` targets resolve against, in search order.
    include_dirs: tuple[str, ...]
    # Vendored path prefixes this library owns: their headers are followed and must exist.
    owned: tuple[str, ...]
    license: str
    # Headers kept even if temporarily unreferenced directly by a wrapper.
    extra_roots: tuple[str, ...] = ()
    # Conditionally included headers whose inclusion depends on disabled macros.
    optional: frozenset[str] = frozenset()
    # Quoted include prefixes that name another vendored library or the CUDA Toolkit.
    foreign: tuple[str, ...] = ()

    @property
    def include_roots(self) -> tuple[str, ...]:
        """Include spellings that name this library, such as `cutlass/` for `include/cutlass/`."""
        return tuple(
            prefix.removeprefix(f"{d}/")
            for prefix in self.owned
            for d in self.include_dirs
            if prefix.startswith(f"{d}/") and prefix != f"{d}/"
        )

    @property
    def dest(self) -> Path:
        return THIRD_PARTY_ROOT / self.name

    def wrappers(self, kernels_root: Path) -> list[Path]:
        return sorted({p for glob in self.wrapper_globs for p in kernels_root.glob(glob)})


CUTLASS_FMHA_DIR = "examples/41_fused_multi_head_attention"
LIBRARIES = {
    "flashinfer": Library(
        name="flashinfer",
        url="https://github.com/flashinfer-ai/flashinfer.git",
        wrapper_globs=("flashinfer-*/*.cu",),
        sparse_paths=("LICENSE", "include/flashinfer"),
        include_dirs=("include",),
        owned=("include/flashinfer/",),
        license="LICENSE",
        extra_roots=("include/flashinfer/attention/decode.cuh",),
        optional=frozenset({"include/flashinfer/fp16.h"}),
        foreign=("cute/", "cutlass/"),
    ),
    "flash-attention-3": Library(
        name="flash-attention-3",
        url="https://github.com/sgl-project/sgl-attn.git",
        wrapper_globs=("flash-attention-3/*.cu",),
        sparse_paths=("LICENSE", "hopper"),
        include_dirs=(".",),
        owned=("hopper/",),
        license="LICENSE",
        foreign=("cute/", "cutlass/"),
    ),
    "deepgemm": Library(
        name="deepgemm",
        url="https://github.com/deepseek-ai/DeepGEMM.git",
        wrapper_globs=("deepgemm-sm90a/*.cu",),
        sparse_paths=("LICENSE", "deep_gemm/include"),
        include_dirs=("deep_gemm/include",),
        owned=("deep_gemm/include/deep_gemm/",),
        license="LICENSE",
        foreign=("cute/", "cutlass/"),
    ),
    "cutlass": Library(
        name="cutlass",
        url="https://github.com/NVIDIA/cutlass.git",
        wrapper_globs=(
            "cutlass-*/*.cu",
            "flashinfer-fa3/cutlass_subset.cuh",
            "flash-attention-3/cutlass_subset.cuh",
            "deepgemm-sm90a/cutlass_subset.cuh",
        ),
        sparse_paths=("LICENSE.txt", "include/cutlass", "include/cute", CUTLASS_FMHA_DIR),
        include_dirs=("include", CUTLASS_FMHA_DIR),
        owned=("include/cutlass/", "include/cute/", f"{CUTLASS_FMHA_DIR}/"),
        license="LICENSE.txt",
        foreign=("cuda",),
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_include(library: Library, root: Path, parent: str | None, kind: str, target: str):
    """The vendored path `target` names when included from `parent`, or `None` outside the library.

    A quoted include searches the including header's directory first, then the include
    directories. Raises `FileNotFoundError` when a target the library must provide is absent:
    one spelled from an owned include root (`flashinfer/...`), or a quoted include any of whose
    search locations lies inside the library (a header beside its includer, an example header).
    """
    candidates = []
    if kind == '"' and parent is not None:
        candidates.append(posixpath.normpath(posixpath.join(parent, target)))
    candidates.extend(posixpath.normpath(f"{d}/{target}") for d in library.include_dirs)
    owned = [c for c in candidates if c.startswith(library.owned)]
    for candidate in owned:
        if (root / candidate).is_file():
            return candidate
    if library.foreign and target.startswith(library.foreign):
        return None
    required = target.startswith(library.include_roots) or (kind == '"' and bool(owned))
    if required and not any(c in library.optional for c in owned):
        raise FileNotFoundError(
            f"{parent or 'wrapper'} includes missing {library.name} header `{target}`"
        )
    return None


def wrapper_include_roots(
    library: Library, root: Path, kernels_root: Path = KERNELS_ROOT
) -> list[str]:
    """Collect the vendored headers the library's wrappers include, resolved against `root`."""
    roots = set(library.extra_roots)
    if kernels_root.is_dir():
        for cu_path in library.wrappers(kernels_root):
            text = cu_path.read_text(errors="ignore")
            for kind, target in INCLUDE_RE.findall(text):
                if kind == '"' and (
                    (cu_path.parent / target).is_file() or (kernels_root / target).is_file()
                ):
                    continue
                resolved = resolve_include(library, root, None, kind, target)
                if resolved is not None:
                    roots.add(resolved)
    return sorted(roots)


def resolve_header_closure(library: Library, root: Path, roots: Iterable[str]) -> list[str]:
    """Compute the transitive header closure from `roots` inside `root`."""
    visited: set[str] = set()
    queue: deque[str] = deque(posixpath.normpath(r) for r in roots)
    while queue:
        rel = queue.popleft()
        if rel in visited:
            continue
        header_path = root / rel
        if not header_path.is_file():
            if rel in library.optional:
                continue
            raise FileNotFoundError(f"Missing {library.name} header during closure scan: {rel}")
        visited.add(rel)
        text = header_path.read_text(errors="ignore")
        parent = posixpath.dirname(rel)
        for kind, target in INCLUDE_RE.findall(text):
            resolved = resolve_include(library, root, parent, kind, target)
            if resolved is not None and resolved not in visited:
                queue.append(resolved)
    closure = sorted(visited)
    if (root / library.license).is_file():
        return [library.license, *closure]
    return closure


def apply_sync(
    library: Library,
    source_root: Path,
    rev: str,
    commit: str,
    dest: Path | None = None,
    kernels_root: Path = KERNELS_ROOT,
) -> dict:
    """Copy the resolved header closure from `source_root` into `dest` and write `upstream.json`."""
    dest = library.dest if dest is None else dest
    previous_files: dict[str, str] = {}
    manifest_path = dest / "upstream.json"
    if manifest_path.is_file():
        previous_files = json.loads(manifest_path.read_text()).get("files", {})

    roots = wrapper_include_roots(library, source_root, kernels_root)
    closure = resolve_header_closure(library, source_root, roots)

    for rel in previous_files:
        stale = dest / rel
        if stale.is_file():
            stale.unlink()
    dest.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for rel in sorted(closure):
        src = source_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing {library.name} file: {rel}")
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        files[rel] = sha256_file(dst)
    # Deepest first, so a directory emptied by pruning its children is pruned in turn.
    for directory in sorted((p for p in dest.rglob("*") if p.is_dir()), reverse=True):
        _prune_empty(directory, dest)

    manifest = {
        "schema": 1,
        "repo": library.url,
        "rev": rev,
        "commit": commit,
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    added = sorted(set(files) - set(previous_files))
    removed = sorted(set(previous_files) - set(files))
    updated = sorted(k for k in set(files) & set(previous_files) if files[k] != previous_files[k])
    return {
        "library": library.name,
        "rev": rev,
        "commit": commit,
        "file_count": len(files),
        "added": len(added),
        "removed": len(removed),
        "updated": len(updated),
    }


def _prune_empty(directory: Path, dest: Path) -> None:
    while directory != dest and directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()
        directory = directory.parent


def sync(library: Library, rev: str, from_local: Path | None = None) -> dict:
    """Sync headers from a `from_local` checkout or the upstream tag/commit `rev`."""
    if from_local is not None:
        source_root = from_local.resolve()
        commit = rev
        if (source_root / ".git").exists():
            commit = subprocess.check_output(
                ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
            ).strip()
        return apply_sync(library, source_root, rev, commit)

    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp) / library.name
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                library.url,
                str(checkout),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "sparse-checkout",
                "set",
                "--no-cone",
                *library.sparse_paths,
            ],
            check=True,
        )
        # A fetch, unlike `clone --branch`, also takes a commit no upstream tag names.
        for command in (["fetch", "--depth", "1", "origin", rev], ["checkout", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(checkout), *command], check=True)
        commit = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        return apply_sync(library, checkout, rev, commit)


def check_latest(library: Library) -> dict:
    """Query the latest upstream `v*` release tag and compare with the pinned manifest."""
    raw = subprocess.check_output(
        ["git", "ls-remote", "--tags", "--sort=-v:refname", library.url, "refs/tags/v*"],
        text=True,
    )
    tags = []
    for line in raw.splitlines():
        if "\trefs/tags/" not in line:
            continue
        ref = line.split("\trefs/tags/", 1)[1]
        if ref.endswith("^{}") or any(suffix in ref for suffix in ("rc", "alpha", "beta", "dev")):
            continue
        tags.append(ref)
    latest = tags[0] if tags else None
    current = None
    manifest_path = library.dest / "upstream.json"
    if manifest_path.is_file():
        current = json.loads(manifest_path.read_text()).get("rev")
    return {
        "library": library.name,
        "current": current,
        "latest": latest,
        "up_to_date": current == latest,
    }


def find_nvcc() -> Path:
    """Locate `nvcc` across explicit env overrides, `PATH`, and standard CUDA install roots."""
    candidates: list[Path] = []
    if explicit := os.environ.get("CUDA_NVCC"):
        candidates.append(Path(explicit))
    candidates.extend(
        Path(root) / "bin" / "nvcc"
        for var in ("CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH")
        if (root := os.environ.get(var))
    )
    if path_nvcc := shutil.which("nvcc"):
        candidates.append(Path(path_nvcc))
    candidates.extend([Path("/opt/cuda/bin/nvcc"), Path("/usr/local/cuda/bin/nvcc")])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Unable to locate `nvcc` for --compile-check")


def compile_check(library: Library, kernels_root: Path = KERNELS_ROOT) -> list[str]:
    """Smoke-compile the library's `.cu` wrappers against its vendored headers with local `nvcc`."""
    nvcc = find_nvcc()
    includes = [arg for d in library.include_dirs for arg in ("-I", str(library.dest / d))]
    wrappers = [p for p in library.wrappers(kernels_root) if p.suffix == ".cu"]
    if not wrappers:
        raise FileNotFoundError(f"no {library.name} wrapper matches {library.wrapper_globs}")
    compiled: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for cu_path in wrappers:
            out_fatbin = Path(tmp) / f"{cu_path.stem}.fatbin"
            subprocess.run(
                [
                    str(nvcc),
                    "-O3",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",
                    "--fatbin",
                    "-I",
                    str(cu_path.parent),
                    *includes,
                    "-gencode",
                    "arch=compute_80,code=compute_80",
                    str(cu_path),
                    "-o",
                    str(out_fatbin),
                ],
                check=True,
            )
            compiled.append(cu_path.name)
    return compiled


def verify(library: Library, dest: Path | None = None, kernels_root: Path = KERNELS_ROOT) -> dict:
    """Verify vendored headers offline against `upstream.json` and the wrapper roots."""
    dest = library.dest if dest is None else dest
    manifest_path = dest / "upstream.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing {library.name} manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != 1:
        raise ValueError(f"Unsupported {library.name} manifest schema: {manifest.get('schema')}")
    expected = manifest.get("files")
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"{library.name} manifest `files` must be a non-empty mapping")

    actual = {
        p.relative_to(dest).as_posix()
        for p in dest.rglob("*")
        if p.is_file() and p.name != "upstream.json"
    }
    if actual != set(expected):
        raise ValueError(
            f"{library.name} vendored files differ from manifest: "
            f"extra={sorted(actual - set(expected))}, missing={sorted(set(expected) - actual)}"
        )

    for rel, digest in sorted(expected.items()):
        got = sha256_file(dest / rel)
        if got != digest:
            raise ValueError(f"SHA256 mismatch for {rel}: expected {digest}, got {got}")

    roots = wrapper_include_roots(library, dest, kernels_root)
    missing_roots = [r for r in roots if r not in expected]
    if missing_roots:
        raise ValueError(f"{library.name} wrapper roots missing from manifest: {missing_roots}")
    closure = set(resolve_header_closure(library, dest, roots))
    unused = sorted(set(expected) - closure)
    if unused:
        raise ValueError(f"{library.name} vendors headers no wrapper reaches: {unused}")

    return {
        "library": library.name,
        "verified": len(expected),
        "rev": manifest["rev"],
        "commit": manifest["commit"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library", choices=sorted(LIBRARIES), help="Library to act on (default: all for --verify)"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rev", help="Upstream tag or commit to sync")
    mode.add_argument("--from-local", type=Path, help="Sync from a local checkout")
    mode.add_argument("--verify", action="store_true", help="Verify vendored headers offline")
    mode.add_argument("--check-latest", action="store_true", help="Query the latest upstream tag")
    parser.add_argument("--label", help="Version label to record with --from-local")
    parser.add_argument(
        "--compile-check",
        action="store_true",
        help="Smoke-compile the wrappers via local `nvcc`",
    )
    args = parser.parse_args(argv)

    if args.library is None and not (args.verify or args.check_latest):
        parser.error("--library is required to sync")
    libraries = [LIBRARIES[args.library]] if args.library else list(LIBRARIES.values())
    results = []
    for library in libraries:
        if args.check_latest:
            result = check_latest(library)
        elif args.verify:
            result = verify(library)
        elif args.from_local is not None:
            result = sync(library, args.label or "local", from_local=args.from_local)
        else:
            result = sync(library, args.rev)
        if args.compile_check and not args.check_latest:
            result["compile_checked"] = compile_check(library)
        results.append(result)

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
