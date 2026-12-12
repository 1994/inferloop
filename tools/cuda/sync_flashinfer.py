#!/usr/bin/env python3
"""Sync, upgrade, compile-check, and verify vendored FlashInfer C++ headers."""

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
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPSTREAM_URL = "https://github.com/flashinfer-ai/flashinfer.git"
KERNELS_ROOT = REPO_ROOT / "crates/backend/cuda-kernels/kernels"
DEST_ROOT = REPO_ROOT / "crates/backend/cuda-kernels/third_party/flashinfer"
MANIFEST_PATH = DEST_ROOT / "upstream.json"

# Headers kept in the vendored snapshot even if temporarily unreferenced directly by a wrapper.
EXTRA_ROOT_HEADERS = ("include/flashinfer/attention/decode.cuh",)
# Conditionally included headers (`#ifdef`) whose upstream inclusion depends on disabled macros.
OPTIONAL_HEADERS = frozenset({"include/flashinfer/fp16.h"})
WRAPPER_GLOB = "flashinfer-*/*.cu"
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.MULTILINE)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wrapper_include_roots(kernels_root: Path = KERNELS_ROOT) -> list[str]:
    """Collect root `include/flashinfer/...` paths required by all FlashInfer `.cu` wrappers."""
    roots = set(EXTRA_ROOT_HEADERS)
    if kernels_root.is_dir():
        for cu_path in sorted(kernels_root.glob(WRAPPER_GLOB)):
            text = cu_path.read_text(errors="ignore")
            for _kind, target in INCLUDE_RE.findall(text):
                if target.startswith("flashinfer/"):
                    roots.add(posixpath.normpath(f"include/{target}"))
    return sorted(roots)


def resolve_header_closure(source_root: Path, roots: Iterable[str]) -> list[str]:
    """Compute transitive FlashInfer header closure from `roots` inside `source_root`."""
    visited: set[str] = set()
    queue: deque[str] = deque(posixpath.normpath(r) for r in roots)
    while queue:
        rel = queue.popleft()
        if rel in visited:
            continue
        header_path = source_root / rel
        if not header_path.is_file():
            if rel in OPTIONAL_HEADERS:
                continue
            raise FileNotFoundError(f"Missing FlashInfer header during closure scan: {rel}")
        visited.add(rel)
        text = header_path.read_text(errors="ignore")
        parent = posixpath.dirname(rel)
        for kind, target in INCLUDE_RE.findall(text):
            if target.startswith("flashinfer/"):
                cand = posixpath.normpath(f"include/{target}")
            elif kind == '"':
                cand = posixpath.normpath(posixpath.join(parent, target))
            else:
                continue
            if not cand.startswith("include/flashinfer/"):
                continue
            if (source_root / cand).is_file():
                if cand not in visited:
                    queue.append(cand)
            elif cand not in OPTIONAL_HEADERS:
                raise FileNotFoundError(f"{rel} includes missing FlashInfer header `{cand}`")
    closure = sorted(visited)
    license_rel = "LICENSE"
    if (source_root / license_rel).is_file():
        return [license_rel, *closure]
    return closure


def apply_sync(
    source_root: Path,
    rev: str,
    commit: str,
    repo_url: str,
    dest: Path = DEST_ROOT,
    kernels_root: Path = KERNELS_ROOT,
) -> dict:
    """Copy the resolved header closure from `source_root` into `dest` and write `upstream.json`."""
    previous_files: dict[str, str] = {}
    manifest_path = dest / "upstream.json"
    if manifest_path.is_file():
        previous_files = json.loads(manifest_path.read_text()).get("files", {})

    roots = wrapper_include_roots(kernels_root)
    closure = resolve_header_closure(source_root, roots)

    include_dir = dest / "include"
    if include_dir.exists():
        shutil.rmtree(include_dir)
    license_path = dest / "LICENSE"
    if license_path.exists():
        license_path.unlink()
    dest.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for rel in sorted(closure):
        src = source_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing FlashInfer file: {rel}")
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        files[rel] = sha256_file(dst)

    manifest = {
        "schema": 1,
        "repo": repo_url,
        "rev": rev,
        "commit": commit,
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    added = sorted(set(files) - set(previous_files))
    removed = sorted(set(previous_files) - set(files))
    updated = sorted(k for k in set(files) & set(previous_files) if files[k] != previous_files[k])
    return {
        "rev": rev,
        "commit": commit,
        "file_count": len(files),
        "added": len(added),
        "removed": len(removed),
        "updated": len(updated),
    }


def sync(
    rev: str,
    repo_url: str,
    dest: Path = DEST_ROOT,
    from_local: Path | None = None,
    kernels_root: Path = KERNELS_ROOT,
) -> dict:
    """Sync FlashInfer headers from `from_local` checkout or upstream `repo_url` tag/commit."""
    if from_local is not None:
        source_root = from_local.resolve()
        commit = rev
        if (source_root / ".git").exists():
            commit = subprocess.check_output(
                ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
            ).strip()
        return apply_sync(source_root, rev, commit, repo_url, dest=dest, kernels_root=kernels_root)

    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp) / "flashinfer"
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "--branch",
                rev,
                repo_url,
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
                "LICENSE",
                "include/flashinfer",
            ],
            check=True,
        )
        commit = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        return apply_sync(checkout, rev, commit, repo_url, dest=dest, kernels_root=kernels_root)


def check_latest(repo_url: str, dest: Path = DEST_ROOT) -> dict:
    """Query latest upstream `v*` release tag and compare with the pinned manifest."""
    raw = subprocess.check_output(
        ["git", "ls-remote", "--tags", "--sort=-v:refname", repo_url, "refs/tags/v*"],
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
    manifest_path = dest / "upstream.json"
    if manifest_path.is_file():
        current = json.loads(manifest_path.read_text()).get("rev")
    return {"current": current, "latest": latest, "up_to_date": current == latest}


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


def compile_check(kernels_root: Path = KERNELS_ROOT, dest: Path = DEST_ROOT) -> list[str]:
    """Smoke-compile FlashInfer `.cu` wrappers against `dest/include` using local `nvcc`."""
    nvcc = find_nvcc()
    include_dir = dest / "include"
    compiled: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for cu_path in sorted(kernels_root.glob(WRAPPER_GLOB)):
            out_fatbin = Path(tmp) / f"{cu_path.stem}.fatbin"
            subprocess.run(
                [
                    str(nvcc),
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "--fatbin",
                    "-I",
                    str(include_dir),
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


def verify(dest: Path = DEST_ROOT, kernels_root: Path = KERNELS_ROOT) -> dict:
    """Verify vendored FlashInfer headers offline against `upstream.json` and wrapper roots."""
    manifest_path = dest / "upstream.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing FlashInfer manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != 1:
        raise ValueError(f"Unsupported FlashInfer manifest schema: {manifest.get('schema')}")
    expected = manifest.get("files")
    if not isinstance(expected, dict) or not expected:
        raise ValueError("FlashInfer manifest `files` must be a non-empty mapping")

    actual = {
        p.relative_to(dest).as_posix()
        for p in dest.rglob("*")
        if p.is_file() and p.name != "upstream.json"
    }
    if actual != set(expected):
        raise ValueError(
            f"FlashInfer vendored files differ from manifest: "
            f"extra={sorted(actual - set(expected))}, missing={sorted(set(expected) - actual)}"
        )

    for rel, digest in sorted(expected.items()):
        got = sha256_file(dest / rel)
        if got != digest:
            raise ValueError(f"SHA256 mismatch for {rel}: expected {digest}, got {got}")

    # Verify all wrapper root headers and non-optional transitive headers are present.
    roots = wrapper_include_roots(kernels_root)
    missing_roots = [r for r in roots if r not in expected]
    if missing_roots:
        raise ValueError(f"FlashInfer wrapper roots missing from manifest: {missing_roots}")
    resolve_header_closure(dest, roots)

    return {"verified": len(expected), "rev": manifest["rev"], "commit": manifest["commit"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rev", help="Upstream FlashInfer tag or commit to sync")
    mode.add_argument("--from-local", type=Path, help="Sync from a local FlashInfer checkout")
    mode.add_argument("--verify", action="store_true", help="Verify vendored headers offline")
    mode.add_argument("--check-latest", action="store_true", help="Query latest upstream tag")
    parser.add_argument("--repo", default=DEFAULT_UPSTREAM_URL, help="Upstream FlashInfer URL")
    parser.add_argument("--label", help="Version label to record with --from-local")
    parser.add_argument(
        "--compile-check",
        action="store_true",
        help="Smoke-compile FlashInfer `.cu` wrappers via local `nvcc`",
    )
    args = parser.parse_args(argv)

    if args.check_latest:
        result = check_latest(args.repo)
    elif args.verify:
        result = verify()
    elif args.from_local is not None:
        result = sync(args.label or "local", args.repo, from_local=args.from_local)
    else:
        result = sync(args.rev, args.repo)

    if args.compile_check and not args.check_latest:
        result["compile_checked"] = compile_check()

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
