#!/usr/bin/env python3
"""Sync and verify minimal vendored FlashInfer C++ headers for nvcc builds."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPSTREAM_URL = "https://github.com/flashinfer-ai/flashinfer.git"
DEST_ROOT = REPO_ROOT / "crates/backend/cuda-kernels/third_party/flashinfer"
MANIFEST_PATH = DEST_ROOT / "upstream.json"

PINNED_FILES = (
    "LICENSE",
    "include/flashinfer/cp_async.cuh",
    "include/flashinfer/exception.h",
    "include/flashinfer/fastdiv.cuh",
    "include/flashinfer/frag_layout_swizzle.cuh",
    "include/flashinfer/layout.cuh",
    "include/flashinfer/math.cuh",
    "include/flashinfer/mma.cuh",
    "include/flashinfer/page.cuh",
    "include/flashinfer/permuted_smem.cuh",
    "include/flashinfer/pos_enc.cuh",
    "include/flashinfer/utils.cuh",
    "include/flashinfer/vec_dtypes.cuh",
    "include/flashinfer/attention/cascade.cuh",
    "include/flashinfer/attention/decode.cuh",
    "include/flashinfer/attention/default_decode_params.cuh",
    "include/flashinfer/attention/default_prefill_params.cuh",
    "include/flashinfer/attention/mask.cuh",
    "include/flashinfer/attention/prefill.cuh",
    "include/flashinfer/attention/qsa_sparse_paged.cuh",
    "include/flashinfer/attention/state.cuh",
    "include/flashinfer/attention/variant_helper.cuh",
    "include/flashinfer/attention/variants.cuh",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync(rev: str, repo_url: str, dest: Path = DEST_ROOT) -> dict:
    """Clone only the pinned FlashInfer headers at `rev` and record their manifest."""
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
            ["git", "-C", str(checkout), "sparse-checkout", "set", "--no-cone", *PINNED_FILES],
            check=True,
        )
        commit = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()

        for old_dir in ("include",):
            target = dest / old_dir
            if target.exists():
                shutil.rmtree(target)
        license_path = dest / "LICENSE"
        if license_path.exists():
            license_path.unlink()
        dest.mkdir(parents=True, exist_ok=True)

        files: dict[str, str] = {}
        for rel in sorted(PINNED_FILES):
            src = checkout / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing pinned FlashInfer file: {rel}")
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
        (dest / "upstream.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest


def verify(dest: Path = DEST_ROOT) -> dict:
    """Verify vendored FlashInfer headers match `upstream.json` offline."""
    manifest_path = dest / "upstream.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing FlashInfer manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != 1:
        raise ValueError(f"Unsupported FlashInfer manifest schema: {manifest.get('schema')}")
    expected = manifest.get("files")
    if not isinstance(expected, dict) or set(expected) != set(PINNED_FILES):
        raise ValueError("FlashInfer manifest file set differs from pinned list")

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

    return {"verified": len(expected), "rev": manifest["rev"], "commit": manifest["commit"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rev", help="Upstream FlashInfer tag or commit to sync")
    mode.add_argument("--verify", action="store_true", help="Verify vendored headers offline")
    parser.add_argument("--repo", default=DEFAULT_UPSTREAM_URL, help="Upstream FlashInfer URL")
    args = parser.parse_args(argv)

    result = verify() if args.verify else sync(args.rev, args.repo)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
