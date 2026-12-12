"""Regression tests for integrity failures and portable artifact verification."""

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "cuda"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location("cuda_artifacts", TOOLS / "kernels.py")
kernels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernels)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.entries = {e["name"]: e for e in kernels.catalog()["kernels"]}

    def test_all_frozen_ptx_and_sources_verify_without_cuda(self):
        # On macOS the portable hash/target gate still checks the AOT bundles.
        with patch.object(kernels.sys, "platform", "darwin"):
            for entry in self.entries.values():
                self.assertFalse(kernels.verify(entry)["regenerated"])

    def test_nvcc_output_must_be_byte_identical(self):
        entry = self.entries["image-preprocess-portable"]
        with tempfile.TemporaryDirectory() as tmp:
            generated = Path(tmp) / "kernel.ptx"
            generated.write_bytes(
                (kernels.ROOT / entry["name"] / entry["ptx"]).read_bytes() + b"\n"
            )
            with self.assertRaisesRegex(ValueError, "byte-identical"):
                kernels.verify(entry, generated)

    def test_changed_included_header_rejected(self):
        entry = {
            **self.entries["image-preprocess-portable"],
            "includes": ["crates/backend/kernel-api/include/infer_math.h"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "crates/backend/kernel-api/include/infer_math.h"
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_bytes(
                (kernels.REPO / "crates/backend/kernel-api/include/infer_math.h").read_bytes()
                + b"\n"
            )
            with (
                patch.object(kernels, "REPO", Path(tmp)),
                self.assertRaisesRegex(ValueError, "regenerate the PTX"),
            ):
                kernels.verify(entry)

    def test_unregistered_ptx_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "new").mkdir()
            (root / "new/kernel.ptx").write_text("unexpected")
            with (
                patch.object(kernels, "ROOT", root),
                self.assertRaisesRegex(ValueError, "directories differ"),
            ):
                kernels.catalog()

    def test_missing_registration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "kernels.json"
            data = json.loads(kernels.CATALOG.read_text())
            data["kernels"].pop()
            catalog.write_text(json.dumps(data))
            with (
                patch.object(kernels, "CATALOG", catalog),
                self.assertRaisesRegex(ValueError, "directories differ"),
            ):
                kernels.catalog()

    def test_missing_provenance_cannot_bypass_source_and_ptx_identity(self):
        entry = self.entries["image-preprocess-portable"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / entry["name"]
            shutil.copytree(kernels.ROOT / entry["name"], directory)
            (directory / "provenance.json").unlink()
            with (
                patch.object(kernels, "ROOT", root),
                self.assertRaisesRegex(ValueError, "Missing source/PTX identity"),
            ):
                kernels.verify(entry)

    def test_flashinfer_vendored_headers_verify(self):
        sync_spec = importlib.util.spec_from_file_location(
            "sync_flashinfer", TOOLS / "sync_flashinfer.py"
        )
        sync_mod = importlib.util.module_from_spec(sync_spec)
        sync_spec.loader.exec_module(sync_mod)
        summary = sync_mod.verify()
        self.assertGreaterEqual(summary["verified"], 20)

    def test_flashinfer_closure_and_tamper_detection(self):
        sync_spec = importlib.util.spec_from_file_location(
            "sync_flashinfer", TOOLS / "sync_flashinfer.py"
        )
        sync_mod = importlib.util.module_from_spec(sync_spec)
        sync_spec.loader.exec_module(sync_mod)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = root / "upstream"
            dest = root / "vendored"
            kernels_dir = root / "kernels"
            (upstream / "include/flashinfer/attention").mkdir(parents=True)
            (kernels_dir / "flashinfer-prefill").mkdir(parents=True)
            (upstream / "LICENSE").write_text("Apache-2.0")
            (upstream / "include/flashinfer/attention/decode.cuh").write_text("// decode")
            (upstream / "include/flashinfer/attention/prefill.cuh").write_text(
                '#include <cuda_runtime.h>\n#include "../math.cuh"\n'
            )
            (upstream / "include/flashinfer/math.cuh").write_text("// math")
            (kernels_dir / "flashinfer-prefill/test.cu").write_text(
                "#include <flashinfer/attention/prefill.cuh>\n"
            )
            summary = sync_mod.apply_sync(
                upstream,
                "v9.9.9",
                "deadbeef",
                sync_mod.DEFAULT_UPSTREAM_URL,
                dest=dest,
                kernels_root=kernels_dir,
            )
            self.assertEqual(summary["file_count"], 4)
            self.assertEqual(
                sync_mod.verify(dest=dest, kernels_root=kernels_dir)["rev"],
                "v9.9.9",
            )
            (dest / "include/flashinfer/math.cuh").write_text("// tampered")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                sync_mod.verify(dest=dest, kernels_root=kernels_dir)

    def test_hash_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "source.cu"
            file.write_text("original")
            expected = kernels.sha(file)
            file.write_text("modified")
            with self.assertRaisesRegex(ValueError, "Identity mismatch"):
                kernels.check_hash(file, expected)

    def test_failed_rebuild_keeps_failure_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "build"
            args = type(
                "Args",
                (),
                {
                    "output": out,
                    "cuda_root": Path(tmp) / "missing-cuda",
                    "upstream": None,
                    "sdk_site": None,
                },
            )()
            with self.assertRaises(FileNotFoundError):
                kernels.rebuild(self.entries["image-preprocess-portable"], args, "11.8.89")
            result = json.loads((out / "result.json").read_text())
            self.assertFalse(result["completed"])
            self.assertFalse(result["GPU_execution"])
            self.assertTrue(result["error"])
            with self.assertRaises(FileExistsError):
                kernels.rebuild(self.entries["image-preprocess-portable"], args, "11.8.89")

    def test_new_sm120_ptx_target_rejected(self):
        entry = {**self.entries["image-preprocess-portable"], "target": "sm_120"}
        with self.assertRaisesRegex(ValueError, "targets sm_120"):
            kernels.verify(entry)

    def test_excessive_ptx_version_rejected(self):
        entry = self.entries["image-preprocess-portable"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / entry["name"]
            shutil.copytree(kernels.ROOT / entry["name"], directory)
            shutil.copytree(kernels.ROOT / "image-preprocess", root / "image-preprocess")
            ptx_path = directory / entry["ptx"]
            ptx_text = kernels.re.sub(
                r"^\.version\s+\d+\.\d+\b",
                ".version 9.5",
                ptx_path.read_text(),
                count=1,
                flags=kernels.re.M,
            )
            ptx_path.write_text(ptx_text)
            provenance = json.loads((directory / "provenance.json").read_text())
            provenance["ptx_sha256"] = kernels.sha(ptx_path)
            (directory / "provenance.json").write_text(json.dumps(provenance))
            with (
                patch.object(kernels, "ROOT", root),
                self.assertRaisesRegex(ValueError, "PTX 9.2 or lower"),
            ):
                kernels.verify(entry)


if __name__ == "__main__":
    unittest.main()
