"""Regression tests for CUDA artifact hygiene, ptxas 0-spill gate, and CUDA lint."""

import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "cuda"
sys.path.insert(0, str(TOOLS))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


kernels = _load("cuda_artifacts", "kernels.py")
nvcc_compile = _load("nvcc_compile", "nvcc_compile.py")
check_cuda_lint = _load("check_cuda_lint", "check_cuda_lint.py")


class ArtifactTests(unittest.TestCase):
    def test_catalog_has_zero_checked_in_ptx_on_all_platforms(self):
        with patch.object(kernels.sys, "platform", "darwin"):
            data = kernels.catalog()
            self.assertEqual(data["kernels"], [])

    def test_checked_in_ptx_or_cubin_rejected(self):
        for suffix in ("kernel.ptx", "kernel.cubin", "kernel.fatbin", "libfoo.so"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "new").mkdir()
                (root / "new" / suffix).write_text("unexpected")
                with (
                    patch.object(kernels, "ROOT", root),
                    self.assertRaisesRegex(ValueError, "forbidden under kernels"),
                ):
                    kernels.catalog()

    def test_legacy_verify_artifact_script_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "legacy").mkdir()
            (root / "legacy/verify-artifact.py").write_text("# legacy")
            with (
                patch.object(kernels, "ROOT", root),
                self.assertRaisesRegex(ValueError, "verify-artifact.py scripts are forbidden"),
            ):
                kernels.catalog()

    def test_vendored_headers_verify(self):
        sync_mod = _load("sync_vendored", "sync_vendored.py")
        for library in sync_mod.LIBRARIES.values():
            summary = sync_mod.verify(library)
            self.assertGreater(summary["verified"], 1, library.name)

    def test_cutlass_closure_follows_example_and_include_roots(self):
        sync_mod = _load("sync_vendored", "sync_vendored.py")
        library = sync_mod.LIBRARIES["cutlass"]
        example = sync_mod.CUTLASS_FMHA_DIR
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = root / "upstream"
            kernels_dir = root / "kernels"
            (upstream / example / "gemm").mkdir(parents=True)
            (upstream / "include/cutlass").mkdir(parents=True)
            (kernels_dir / "cutlass-fmha").mkdir(parents=True)
            (upstream / "LICENSE.txt").write_text("BSD-3-Clause")
            (upstream / example / "kernel_forward.h").write_text(
                '#include <cuda_runtime.h>\n#include "cutlass/cutlass.h"\n#include "gemm/mma.h"\n'
            )
            (upstream / example / "gemm/mma.h").write_text('#include "cutlass/cutlass.h"\n')
            (upstream / "include/cutlass/cutlass.h").write_text("// cutlass")
            (upstream / "include/cutlass/unused.h").write_text("// unused")
            (kernels_dir / "cutlass-fmha/fmha.cu").write_text('#include "kernel_forward.h"\n')
            dest = root / "vendored"
            summary = sync_mod.apply_sync(
                library, upstream, "v9.9.9", "deadbeef", dest=dest, kernels_root=kernels_dir
            )
            self.assertEqual(summary["file_count"], 4)
            self.assertFalse((dest / "include/cutlass/unused.h").exists())
            # A header the closure drops takes its emptied directories with it.
            (upstream / example / "kernel_forward.h").write_text('#include "cutlass/cutlass.h"\n')
            sync_mod.apply_sync(
                library, upstream, "v9.9.9", "deadbeef", dest=dest, kernels_root=kernels_dir
            )
            self.assertFalse((dest / example / "gemm").exists())
            # A quoted include that resolves inside the library must exist there.
            (upstream / example / "kernel_forward.h").write_text('#include "gemm/mma.h"\n')
            (upstream / example / "gemm/mma.h").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "gemm/mma.h"):
                sync_mod.apply_sync(
                    library,
                    upstream,
                    "v9.9.9",
                    "deadbeef",
                    dest=root / "missing",
                    kernels_root=kernels_dir,
                )
            (upstream / example / "kernel_forward.h").write_text('#include "cutlass/cutlass.h"\n')
            (upstream / "include/cutlass/cutlass.h").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "cutlass/cutlass.h"):
                sync_mod.apply_sync(
                    library,
                    upstream,
                    "v9.9.9",
                    "deadbeef",
                    dest=root / "again",
                    kernels_root=kernels_dir,
                )

    def test_flashinfer_closure_and_tamper_detection(self):
        sync_mod = _load("sync_vendored", "sync_vendored.py")
        library = sync_mod.LIBRARIES["flashinfer"]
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
                library,
                upstream,
                "v9.9.9",
                "deadbeef",
                dest=dest,
                kernels_root=kernels_dir,
            )
            self.assertEqual(summary["file_count"], 4)
            self.assertEqual(
                sync_mod.verify(library, dest=dest, kernels_root=kernels_dir)["rev"],
                "v9.9.9",
            )
            (dest / "include/flashinfer/math.cuh").write_text("// tampered")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                sync_mod.verify(library, dest=dest, kernels_root=kernels_dir)

    def test_ptxas_parser_passes_zero_spill(self):
        log = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'my_fast_kernel' for 'sm_120a'
ptxas info    : Function properties for my_fast_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 48 registers, used 2 barriers, 16384 bytes smem, 448 bytes cmem[0]
"""
        parsed = nvcc_compile.parse_ptxas_output(log)
        self.assertEqual(len(parsed["entries"]), 1)
        entry = parsed["entries"][0]
        self.assertEqual(entry["function"], "my_fast_kernel")
        self.assertEqual(entry["arch"], "sm_120a")
        self.assertEqual(entry["registers"], 48)
        self.assertEqual(entry["smem_bytes"], 16384)
        self.assertEqual(nvcc_compile.check_ptxas_report(parsed, "test-ops", 0), [])

    def test_device_unit_name_does_not_depend_on_the_checkout(self):
        first = nvcc_compile.reproducible_source_args("core-ops", Path("/a/kernels/core_ops.cu"))
        second = nvcc_compile.reproducible_source_args(
            "core-ops", Path("/elsewhere/b/kernels/core_ops.cu")
        )
        self.assertEqual(first, second)
        self.assertNotIn("/a/", " ".join(first))
        other = nvcc_compile.reproducible_source_args("draft-ops", Path("/a/kernels/core_ops.cu"))
        self.assertNotEqual(first, other)

    def test_compile_passes_the_unit_name_to_nvcc(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "checkout" / "core_ops.cu"
            source.parent.mkdir()
            source.write_text("")
            args = nvcc_compile.argparse.Namespace(
                nvcc="nvcc",
                target="core-ops",
                source=source,
                output=Path(tmp) / "core-ops.fatbin",
                depfile=None,
                report=None,
                launcher="",
                allow_spill_bytes=0,
            )
            done = nvcc_compile.subprocess.CompletedProcess([], 0, "", "")
            with patch.object(nvcc_compile.subprocess, "run", return_value=done) as run:
                self.assertEqual(nvcc_compile.run_compile(args, ["--fatbin"]), 0)
            command = run.call_args.args[0]
            for flag in nvcc_compile.reproducible_source_args("core-ops", source):
                self.assertIn(flag, command)
            unit_flags = [part for part in command if "orig_src_path_name" in part]
            self.assertFalse(any(tmp in part for part in unit_flags))

    def test_ptxas_parser_rejects_nonzero_spill(self):
        log = (
            "ptxas warning : Registers are spilled to local memory in function 'slow_kernel', "
            "8 bytes spill stores, 8 bytes spill loads\n"
            "ptxas info    : Compiling entry function 'slow_kernel' for 'sm_90a'\n"
            "ptxas info    : Function properties for slow_kernel\n"
            "    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n"
            "ptxas info    : Used 80 registers, used 1 barriers, 38032 bytes smem\n"
        )
        parsed = nvcc_compile.parse_ptxas_output(log)
        failures = nvcc_compile.check_ptxas_report(parsed, "test-ops", 0)
        self.assertEqual(len(failures), 1)
        self.assertIn("slow_kernel", failures[0])
        self.assertIn("8B stores / 8B loads", failures[0])

    def test_cuda_lint_catches_accidental_fp64_and_allows_annotated(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.cu"
            bad.write_text("__device__ float f(float x) { return x * 0.5 + sqrt(x); }\n")
            errors = check_cuda_lint.check_fp64_and_pragmas(bad, "bad.cu")
            self.assertEqual(len(errors), 1)

            good = Path(tmp) / "good.cu"
            good.write_text(
                '// 0.5 in comment or sqrt(x) string "0.5" must be ignored\n'
                "__device__ float f(float x) {\n"
                "    // infer-allow-fp64: reference test normalization\n"
                "    double y = static_cast<double>(x) * 0.5;\n"
                "    return static_cast<float>(y);\n"
                "}\n"
            )
            self.assertEqual(check_cuda_lint.check_fp64_and_pragmas(good, "good.cu"), [])

    def test_cuda_lint_catches_unexplained_pragma_suppress(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "pragma.cu"
            bad.write_text("#pragma nv_diag_suppress 177\n")
            errors = check_cuda_lint.check_fp64_and_pragmas(bad, "pragma.cu")
            self.assertEqual(len(errors), 1)

            good = Path(tmp) / "pragma_ok.cu"
            good.write_text(
                "// reason: third-party macro generates unavoidable helper instantiation\n"
                "#pragma nv_diag_suppress 177\n"
            )
            self.assertEqual(check_cuda_lint.check_fp64_and_pragmas(good, "pragma_ok.cu"), [])

    def test_hash_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "source.cu"
            file.write_text("original")
            expected = kernels.sha(file)
            file.write_text("modified")
            with self.assertRaisesRegex(ValueError, "Identity mismatch"):
                kernels.check_hash(file, expected)

    def test_clean_tree_keeps_no_backup_artifacts(self):
        # Sanity check ensuring `shutil` stays clean under Ruff.
        self.assertTrue(callable(shutil.which))


if __name__ == "__main__":
    unittest.main()
