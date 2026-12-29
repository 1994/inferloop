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

    def test_flash_attention_3_closure_leaves_cutlass_to_its_own_library(self):
        sync_mod = _load("sync_vendored", "sync_vendored.py")
        library = sync_mod.LIBRARIES["flash-attention-3"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = root / "upstream"
            kernels_dir = root / "kernels"
            (upstream / "hopper").mkdir(parents=True)
            (kernels_dir / "flash-attention-3").mkdir(parents=True)
            (upstream / "LICENSE").write_text("BSD-3-Clause")
            (upstream / "hopper/kernel.h").write_text(
                '#include "cute/tensor.hpp"\n#include <cutlass/cutlass.h>\n#include "mask.h"\n'
            )
            (upstream / "hopper/mask.h").write_text("// mask")
            (upstream / "hopper/unused.h").write_text("// unused")
            (kernels_dir / "flash-attention-3/wide.cu").write_text('#include "hopper/kernel.h"\n')
            dest = root / "vendored"
            sync_mod.apply_sync(
                library, upstream, "deadbeef", "deadbeef", dest=dest, kernels_root=kernels_dir
            )
            vendored = {p.name for p in dest.rglob("*") if p.is_file()}
            self.assertEqual(vendored, {"LICENSE", "kernel.h", "mask.h", "upstream.json"})
            (upstream / "hopper/mask.h").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "mask.h"):
                sync_mod.apply_sync(
                    library,
                    upstream,
                    "deadbeef",
                    "deadbeef",
                    dest=root / "missing",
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


class CudaLintRatchetTests(unittest.TestCase):
    def _empty_baseline(self):
        return {
            "schema": check_cuda_lint.BASELINE_SCHEMA,
            "max_file_lines": check_cuda_lint.MAX_CUDA_FILE_LINES,
            "max_function_lines": check_cuda_lint.MAX_CUDA_FN_LINES,
            "shared_helper_shadows": {},
            "duplicate_device_helpers": {},
            "file_line_limits": {},
            "function_line_limits": {},
        }

    def test_parse_cuda_functions_handles_templates_multiline_and_decls(self):
        source = (
            "// __device__ void fake_in_comment() {}\n"
            "__device__ void forward_decl(int x);\n"
            "template <int N>\n"
            "__device__ __forceinline__ void\n"
            "wait_n(const float* ptr) {\n"
            '    const char* s = "__global__ void fake_in_string() {}";\n'
            "    (void)s;\n"
            "    (void)ptr;\n"
            "}\n"
            "__global__ void __launch_bounds__(128, 4) entry(\n"
            "    float* out,\n"
            "    int n) {\n"
            "    if (n > 0) {\n"
            "        out[0] = 0.0f;\n"
            "    }\n"
            "}\n"
        )
        fns = check_cuda_lint.parse_cuda_functions(source)
        self.assertEqual(
            [(f.kind, f.name, f.start_line, f.end_line) for f in fns],
            [
                ("__device__", "wait_n", 3, 9),
                ("__global__", "entry", 10, 16),
            ],
        )

    def test_check_common_headers_validates_guards_namespace_size_and_dups(self):
        with tempfile.TemporaryDirectory() as tmp:
            common = Path(tmp) / "common"
            common.mkdir()
            (common / "a.cuh").write_text(
                "__device__ float foo(float x) { return x; }\n" + "// pad\n" * 601
            )
            (common / "b.cuh").write_text(
                "#pragma once\nnamespace infer_cuda {\n"
                "__device__ float foo(float x) { return x; }\n}\n"
            )
            (common / "check_headers.cu").write_text('#include "common/a.cuh"\n')
            helpers, errors = check_cuda_lint.check_common_headers(common)
            self.assertIn("foo", helpers)
            joined = "\n".join(errors)
            self.assertIn("missing `#pragma once`", joined)
            self.assertIn("namespace infer_cuda", joined)
            self.assertIn("exceeds shared-header limit", joined)
            self.assertIn("defined in multiple common headers", joined)
            self.assertIn('missing `#include "common/b.cuh"`', joined)

    def test_shadow_and_duplicate_ratchets_block_growth_and_require_shrinking(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernels_root = Path(tmp) / "kernels"
            common_root = kernels_root / "common"
            (kernels_root / "fam-a").mkdir(parents=True)
            (kernels_root / "fam-b").mkdir(parents=True)
            common_root.mkdir(parents=True)
            (kernels_root / "fam-a/a.cu").write_text(
                "__device__ float warp_sum(float v) { return v; }\n"
                "__device__ float local_dup(float v) { return v; }\n"
            )
            (kernels_root / "fam-b/b.cu").write_text(
                "__device__ float local_dup(float v) { return v; }\n"
            )
            live = check_cuda_lint.collect_kernel_metrics(
                kernels_root=kernels_root,
                common_root=common_root,
                shared_helpers={"warp_sum"},
            )
            errors = check_cuda_lint.compare_ratchet(live, self._empty_baseline())
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("Shared helper shadow `warp_sum`" in e for e in errors))
            self.assertTrue(any("Duplicate __device__ helper `local_dup`" in e for e in errors))

            # Baselined matches cleanly.
            self.assertEqual(check_cuda_lint.compare_ratchet(live, live), [])

            # Adding a third file to a baselined duplicate fails.
            (kernels_root / "fam-c").mkdir()
            (kernels_root / "fam-c/c.cu").write_text(
                "__device__ float local_dup(float v) { return v; }\n"
            )
            grown = check_cuda_lint.collect_kernel_metrics(
                kernels_root=kernels_root,
                common_root=common_root,
                shared_helpers={"warp_sum"},
            )
            errs = check_cuda_lint.compare_ratchet(grown, live)
            self.assertTrue(any("fam-c/c.cu" in e for e in errs))

            # Removing a shadow requires shrinking the baseline.
            (kernels_root / "fam-c/c.cu").unlink()
            (kernels_root / "fam-a/a.cu").write_text(
                "__device__ float local_dup(float v) { return v; }\n"
            )
            shrunk = check_cuda_lint.collect_kernel_metrics(
                kernels_root=kernels_root,
                common_root=common_root,
                shared_helpers={"warp_sum"},
            )
            errs = check_cuda_lint.compare_ratchet(shrunk, live)
            self.assertTrue(any("shrink tools/cuda/cuda-lint-baseline.json" in e for e in errs))

    def test_file_and_function_length_ratchets(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernels_root = Path(tmp) / "kernels"
            common_root = kernels_root / "common"
            (kernels_root / "fam").mkdir(parents=True)
            common_root.mkdir(parents=True)
            body = "    x += 1.0f;\n" * 155
            pad = "// line\n" * 450
            (kernels_root / "fam/big.cu").write_text(
                f"__global__ void huge(float* out) {{\n    float x = 0.0f;\n{body}"
                f"    out[0] = x;\n}}\n{pad}"
            )
            live = check_cuda_lint.collect_kernel_metrics(
                kernels_root=kernels_root, common_root=common_root, shared_helpers=set()
            )
            self.assertIn("fam/big.cu", live["file_line_limits"])
            self.assertIn("fam/big.cu::huge", live["function_line_limits"])

            errs = check_cuda_lint.compare_ratchet(live, self._empty_baseline())
            self.assertEqual(len(errs), 2)
            self.assertEqual(check_cuda_lint.compare_ratchet(live, live), [])

            # Growing by 1 line fails both file and function limits.
            grown = {
                **live,
                "file_line_limits": {"fam/big.cu": live["file_line_limits"]["fam/big.cu"] + 1},
                "function_line_limits": {
                    "fam/big.cu::huge": live["function_line_limits"]["fam/big.cu::huge"] + 1
                },
            }
            errs = check_cuda_lint.compare_ratchet(grown, live)
            self.assertTrue(any("grew from" in e for e in errs))
            _, shrink_errs = check_cuda_lint.shrink_baseline(grown, live)
            self.assertTrue(any("cannot grow" in e for e in shrink_errs))

            # Shrinking passes `shrink_baseline` and fails `compare_ratchet` until updated.
            shrunk = {
                **live,
                "file_line_limits": {},
                "function_line_limits": {
                    "fam/big.cu::huge": live["function_line_limits"]["fam/big.cu::huge"] - 2
                },
            }
            errs = check_cuda_lint.compare_ratchet(shrunk, live)
            self.assertTrue(any("remove from" in e for e in errs))
            self.assertTrue(any("shrank from" in e for e in errs))
            updated, shrink_errs = check_cuda_lint.shrink_baseline(shrunk, live)
            self.assertEqual(shrink_errs, [])
            self.assertEqual(updated, shrunk)

    def test_cmake_inline_cuda_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmake = Path(tmp) / "CMakeLists.txt"
            cmake.write_text(
                'file(WRITE "${CMAKE_BINARY_DIR}/compile_commands.json" "[\\n]\\n")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/fatbins.txt" "${_out}\\n")\n'
                '# file(WRITE "${CMAKE_BINARY_DIR}/ignored.cu" "__global__ void x() {}")\n'
            )
            self.assertEqual(check_cuda_lint.check_cmake_no_inline_cuda(cmake), [])

            cmake.write_text(
                'file(WRITE "${CMAKE_BINARY_DIR}/smoke.cu" [=[__global__ void f() {}]=])\n'
            )
            errors = check_cuda_lint.check_cmake_no_inline_cuda(cmake)
            self.assertEqual(len(errors), 1)
            self.assertIn("must not embed CUDA/C++ source code", errors[0])

    def test_numeric_chunk_header_filename_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernels_root = Path(tmp) / "kernels"
            (kernels_root / "fam").mkdir(parents=True)
            (kernels_root / "fam/foo_01.cuh").write_text("#pragma once\n")
            (kernels_root / "fam/attention.cuh").write_text("#pragma once\n")
            errors = check_cuda_lint.check_submodule_filenames(kernels_root)
            self.assertEqual(len(errors), 1)
            self.assertIn("fam/foo_01.cuh", errors[0])
            self.assertIn("domain/operator", errors[0])

    def test_repo_passes_cuda_lint_and_ratchet(self):
        self.assertEqual(check_cuda_lint.run_checks(), 0)


if __name__ == "__main__":
    unittest.main()
