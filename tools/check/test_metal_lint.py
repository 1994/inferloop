"""Regression tests for Metal MSL static lint, parity, duplicate-helper, and style gates."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

CHECK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CHECK_DIR))


def _load_metal_lint():
    spec = importlib.util.spec_from_file_location("metal_lint", CHECK_DIR / "metal_lint.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["metal_lint"] = mod
    spec.loader.exec_module(mod)
    return mod


metal_lint = _load_metal_lint()


class MetalLintTests(unittest.TestCase):
    def _write_minimal_tree(self, root: Path, extra_files: dict[str, str] | None = None):
        kdir = root / "kernels"
        kdir.mkdir(parents=True)
        (kdir / "common.metal").write_text(
            "inline float bf16_to_f32(ushort bits) {\n"
            "    return as_type<float>(uint(bits) << 16);\n"
            "}\n"
        )
        (kdir / "storage.metal").write_text("inline float read_val(float x) {\n    return x;\n}\n")
        extra = extra_files or {}
        for name, content in extra.items():
            (kdir / name).write_text(content)
        entries = ["common.metal", "storage.metal", *sorted(extra.keys())]
        rs_lines = [f'    include_str!("kernels/{name}"),' for name in entries]
        shaders_rs = root / "shaders.rs"
        shaders_rs.write_text("pub const SOURCES: &[&str] = &[\n" + "\n".join(rs_lines) + "\n];\n")
        registry_rs = root / "registry.rs"
        fam = next(iter(extra)).removesuffix(".metal") if extra else "common"
        registry_rs.write_text(f'const fn family(op: Op) -> &\'static str {{\n    "{fam}"\n}}\n')
        return kdir, shaders_rs, registry_rs

    def test_clean_minimal_tree_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir, shaders_rs, registry_rs = self._write_minimal_tree(
                Path(tmp),
                {"norm.metal": "kernel void norm_ok(device float* x) {\n    x[0] = 0.0f;\n}\n"},
            )
            self.assertEqual(metal_lint.run_checks(kdir, shaders_rs, registry_rs), 0)

    def test_parity_checks_missing_extra_and_shared_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir, shaders_rs, registry_rs = self._write_minimal_tree(
                root,
                {"a.metal": "kernel void ka() {\n}\n"},
            )
            # Reorder shared headers and reference a missing file.
            shaders_rs.write_text(
                "pub const SOURCES: &[&str] = &[\n"
                '    include_str!("kernels/storage.metal"),\n'
                '    include_str!("kernels/common.metal"),\n'
                '    include_str!("kernels/missing.metal"),\n'
                "];\n"
            )
            errs = metal_lint.check_shaders_parity(kdir, shaders_rs, registry_rs)
            joined = "\n".join(errs)
            self.assertIn("not included in shaders.rs", joined)
            self.assertIn("missing Metal files", joined)
            self.assertIn("must list shared files", joined)

    def test_detects_raw_bf16_double_pragma_long_line_and_multi_stmt(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "ops.metal"
            bad.write_text(
                '#pragma clang diagnostic ignored "-Wunused"\n'
                "kernel void bad_op(device ushort* w) {\n"
                "    double y = 1.0;\n"
                "    float a = as_type<float>(uint(w[0]) << 16);\n"
                "    float b = 1.0f; float c = 2.0f;\n"
                f"    // {'x' * 105}\n"
                "    (void)y; (void)a; (void)b; (void)c;\n"
                "}\n"
            )
            _, errs = metal_lint.check_metal_file(bad)
            joined = "\n".join(errs)
            self.assertIn("diagnostic suppression", joined)
            self.assertIn("`double` is forbidden", joined)
            self.assertIn("use shared `bf16_to_f32`", joined)
            self.assertIn("multiple statements on one line", joined)
            self.assertIn("exceeds 100 columns", joined)

    def test_detects_shadow_duplicate_and_oversized_file_or_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir, _, _ = self._write_minimal_tree(
                Path(tmp),
                {
                    "a.metal": (
                        "inline float bf16_to_f32(ushort b) {\n    return 0.0f;\n}\n"
                        "inline float dup_fn(float x) {\n    return x;\n}\n"
                    ),
                    "b.metal": (
                        "inline float dup_fn(float x) {\n    return x;\n}\n"
                        "kernel void huge() {\n"
                        + "    float v = 0.0f;\n" * 155
                        + "}\n"
                        + "// pad\n" * 450
                    ),
                },
            )
            errs = metal_lint.check_helpers(kdir)
            joined = "\n".join(errs)
            self.assertIn("shadows shared definition", joined)
            self.assertIn("Duplicate Metal function `dup_fn`", joined)
            _, file_errs = metal_lint.check_metal_file(kdir / "b.metal")
            file_joined = "\n".join(file_errs)
            self.assertIn("exceeds limit 600", file_joined)
            self.assertIn("limit 150", file_joined)

    def test_repo_passes_metal_lint(self):
        self.assertEqual(metal_lint.run_checks(), 0)


if __name__ == "__main__":
    unittest.main()
