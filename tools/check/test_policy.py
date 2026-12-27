"""The algorithm-neutrality rule: code in the common layers must not name one algorithm."""

import copy
import tempfile
import unittest
from pathlib import Path

import policy


class AlgorithmNeutralityTest(unittest.TestCase):
    def build(self, code: str, layers=None) -> Path:
        root = Path(tempfile.mkdtemp())
        for layer in policy.COMMON_LAYERS if layers is None else layers:
            directory = root / layer
            directory.mkdir(parents=True)
            (directory / "lib.rs").write_text(code)
        return root

    def test_code_naming_an_algorithm_is_rejected(self):
        root = self.build("pub fn draft() -> bool { mtp_depth > 0 }\n")
        with self.assertRaises(SystemExit) as raised:
            policy.check_algorithm_neutrality(root, {})
        self.assertIn("must not name a speculation algorithm", str(raised.exception))

    def test_a_comment_may_name_it(self):
        root = self.build("// MTP draft layers declared by the configuration.\npub fn draft() {}\n")
        policy.check_algorithm_neutrality(root, {})

    def test_a_test_module_may_name_it(self):
        root = self.build("pub fn draft() {}\n#[cfg(test)]\nmod tests {\n    fn mtp() {}\n}\n")
        policy.check_algorithm_neutrality(root, {})

    def test_a_baselined_symbol_passes(self):
        root = self.build("pub mtp_layers: usize,\n", layers=[policy.COMMON_LAYERS[0]])
        policy.check_algorithm_neutrality(root, {"crates/foundation/ir/src/lib.rs": {"mtp_layers"}})

    def test_a_stale_entry_fails_once_the_migration_removes_it(self):
        root = self.build("pub fn draft() {}\n")
        with self.assertRaises(SystemExit) as raised:
            policy.check_algorithm_neutrality(
                root, {"crates/foundation/ir/src/lib.rs": {"mtp_layers"}}
            )
        self.assertIn("Drop the entries", str(raised.exception))

    def test_the_tree_passes(self):
        policy.check_algorithm_neutrality()


class ProductionUnwrapTest(unittest.TestCase):
    def test_a_production_unwrap_is_rejected(self):
        root = Path(tempfile.mkdtemp())
        source = root / "crates/example/src/lib.rs"
        source.parent.mkdir(parents=True)
        source.write_text("pub fn read() -> usize { value().unwrap() }\n")
        with self.assertRaises(SystemExit) as raised:
            policy.check_production_unwraps(root)
        self.assertIn("must propagate this failure", str(raised.exception))

    def test_a_test_source_may_unwrap(self):
        root = Path(tempfile.mkdtemp())
        source = root / "crates/example/tests/unit/case.rs"
        source.parent.mkdir(parents=True)
        source.write_text("fn case() { value().unwrap(); }\n")
        policy.check_production_unwraps(root)

    def test_a_cfg_test_block_in_a_production_file_may_unwrap(self):
        root = Path(tempfile.mkdtemp())
        source = root / "crates/example/src/lib.rs"
        source.parent.mkdir(parents=True)
        body = "pub fn read() -> usize { 1 }\n#[cfg(test)]\nmod tests {\n"
        body += "    fn case() { value().unwrap(); }\n}\n"
        source.write_text(body)
        policy.check_production_unwraps(root)

    def test_the_tree_has_no_production_unwrap(self):
        policy.check_production_unwraps()


def crate_source(text, relative="crates/example/src/lib.rs"):
    root = Path(tempfile.mkdtemp())
    source = root / relative
    source.parent.mkdir(parents=True)
    source.write_text(text)
    return root


class EnvReadTest(unittest.TestCase):
    def test_a_library_environment_read_is_rejected(self):
        root = crate_source('pub fn path() -> Option<OsString> { var_os("OUT") }\n')
        with self.assertRaises(SystemExit) as raised:
            policy.check_env_reads(root, exceptions={})
        self.assertIn("crates/example/src/lib.rs", str(raised.exception))

    def test_a_cfg_test_read_and_the_cli_are_allowed(self):
        body = 'pub fn one() -> u8 { 1 }\n#[cfg(test)]\nfn toggle() -> bool { var("X").is_ok() }\n'
        root = crate_source(body)
        cli = root / "crates/service/cli/src/main.rs"
        cli.parent.mkdir(parents=True)
        cli.write_text('fn main() { let _ = var_os("INFER_LOG"); }\n')
        policy.check_env_reads(root, exceptions={})

    def test_a_method_named_var_is_not_an_environment_read(self):
        policy.check_env_reads(crate_source("pub fn f(x: X) -> u8 { x.var(1) }\n"), exceptions={})

    def test_a_stale_exception_must_be_deleted(self):
        root = crate_source("pub fn one() -> u8 { 1 }\n")
        with self.assertRaises(SystemExit) as raised:
            policy.check_env_reads(root, exceptions={"crates/example/src/lib.rs": "gone"})
        self.assertIn("delete their ENV_READ_EXCEPTIONS", str(raised.exception))

    def test_a_glob_in_a_doc_comment_does_not_hide_the_rest_of_the_file(self):
        root = crate_source(
            '//! Searches `nvidia/*` wheels.\npub fn p() -> Option<OsString> { var_os("A") }\n'
        )
        with self.assertRaises(SystemExit):
            policy.check_env_reads(root, exceptions={})

    def test_function_items_turbofish_imports_and_vars_are_reads(self):
        for body in [
            'pub fn p() -> Vec<PathBuf> { ["A"].iter().filter_map(var_os).collect() }\n',
            'pub fn p() -> Option<OsString> { var_os::<&str>("A") }\n',
            "use std::env::{temp_dir, var};\npub fn p() {}\n",
            "pub fn p() -> usize { std::env::vars().count() }\n",
        ]:
            with self.subTest(body=body), self.assertRaises(SystemExit):
                policy.check_env_reads(crate_source(body), exceptions={})

    def test_definitions_paths_strings_and_comments_are_not_reads(self):
        for body in [
            "pub fn var(&self) -> f32 { self.v }\n",
            "pub fn v(x: &[f32]) -> f32 { stats::var(x) }\n",
            'pub fn s() -> &\'static str { "call var_os(\\"X\\") here" }\n',
            '/* var_os("X") */ pub fn one() -> u8 { 1 }\n',
            "// mentions #[cfg(test)]\npub fn one() -> u8 { 1 }\n",
            'pub fn u() -> &\'static str { "https://x" }\n',
        ]:
            with self.subTest(body=body):
                policy.check_env_reads(crate_source(body), exceptions={})

    def test_a_read_after_a_url_string_on_the_same_line_is_found(self):
        body = 'pub fn p() -> (&\'static str, Option<OsString>) { ("https://x", var_os("A")) }\n'
        with self.assertRaises(SystemExit):
            policy.check_env_reads(crate_source(body), exceptions={})

    def test_the_tree_reads_the_environment_only_where_listed(self):
        policy.check_env_reads()


class ErrorTextDecisionTest(unittest.TestCase):
    def test_matching_on_a_message_is_reported(self):
        root = Path(tempfile.mkdtemp())
        source = root / "crates/example/src/lib.rs"
        source.parent.mkdir(parents=True)
        source.write_text('fn oom(e: &Error) -> bool { e.message.contains("memory") }\n')
        with self.assertRaises(SystemExit) as raised:
            policy.check_error_text_decisions(root)
        self.assertIn("decide on the error's `Fault`", str(raised.exception))

    def test_a_test_source_may_assert_on_text(self):
        root = Path(tempfile.mkdtemp())
        source = root / "crates/example/tests/case.rs"
        source.parent.mkdir(parents=True)
        source.write_text('fn case() { assert!(e.message.contains("x")); }\n')
        policy.check_error_text_decisions(root)

    def test_the_tree_decides_on_faults(self):
        policy.check_error_text_decisions()


class EmbeddedPathTest(unittest.TestCase):
    def test_a_three_segment_call_is_reported(self):
        found = list(policy.embedded_paths("fn f() {\n    super::batch::run();\n}\n"))
        self.assertEqual(found, [(2, "super::batch::run")])

    def test_imports_strings_comments_and_macros_are_not_code(self):
        text = (
            "use super::batch::run;\n"
            "// super::batch::run\n"
            'const A: &str = "super::batch::run \\\n continued";\n'
            "macro_rules! m { () => { $crate::a::b::c() } }\n"
            "fn f() { batch::run() }\n"
        )
        self.assertEqual(list(policy.embedded_paths(text)), [])

    def test_the_tree_has_no_embedded_path(self):
        policy.check_embedded_paths()


class UnsafeBoundaryTest(unittest.TestCase):
    def _write(self, root: Path, rel: str, code: str) -> None:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)

    def test_unbudgeted_unsafe_in_low_level_layer_is_rejected(self):
        root = Path(tempfile.mkdtemp())
        self._write(
            root,
            "crates/backend/cuda/src/device/new_ffi.rs",
            "pub fn f() { unsafe { do_it() } }\n",
        )
        with self.assertRaises(SystemExit) as raised:
            policy.check_unsafe_budget(root, {})
        self.assertIn("outside UNSAFE_BUDGET", str(raised.exception))

    def test_upper_layer_unsafe_is_rejected_even_if_budgeted(self):
        for rel in (
            "crates/backend/cuda/src/resident/foo.rs",
            "crates/backend/cuda/src/loading/bar.rs",
            "crates/backend/cuda/src/executor/baz.rs",
            "crates/engine/runtime/src/foo.rs",
        ):
            root = Path(tempfile.mkdtemp())
            self._write(root, rel, "pub fn f() { unsafe { do_it() } }\n")
            with self.assertRaises(SystemExit) as raised:
                policy.check_unsafe_budget(root, {})
            self.assertIn("low-level OS/driver/device FFI layers", str(raised.exception))
            with self.assertRaises(SystemExit) as raised_budgeted:
                policy.check_unsafe_budget(root, {rel: 1})
            self.assertIn("low-level OS/driver/device FFI layers", str(raised_budgeted.exception))

    def test_budgeted_unsafe_growth_is_rejected(self):
        root = Path(tempfile.mkdtemp())
        rel = "crates/backend/cuda/src/device/example.rs"
        self._write(
            root,
            rel,
            "pub unsafe fn a() {}\npub fn b() { unsafe { a(); } }\n",
        )
        with self.assertRaises(SystemExit) as raised:
            policy.check_unsafe_budget(root, {rel: 1})
        self.assertIn("unsafe count grew", str(raised.exception))

    def test_budgeted_unsafe_shrink_requires_lowering_ratchet(self):
        root = Path(tempfile.mkdtemp())
        rel = "crates/backend/cuda/src/device/example.rs"
        self._write(root, rel, "pub fn clean() {}\n")
        with self.assertRaises(SystemExit) as raised:
            policy.check_unsafe_budget(root, {rel: 1})
        self.assertIn("unsafe count fell", str(raised.exception))

    def test_unsafe_budget_keys_stay_in_low_level_layers(self):
        for rel in policy.UNSAFE_BUDGET:
            self.assertTrue(
                policy.in_low_level_unsafe_layer(rel),
                f"{rel} is not in UNSAFE_LOW_LEVEL_LAYERS",
            )

    def test_comments_strings_and_raw_strings_are_ignored(self):
        root = Path(tempfile.mkdtemp())
        code = (
            "// unsafe { ignored() }\n"
            "/* outer /* unsafe fn nested() {} */ unsafe impl Foo for Bar {} */\n"
            'const MSG: &str = "unsafe { string() }";\n'
            'const RAW: &str = r#"unsafe extern "C" {}"#;\n'
            "pub fn ok<'a>(x: &'a str) -> char { '\\'' }\n"
        )
        self._write(root, "crates/example/src/lib.rs", code)
        policy.check_unsafe_budget(root, {})

    def test_cuda_kernels_forbids_unsafe_in_kernel_module(self):
        root = Path(tempfile.mkdtemp())
        self._write(
            root,
            "crates/backend/cuda-kernels/src/aot/new_kernel.rs",
            "pub fn run() { unsafe { launch() } }\n",
        )
        with self.assertRaises(SystemExit) as raised:
            policy.check_cuda_unsafe_boundary(root)
        self.assertIn("unsafe is forbidden in cuda-kernels kernel modules", str(raised.exception))

    def test_cuda_forbids_raw_kernel_launch_new(self):
        root = Path(tempfile.mkdtemp())
        self._write(
            root,
            "crates/backend/cuda/src/resident/new_launcher.rs",
            "fn f() { let _ = KernelLaunch::new(fn_ptr, 0, 1, 1, vec![]); }\n",
        )
        with self.assertRaises(SystemExit) as raised:
            policy.check_cuda_unsafe_boundary(root)
        self.assertIn("runtime::LaunchSpec instead of KernelLaunch::new", str(raised.exception))

    def test_the_tree_passes_unsafe_gates(self):
        policy.check_unsafe_budget()
        policy.check_cuda_unsafe_boundary()


class PairedTimingTest(unittest.TestCase):
    OWNER = "crates/backend/cuda/src/tuning/measure.rs"

    def build(self, files: dict[str, str]) -> Path:
        root = Path(tempfile.mkdtemp())
        for rel, code in {
            self.OWNER: "fn frame() { tile.time_paired(&o, a, b); }\n",
            **files,
        }.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code)
        return root

    def test_a_private_paired_window_is_rejected(self):
        root = self.build(
            {"crates/backend/cuda/src/tuning/family.rs": "let t = tile.time_paired(&o, a, b);\n"}
        )
        with self.assertRaises(SystemExit) as raised:
            policy.check_paired_timing(root, {self.OWNER: "frame"})
        self.assertIn("family.rs:1", str(raised.exception))

    def test_the_owner_comments_and_tests_may_time(self):
        root = self.build(
            {
                "crates/backend/cuda/src/tuning/family.rs": "// see time_paired(\nfn f() {}\n",
                "crates/backend/cuda/src/tuning/tests/bench.rs": "tile.time_paired(&o, a, b);\n",
            }
        )
        policy.check_paired_timing(root, {self.OWNER: "frame"})

    def test_paths_aliases_and_line_breaks_are_rejected(self):
        for code in (
            "let t = Tile::time_paired(&tile, &o, a, b);\n",
            "let f = Tile::time_paired;\n",
            "let t = tile\n    .time_paired::<_, _>\n    (&o, a, b);\n",
            "let t = do_bench_paired(&o, a, b);\n",
            'let s = "//"; let t = tile.time_paired(&o, a, b);\n',
        ):
            root = self.build({"crates/backend/cuda/src/tuning/family.rs": code})
            with self.assertRaises(SystemExit, msg=code):
                policy.check_paired_timing(root, {self.OWNER: "frame"})

    def test_strings_and_block_comments_are_not_calls(self):
        code = 'let s = "time_paired("; /* tile.time_paired( */\n'
        root = self.build({"crates/backend/cuda/src/tuning/family.rs": code})
        policy.check_paired_timing(root, {self.OWNER: "frame"})

    def test_a_stale_owner_fails(self):
        root = self.build({})
        with self.assertRaises(SystemExit):
            policy.check_paired_timing(root, {self.OWNER: "frame", "crates/gone.rs": "old"})

    def test_an_owner_that_no_longer_times_fails(self):
        root = self.build({"crates/backend/cuda/src/benchmark.rs": "fn baseline() {}\n"})
        with self.assertRaises(SystemExit):
            policy.check_paired_timing(
                root, {self.OWNER: "frame", "crates/backend/cuda/src/benchmark.rs": "old"}
            )

    def test_the_tree_passes(self):
        policy.check_paired_timing()


class DeviceConformanceTest(unittest.TestCase):
    IMPL = "crates/backend/gpu/src/device.rs"

    def build(self, files: dict[str, str]) -> Path:
        root = Path(tempfile.mkdtemp())
        for rel, code in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code)
        return root

    def test_an_implementation_without_the_suite_fails(self):
        root = self.build({self.IMPL: "impl infer_gpu_api::Device for GpuDevice {}\n"})
        with self.assertRaises(SystemExit) as raised:
            policy.check_device_conformance(root)
        self.assertIn("device.rs:1", str(raised.exception))

    def test_a_suite_in_another_crate_does_not_count(self):
        root = self.build(
            {
                self.IMPL: "impl Device for GpuDevice {}\n",
                "crates/backend/other/src/tests/mod.rs": "use infer_backend_conformance::device;\n",
            }
        )
        with self.assertRaises(SystemExit):
            policy.check_device_conformance(root)

    def test_generic_implementations_are_found(self):
        root = self.build({self.IMPL: "impl<Q: Queue> Device for Gpu<Q> {}\n"})
        with self.assertRaises(SystemExit):
            policy.check_device_conformance(root)

    def test_nested_generic_bounds_are_found(self):
        for code in (
            "impl<T: Into<Foo>> Device for Gpu<T> {}\n",
            "impl<F: Fn() -> u32> Device for Gpu<F> {}\n",
        ):
            root = self.build({self.IMPL: code})
            with self.assertRaises(SystemExit, msg=code):
                policy.check_device_conformance(root)

    def test_an_import_without_a_call_does_not_count(self):
        root = self.build(
            {
                self.IMPL: "impl Device for GpuDevice {}\n",
                "crates/backend/gpu/tests/integration.rs": (
                    "use infer_backend_conformance::device;\n"
                ),
            }
        )
        with self.assertRaises(SystemExit):
            policy.check_device_conformance(root)

    def test_a_braced_import_counts(self):
        root = self.build(
            {
                self.IMPL: "impl Device for GpuDevice {}\n",
                "crates/backend/gpu/tests/integration.rs": (
                    "use infer_backend_conformance::{device::suite, lifecycle};\n"
                    "fn t() { suite(&a, &b).unwrap(); }\n"
                ),
            }
        )
        policy.check_device_conformance(root)

    def test_an_integration_target_may_run_the_suite(self):
        root = self.build(
            {
                self.IMPL: "impl Device for GpuDevice {}\n",
                "crates/backend/gpu/tests/integration.rs": (
                    "use infer_backend_conformance::device::suite;\nfn t() { suite(&a, &b); }\n"
                ),
            }
        )
        policy.check_device_conformance(root)

    def test_an_implementation_with_the_suite_passes(self):
        root = self.build(
            {
                self.IMPL: "// impl Device for Comment {}\nimpl Device for GpuDevice {}\n",
                "crates/backend/gpu/src/device/tests/mod.rs": (
                    "use infer_backend_conformance::device::suite;\nfn t() { suite(&a, &b); }\n"
                ),
            }
        )
        policy.check_device_conformance(root)

    def test_the_tree_passes(self):
        policy.check_device_conformance()


class ColdPathTest(unittest.TestCase):
    def build(self, files: dict[str, str]) -> Path:
        root = Path(tempfile.mkdtemp())
        for rel, body in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        return root

    def test_forging_cold_path_in_step_code_fails(self):
        root = self.build(
            {
                "crates/backend/cuda/src/executor/execution.rs": (
                    "fn step(d: &CudaDevice) { let _ = d.memory_info(ColdPath::loading()); }\n"
                )
            }
        )
        with self.assertRaises(SystemExit) as raised:
            policy.check_cold_path(root, {})
        self.assertIn("ColdPath::loading()", str(raised.exception))

    def test_runtime_bypass_fails_outside_device_owners(self):
        root = self.build(
            {
                "crates/backend/cuda/src/executor/execution.rs": (
                    "fn step(d: &CudaDevice) { let _ = d.runtime().synchronize(); }\n"
                )
            }
        )
        with self.assertRaises(SystemExit) as raised:
            policy.check_cold_path(root, {})
        self.assertIn("bypassing via runtime", str(raised.exception))

    def test_legacy_ratchet_rejects_growth_and_stale_entries(self):
        rel = "crates/backend/cuda/src/executor/execution.rs"
        root = self.build(
            {
                rel: (
                    "fn step(d: &CudaDevice) { "
                    "let _ = d.drain(ColdPath::legacy_step_boundary()); }\n"
                )
            }
        )
        with self.assertRaises(SystemExit):
            policy.check_cold_path(root, {})
        with self.assertRaises(SystemExit) as stale:
            policy.check_cold_path(root, {rel: 2})
        self.assertIn("shrink or remove", str(stale.exception))
        policy.check_cold_path(root, {rel: 1})

    def test_the_tree_respects_cold_path_budget(self):
        policy.check_cold_path()


class ManifestLintsTest(unittest.TestCase):
    def test_dropping_a_required_lint_is_rejected(self):
        for section, lint in (
            ("rust", "raw_borrows_via_references"),
            ("rust", "let_underscore_drop_guard"),
            ("rust", "dead_code_pub_in_binary"),
            ("rustdoc", "invalid_markdown_table"),
            ("rustdoc", "unused_footnote_definition"),
        ):
            with self.subTest(section=section, lint=lint):
                lints = copy.deepcopy(policy.WORKSPACE["lints"])
                lints[section].pop(lint)
                with self.assertRaises(SystemExit) as raised:
                    policy.check_workspace_lints(lints)
                self.assertIn(f"{section}::{lint}", str(raised.exception))

    def test_the_tree_manifests_pass(self):
        policy.check_manifests()


if __name__ == "__main__":
    unittest.main()
