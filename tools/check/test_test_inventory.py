"""The migration ratchet: it must catch growth, and it must not fire on progress."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "test_inventory", Path(__file__).with_name("test-inventory.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def inventory(src=10, tests=4, consumers=("a.rs",), crate="g"):
    return {
        "crates": {"crate-a": {"src_inline": src, "src_near": 0, "tests": tests, "benches": 0}},
        "totals": {
            "src_inline": src,
            "src_near": 0,
            "tests": tests,
            "benches": 0,
            "src": src,
            "all": src + tests,
        },
        "ignored_categories": {},
        "gated": {},
        "path_mounts": [],
        "executor_consumers": [
            {
                "path": f"crates/{crate}/{name}",
                "crate": crate,
                "patterns": ["test-backends"],
                "role": "protocol",
            }
            for name in consumers
        ],
    }


class ClassifyTest(unittest.TestCase):
    def test_the_plan_s_layout_names(self):
        self.assertEqual(module.classify("tests/integration.rs"), "tests")
        self.assertEqual(module.classify("benches/serving.rs"), "benches")
        self.assertEqual(module.classify("src/resource/tests/waiters.rs"), "src_near")
        self.assertEqual(module.classify("src/storage/tests/shards.rs"), "src_near")
        self.assertEqual(
            module.classify("src/resident/tests/prefill_gemm_bench_check.rs"), "src_near"
        )
        self.assertEqual(module.classify("src/pipeline/lifecycle.rs"), "src_inline")


class ScanTest(unittest.TestCase):
    def test_entries_are_counted_where_they_live(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src" / "deep" / "tests").mkdir(parents=True)
            (root / "tests").mkdir()
            (root / "src" / "lib.rs").write_text(
                "#[test]\nfn a() {}\n#[tokio::test]\nasync fn b() {}"
            )
            (root / "src" / "deep" / "tests" / "mod.rs").write_text("#[test]\nfn c() {}")
            (root / "tests" / "integration.rs").write_text("#[test]\nfn d() {}")
            entries, _ignored, _gated, mounts = module.scan_crate(root)
            self.assertEqual(entries["src_inline"], 2)
            self.assertEqual(entries["src_near"], 1)
            self.assertEqual(entries["tests"], 1)
            self.assertEqual(mounts, [])

    def test_ignore_reasons_and_feature_gates_are_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src" / "lib.rs").write_text(
                '#[test]\n#[ignore = "cuda-device: needs a GPU"]\nfn a() {}\n'
                '#[cfg(feature = "test-backends")]\n#[test]\nfn b() {}\n'
                '#[cfg(target_os = "macos")]\n#[test]\nfn c() {}\n'
            )
            _entries, ignored, gated, _mounts = module.scan_crate(root)
            self.assertEqual(ignored, {"cuda-device": 1})
            self.assertEqual(gated, {'feature = "test-backends"': 1, 'target_os = "macos"': 1})

    def test_path_mounts_are_collected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src" / "mod.rs").write_text('#[cfg(test)]\n#[path = "tests.rs"]\nmod tests;\n')
            (root / "src" / "tests.rs").write_text("#[test]\nfn a() {}")
            _entries, _i, _g, mounts = module.scan_crate(root)
            self.assertEqual(
                mounts,
                [{"crate": root.name, "file": "src/mod.rs", "mount": "tests.rs"}],
            )


class MountTest(unittest.TestCase):
    def tree(self, directory, files):
        root = Path(directory)
        crate = root / "crates" / "group" / "crate-a" / "src"
        crate.mkdir(parents=True)
        for name in files:
            (crate / name).write_text("")

    def test_a_missing_mount_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            self.tree(directory, ["mod.rs"])
            data = inventory()
            data["path_mounts"] = [
                {"crate": "group/crate-a", "file": "src/mod.rs", "mount": "missing.rs"}
            ]
            problems = module.check_mounts(data, Path(directory))
            self.assertTrue(any("missing" in problem for problem in problems))

    def test_a_resolving_mount_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            self.tree(directory, ["mod.rs", "cases.rs"])
            data = inventory()
            data["path_mounts"] = [
                {"crate": "group/crate-a", "file": "src/mod.rs", "mount": "cases.rs"}
            ]
            self.assertEqual(module.check_mounts(data, Path(directory)), [])

    def test_a_duplicate_mount_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            self.tree(directory, ["mod.rs", "cases.rs"])
            mount = {"crate": "group/crate-a", "file": "src/mod.rs", "mount": "cases.rs"}
            data = inventory()
            data["path_mounts"] = [mount, dict(mount)]
            problems = module.check_mounts(data, Path(directory))
            self.assertTrue(any("times" in problem for problem in problems))


class TargetTest(unittest.TestCase):
    def crate(self, root, name, manifest, files):
        crate = root / "crates" / "group" / name
        (crate / "tests").mkdir(parents=True)
        (crate / "Cargo.toml").write_text(manifest)
        for path, content in files.items():
            target = crate / "tests" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        return crate

    def test_single_integration_file_and_directory_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.crate(
                root,
                "crate-a",
                '[package]\nname = "crate-a"\n',
                {"integration.rs": "#[test]\nfn a() {}\n"},
            )
            self.crate(
                root,
                "crate-b",
                '[package]\nname = "crate-b"\n',
                {
                    "integration/main.rs": "mod domain;\n",
                    "integration/domain.rs": "#[test]\nfn b() {}\n",
                    "fixtures/sample.json": "{}\n",
                },
            )
            self.assertEqual(module.check_targets(root), [])
            self.assertEqual(module.check_orphans(root), [])

    def test_extra_integration_binary_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.crate(
                root,
                "crate-a",
                '[package]\nname = "crate-a"\n',
                {"extra.rs": "#[test]\nfn a() {}\n"},
            )
            problems = module.check_targets(root)
            self.assertTrue(any("extra.rs" in problem for problem in problems))

    def test_autotests_false_and_manual_test_entries_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.crate(
                root,
                "crate-a",
                '[package]\nname = "crate-a"\nautotests = false\n\n'
                '[[test]]\nname = "integration"\npath = "tests/integration.rs"\n',
                {"integration.rs": "#[test]\nfn a() {}\n"},
            )
            problems = module.check_targets(root)
            self.assertTrue(any("autotests = false" in problem for problem in problems))
            self.assertTrue(any("[[test]]" in problem for problem in problems))

    def test_orphan_integration_submodule_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.crate(
                root,
                "crate-a",
                '[package]\nname = "crate-a"\n',
                {
                    "integration/main.rs": "",
                    "integration/forgotten.rs": "#[test]\nfn a() {}\n",
                },
            )
            problems = module.check_orphans(root)
            self.assertTrue(any("forgotten.rs" in problem for problem in problems))

    def test_testing_group_crates_are_scanned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            crate = root / "crates" / "testing" / "cpu" / "ref-ops"
            (crate / "tests").mkdir(parents=True)
            (crate / "Cargo.toml").write_text('[package]\nname = "ref-ops"\n')
            (crate / "tests" / "extra.rs").write_text("#[test]\nfn a() {}\n")
            self.assertEqual([c.name for c in module.crates(root)], ["ref-ops"])
            problems = module.check_targets(root)
            self.assertTrue(any("extra.rs" in problem for problem in problems))


class CrateKeyTest(unittest.TestCase):
    def test_crates_of_one_directory_name_are_counted_apart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for group, cases in (("foundation", 2), ("service", 3)):
                crate = root / "crates" / group / "spi"
                (crate / "src" / "tests").mkdir(parents=True)
                (crate / "Cargo.toml").write_text('[package]\nname = "spi"\n')
                (crate / "src" / "lib.rs").write_text("#[cfg(test)]\nmod tests;\n")
                (crate / "src" / "tests" / "mod.rs").write_text("#[test]\nfn a() {}\n" * cases)
            inventory, _ignored, _gated, _mounts = module.count_crates(root)
            self.assertEqual(inventory["foundation/spi"]["src_near"], 2)
            self.assertEqual(inventory["service/spi"]["src_near"], 3)


class IgnoreTaxonomyTest(unittest.TestCase):
    def build(self, directory, source):
        root = Path(directory)
        crate = root / "crates" / "group" / "crate-a"
        (crate / "src" / "sub" / "tests").mkdir(parents=True)
        (crate / "Cargo.toml").write_text('[package]\nname = "crate-a"\n')
        (crate / "src" / "sub" / "tests" / "mod.rs").write_text(source)
        return root

    def test_valid_category_passes_and_is_listed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.build(
                directory,
                '#[test]\n#[ignore = "cuda-device: requires GPU"]\nfn runs_on_gpu() {}\n',
            )
            self.assertEqual(module.check_ignores(root), [])
            self.assertEqual(
                module.list_by_category("cuda-device", root=root),
                [("crate-a", "sub::tests::runs_on_gpu")],
            )

    def test_bare_or_unknown_ignore_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.build(
                directory,
                "#[test]\n#[ignore]\nfn bare() {}\n"
                '#[test]\n#[ignore = "requires GPU"]\nfn unprefixed() {}\n',
            )
            problems = module.check_ignores(root)
            self.assertEqual(len(problems), 2)
            self.assertTrue(any("<bare #[ignore]>" in problem for problem in problems))
            self.assertTrue(any("'requires GPU'" in problem for problem in problems))


class OrphanTest(unittest.TestCase):
    def build(self, directory, declared, files):
        root = Path(directory)
        crate = root / "crates" / "group" / "crate-a" / "src"
        (crate / "deep").mkdir(parents=True)
        (root / "crates" / "group" / "crate-a" / "Cargo.toml").write_text("[package]\n")
        (crate / "lib.rs").write_text(declared)
        for path in files:
            dest = crate / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("#[test]\nfn a() {}")
        return root

    def test_a_legacy_or_unmounted_file_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.build(directory, "#[cfg(test)]\nmod orphan_tests;\n", ["orphan_tests.rs"])
            problems = module.check_orphans(root)
            self.assertTrue(any("tests/" in problem for problem in problems))

    def test_an_unmounted_tests_submodule_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.build(
                directory, "#[cfg(test)]\nmod tests;\n", ["tests/mod.rs", "tests/orphan.rs"]
            )
            problems = module.check_orphans(root)
            self.assertTrue(any("never run" in problem for problem in problems))

    def test_a_phantom_tests_dir_without_prod_files_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.build(directory, "", ["deep/mod.rs", "deep/tests/mod.rs"])
            (root / "crates" / "group" / "crate-a" / "src" / "deep" / "mod.rs").unlink()
            problems = module.check_orphans(root)
            self.assertTrue(any("production" in problem for problem in problems))

    def test_a_conventionally_mounted_file_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.build(
                directory,
                "#[cfg(test)]\nmod tests;\n",
                ["tests/mod.rs"],
            )
            self.assertEqual(module.check_orphans(root), [])

    def test_a_nested_tests_submodule_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.build(directory, "#[cfg(test)]\nmod tests;\n", ["tests/nested.rs"])
            (root / "crates" / "group" / "crate-a" / "src" / "tests" / "mod.rs").write_text(
                "mod nested;\n"
            )
            self.assertEqual(module.check_orphans(root), [])


class RoleTest(unittest.TestCase):
    def test_every_role_is_reachable_from_a_path(self):
        for path, expected in (
            ("crates/testing/cpu/host/tests/hybrid.rs", "fixture"),
            ("crates/foundation/ir/Cargo.toml", "plumbing"),
            ("tools/check/gate.sh", "plumbing"),
            ("crates/engine/runtime/tests/control_path.rs", "protocol"),
            ("crates/engine/runtime/tests/checkpoint_owner.rs", "protocol"),
            ("crates/engine/runtime/tests/runner.rs", "protocol"),
            ("crates/service/frontdoor/tests/isolation.rs", "protocol"),
            ("crates/service/cli/tests/smoke.rs", "service"),
            ("crates/backend/cuda/examples/model_smoke/mod.rs", "numeric"),
            ("tools/bench/cpu/src/engine/mod.rs", "benchmark"),
        ):
            with self.subTest(path=path):
                self.assertEqual(module.role(path), expected)

    def test_an_unknown_consumer_has_no_role(self):
        self.assertIsNone(module.role("crates/somewhere/new_tests.rs"))

    def test_an_unclassified_consumer_is_reported(self):
        recorded = inventory()
        current = inventory()
        current["executor_consumers"][0]["role"] = None
        problems = module.regressions(current, recorded)
        self.assertTrue(any("no removal role" in problem for problem in problems))

    def test_vendored_paths_are_not_consumers(self):
        for path in (
            "artifacts/sglang-compare/lib/python3.12/site-packages/einops/tests/test_ops.py",
            "artifacts/perf/report.py",
            "target/debug/build/x.py",
        ):
            with self.subTest(path=path):
                self.assertTrue(
                    path.startswith(module.SCAN_EXCLUDED_PREFIXES)
                    or any(part in path for part in module.SCAN_EXCLUDED_PARTS)
                )


class RatchetTest(unittest.TestCase):
    def test_inline_growth_in_src_is_refused(self):
        recorded = inventory(src=10)
        problems = module.regressions(inventory(src=11), recorded)
        self.assertTrue(any("inline test entries in src grew" in problem for problem in problems))

    def test_moving_a_mounted_body_next_to_its_module_is_progress(self):
        recorded = inventory(src=10)
        recorded["path_mounts"] = [{"crate": "crate-a", "file": "src/a.rs", "mount": "x.rs"}]
        moved = inventory(src=10)
        self.assertEqual(module.regressions(moved, recorded), [])

    def test_a_new_path_mount_is_refused(self):
        recorded = inventory()
        grown = inventory()
        grown["path_mounts"] = [{"crate": "crate-a", "file": "src/a.rs", "mount": "x.rs"}]
        problems = module.regressions(grown, recorded, root=Path("/nonexistent"))
        self.assertTrue(any("#[path] test mounts grew" in problem for problem in problems))

    def test_moving_tests_out_of_src_is_progress(self):
        recorded = inventory(src=10, tests=4)
        # Four entries left src and joined tests/: the plan's direction.
        moved = inventory(src=6, tests=8)
        self.assertEqual(module.regressions(moved, recorded), [])

    def test_losing_cases_is_refused_until_the_destination_is_recorded(self):
        recorded = inventory(src=10, tests=4)
        shrunk = inventory(src=10, tests=2)
        problems = module.regressions(shrunk, recorded)
        self.assertTrue(any("test entries fell" in problem for problem in problems))

    def test_a_relocated_consumer_is_not_a_new_dependency(self):
        # The migration moves these files by design; only the dependency surface matters.
        recorded = inventory(consumers=("a.rs",))
        moved = inventory(consumers=("unit/a.rs",))
        self.assertEqual(module.regressions(moved, recorded), [])

    def test_splitting_a_consumer_file_is_not_a_new_dependency(self):
        # Moving a block out of a source file turns one consumer into two, not into a dependency.
        recorded = inventory(consumers=("a.rs",))
        self.assertEqual(
            module.regressions(inventory(consumers=("a.rs", "unit/a.rs")), recorded), []
        )

    def test_a_new_executor_consumer_is_refused(self):
        recorded = inventory(consumers=("a.rs",))
        problems = module.regressions(inventory(consumers=("a.rs",), crate="h"), recorded)
        self.assertTrue(any("new dependency" in problem for problem in problems))

    def test_the_recorded_tree_passes_its_own_ratchet(self):
        # The committed snapshot must hold for the committed tree, or the gate is red on arrival.
        recorded = json.loads(module.SNAPSHOT.read_text())
        if module.uncommitted():
            # The record describes the committed corpus, so a dirty tree cannot be judged by it.
            self.skipTest("the working tree holds uncommitted files")
        self.assertEqual(module.regressions(module.collect(), recorded), [])


class RenderTest(unittest.TestCase):
    def test_the_table_ends_with_the_total(self):
        table = module.render(inventory())
        self.assertIn("| crate |", table)
        self.assertIn("**total**", table.splitlines()[-1])


if __name__ == "__main__":
    unittest.main()
