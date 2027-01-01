"""Architecture gates prevent model logic from returning to orchestration."""

import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

from layout import (
    CUDA_HOST,
    check_capture_literals,
    check_crate_table,
    check_cuda_host_ratchet,
    check_cuda_layering,
    check_dependency_closure,
    check_dflash2_containment,
    check_frontdoor_model_blindness,
    check_fusion_matchers,
    check_graph_walks,
    check_host_architecture_names,
    check_kernel_catalog_declarations,
    check_launcher_blindness,
    check_lowering_ownership,
    check_model_name_ratchet,
    check_node_views,
    check_ownership,
    check_quote_ownership,
    check_resident_order,
    check_sequence_record,
    check_single_public_paths,
    check_translations,
    check_workload_blindness,
    production_dependencies,
)


class TranslationTests(unittest.TestCase):
    def check(self, pages):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in pages.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            check_translations(root)

    def test_pages_that_link_to_each_other_pass(self):
        self.check(
            {
                "docs/a/b.md": "[zh](../zh/a/b.md)",
                "docs/zh/a/b.md": "[English](../../a/b.md)",
                "SECURITY.md": "[zh](docs/zh/SECURITY.md)",
                "docs/zh/SECURITY.md": "[English](../../SECURITY.md)",
            }
        )

    def test_a_translation_without_an_english_page_fails(self):
        with self.assertRaisesRegex(SystemExit, "translates no English page"):
            self.check({"docs/zh/a.md": "text"})

    def test_a_missing_language_switch_fails(self):
        with self.assertRaisesRegex(SystemExit, "no link to"):
            self.check({"docs/a.md": "text", "docs/zh/a.md": "[English](../a.md)"})


class OwnershipTests(unittest.TestCase):
    def test_allowed_dependencies(self):
        for member, deps in [
            ("crates/model/input", {"infer-core", "infer-ir", "infer-spi"}),
            ("crates/foundation/ggml-tables", set()),
            ("crates/model/format", {"infer-core", "infer-ir", "infer-ggml-tables"}),
            ("crates/backend/kernel-api", {"infer-core", "infer-ir", "infer-ggml-tables"}),
            ("crates/model/package", {"infer-format", "infer-spi"}),
            (
                "crates/model/providers",
                {"infer-models", "infer-model-input", "infer-model-recipes", "infer-spi"},
            ),
            ("crates/model/compiler", {"infer-ir", "infer-kernel-api"}),
            ("crates/engine/runtime", {"infer-compiler", "infer-state"}),
            ("crates/service/frontdoor", {"infer-model-input", "infer-runtime"}),
            (
                "crates/engine/workloads",
                {"infer-core", "infer-ir", "infer-spi", "infer-format"},
            ),
        ]:
            check_ownership(member, deps)

    def test_model_and_device_logic_cannot_leak_into_core(self):
        for member, dependency in [
            ("crates/model/compiler", "infer-model-recipes"),
            ("crates/model/package", "infer-compiler"),
            ("crates/model/package", "infer-model-recipes"),
            ("crates/model/package", "infer-model-input"),
            ("crates/model/providers", "infer-compiler"),
            ("crates/engine/runtime", "infer-models"),
            ("crates/engine/runtime", "infer-model-providers"),
            ("crates/service/frontdoor", "infer-model-providers"),
            ("crates/engine/scheduler", "infer-kernel-api"),
            ("crates/engine/state", "infer-backend-cuda"),
            ("crates/foundation/spi", "infer-runtime"),
            ("crates/backend/kernel-api", "infer-backend-cuda"),
            # I1: the common algorithm layer plans over the shared contracts only.
            ("crates/engine/workloads", "infer-backend-cuda"),
            ("crates/engine/workloads", "infer-backend-metal"),
            ("crates/engine/workloads", "infer-kernel-api"),
            ("crates/engine/workloads", "infer-runtime"),
            ("crates/engine/runtime", "infer-backend-cuda"),
            ("crates/engine/runtime", "infer-backend-metal"),
            ("crates/backend/cuda", "infer-scheduler"),
            ("crates/backend/cuda", "infer-workloads"),
            ("crates/backend/cuda", "infer-model-recipes"),
            ("crates/backend/cuda", "infer-service-spi"),
            ("crates/backend/metal", "infer-model-recipes"),
            ("crates/backend/metal", "infer-scheduler"),
            ("crates/backend/metal", "infer-workloads"),
            ("crates/foundation/spi", "infer-service-spi"),
            ("crates/service/spi", "infer-runtime"),
            ("crates/foundation/sampling", "infer-models"),
            ("crates/model/input", "infer-models"),
            ("crates/model/input", "infer-format"),
            ("crates/service/frontdoor", "infer-models"),
            ("crates/backend/metal", "infer-diagnose"),
            # The codebooks are pure data: nothing in, and only their two readers out.
            ("crates/foundation/ggml-tables", "infer-core"),
            ("crates/foundation/ggml-tables", "serde"),
            ("crates/foundation/ir", "infer-ggml-tables"),
            ("crates/engine/state", "infer-ggml-tables"),
        ]:
            with self.subTest(member=member), self.assertRaises(SystemExit):
                check_ownership(member, {dependency})

    def test_target_specific_dependencies_cannot_bypass_gate(self):
        dependencies = production_dependencies(
            {
                "dev-dependencies": {"infer-models": {}},
                "target": {"cfg(unix)": {"dependencies": {"infer-model-recipes": {}}}},
            }
        )
        self.assertEqual(dependencies, {"infer-model-recipes"})
        with self.assertRaises(SystemExit):
            check_ownership("crates/engine/runtime", dependencies)


class HostBoundaryTests(unittest.TestCase):
    BASELINE: ClassVar = {
        "Tensor<": 1,
        ".partition(": 0,
        ".generics(": 0,
        "cuda_core": 0,
        "CudaGraph": 0,
        "cutile": 0,
        "cuda_kernels::tile": 0,
    }

    def tree(self, source):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        host = root / CUDA_HOST
        host.mkdir(parents=True)
        (root / "crates/engine/runtime/src").mkdir(parents=True)
        (host / "lib.rs").write_text(source)
        return root

    def test_the_baseline_holds(self):
        check_cuda_host_ratchet(self.tree("let t: Tensor<f32>;"), self.BASELINE)

    def test_new_host_recording_fails(self):
        with self.assertRaisesRegex(SystemExit, "exceed the baseline"):
            check_cuda_host_ratchet(self.tree("Tensor<f32> Tensor<f32>"), self.BASELINE)

    def test_a_gain_must_lower_the_baseline(self):
        with self.assertRaisesRegex(SystemExit, "lower CUDA_HOST_TOKENS"):
            check_cuda_host_ratchet(self.tree(""), self.BASELINE)

    def test_only_artifact_catalogs_name_an_architecture(self):
        root = self.tree('let arch = "sm_120";')
        with self.assertRaisesRegex(SystemExit, "ask contract::target::Arch"):
            check_host_architecture_names(root)
        catalog = self.tree("// sm_120 in a comment")
        directory = catalog / CUDA_HOST / "launch/attention_mma"
        directory.mkdir(parents=True)
        (directory / "catalog.rs").write_text('"sm_120" => &[Self::Sm120],')
        with self.assertRaisesRegex(SystemExit, "ask contract::target::Arch"):
            check_host_architecture_names(catalog)

    def test_workload_branches_fail_but_comments_pass(self):
        check_workload_blindness(self.tree("// WorkloadKind stays elsewhere"))
        with self.assertRaisesRegex(SystemExit, "must not branch"):
            check_workload_blindness(self.tree("match kind { WorkloadKind::Embed => {} }"))

    def test_single_public_paths_rejects_double_export(self):
        check_single_public_paths("crates/example", "pub use storage::gguf;\n")
        with self.assertRaisesRegex(SystemExit, "double public path"):
            check_single_public_paths(
                "crates/example",
                "pub use storage::gguf;\npub use storage::gguf::{GgufPackage};\n",
            )

    def test_frontdoor_model_blindness_rejects_model_helpers(self):
        root = self.tree("")
        frontdoor = root / "crates/service/frontdoor/src"
        frontdoor.mkdir(parents=True)
        (frontdoor / "ok.rs").write_text("use infer_model_input::vision::prepare_encoder_image;\n")
        check_frontdoor_model_blindness(root)
        (frontdoor / "bad.rs").write_text("use infer_models::prepare_gemma4_image;\n")
        with self.assertRaisesRegex(SystemExit, "model-agnostic"):
            check_frontdoor_model_blindness(root)

    def test_kernel_cells_live_only_in_catalog_declarations(self):
        root = self.tree("")
        catalog = root / "crates/backend/cuda-kernels/src/contract"
        catalog.mkdir(parents=True)
        (catalog / "catalog.rs").write_text(
            "pub const A: KernelCell =\n"
            '    KernelCell::new(CellId::new("a"), F, KernelFramework::Aot, "a", R);\n'
        )
        metal_src = root / "crates/backend/metal/src"
        metal_src.mkdir(parents=True)
        (metal_src / "catalog.rs").write_text(
            "pub const M: KernelCell =\n"
            '    KernelCell::new(CellId::new("m"), F, KernelFramework::Msl, "m", R);\n'
        )
        host = root / CUDA_HOST
        (host / "ok.rs").write_text("// KernelFramework::Aot in a comment\nlet c = &A;\n")
        check_kernel_catalog_declarations(root)
        (metal_src / "bad.rs").write_text("if cell.framework() == KernelFramework::Msl {}\n")
        with self.assertRaisesRegex(SystemExit, "not on a cell's framework"):
            check_kernel_catalog_declarations(root)
        (metal_src / "bad.rs").unlink()
        for code, advice in (
            ("if cell.framework == KernelFramework::FlashInfer {}", "not on a cell's framework"),
            ('let id = CellId::new("a");', "name cells only"),
            ("let c = KernelCell::new(id, f, w, l, r);", "declare cells only"),
            ("let c = KernelCell::new (id, f, w, l, r);", "declare cells only"),
            ('const F: CellFamily = CellFamily::new("f");', "families only"),
            ("use infer_ir::kernel_catalog::KernelFramework;", "not on a cell's framework"),
            ("const S: ScratchFormula = ScratchFormula::Staging { a: 1 };", "cell scratch only"),
            (
                "const P: ScratchFormula = ScratchFormula::ProjectionSplitPartials { splits: 2 };",
                "cell scratch only",
            ),
            (
                "const Q: ScratchFormula = ScratchFormula::SparseSelection { index_bytes: 4 };",
                "cell scratch only",
            ),
            (
                "const R: ScratchFormula = ScratchFormula::SparseAttention { index_bytes: 4 };",
                "cell scratch only",
            ),
        ):
            (host / "bad.rs").write_text(code)
            with self.assertRaisesRegex(SystemExit, advice):
                check_kernel_catalog_declarations(root)
        (host / "bad.rs").unlink()
        for relative, forbidden, ok in (
            (
                "crates/backend/cuda/src/loading/budget.rs",
                "let rows = kv_heads * MAX_GROUPED_PARTS * GROUPED_ROWS;\n",
                "plan.add(&ATTENTION_DECODE_SPLIT_KV, shape(1))?;\n",
            ),
            (
                "crates/backend/cuda/src/resident/slot_batch/budget.rs",
                "let rows = kv_heads * MAX_STACKED_PARTS;\n",
                "attention_decode::cell_scratch(graph, weights, arch, 0)?;\n",
            ),
            (
                "crates/backend/cuda/src/resident/attention_decode/budget.rs",
                "let n = kv_heads * PARTIAL_SCALARS;\n",
                "plan.add(&ATTENTION_PREFILL_FA3_BF16, shape(64))?;\n",
            ),
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(forbidden)
            with self.assertRaisesRegex(SystemExit, "declared formulas"):
                check_kernel_catalog_declarations(root)
            path.write_text(ok)
            check_kernel_catalog_declarations(root)
        prompt = root / "crates/backend/cuda/src/resident/prompt_scratch.rs"
        prompt.parent.mkdir(parents=True, exist_ok=True)
        prompt.write_text("let elems = PREFILL_SPLIT_K * lanes * rows;\n")
        with self.assertRaisesRegex(SystemExit, "PROJECTION_NVFP4_LEGACY_SPLIT"):
            check_kernel_catalog_declarations(root)
        prompt.write_text("plan.add_projection(&PROJECTION_NVFP4_LEGACY_SPLIT, shape)?;\n")
        check_kernel_catalog_declarations(root)
        lanes = root / "crates/backend/cuda/src/resident/attention_lanes.rs"
        lanes.write_text("const PARTIAL_ROW_SCALARS: usize = 2;\n")
        with self.assertRaisesRegex(SystemExit, "ATTENTION_DECODE_LANES"):
            check_kernel_catalog_declarations(root)
        lanes.write_text("plan.add_shared_partial_rows(&ATTENTION_DECODE_LANES, geom, rows)?;\n")
        check_kernel_catalog_declarations(root)
        mma = root / "crates/backend/cuda/src/launch/attention_mma/catalog.rs"
        mma.parent.mkdir(parents=True, exist_ok=True)
        mma.write_text("if arch.admits(&ATTENTION_PREFILL_FA3_BF16) {}\n")
        with self.assertRaisesRegex(SystemExit, "KernelCatalog::eligible"):
            check_kernel_catalog_declarations(root)
        mma.write_text("let cells = catalog.eligible(&scenario, target);\n")
        check_kernel_catalog_declarations(root)
        for reg_path, forbidden, ok in (
            (
                "crates/foundation/spi/src/kernel.rs",
                "pub struct KernelRegistration { pub priority: i32 }\n",
                "pub struct KernelRegistration { pub workspace_bytes: u64 }\n",
            ),
            (
                "crates/backend/kernel-api/src/registry.rs",
                "let _ = k.estimated_ns;\n",
                "catalog.resolve_group(group, scenario, target, evidence)\n",
            ),
            (
                "crates/backend/cuda/src/registry.rs",
                "let _ = KernelRegistration { priority: 0 };\n",
                "let _ = KernelRegistration { workspace_bytes: 0 };\n",
            ),
            (
                "crates/backend/metal/src/registry.rs",
                "let _ = KernelRegistration { estimated_ns: 1 };\n",
                "let _ = KernelRegistration { workspace_bytes: 0 };\n",
            ),
        ):
            path = root / reg_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(forbidden)
            with self.assertRaisesRegex(SystemExit, "placeholder scores"):
                check_kernel_catalog_declarations(root)
            path.write_text(ok)
            check_kernel_catalog_declarations(root)


class ClosureTests(unittest.TestCase):
    """The layer rules hold for transitive production dependencies, not only direct edges."""

    def tree(self, crates):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        members = []
        for member, (name, dependencies, dev) in crates.items():
            (root / member).mkdir(parents=True)
            lines = [f'[package]\nname = "{name}"\n[dependencies]']
            lines += [f"{dependency}.workspace = true" for dependency in dependencies]
            lines += ["[dev-dependencies]"] + [
                f"{dependency}.workspace = true" for dependency in dev
            ]
            (root / member / "Cargo.toml").write_text("\n".join(lines) + "\n")
            members.append(member)
        listed = ", ".join(f'"{member}"' for member in members)
        (root / "Cargo.toml").write_text(f"[workspace]\nmembers = [{listed}]\n")
        return root

    def engine(self, middle_dependencies, dev=()):
        return self.tree(
            {
                "crates/engine/runtime": ("infer-runtime", ["infer-workloads"], []),
                "crates/engine/workloads": ("infer-workloads", middle_dependencies, list(dev)),
                "crates/model/package": ("infer-models", [], []),
            }
        )

    def test_an_indirect_model_dependency_fails(self):
        with self.assertRaisesRegex(SystemExit, "infer-runtime -> infer-models"):
            check_dependency_closure(self.engine(["infer-models"]), set())

    def test_dev_dependencies_do_not_count(self):
        check_dependency_closure(self.engine([], dev=["infer-models"]), set())

    def test_a_recorded_exception_holds_and_must_shrink(self):
        root = self.engine(["infer-models"])
        recorded = {"infer-runtime -> infer-models", "infer-workloads -> infer-models"}
        check_dependency_closure(root, recorded)
        with self.assertRaisesRegex(SystemExit, "no longer occur"):
            check_dependency_closure(self.engine([]), recorded)

    def test_a_renamed_dependency_is_resolved_to_its_package(self):
        root = self.engine([])
        manifest = root / "crates/engine/workloads/Cargo.toml"
        manifest.write_text(
            manifest.read_text().replace(
                "[dependencies]",
                '[dependencies]\nmodels = { package = "infer-models" }',
            )
        )
        with self.assertRaisesRegex(SystemExit, "infer-workloads -> infer-models"):
            check_dependency_closure(root, set())

    def test_direct_ownership_rules_hold_transitively(self):
        root = self.tree(
            {
                "crates/model/format": ("infer-format", ["infer-ir"], []),
                "crates/foundation/ir": ("infer-ir", ["infer-state"], []),
                "crates/engine/state": ("infer-state", [], []),
            }
        )
        with self.assertRaisesRegex(SystemExit, "infer-format -> infer-state"):
            check_dependency_closure(root, {"infer-ir -> infer-state"})


DISPATCH = "resident/capture.rs:record_fused_run"


class BackflowRatchetTests(unittest.TestCase):
    def tree(self, files):
        """A temporary repository root holding `files` (relative path to text)."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for relative, text in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root

    def test_model_names_may_only_fall_and_the_fall_is_recorded(self):
        files = {
            "crates/backend/x/src/lib.rs": "// qwen\nfn gemma_path() {}\nstruct HyperConnection;\n",
            "crates/backend/x/src/tests/mod.rs": "// dflash dspine\n",
        }
        root = self.tree(files)
        check_model_name_ratchet(root, {"crates/backend/x/src": 3})
        for baseline, message in ((2, "exceed the baseline"), (4, "fell to 3")):
            with self.subTest(baseline=baseline), self.assertRaisesRegex(SystemExit, message):
                check_model_name_ratchet(root, {"crates/backend/x/src": baseline})

    def test_every_backend_and_engine_crate_is_counted(self):
        root = self.tree(
            {
                "crates/backend/x/src/lib.rs": "fn x() {}\n",
                "crates/engine/y/src/lib.rs": "// qwen\n",
            }
        )
        with self.assertRaisesRegex(SystemExit, "missing .*crates/engine/y/src"):
            check_model_name_ratchet(root, {"crates/backend/x/src": 0})
        with self.assertRaisesRegex(SystemExit, "gone .*crates/backend/z/src"):
            check_model_name_ratchet(
                root,
                {"crates/backend/x/src": 0, "crates/engine/y/src": 1, "crates/backend/z/src": 0},
            )

    def test_a_cuda_module_uses_only_the_modules_below_it(self):
        direct = "use crate::executor::Owner;\n"
        grouped = "use crate::{\n    device::{Device, error},\n    executor::Owner,\n};\n"
        parent = "use super::super::executor::Owner;\n"
        split = "use super::{y, super::{device, executor::Owner}};\n"
        lifted = "use crate::Owner;\n"
        facade = "mod executor;\npub use executor::Owner;\n"
        for text in (direct, grouped, parent, split, lifted):
            root = self.tree({f"{CUDA_HOST}/resident/x.rs": text, f"{CUDA_HOST}/lib.rs": facade})
            with (
                self.subTest(text),
                self.assertRaisesRegex(SystemExit, "resident/x.rs -> executor"),
            ):
                check_cuda_layering(root)
        downward = self.tree(
            {
                f"{CUDA_HOST}/mlp/x.rs": "use crate::{device::executor, buffers};\n",
                f"{CUDA_HOST}/resident/block.rs": "/* use crate::{ */ use super::x;\n",
                f"{CUDA_HOST}/resident/tests/x.rs": direct,
                f"{CUDA_HOST}/resident/doc.rs": "/// See crate::executor.\n",
            }
        )
        check_cuda_layering(downward)
        with self.assertRaisesRegex(SystemExit, "no place in CUDA_LAYERS"):
            check_cuda_layering(self.tree({f"{CUDA_HOST}/extra.rs": ""}))

    def test_launch_and_tuning_may_not_read_a_model_graph(self):
        for module in ("launch/x", "tuning/x", "tuning"):
            path = f"{CUDA_HOST}/{module}.rs"
            check_launcher_blindness(self.tree({path: "fn record(rows: usize) {}\n"}))
            with self.subTest(module), self.assertRaisesRegex(SystemExit, "read a model graph"):
                check_launcher_blindness(self.tree({path: "fn fits(g: &DataflowGraph) {}\n"}))

    def test_resident_modules_may_not_form_a_cycle(self):
        lower = {f"{CUDA_HOST}/resident/a.rs": "use super::{b::Item, c};\n"}
        facade = {f"{CUDA_HOST}/resident/mod.rs": "pub use a::{Graph, Row as Lane};\n"}
        for name, text in (
            ("b.rs", "use crate::resident::a::Row;\n"),
            ("b.rs", "fn f() -> super::Graph {}\n"),
            ("b.rs", "use crate::resident::{Lane};\n"),
            ("b/deep.rs", "use crate::{buffers, resident::{a as low}};\n"),
            ("b/mod.rs", "use super::a;\n"),
        ):
            root = self.tree({**lower, **facade, f"{CUDA_HOST}/resident/{name}": text})
            with self.subTest(text), self.assertRaisesRegex(SystemExit, "a <- b <- a|b <- a <- b"):
                check_resident_order(root)
        for text in ("use crate::resident;\n", "use super as up;\n", "use super::{self as up};\n"):
            root = self.tree({f"{CUDA_HOST}/resident/b.rs": text})
            with self.subTest(text), self.assertRaisesRegex(SystemExit, "import modules of"):
                check_resident_order(root)
        for name, text in (
            ("b.rs", "#[cfg(test)]\nuse super::a;\n"),
            ("b/deep.rs", "use super::a;\n"),
            ("b/tests/x.rs", "use crate::resident::a;\n"),
        ):
            with self.subTest(text):
                check_resident_order(self.tree({**lower, f"{CUDA_HOST}/resident/{name}": text}))

    def test_admission_may_only_lose_size_products(self):
        text = "/// mul(a, b)\nfn mul(a: u64) {}\nmul(rows, a.checked_mul(4)?)? + *b\n* *c;\n"
        root = self.tree({f"{CUDA_HOST}/loading/budget.rs": text})
        check_quote_ownership(root, baseline=3)
        for baseline, message in ((2, "beside its allocation"), (4, "lower QUOTE_PRODUCTS")):
            with self.subTest(baseline), self.assertRaisesRegex(SystemExit, message):
                check_quote_ownership(root, baseline=baseline)

    def test_node_matches_outside_a_view_may_only_shrink(self):
        text = "a.op == TensorOp::Linear || matches!(b, TensorOp::Linear)\n// TensorOp::Linear\n"
        view = "resident/view.rs"
        root = self.tree({f"{CUDA_HOST}/resident/plan.rs": text, f"{CUDA_HOST}/{view}": text})
        check_node_views(root, {"Linear": (view, 2)})
        for baseline, message in ((1, "read the node through"), (3, "lower NODE_VIEWS")):
            with self.subTest(baseline), self.assertRaisesRegex(SystemExit, message):
                check_node_views(root, {"Linear": (view, baseline)})

    def test_captures_walking_the_graph_themselves_are_rejected(self):
        plan = "let plan = QuantPairPlan::new(graph, weights);\n// QuantPairPlan::new(\n"
        check_graph_walks(self.tree({f"{CUDA_HOST}/resident/walk.rs": plan}))
        root = self.tree(
            {f"{CUDA_HOST}/resident/walk.rs": plan, f"{CUDA_HOST}/resident/capture.rs": plan}
        )
        with self.assertRaisesRegex(SystemExit, "use resident/walk.rs"):
            check_graph_walks(root)

    def test_lowering_primitives_stay_inside_resident_lowered(self):
        allowed = {
            f"{CUDA_HOST}/resident/lowered.rs": "use super::dispatch::dispatch32_with;\n",
            f"{CUDA_HOST}/resident/lowered/nodes.rs": (
                "use crate::resident::attention_lowering::lower as lower_attn;\n"
                "use crate::resident::recurrent_lowering::lower as lower_rec;\n"
                "let _ = dispatch32_with(node, f, g);\n"
            ),
            f"{CUDA_HOST}/resident/lowered/fused.rs": (
                "use crate::resident::capture::FUSED_RUN_ORDER;\nfor entry in FUSED_RUN_ORDER {}\n"
            ),
            f"{CUDA_HOST}/resident/attention_lowering.rs": "pub fn lower() {}\n",
            f"{CUDA_HOST}/resident/recurrent_lowering.rs": "pub fn lower() {}\n",
            f"{CUDA_HOST}/resident/dispatch.rs": "pub fn dispatch32_with() {}\n",
            f"{CUDA_HOST}/resident/capture.rs": (
                "/// Docs mention FUSED_RUN_ORDER.\npub const FUSED_RUN_ORDER: &[usize] = &[];\n"
            ),
            f"{CUDA_HOST}/resident/capture/attention.rs": (
                "use crate::resident::attention_lowering::{Lowering, decode_plan};\n"
                "#[cfg(test)] use crate::resident::attention_lowering::lower;\n"
            ),
            f"{CUDA_HOST}/resident/capture/state.rs": (
                "use crate::resident::recurrent_lowering::{Delta, Lowering, Recurrence};\n"
            ),
            f"{CUDA_HOST}/registry.rs": (
                'const MAP: (&str, &str) = ("attention_lowering::lower", '
                '"recurrent_lowering::lower");\n'
            ),
            f"{CUDA_HOST}/resident/tests/lowering.rs": (
                "use super::super::attention_lowering::lower;\n"
                "let _ = dispatch32(node, weights);\n"
                "let _ = FUSED_RUN_ORDER;\n"
            ),
        }
        check_lowering_ownership(self.tree(allowed))
        for relative, text, expected in (
            (
                "resident/capture/attention.rs",
                "let _ = attention_lowering::lower(mode, None, prep);\n",
                "attention_lowering::lower",
            ),
            (
                "resident/capture/attention.rs",
                "use crate::resident::attention_lowering::{Lowering, lower as l};\n",
                "attention_lowering::lower",
            ),
            (
                "resident/capture/attention.rs",
                "use crate::resident::attention_lowering::*;\n",
                "attention_lowering::lower",
            ),
            (
                "resident/capture/state.rs",
                "let _ = recurrent_lowering::lower(rec, mode);\n",
                "recurrent_lowering::lower",
            ),
            (
                "resident/recurrent_prefill/workspace.rs",
                "use super::super::recurrent_lowering::{Lowering, lower};\n",
                "recurrent_lowering::lower",
            ),
            (
                "resident/planning/dispatch_audit.rs",
                "use crate::resident::dispatch::{Dispatch32, dispatch32};\n",
                "dispatch32",
            ),
            (
                "resident/batch/prompt.rs",
                "let _ = dispatch32_with(node, f, g);\n",
                "dispatch32",
            ),
            (
                "resident/batch/slots.rs",
                "use super::dispatch::*;\n",
                "dispatch32",
            ),
            (
                "resident/batch/slots.rs",
                "for entry in FUSED_RUN_ORDER {}\n",
                "FUSED_RUN_ORDER",
            ),
            (
                "resident/capture.rs",
                "pub const FUSED_RUN_ORDER: &[usize] = &[];\n"
                "fn run() { for _ in FUSED_RUN_ORDER {} }\n",
                "uses FUSED_RUN_ORDER outside its declaration",
            ),
            (
                "resident/planning/dispatch_audit.rs",
                "let _ = catalog.provenance(candidates, &scenario, target);\n",
                "catalog.provenance",
            ),
            (
                "resident/planning/dispatch_audit.rs",
                "use crate::resident::projection_lowering::candidates;\n",
                "projection_lowering::candidates",
            ),
            (
                "resident/planning/dispatch_audit.rs",
                "use crate::resident::attention_lowering::prefill_candidates;\n",
                "attention_lowering::candidates",
            ),
        ):
            root = self.tree({**allowed, f"{CUDA_HOST}/{relative}": text})
            with self.subTest((relative, expected)), self.assertRaisesRegex(SystemExit, expected):
                check_lowering_ownership(root)

    def test_capture_literals_stay_in_constructors_and_may_only_shrink(self):
        home = (
            "fn a() { Capture { x: 1 }; }\n"
            "fn b() { Capture { x: 2 }; }\n"
            "// Capture { x: 3 }\n"
            "struct PromptCapture { x: usize }\n"
            "let _ = PromptCapture { x: 0 };\n"
        )
        other = "fn c() { Capture { x: 1 }; }\nstruct Capture<'a> { x: &'a u8 }\n"
        root = self.tree(
            {
                f"{CUDA_HOST}/resident/batch/mod.rs": home,
                f"{CUDA_HOST}/resident/ragged_program.rs": other,
                f"{CUDA_HOST}/resident/tests/capture.rs": other,
            }
        )
        check_capture_literals(root, constructors=2, outside=1)
        for constructors, outside, message in (
            (1, 1, "exceed the baseline 1"),
            (3, 1, "lower CAPTURE_CONSTRUCTORS"),
            (2, 0, "exceed the baseline 0"),
            (2, 2, "lower CAPTURE_LITERALS"),
        ):
            with self.subTest((constructors, outside)), self.assertRaisesRegex(SystemExit, message):
                check_capture_literals(root, constructors=constructors, outside=outside)

    def test_only_the_record_holds_a_sequences_capacity_and_tokens(self):
        fields = "{\n    capacity: usize,\n    history: Vec<u32>,\n}\n"
        check_sequence_record(
            self.tree(
                {
                    "crates/backend/executor/src/record.rs": f"pub struct SequenceRecord {fields}",
                    "crates/backend/x/src/saved.rs": f"#[derive(Serialize)]\nstruct Saved {fields}",
                    "crates/backend/x/src/view.rs": (
                        "mod a {\n    struct View {\n        capacity: usize,\n    }\n"
                        "    struct Rows {\n        rows: Vec<u32>,\n    }\n}\n"
                    ),
                }
            )
        )
        for text in (
            f"struct State<B> {fields}",
            f"struct State<F: Fn()> {fields}",
            "mod a {\n    #[derive(Serialize)]\n    struct Saved {\n        id: u64,\n    }\n"
            f"struct State {fields}}}",
        ):
            copy = self.tree({"crates/backend/x/src/state.rs": text})
            with (
                self.subTest(text),
                self.assertRaisesRegex(SystemExit, "state.rs: State.*hold a `SequenceRecord`"),
            ):
                check_sequence_record(copy)

    def test_the_layout_chapter_lists_exactly_the_workspace_crates(self):
        manifest = '[workspace]\nmembers = ["crates/a/x", "crates/a/y", "tools/z"]\n'
        chapter = "docs/architecture/layout.md"
        rows = "| `crates/a/x` | `x` | X |\n| `crates/a/y` | `y` | Y |\n"
        check_crate_table(self.tree({"Cargo.toml": manifest, chapter: rows}))
        for table, message in (
            ("| `crates/a/x` | `x` | X |\n", "missing .*crates/a/y"),
            (rows + "| `crates/a/w` | `w` | W |\n", "unknown .*crates/a/w"),
        ):
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                check_crate_table(self.tree({"Cargo.toml": manifest, chapter: table}))

    def test_a_new_dflash2_importer_is_rejected_but_the_draft_entry_may_import(self):
        reach = "use crate::resident::block_draft::Engine;\n"
        legacy = "use crate::resident::dflash2::Engine;\n"
        check_dflash2_containment(
            self.tree({f"{CUDA_HOST}/executor/drafter.rs": reach}), importers=set()
        )
        for relative, text in (
            ("executor/new.rs", reach),
            ("executor/legacy.rs", legacy),
            ("executor/alias.rs", "use crate::resident::{arena, block_draft as df};\n"),
            ("resident/block_draft_bridge.rs", reach),
        ):
            root = self.tree({f"{CUDA_HOST}/{relative}": text})
            with self.subTest(relative), self.assertRaisesRegex(SystemExit, "reach into"):
                check_dflash2_containment(root, importers=set())
        inside = self.tree({f"{CUDA_HOST}/resident/block_draft/mod.rs": reach})
        check_dflash2_containment(inside, importers=set())
        comment = self.tree({f"{CUDA_HOST}/executor/doc.rs": "/// See block_draft::Engine.\n"})
        check_dflash2_containment(comment, importers=set())
        with self.assertRaisesRegex(SystemExit, "no longer reach"):
            check_dflash2_containment(comment, importers={"executor/doc.rs"})

    def test_a_dispatcher_may_not_try_a_new_matcher(self):
        capture = (
            "fn record_fused_run(&self, graph: &DataflowGraph, index: usize, state: RunState)\n"
            "    -> Result<usize> {\n"
            "    // record_mentioned(graph) in a comment is not a call\n"
            "    let a = self.record_known(graph, index)?;\n"
            "    if a > 0 { return Ok(a); }\n"
            "    self.try_record_new(graph, index)\n"
            "}\n"
        )
        root = self.tree({f"{CUDA_HOST}/resident/capture.rs": capture})
        check_fusion_matchers(root, {DISPATCH: {"record_known", "try_record_new"}}, set())
        with self.assertRaisesRegex(SystemExit, "new .*matchers .*try_record_new"):
            check_fusion_matchers(root, {DISPATCH: {"record_known"}}, set())
        with self.assertRaisesRegex(SystemExit, "left the"):
            check_fusion_matchers(
                root, {DISPATCH: {"record_known", "try_record_new", "record_gone"}}, set()
            )
        with self.assertRaisesRegex(SystemExit, "dispatcher .* is gone"):
            check_fusion_matchers(root, {"resident/capture.rs:record_other": set()}, set())

    def test_a_new_graph_matcher_anywhere_in_resident_is_rejected(self):
        matcher = (
            "impl Capture {\n    fn match_fresh<'a>(\n        &self,\n"
            "        nodes: &'a [TensorNode],\n        rows: [usize; 2],\n"
            "    ) -> Option<usize> { None }\n}\n"
        )
        root = self.tree(
            {
                f"{CUDA_HOST}/resident/capture.rs": "fn record_fused_run() {}\n",
                f"{CUDA_HOST}/resident/fresh.rs": matcher,
                f"{CUDA_HOST}/resident/tests/mod.rs": matcher.replace("fresh", "test_only"),
            }
        )
        found = {"resident/fresh.rs:match_fresh"}
        check_fusion_matchers(root, {DISPATCH: set()}, found)
        with self.assertRaisesRegex(SystemExit, "new hand-written .*match_fresh"):
            check_fusion_matchers(root, {DISPATCH: set()}, set())
        with self.assertRaisesRegex(SystemExit, "left the hand-written"):
            check_fusion_matchers(root, {DISPATCH: set()}, found | {"resident/x.rs:match_gone"})

    def test_a_recorder_of_a_declared_fused_run_pattern_is_allowed(self):
        capture = (
            "fn record_fused_run(&self, graph: &DataflowGraph, index: usize, state: RunState)\n"
            "    -> Result<usize> {\n"
            "    self.record_declared(graph, index)\n"
            "}\n"
            "fn record_declared(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {\n"
            "    let Some(run) = FusedRun::at(graph, index) else { return Ok(0) };\n"
            "    Ok(run.len())\n"
            "}\n"
        )
        root = self.tree({f"{CUDA_HOST}/resident/capture.rs": capture})
        check_fusion_matchers(root, {DISPATCH: set()}, set())

    def test_mentioning_fused_run_in_a_comment_does_not_exempt_a_matcher(self):
        capture = (
            "fn record_fused_run(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {\n"
            "    self.record_sneaky(graph, index)\n"
            "}\n"
            "fn record_sneaky(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {\n"
            "    // TODO: FusedRun::at\n"
            "    Ok(0)\n"
            "}\n"
        )
        root = self.tree({f"{CUDA_HOST}/resident/capture.rs": capture})
        with self.assertRaisesRegex(SystemExit, "record_sneaky"):
            check_fusion_matchers(root, {DISPATCH: set()}, set())

    def test_fused_run_recorders_only_called_through_single_dispatcher(self):
        capture = (
            "fn record_fused_run(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {\n"
            "    self.record_dense_group(graph, index)\n"
            "}\n"
            "fn record_dense_group(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {\n"
            "    let _ = FusedRun::at(graph, index);\n"
            "    Ok(0)\n"
            "}\n"
        )
        bypass = (
            "fn other(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {\n"
            "    self.record_dense_group(graph, index)\n"
            "}\n"
        )
        check_fusion_matchers(
            self.tree({f"{CUDA_HOST}/resident/capture.rs": capture}), {DISPATCH: set()}, set()
        )
        with self.assertRaisesRegex(
            SystemExit, "route through resident/capture.rs:record_fused_run"
        ):
            check_fusion_matchers(
                self.tree(
                    {
                        f"{CUDA_HOST}/resident/capture.rs": capture,
                        f"{CUDA_HOST}/resident/slot_batch/verify.rs": bypass,
                    }
                ),
                {DISPATCH: set()},
                set(),
            )


if __name__ == "__main__":
    unittest.main()
