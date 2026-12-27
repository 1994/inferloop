"""The operator coverage gate: CPU references and per-backend gaps stay explicit."""

import shutil
import tempfile
import unittest
from pathlib import Path

import coverage


class CoverageTest(unittest.TestCase):
    def tree(self) -> Path:
        """A copy of the files the gate reads, so a scene can edit one of them."""
        root = Path(tempfile.mkdtemp())
        paths = [coverage.DATAFLOW, coverage.METAL_LOWERING, *coverage.REGISTRIES.values()]
        for relative in paths:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(coverage.ROOT / relative, target)
        shutil.copytree(coverage.ROOT / coverage.REFERENCE, root / coverage.REFERENCE)
        self.addCleanup(shutil.rmtree, root)
        return root

    def edit(self, path: Path, old: str, new: str):
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def test_the_tree_matches_the_listed_gaps(self):
        coverage.check_coverage()

    def test_an_operator_without_a_cpu_reference_is_rejected(self):
        root = self.tree()
        for file in (root / coverage.REFERENCE).rglob("*.rs"):
            file.write_text(file.read_text().replace("TensorOp::Concat", "TensorOp::Gone"))
        with self.assertRaises(SystemExit) as raised:
            coverage.check_coverage(root)
        self.assertIn("without a CPU reference: ['Concat']", str(raised.exception))

    def test_a_backend_gap_must_be_listed(self):
        root = self.tree()
        self.edit(root / coverage.REGISTRIES["cuda"], "Operation::Concat,", "")
        with self.assertRaises(SystemExit) as raised:
            coverage.check_coverage(root)
        self.assertIn("cuda does not implement ['Concat']", str(raised.exception))

    def test_an_implemented_operator_must_leave_the_list(self):
        root = self.tree()
        listed = {"cuda": {"Concat": "test"}, "metal": coverage.UNSUPPORTED["metal"]}
        with self.assertRaises(SystemExit) as raised:
            coverage.check_coverage(root, unsupported=listed)
        self.assertIn("cuda now implements ['Concat']", str(raised.exception))

    def test_a_metal_lowering_rejection_must_be_explained(self):
        root = self.tree()
        lowering = root / coverage.METAL_LOWERING
        self.edit(
            lowering,
            "            TensorOp::MediaFeature { index } => "
            "Self::MediaFeature(MediaFeatureArgs {\n"
            "                width,\n"
            "                active: 0,\n"
            "                index: word(*index)?,\n"
            "            }),",
            "            TensorOp::MediaFeature { .. } => Self::unsupported(&node.op)?,",
        )
        with self.assertRaises(SystemExit) as raised:
            coverage.check_coverage(root, rejected={"metal": {}})
        self.assertIn("cannot lower ['MediaFeature']", str(raised.exception))

    def test_a_variant_needs_an_operation_arm(self):
        root = self.tree()
        self.edit(root / coverage.DATAFLOW, "            Self::Concat => O::Concat,\n", "")
        with self.assertRaises(SystemExit) as raised:
            coverage.check_coverage(root)
        self.assertIn("disagree: ['Concat']", str(raised.exception))

    def test_a_rejected_operator_variant_must_be_listed(self):
        root = self.tree()
        lowering = root / coverage.METAL_LOWERING
        self.edit(
            lowering,
            "            TensorOp::MoeRoute {\n                experts,",
            "            TensorOp::MoeRoute { normalize: false, .. } => {\n"
            "                return Err(Error::unsupported(\n"
            '                    "no dense kernel ABI for unnormalized routing",\n'
            "                ));\n            }\n"
            "            TensorOp::MoeRoute {\n                experts,",
        )
        with self.assertRaises(SystemExit) as raised:
            coverage.check_coverage(root)
        self.assertIn("unnormalized routing", str(raised.exception))

    def test_a_lowered_variant_must_leave_the_list(self):
        root = self.tree()
        listed = {"metal": {**coverage.REJECTED_VARIANTS["metal"], "sigmoid routing": "test"}}
        with self.assertRaises(SystemExit) as raised:
            coverage.check_coverage(root, variants=listed)
        self.assertIn("differ from REJECTED_VARIANTS", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
