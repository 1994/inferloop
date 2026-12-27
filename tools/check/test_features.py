"""The backend feature gate: every optional feature is declared, consistently with the source."""

import shutil
import tempfile
import unittest
from pathlib import Path

import features


class FeaturesTest(unittest.TestCase):
    def tree(self) -> Path:
        """A copy of the sources the gate reads, so a scene can edit one of them."""
        root = Path(tempfile.mkdtemp())
        target = root / features.FEATURES
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(features.ROOT / features.FEATURES, target)
        for source in features.BACKENDS.values():
            shutil.copytree(features.ROOT / source, root / source)
        self.addCleanup(shutil.rmtree, root)
        return root

    def edit(self, path: Path, old: str, new: str):
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def rejected(self, root: Path) -> str:
        with self.assertRaises(SystemExit) as raised:
            features.check_features(root)
        return str(raised.exception)

    def test_the_tree_declares_every_feature_consistently(self):
        features.check_features()

    def test_a_catch_all_arm_is_rejected(self):
        root = self.tree()
        path = root / features.BACKENDS["metal"] / "features.rs"
        self.edit(path, "BackendFeature::DeviceSampling =>", "_ =>")
        self.assertIn("no catch-all arm", self.rejected(root))

    def test_a_feature_declared_implemented_needs_its_method(self):
        root = self.tree()
        provider = root / features.BACKENDS["metal"] / "executor/provider.rs"
        self.edit(provider, "fn set_waker(", "fn install_waker(")
        self.assertIn("CompletionWaker is declared implemented", self.rejected(root))

    def test_a_feature_declared_unsupported_must_not_override_its_method(self):
        root = self.tree()
        path = root / features.BACKENDS["metal"] / "features.rs"
        self.edit(
            path,
            "        | BackendFeature::Multimodal => FeatureSupport::Implemented,",
            "        => FeatureSupport::Implemented,\n"
            '        BackendFeature::Multimodal => FeatureSupport::Unsupported { reason: "x" },',
        )
        self.assertIn("Multimodal is declared unsupported", self.rejected(root))

    def test_a_wrapper_that_leaves_a_method_to_its_default_is_rejected(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        for source in [features.PROVIDER, *features.WRAPPERS]:
            (root / source).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(features.ROOT / source, root / source)
        features.check_wrappers(root)
        self.edit(root / features.WRAPPERS[0], "    fn free_state_bytes(", "    fn free_bytes(")
        with self.assertRaises(SystemExit) as raised:
            features.check_wrappers(root)
        self.assertIn("define free_state_bytes", str(raised.exception))

    def test_the_unsupported_count_is_exact(self):
        actual = features.UNSUPPORTED_COUNT["cuda"]
        expected = dict(features.UNSUPPORTED_COUNT)
        expected["cuda"] = actual + 1
        with self.assertRaises(SystemExit) as raised:
            features.check_features(unsupported_count=expected)
        self.assertIn(f"set UNSUPPORTED_COUNT to {actual}", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
