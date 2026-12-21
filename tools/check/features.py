"""Backend features: which optional capabilities each production backend implements.

`BackendProvider` gives optional methods default bodies that do nothing, so a backend that never
implements one keeps working, only slower or with less insight, and nothing says so. Each
production backend declares every `BackendFeature` in an exhaustive match (`features.rs`); this
gate prints the resulting matrix and checks the declarations against the source:

- every feature is declared exactly once per backend, with no catch-all arm;
- a feature declared implemented overrides at least one of its SPI methods, and one declared
  unsupported overrides none (a feature with no SPI method, such as device greedy tokens or device
  sampling, is checked only for its declaration);
- the number of unsupported features per backend matches `UNSUPPORTED_COUNT`, so implementing one
  lowers the count in the same change and adding a gap is visible in review.

CUDA builds only on Linux and Metal only on macOS, so this reads both declarations as source.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FEATURES = "crates/foundation/spi/src/features.rs"
BACKENDS = {
    "cuda": "crates/backend/cuda/src",
    "metal": "crates/backend/metal/src",
}
# The SPI methods whose override implements each feature.
METHODS = {
    "CompletionWaker": ["set_waker"],
    "CompletionTiming": ["completion_timing"],
    "DeviceTiming": ["device_timing"],
    "NodeTiming": [],
    "DeviceGreedyToken": [],
    "DeviceSampling": [],
    "PrefixReuse": ["reuse_prefix", "reuse_prefix_shared"],
    "RecomputePreemption": ["supports_recompute_preemption"],
    "ExecutionCheckpoint": ["capture_execution_state", "restore_execution_state"],
    "ControlCheckpoint": ["supports_control_checkpoint"],
    "Multimodal": ["supports_multimodal", "image_preprocessing"],
    "Speculation": ["speculation_capability"],
    "StateRecipe": ["state_recipe"],
}
# Unsupported features per backend. Exact: implementing one lowers its count here.
UNSUPPORTED_COUNT = {"cuda": 0, "metal": 1}

ARM = re.compile(
    r"((?:\|?\s*BackendFeature::\w+\s*)+)=>\s*\{?\s*FeatureSupport::(Implemented|Unsupported)"
)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def declared_features(root=ROOT):
    """The `BackendFeature` variants, in declaration order."""
    source = (root / FEATURES).read_text()
    enum = source[source.index("pub enum BackendFeature") :]
    enum = enum[: enum.index("\n}\n")]
    return re.findall(r"^    ([A-Z]\w*),", enum, re.M)


def declarations(path):
    """Each feature a backend's `feature` match names, and whether it is implemented."""
    source = path.read_text()
    body = source[source.index("match feature {") :]
    require("_ =>" not in body, f"{path}: declare every feature; no catch-all arm")
    found = {}
    for variants, support in ARM.findall(body):
        for variant in re.findall(r"BackendFeature::(\w+)", variants):
            require(variant not in found, f"{path}: {variant} declared twice")
            found[variant] = support == "Implemented"
    return found


def overridden_methods(path):
    """Function names defined in a backend crate's production sources."""
    names = set()
    for file in sorted(path.rglob("*.rs")):
        if "test" in file.name or "tests" in file.parts:
            continue
        names.update(re.findall(r"\bfn (\w+)\s*[<(]", file.read_text()))
    return names


def check_features(root=ROOT, unsupported_count=None):
    """Every backend declares every feature, consistently with the methods it overrides."""
    unsupported_count = UNSUPPORTED_COUNT if unsupported_count is None else unsupported_count
    features = declared_features(root)
    require(
        set(features) == set(METHODS),
        f"{FEATURES}: update METHODS for {sorted(set(features) ^ set(METHODS))}",
    )
    matrix = {}
    for backend, source in BACKENDS.items():
        path = root / source / "features.rs"
        declared = declarations(path)
        require(
            set(declared) == set(features),
            f"{path}: undeclared or unknown features {sorted(set(declared) ^ set(features))}",
        )
        methods = overridden_methods(root / source)
        for feature, implemented in declared.items():
            overrides = [name for name in METHODS[feature] if name in methods]
            if not METHODS[feature]:
                continue
            require(
                bool(overrides) == implemented,
                f"{path}: {feature} is declared {'implemented' if implemented else 'unsupported'} "
                f"but {backend} {'overrides none of' if implemented else 'overrides'} "
                f"{overrides or METHODS[feature]}",
            )
        gaps = sum(not implemented for implemented in declared.values())
        require(
            gaps == unsupported_count[backend],
            f"tools/check/features.py: {backend} declares {gaps} unsupported features; "
            f"set UNSUPPORTED_COUNT to {gaps} after review",
        )
        matrix[backend] = declared
    width = max(map(len, features))
    print(f"Backend features: {len(features)} optional features")
    print(f"  {'':{width}}  " + "  ".join(f"{backend:5}" for backend in matrix))
    for feature in features:
        cells = "  ".join(f"{'yes' if matrix[backend][feature] else 'no':5}" for backend in matrix)
        print(f"  {feature:{width}}  {cells}")


if __name__ == "__main__":
    check_features()
