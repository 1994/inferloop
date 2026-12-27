"""Backend features: which optional capabilities each production backend implements.

`BackendProvider` gives optional methods default bodies that do nothing, so a backend that never
implements one keeps working, only slower or with less insight, and nothing says so. Each
production backend declares every `BackendFeature` in an exhaustive match (`features.rs`); this
gate prints the resulting matrix and checks the declarations against the source:

- every feature is declared exactly once per backend, with no catch-all arm;
- a feature declared implemented overrides at least one of its SPI methods, and one declared
  unsupported overrides none (a feature with neither a method nor a fact, such as device sampling,
  speculation or recompute preemption, is checked only for its declaration);
- a feature that is a fact of the loaded model is stated in the backend's `BackendDescription`
  exactly when it is declared implemented;
- a backend that wraps another one defines every `BackendProvider` method, so no call falls
  through to a default body that answers for the wrapper instead of the wrapped backend;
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
    "PrefixReuse": ["reuse_prefix"],
    "RecomputePreemption": [],
    "ExecutionCheckpoint": ["capture_execution_state", "restore_execution_state"],
    "ControlCheckpoint": ["capture_execution_state", "restore_execution_state"],
    "Multimodal": [],
    "Speculation": [],
    "StateRecipe": [],
}
# The `BackendDescription` field that states each feature which is a fact of the loaded model.
FACTS = {"Multimodal": "multimodal", "StateRecipe": "state_recipe"}
PROVIDER = "crates/foundation/spi/src/backend.rs"
# Backends that wrap another backend.
WRAPPERS = [
    "crates/engine/runtime/src/runner/control.rs",
    "crates/service/cli/src/backend/selected.rs",
]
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


def described_facts(path):
    """Fields a backend's `BackendDescription` literal states as something other than absent."""
    literal = re.compile(r"\bBackendDescription \{\n(.*?)\n( *)\}\)?\n", re.S)
    for file in sorted(path.rglob("*.rs")):
        if "tests" in file.parts:
            continue
        for body, _ in literal.findall(file.read_text()):
            if "identity:" not in body:
                continue
            fields = dict(re.findall(r"^ {8}(\w+)(?::\s*([^\n]*))?,?$", body, re.M))
            return {name for name, value in fields.items() if value not in ("None,", "false,")}
    raise SystemExit(f"{path}: no BackendDescription literal")


def block(source, start):
    """The item beginning with `start`, up to its closing brace in the first column."""
    item = source[source.index(start) :]
    return item[: item.index("\n}\n")]


def check_wrappers(root=ROOT):
    """Every wrapping backend defines every provider method."""
    source = (root / PROVIDER).read_text()
    method = re.compile(r"^    fn (\w+)", re.M)
    provided = set(method.findall(block(source, "pub trait BackendProvider ")))
    for wrapper in WRAPPERS:
        text = (root / wrapper).read_text()
        header = re.search(r"^impl\b.*\bBackendProvider for ", text, re.M)
        require(header, f"{wrapper}: no BackendProvider implementation")
        missing = sorted(provided - set(method.findall(block(text, header.group(0)))))
        require(
            not missing,
            f"{wrapper}: define {', '.join(missing)}; the default body would answer instead of "
            "the wrapped backend",
        )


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
        facts = described_facts(root / source)
        for feature, field in FACTS.items():
            require(
                (field in facts) == declared[feature],
                f"{path}: {feature} is declared "
                f"{'implemented' if declared[feature] else 'unsupported'} but the "
                f"BackendDescription {'omits' if declared[feature] else 'states'} {field}",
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
    check_wrappers()
    check_features()
