"""Operator coverage: which IR operators the CPU reference and each execution backend implement.

A new model is cheap to bring up only when every operator it uses runs on every backend. This gate
makes the gaps visible and keeps them deliberate: every `TensorOp` needs a CPU reference, and an
operator a backend does not declare must be listed below with the backend. Implementing one removes
its entry (a stale entry fails); adding an operator without a backend implementation means adding
it to the list in the same change, where review sees it.

Backends declare support per `Operation` in their `KernelProvider` (`registry.rs`);
`TensorOp::operation` maps IR operators onto those. CUDA builds only on Linux and Metal only on
macOS, so no single host can compile both registries; this reads them as source instead.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATAFLOW = "crates/foundation/ir/src/dataflow.rs"
REFERENCE = "crates/testing/cpu/reference-ops/src"
REGISTRIES = {
    "cuda": "crates/backend/cuda/src/registry.rs",
    "metal": "crates/backend/metal/src/registry.rs",
}
# Metal lowers every node through the shared kernel ABI; operators it rejects there.
METAL_LOWERING = "crates/backend/kernel-api/src/abi/lowering.rs"

# Operators a backend does not implement yet. Exact: implementing one must remove it here.
UNSUPPORTED = {
    "cuda": {},
    "metal": {
        "Concat": "Inkling 2 block residual",
        "DepthMix": "Inkling 2 block residual",
        "GatedUpdate": "Inkling 2 block residual",
        "HeadClip": "Inkling 2 block residual",
        "ShortConv": "Inkling 2 block residual",
        "Softcap": "Inkling 2 block residual",
        "SoftcapGlu": "Inkling 2 block residual",
        "Subtract": "Inkling 2 block residual",
    },
}
# Operators whose `Operation` a backend registers but whose lowering still rejects them, with why
# no model reaches them there.
DECLARED_BUT_REJECTED = {
    "metal": {
        "MediaFeature": "media prefill: the Metal backend reports no multimodal support",
    },
}

ARM = re.compile(r"((?:Self::\w+(?:\s*\{\s*\.\.\s*\})?\s*\|?\s*)+)(?:if\s+\w+\s*)?=>\s*O::(\w+)")
VARIANT = re.compile(r"Self::(\w+)")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def tensor_operations(root=ROOT):
    """Each `TensorOp` variant and the `Operation`s it maps onto."""
    source = (root / DATAFLOW).read_text()
    start = source.index("pub const fn operation(")
    body = source[start : source.index("\n    }\n", start)]
    mapping = {}
    for variants, operation in ARM.findall(body):
        for variant in VARIANT.findall(variants):
            mapping.setdefault(variant, set()).add(operation)
    enum = source[source.index("pub enum TensorOp") :]
    enum = enum[: enum.index("\n}\n")]
    declared = set(re.findall(r"^    ([A-Z]\w*)\b", enum, re.M))
    require(
        declared == set(mapping),
        f"{DATAFLOW}: TensorOp variants and `operation()` arms disagree: "
        f"{sorted(declared ^ set(mapping))}",
    )
    return mapping


def registered_operations(path):
    """The `Operation`s a backend's `KernelProvider::kernels` registers."""
    source = path.read_text()
    start = source.index("fn kernels(")
    body = source[start : source.index(".into_iter()", start)]
    return set(re.findall(r"Operation::(\w+)", body))


def referenced_variants(path):
    found = set()
    for file in sorted(path.rglob("*.rs")):
        found.update(re.findall(r"TensorOp::(\w+)", file.read_text()))
    return found


def lowering_rejections(path):
    """`TensorOp`s the shared kernel-ABI lowering sends to `Self::unsupported`."""
    source = path.read_text()
    end = source.index("=> Self::unsupported(&node.op)")
    arm = source[source.rindex("=>", 0, end) + 2 : end]
    return set(re.findall(r"TensorOp::(\w+)", arm))


def check_coverage(root=ROOT, unsupported=None, rejected=None):
    """Every operator has a CPU reference; each backend's gaps are exactly the listed ones."""
    unsupported = UNSUPPORTED if unsupported is None else unsupported
    rejected = DECLARED_BUT_REJECTED if rejected is None else rejected
    mapping = tensor_operations(root)
    missing = sorted(set(mapping) - referenced_variants(root / REFERENCE))
    require(not missing, f"{REFERENCE}: operators without a CPU reference: {missing}")
    counts = {}
    for backend, registry in REGISTRIES.items():
        registered = registered_operations(root / registry)
        gaps = {op for op, operations in mapping.items() if not operations <= registered}
        listed = set(unsupported.get(backend, {}))
        require(
            not gaps - listed,
            f"{registry}: {backend} does not implement {sorted(gaps - listed)}; implement them or "
            f"list them in tools/check/coverage.py UNSUPPORTED",
        )
        require(
            not listed - gaps,
            f"tools/check/coverage.py: {backend} now implements {sorted(listed - gaps)}; "
            "remove them from UNSUPPORTED",
        )
        counts[backend] = len(mapping) - len(gaps)
    lowering = lowering_rejections(root / METAL_LOWERING)
    unexplained = lowering - set(unsupported.get("metal", {})) - set(rejected.get("metal", {}))
    require(
        not unexplained,
        f"{METAL_LOWERING}: Metal registers but cannot lower {sorted(unexplained)}; "
        "list them as UNSUPPORTED or DECLARED_BUT_REJECTED",
    )
    stale = set(rejected.get("metal", {})) - lowering
    require(not stale, f"tools/check/coverage.py: Metal now lowers {sorted(stale)}; drop the entry")
    summary = ", ".join(f"{backend} {count}" for backend, count in counts.items())
    print(
        f"Operator coverage: {len(mapping)} operators; cpu {len(mapping)}, {summary} "
        f"({len(rejected.get('metal', {}))} registered on Metal but not lowered)"
    )


if __name__ == "__main__":
    check_coverage()
