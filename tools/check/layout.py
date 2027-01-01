"""Keep crate ownership, API facades, dependency direction, and local links coherent."""

import re
import tomllib
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from urllib.parse import unquote

from policy import strip_rust_non_code

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {"foundation", "backend", "model", "engine", "diagnostics", "service", "testing"}
# Dev-only crates: backend/storage conformance suites and CPU reference backends.
TESTING_KINDS = {"backend", "cpu", "storage"}
# Development tools live outside the responsibility groups: they are members so they share the
# workspace's lock, versions and lints, but they are not part of the product crate layout.
TOOL_MEMBERS = {"tools/bench/cpu", "tools/build"}
# Standalone reference/sidecar build trees kept outside the root workspace resolution graph.
DEVICE_BUILD_MEMBERS = set()
SERVICE = {
    "infer-frontdoor",
    "infer-media-input",
    "infer-cli",
    "infer-agentic",
    "infer-realtime",
    "infer-storage",
    "infer-storage-sql",
}
SERVICE_SPI = {"infer-service-spi"}
BACKEND_FORBIDDEN = {
    "infer-scheduler",
    "infer-workloads",
    "infer-model-recipes",
    "infer-runtime",
    "infer-observe",
    "infer-quality",
    "infer-diagnose",
    "infer-explain",
    *SERVICE,
    *SERVICE_SPI,
}
FRONTDOOR_FORBIDDEN_MODELS = ("prepare_gemma4", "gemma4_", "QwenPackage", "DFlash2")
BACKENDS = {
    "infer-backend-metal",
    "infer-backend-cuda",
    "infer-cuda-kernels",
    "infer-cuda-cutile",
}
# Direct cuTile use in the CUDA host, counted at main ef4d662 plus the O1 step clock. The counts may
# only fall: each lowering moved behind `infer-cuda-kernels` lowers them, and that commit lowers the
# baseline too.
CUDA_HOST = "crates/backend/cuda/src"
CUDA_HOST_TOKENS = {
    "Tensor<": 0,
    ".partition(": 0,
    ".generics(": 0,
    "cuda_core": 0,
    "CudaGraph": 0,
    # Every remaining mention of cuTile; M6 ends when the host builds without it.
    "cutile": 3,
    # Host reach into the cuTile implementation rather than the shared runtime facade.
    "cuda_kernels::tile": 0,
}
# Model knowledge belongs to providers and recipes. Mentions of a model or family name in backend
# and engine production code may only fall (tracked in #501 item 4); each count reaches 0 when that
# crate's model-specific branches become provider declarations, and the engine has none left.
# Every backend and engine crate is listed, so moving code between them cannot hide a mention.
MODEL_NAME_PATTERN = re.compile(
    r"qwen|inkling|gemma|hyper[-_]?connection|dspine|dflash", re.IGNORECASE
)
MODEL_NAME_LAYERS = ("crates/backend", "crates/engine")
MODEL_NAME_COUNTS = {
    "crates/backend/cuda/src": 5,
    "crates/backend/cuda-cutile/src": 0,
    "crates/backend/cuda-kernels/src": 0,
    "crates/backend/metal/src": 0,
    "crates/backend/kernel-api/src": 0,
    "crates/backend/api/src": 0,
    "crates/backend/executor/src": 0,
    "crates/engine/runtime/src": 0,
    "crates/engine/scheduler/src": 0,
    "crates/engine/state/src": 0,
    "crates/engine/workloads/src": 0,
}
# The DFlash2 implementation stays behind the draft entry point. Shrink-only: each file leaves as
# #501 item 2 moves draft topology to the model layer and item 3 de-models the budget.
DFLASH2_HOME = "resident/block_draft/"
# A path into the module, also through a braced or aliased import of it.
DFLASH2_REACH = re.compile(
    r"\b(?:dflash2|block_draft)::|\b(?:resident|super)::(?:\{[^}]*\b)?(?:dflash2|block_draft)\b"
)
DFLASH2_ENTRY = {"loading/draft.rs", "executor/drafter.rs"}
DFLASH2_IMPORTERS = set()
# A new fusion is declared once in the shared IR (`FusedRun`) or the compiler (`FusionRule`) and the
# backend only records it; hand-written structural matching in CUDA capture does not grow. One
# ordered dispatcher tries every fused run (recorders that ask `FusedRun::at` for a declared
# pattern are free), and no other resident function may call those recorders directly.
FUSION_DISPATCHERS = {
    "resident/capture.rs:record_fused_run": {},
}
FUSED_RUN_RECORDERS = frozenset(
    {
        "record_hc_up_gate",
        "record_dense_group",
        "record_normed_mix",
        "record_normed_group",
        "record_moe_fused_run",
        "record_hc_fused_run",
        "record_flat",
        "record_product_run",
        "record_residual_norm",
        "record_residual_projection",
        "record_attention_input_batch",
    }
)
# A lookup of a declared pattern: `FusedRun::at`, or one pattern's own `FusedRun::<pattern>_at`.
DECLARED_RUN = re.compile(r"\bFusedRun::(?:\w+_)?at\b")
# A dispatcher call that tries a matcher.
FUSION_CALL = re.compile(r"\b((?:try_)?record_\w+|match_\w+)\s*\(")
# Hand-written graph matchers anywhere in the resident capture: a matcher-named function that reads
# the graph or a node slice without asking `FusedRun::at` for a declared pattern. Shrink-only, by
# file and name; the program driver and the dispatchers are not matchers.
FUSION_MATCHER_NAME = re.compile(r"(?:try_)?record_\w+|match_\w+")
FUSION_MATCHER_INPUT = re.compile(
    r"\w+:\s*&(?:'\w+\s+)?(?:DataflowGraph|\[TensorNode\])|\(\s*usize,\s*&\[TensorNode\]\)"
)
FUSION_DRIVERS = {"resident/walk.rs:record_program", *FUSION_DISPATCHERS}
FUSION_MATCHER_FUNCTIONS: set[str] = set()
# Layers that launch and compare kernels by shape, and the graph types they may not read.
GRAPH_BLIND_LAYERS = {"launch", "tuning"}
# Multiplications in `loading/budget.rs`: scaling a quote by lanes or tokens, and the sizes it
# still works out for buffers it does not allocate. Whether a workspace allocates by the extents
# it quotes needs types, so review holds that half of the rule. Only lower this.
QUOTE_PRODUCTS = 20
# Operators with one shared view, and how often other modules match their nodes themselves: mostly
# code that dispatches on the operator to record it, which is fine. Only lower the counts.
NODE_VIEWS = {
    "Linear": ("resident/weights/projection.rs", 19),
    "Attention": ("resident/dense_attention.rs", 6),
}
# Graph-level lowering decisions live exclusively in `resident/lowered`: capture loops and
# dispatch audit read `LoweredGraph` instead of calling operator-family lowerers, `dispatch32`,
# or reading `FUSED_RUN_ORDER` directly.
LOWERED_HOME = "resident/lowered"
LOWERING_OWNERS = (
    (
        "attention_lowering::lower",
        "resident/attention_lowering.rs",
        re.compile(r"\battention_lowering::lower\b"),
        re.compile(r"(?:^|::)attention_lowering::(?:lower|\*)$"),
    ),
    (
        "recurrent_lowering::lower",
        "resident/recurrent_lowering.rs",
        re.compile(r"\brecurrent_lowering::lower\b"),
        re.compile(r"(?:^|::)recurrent_lowering::(?:lower|\*)$"),
    ),
    (
        "dispatch32",
        "resident/dispatch.rs",
        re.compile(r"\bdispatch32(?:_with)?\b"),
        re.compile(r"(?:^|::)dispatch::(?:dispatch32(?:_with)?|\*)$"),
    ),
    (
        "FUSED_RUN_ORDER",
        "resident/capture.rs",
        re.compile(r"\bFUSED_RUN_ORDER\b"),
        re.compile(r"(?:^|::)FUSED_RUN_ORDER$"),
    ),
    (
        "catalog.provenance",
        "resident/lowered/cells.rs",
        re.compile(r"\.\s*provenance\s*\("),
        re.compile(r"$^"),
    ),
    (
        "projection_lowering::candidates",
        "resident/projection_lowering.rs",
        re.compile(r"\bprojection_lowering::candidates\b"),
        re.compile(r"(?:^|::)projection_lowering::(?:candidates|\*)$"),
    ),
    (
        "attention_lowering::candidates",
        "resident/attention_lowering.rs",
        re.compile(r"\battention_lowering::(?:prefill_candidates|decode_verify_candidates)\b"),
        re.compile(
            r"(?:^|::)attention_lowering::(?:prefill_candidates|decode_verify_candidates|\*)$"
        ),
    ),
)
FUSED_RUN_ORDER_DECL = re.compile(r"\bconst\s+FUSED_RUN_ORDER\b")
# Attributes, name and fields of a struct that rustfmt laid out, at any indentation.
RUST_STRUCT = re.compile(
    r"^([ \t]*)((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?struct (\w+)[^{};]*\{\n(.*?)\n\1\}",
    re.DOTALL | re.MULTILINE,
)
# Every capture walks the graph through `GraphWalk`; no other production module may build its
# own `QuantPairPlan`.
GRAPH_WALK = "resident/walk.rs"
# `Capture {` construction goes through `BatchBuilder`'s two constructors in `resident/batch/mod.rs`
# (whole-batch and per-lane); remaining hand-written literals live only in `ragged_program.rs` (1)
# and `self_draft/graph.rs` (2). Only lower these counts.
CAPTURE_HOME = "resident/batch/mod.rs"
CAPTURE_CONSTRUCTORS = 2
CAPTURE_LITERALS = 3
CAPTURE_LITERAL_PATTERN = re.compile(r"\bCapture\s*\{")
TEST_IMPORT = re.compile(r"#\[cfg\(test\)\]\s*(?:pub(?:\([^)]*\))? )?use [^;]*;")
GRAPH_TYPES = re.compile(r"\b(?:DataflowGraph|TensorNode|TensorOp|ProgramWeights)\b")
# The CUDA host's modules, lowest first: a module uses only the ones before it. Every module is
# listed, so none can carry a dependency around the order, and there are no exceptions.
CUDA_LAYERS = (
    "constants",
    "kernel_source",
    "nvfp4",
    "features",
    "stored_weights",
    "strategy",
    "diagnostics",
    "buffers",
    "device",
    "attention",
    "mlp",
    "quantized",
    "recurrent_profile",
    "launch",
    "attention_profile",
    "tuning",
    "resident",
    "loading",
    "vision",
    "registry",
    "executor",
    "benchmark",
)

# No host module hardcodes architecture names or `Arch::Sm*` variants; every capability check
# queries `KernelCatalog` or `Arch` methods in `cuda-kernels/src/contract/target.rs`.
ARCHITECTURE_CATALOGS: tuple[str, ...] = ()
ARCH_VARIANT_WHITELIST_ALLOW = "contract/target.rs"
ARCH_VARIANT_PATTERN = re.compile(r"\bArch::Sm\d+")
# Workload meaning stays in `infer-workloads`; these layers execute programs and never branch on it.
WORKLOAD_BLIND_LAYERS = (CUDA_HOST, "crates/engine/runtime/src")
# Kernel cells are declared in catalogs and selected by their declared facts. Their framework
# is a diagnostic attribute, so no other production code may name a framework or a cell.
KERNEL_CATALOG_DECLARATIONS = (
    "crates/foundation/ir/src/kernel_catalog/",
    "crates/backend/cuda-kernels/src/contract/catalog.rs",
    "crates/backend/metal/src/catalog.rs",
)
KERNEL_CATALOG_TOKENS = (
    (re.compile(r"\bKernelFramework\b"), "branch on declared facts, not on a cell's framework"),
    (re.compile(r"\bCellId::new\s*\("), "name cells only in a catalog declaration"),
    (re.compile(r"\bKernelCell::new\s*\("), "declare cells only in a catalog"),
    (re.compile(r"\bCellFamily::new\s*\("), "name cell families only in a catalog"),
    (
        re.compile(
            r"\bScratchFormula::(?:Staging|StagingWithLse|Partials|ProjectionSplitPartials"
            r"|SparseSelection|SparseAttention)\b"
        ),
        "declare cell scratch only in a catalog",
    ),
)
# Admission and budget modules price attention/projection scratch from the formulas the cells
# declare, never from the kernels' partition, split, or row bounds, so a kernel layout change
# cannot leave the quote behind.
ADMISSION_SCRATCH_SOURCES = frozenset(
    {
        "crates/backend/cuda/src/loading/budget.rs",
        "crates/backend/cuda/src/resident/program/budget.rs",
        "crates/backend/cuda/src/resident/slot_batch/budget.rs",
        "crates/backend/cuda/src/resident/attention_decode/budget.rs",
    }
)
ADMISSION_SCRATCH_TOKENS = re.compile(
    r"\b(?:MAX_GROUPED_PARTS|SPLIT_MAX_PARTS|MAX_STACKED_PARTS|GROUPED_ROWS|STACKED_ROWS"
    r"|PARTIAL_SCALARS|PARTIAL_ROW_SCALARS|PREFILL_SPLIT_K|workspace_bytes_for)\b"
)
# Workspaces and registries whose selection or scratch is catalog-driven instead of duplicated
# split/scalar constants, placeholder priority/cost scores, or ad-hoc `Arch::admits` lists.
CATALOG_PRICED_WORKSPACES = (
    (
        "crates/backend/cuda/src/resident/prompt_scratch.rs",
        re.compile(r"\bPREFILL_SPLIT_K\b"),
        "price and size NVFP4 split partials from PROJECTION_NVFP4_LEGACY_SPLIT's formula",
    ),
    (
        "crates/backend/cuda/src/resident/attention_lanes.rs",
        re.compile(r"\b(?:PARTIAL_ROW_SCALARS|PARTIAL_SCALARS)\b"),
        "price lane attention partials from ATTENTION_DECODE_LANES* cells' declared formulas",
    ),
    (
        "crates/backend/cuda/src/launch/attention_mma/catalog.rs",
        re.compile(r"\.\s*admits\s*\("),
        "derive MMA attention candidates from KernelCatalog::eligible instead of Arch::admits",
    ),
    (
        "crates/foundation/spi/src/kernel.rs",
        re.compile(r"\b(?:priority|estimated_ns)\b"),
        "select competing kernels via KernelCatalog and SelectionGroup, not placeholder scores",
    ),
    (
        "crates/backend/kernel-api/src/registry.rs",
        re.compile(r"\b(?:priority|estimated_ns)\b"),
        "select competing kernels via KernelCatalog and SelectionGroup, not placeholder scores",
    ),
    (
        "crates/backend/cuda/src/registry.rs",
        re.compile(r"\b(?:priority|estimated_ns)\b"),
        "select competing kernels via KernelCatalog and SelectionGroup, not placeholder scores",
    ),
    (
        "crates/backend/metal/src/registry.rs",
        re.compile(r"\b(?:priority|estimated_ns)\b"),
        "select competing kernels via KernelCatalog and SelectionGroup, not placeholder scores",
    ),
)

# Model providers, recipes and input preparation: layers below the model layer must not reach them
# through any chain of production dependencies, not just directly.
# Model families, their recipes and input preparation. `infer-models` is not in it: it reads
# packages into the weight vocabulary backends bind, and names no model family.
MODEL_LAYER = {"infer-model-providers", "infer-model-input", "infer-model-recipes"}
DIAGNOSTIC_TOOLS = {"infer-quality", "infer-diagnose", "infer-explain"}
# Crates whose transitive production closure must avoid a set of crates. A direct-edge check is
# not enough: one convenience dependency deep in the graph pulls a whole layer in.
# Every direct ownership rule in `check_ownership` also applies to the closure; these add the rules
# that only matter transitively.
CLOSURE_FORBIDDEN = {
    "crates/engine/": MODEL_LAYER
    | {"infer-models"}
    | DIAGNOSTIC_TOOLS
    | BACKENDS
    | SERVICE
    | SERVICE_SPI,
    "crates/service/frontdoor": {"infer-models", "infer-model-providers", "infer-model-recipes"}
    | BACKENDS,
    "crates/backend/": MODEL_LAYER | BACKEND_FORBIDDEN,
}
# Closure violations that predate the gate, as "crate -> dependency". The list may only shrink:
# each split that removes a path deletes its entries in the same change, and a new entry names
# its tracking issue and removal condition.
CLOSURE_EXCEPTIONS: set[str] = set()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def dependency_tables(manifest):
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        yield manifest.get(section, {})
    for target in manifest.get("target", {}).values():
        yield from dependency_tables(target)


def check_ownership(member, dependencies):
    """Production dependencies must preserve model, compiler, backend and service ownership."""
    internal = {name for name in dependencies if name.startswith("infer-")}
    foundation = {
        "infer-core",
        "infer-ir",
        "infer-spi",
        "infer-sampling",
        "infer-speculation",
        "infer-ggml-tables",
    }
    contracts = {"infer-gpu-api", "infer-kernel-api"}
    if member == "crates/foundation/ggml-tables":
        require(
            not dependencies,
            f"{member}: the codebooks are pure data and have no production dependencies",
        )
    if member == "crates/foundation/sampling":
        require(
            not internal - {"infer-core", "infer-ir"},
            f"{member}: sampling primitives depend only on infer-core and infer-ir",
        )
    if member == "crates/foundation/speculation":
        require(
            not internal - {"infer-core", "infer-ir", "infer-sampling"},
            f"{member}: speculation semantics depend only on infer-core, infer-ir and "
            "infer-sampling",
        )
    if member == "crates/service/spi":
        require(
            not internal - {"infer-core", "infer-ir"},
            f"{member}: service SPI depends only on infer-core and infer-ir",
        )
    if not member.startswith(("crates/service/", "crates/testing/storage/")):
        require(
            not internal & SERVICE_SPI,
            f"{member}: non-service crates must not depend on infer-service-spi",
        )
    if member.startswith("crates/foundation/") or member in {
        "crates/model/recipes",
        "crates/engine/state",
        "crates/engine/scheduler",
        "crates/backend/api",
        "crates/backend/kernel-api",
    }:
        require(
            not internal - foundation,
            f"{member}: keep contracts and state independent of implementations",
        )
    if member != "crates/backend/kernel-api" and (
        member.startswith("crates/foundation/")
        or member
        in {
            "crates/model/recipes",
            "crates/engine/state",
            "crates/engine/scheduler",
            "crates/backend/api",
        }
    ):
        require(
            "infer-ggml-tables" not in internal,
            f"{member}: only the container decoders and the kernel ABI read the GGML codebooks",
        )
    if member == "crates/backend/cuda-kernels":
        require(
            not internal - {"infer-core", "infer-ir"},
            f"{member}: kernel libraries depend only on infer-core and infer-ir",
        )
    elif member == "crates/backend/cuda-cutile":
        require(
            not internal - {"infer-core", "infer-ir", "infer-cuda-kernels"},
            f"{member}: future cuTile crate depends only on infer-core, infer-ir, and "
            "infer-cuda-kernels",
        )
    elif member.startswith("crates/backend/") and member not in {
        "crates/backend/api",
        "crates/backend/kernel-api",
    }:
        require(
            not internal & BACKEND_FORBIDDEN,
            f"{member}: backends must not depend on scheduler, workloads, "
            "recipes, runtime or services",
        )
    if member == "crates/model/input":
        require(
            not internal - {"infer-core", "infer-ir", "infer-spi"},
            f"{member}: input preparation depends only on infer-core, infer-ir and infer-spi",
        )
    if member == "crates/model/format":
        require(
            not internal - {"infer-core", "infer-ir", "infer-ggml-tables"},
            f"{member}: container formats depend only on infer-core, infer-ir and the codebooks",
        )
    if member == "crates/model/compiler":
        require(
            not internal - foundation - contracts,
            f"{member}: compile supplied IR; do not construct model recipes",
        )
    if member == "crates/model/package":
        require(
            not internal - foundation - {"infer-format"},
            f"{member}: the package reader names no model family; families, recipes and input "
            "preparation belong to infer-model-providers",
        )
    if member == "crates/model/providers":
        require(
            not internal
            - foundation
            - {"infer-models", "infer-model-input", "infer-model-recipes", "infer-format"},
            f"{member}: model providers must not depend on compilation or execution",
        )
    if member == "crates/service/frontdoor":
        require(
            not internal & {"infer-models", "infer-model-providers"},
            f"{member}: depend on infer-model-input, not the package loader or model families",
        )
    if member == "crates/engine/workloads":
        # I1's boundary: the algorithm providers describe plans, candidates, sampling and state
        # needs over the shared IR/SPI and the model description. A device backend, its kernel API
        # or the GPU API would make this layer the place per-algorithm branches accumulate, which is
        # what moving the policies out of CUDA is meant to end.
        require(
            not internal - foundation - {"infer-format"},
            f"{member}: algorithms plan over the shared contracts, not over a device backend",
        )
    if member == "crates/engine/runtime":
        require(
            not internal & {"infer-models", "infer-model-providers", "infer-model-recipes"},
            f"{member}: orchestrate the bound graph; do not import model recipes",
        )
        # I1: the runtime coordinates lifecycles, budgets and fairness over the contracts; a device
        # executor in its production dependencies is what makes one algorithm's execution the
        # runtime's concern. Test executors are dev-dependencies and are not considered here.
        require(
            not internal & BACKENDS,
            f"{member}: orchestrate over the contracts; do not depend on a device executor",
        )


def package_name(key, value, workspace_dependencies):
    """The package a dependency entry names: `package = ...` renames it, also in the workspace."""
    if isinstance(value, dict):
        if "package" in value:
            return value["package"]
        if value.get("workspace"):
            return package_name(key, workspace_dependencies.get(key, key), {})
    return key


def production_dependencies(manifest, workspace_dependencies=None):
    workspace_dependencies = workspace_dependencies or {}
    dependencies = set()
    for section in ("dependencies", "build-dependencies"):
        for key, value in manifest.get(section, {}).items():
            dependencies.add(package_name(key, value, workspace_dependencies))
    for target in manifest.get("target", {}).values():
        dependencies.update(production_dependencies(target, workspace_dependencies))
    return dependencies


def production_graph(root=ROOT):
    """Map each workspace crate to its member path and its internal production dependencies."""
    workspace = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]
    shared = workspace.get("dependencies", {})
    manifests = {}
    for member in workspace["members"]:
        manifest = tomllib.loads((root / member / "Cargo.toml").read_text())
        manifests[manifest["package"]["name"]] = (member, manifest)
    return {
        name: (member, production_dependencies(manifest, shared) & manifests.keys())
        for name, (member, manifest) in manifests.items()
    }


def closure(graph, name):
    seen, pending = set(), [name]
    while pending:
        for dependency in graph.get(pending.pop(), ("", set()))[1]:
            if dependency not in seen:
                seen.add(dependency)
                pending.append(dependency)
    return seen


def check_dependency_closure(root=ROOT, exceptions=None):
    """Layer rules hold for every chain of production dependencies, with a shrink-only ratchet."""
    exceptions = CLOSURE_EXCEPTIONS if exceptions is None else exceptions
    graph = production_graph(root)
    found = set()
    for name, (member, _) in sorted(graph.items()):
        reached = closure(graph, name)
        for crate in reached:
            try:
                check_ownership(member, {crate})
            except SystemExit:
                found.add(f"{name} -> {crate}")
        for prefix, forbidden in CLOSURE_FORBIDDEN.items():
            if member == prefix or (prefix.endswith("/") and member.startswith(prefix)):
                found.update(f"{name} -> {crate}" for crate in reached & forbidden)
    new = sorted(found - exceptions)
    require(not new, f"Production closure crosses a layer: {new}")
    gone = sorted(exceptions - found)
    require(not gone, f"Closure exceptions no longer occur; delete them from the baseline: {gone}")
    print(f"Dependency closure: {len(graph)} crates, {len(found)} recorded exceptions")


def check_crates():
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
    members = set(workspace["members"])
    require(members >= TOOL_MEMBERS, f"Unregistered tool members: {sorted(TOOL_MEMBERS - members)}")
    found = {str(path.parent.relative_to(ROOT)) for path in (ROOT / "crates").rglob("Cargo.toml")}
    product = members - TOOL_MEMBERS
    expected = product | DEVICE_BUILD_MEMBERS
    require(found == expected, f"Unregistered or missing crates: {sorted(found ^ expected)}")
    for member in sorted(product):
        directory = ROOT / member
        parts = Path(member).parts
        require(len(parts) >= 3 and parts[1] in GROUPS, f"{member}: choose a responsibility group")
        require(
            len(parts) == (4 if parts[1] == "testing" else 3),
            f"{member}: use group/crate, or testing/<kind>/crate",
        )
        if parts[1] == "testing":
            require(
                parts[2] in TESTING_KINDS,
                f"{member}: testing crates belong in testing/{{{','.join(sorted(TESTING_KINDS))}}}",
            )
        manifest = tomllib.loads((directory / "Cargo.toml").read_text())
        check_ownership(
            member, production_dependencies(manifest, workspace.get("dependencies", {}))
        )
        dependencies = set()
        for table in dependency_tables(manifest):
            dependencies.update(table)
            for name, value in table.items():
                if isinstance(value, dict) and "path" in value:
                    target = directory / value["path"] / "Cargo.toml"
                    require(target.is_file(), f"{member}: broken path dependency {name}")
        if parts[1] != "service":
            require(
                not dependencies & SERVICE, f"{member}: implementation must not depend on services"
            )
        if parts[1] == "engine":
            require(
                not set(manifest.get("dependencies", {})) & BACKENDS,
                f"{member}: depend on backend contracts, not concrete executors",
            )
        facade = directory / "src/lib.rs"
        if facade.is_file():
            source = facade.read_text()
            require(len(source.splitlines()) <= 100, f"{member}: keep lib.rs a small API facade")
            require(
                not re.search(
                    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s|^impl\b", source, re.M
                ),
                f"{member}: place implementation in responsibility modules",
            )
            for match in re.finditer(r"^\s*pub\s+use\s+(infer_[a-z0-9_]+)::", source, re.M):
                target = match[1]
                allowed_companion = (
                    member == "crates/backend/cuda" and target == "infer_cuda_kernels"
                )
                require(
                    allowed_companion,
                    f"{member}: do not re-export sibling crate {target} from lib.rs",
                )
            if member not in {"crates/backend/cuda-kernels", "crates/backend/cuda-cutile"}:
                check_single_public_paths(member, source)
    for name, value in workspace["dependencies"].items():
        if isinstance(value, dict) and "path" in value:
            require(
                (ROOT / value["path"] / "Cargo.toml").is_file(), f"Broken workspace path: {name}"
            )
    print(f"Layout: {len(members)} grouped crates, thin facades and dependency boundaries passed")


def is_test_source(path, base):
    """Whether a file under `src/` is a unit test inside a module's `tests/` tree.

    Every private unit test sits under `src/**/tests/`, so scans below hold production code only.
    """
    return "tests" in path.relative_to(base).parts


def production_sources(base):
    return (path for path in base.rglob("*.rs") if not is_test_source(path, base))


def check_kernel_boundary():
    """Kernel bodies and driver launches stay in their source directories."""
    host = ROOT / "crates/backend/cuda/src"
    for path in production_sources(host):
        if "#[cutile::module]" in path.read_text():
            raise SystemExit(
                f"{path.relative_to(ROOT)}: "
                "move the kernel module to crates/backend/cuda-cutile/src/tile"
            )
    for path in production_sources(host):
        if "infer_cuda_kernels::aot" in path.read_text():
            raise SystemExit(f"{path.relative_to(ROOT)}: the host selects a source by feature")
    for directory in ("resident", "executor"):
        for path in production_sources(host / directory):
            text = path.read_text()
            if ".matvec_tiled(" in text or ".matvec(" in text:
                raise SystemExit(
                    f"{path.relative_to(ROOT)}: resident/executor must use recorded kernels, "
                    "not the host matvec fallback"
                )
    kernels = ROOT / "crates/backend/cuda-kernels/src"
    for path in kernels.rglob("*.rs"):
        profile = path.relative_to(kernels).parts[0]
        text = path.read_text()
        if "use cutile::" in text:
            raise SystemExit(
                f"{path.relative_to(ROOT)}: cuTile belongs to crates/backend/cuda-cutile"
            )
        if ("cuLaunchKernel" in text or "cuModuleLoadData" in text) and profile != "aot":
            raise SystemExit(f"{path.relative_to(ROOT)}: driver launches belong to the aot source")
    cutile_kernels = ROOT / "crates/backend/cuda-cutile/src"
    if cutile_kernels.is_dir():
        for path in cutile_kernels.rglob("*.rs"):
            text = path.read_text()
            if "cuLaunchKernel" in text or "cuModuleLoadData" in text:
                raise SystemExit(
                    f"{path.relative_to(ROOT)}: driver launches belong to the aot source"
                )
    print("Kernel boundary: host has no kernels; source dependencies are separated")


def check_links():
    paths = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "SECURITY.md",
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "crates").rglob("*.md"),
        *(ROOT / "tools").rglob("*.md"),
        *(ROOT / "examples").rglob("*.md"),
    ]
    for path in paths:
        # Generated validation artifacts may be absent in a fresh checkout.
        for match in re.finditer(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", path.read_text()):
            link = unquote(match[1].split("#", 1)[0].strip("<>"))
            if not link or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", link):
                continue
            target = (path.parent / link).resolve()
            if target.is_relative_to(ROOT / "artifacts"):
                continue
            require(target.exists(), f"{path.relative_to(ROOT)}: broken local link {link}")
    print("Documentation: local navigation links passed")


def check_translations(root=ROOT):
    """Every page in docs/zh translates an English page, and the two link to each other."""
    translations = root / "docs/zh"
    for page in sorted(translations.rglob("*.md")):
        relative = page.relative_to(translations)
        # The community files live at the repository root, everything else below docs/.
        candidates = [root / "docs" / relative, root / relative]
        english = next((path for path in candidates if path.is_file()), None)
        name = page.relative_to(root)
        require(english is not None, f"{name}: translates no English page")
        for source, target in ((page, english), (english, page)):
            links = re.findall(r"\]\(([^)#]+)\)", source.read_text())
            require(
                any((source.parent / link).resolve() == target.resolve() for link in links),
                f"{source.relative_to(root)}: no link to {target.relative_to(root)}",
            )
    print("Documentation: translations and English pages link to each other")


def check_install_version():
    """The README's download commands must name the version the release tag will publish."""
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    readme = (ROOT / "README.md").read_text()
    named = re.findall(r"^(?:VERSION=|\$Version = \")([0-9][^\s\"]*)", readme, re.M)
    require(named, "README.md: no install command names a version")
    for found in named:
        require(found == version, f"README.md installs {found}, but the workspace is {version}")
    print("Documentation: install commands name the workspace version")


def check_sources():
    for path in (ROOT / "crates").rglob("*.rs"):
        for source in re.findall(r'file:\s*"(crates/[^"\n]+)"', path.read_text()):
            require(
                (ROOT / source).is_file(), f"{path.relative_to(ROOT)}: stale source map {source}"
            )
        for fixture in re.findall(
            r'env!\("CARGO_MANIFEST_DIR"\)[^;]{0,80}?\.join\("([^"\n]+)"\)',
            path.read_text(),
        ):
            directory = next(parent for parent in path.parents if (parent / "Cargo.toml").is_file())
            require(
                (directory / fixture).exists(),
                f"{path.relative_to(ROOT)}: broken manifest-relative fixture {fixture}",
            )
    print("Observability and fixtures: source paths passed")


def count_host_tokens(root=ROOT):
    counts = dict.fromkeys(CUDA_HOST_TOKENS, 0)
    for path in production_sources(root / CUDA_HOST):
        text = path.read_text()
        for token in counts:
            counts[token] += text.count(token)
    return counts


def check_cuda_host_ratchet(root=ROOT, baseline=None):
    """The host may only lose direct cuTile use, and the baseline must follow the fall."""
    baseline = CUDA_HOST_TOKENS if baseline is None else baseline
    counts = count_host_tokens(root)
    for token, count in counts.items():
        require(
            count <= baseline[token],
            f"{CUDA_HOST}: {count} uses of `{token}` exceed the baseline {baseline[token]}; "
            "put new kernel recording behind infer-cuda-kernels",
        )
        require(
            count == baseline[token],
            f"{CUDA_HOST}: `{token}` fell to {count}; lower CUDA_HOST_TOKENS to hold the gain",
        )
    print(f"CUDA host: cuTile use holds at {counts}")


def crate_modules(text, depth, parent="crate"):
    """The child modules of `parent` that `text` names from a module `depth` levels below it."""
    code = re.sub(r"\s*::\s*", "::", strip_rust_non_code(text))
    root = rf"\b(?:{parent}::" + (r"|(?<!super::)" + "super::" * depth if depth else "") + ")"
    names = set(re.findall(root + r"(\w+)", code)) - {"super"}
    for tree in re.findall(r"\buse\s+([^;]*\{[^;]*);", code):
        for path in use_paths(tree):
            names.update(set(re.findall(root + r"(\w+)", path)) - {"super"})
    return names


def use_paths(tree):
    """Every path a braced `use` tree imports, written out in full, an alias after `@`."""
    tree = re.sub(r"\s+as\s+", "@", tree)
    prefix, brace, rest = "".join(tree.split()).partition("{")
    if not brace:
        return [prefix]
    paths, depth, item = [], 0, ""
    for char in rest[: rest.rindex("}")] + ",":
        if char == "," and depth == 0:
            paths += [prefix + path for path in use_paths(item)] if item else []
            item = ""
            continue
        depth += (char == "{") - (char == "}")
        item += char
    return paths


def facade_exports(text):
    """Module behind each name a facade such as `lib.rs` lifts to its own level."""
    exports = {}
    for tree in re.findall(r"\buse\s+([^;]*);", TEST_IMPORT.sub("", strip_rust_non_code(text))):
        for path in use_paths(tree):
            parts = re.sub(r"^(?:crate|self)::", "", path).split("::")
            exports[parts[-1].rpartition("@")[2]] = parts[0].partition("@")[0]
    return exports


def check_cuda_layering(root=ROOT):
    """Every module of the CUDA host uses only the modules below it."""
    host = root / CUDA_HOST
    facade = host / "lib.rs"
    exports = facade_exports(facade.read_text()) if facade.exists() else {}
    upward = []
    for path in production_sources(host):
        name = path.relative_to(host)
        parts = name.with_suffix("").parts
        if parts[0] == "lib":
            continue
        require(
            parts[0] in CUDA_LAYERS,
            f"{CUDA_HOST}: module `{parts[0]}` has no place in CUDA_LAYERS; add it there",
        )
        depth = len(parts) - (parts[-1] == "mod")
        higher = CUDA_LAYERS[CUDA_LAYERS.index(parts[0]) + 1 :]
        named = crate_modules(path.read_text(), depth)
        used = {exports.get(name, name) for name in named} & set(higher)
        upward += [f"{name.as_posix()} -> {layer}" for layer in sorted(used)]
    require(
        not upward,
        f"{CUDA_HOST}: {upward} use a higher layer; move the shared item down instead",
    )
    print(f"CUDA layers: {len(CUDA_LAYERS)} modules in one order")


def module_uses(directory, parent):
    """The sibling modules each module of `directory` uses in production code."""
    facade = directory / "mod.rs"
    exports = facade_exports(facade.read_text()) if facade.exists() else {}
    uses = {}
    for path in production_sources(directory):
        parts = path.relative_to(directory).with_suffix("").parts
        if parts != ("mod",):
            depth = len(parts) - (parts[-1] == "mod")
            code = TEST_IMPORT.sub("", strip_rust_non_code(path.read_text()))
            whole = {parent, "::".join(["super"] * depth)}
            aliases = [
                path
                for tree in re.findall(r"\buse\s+([^;]*);", code)
                for path in use_paths(tree)
                if path.partition("@")[0].removesuffix("::self") in whole
            ]
            require(not aliases, f"{path}: import modules of `{parent}`, not `{parent}` itself")
            named = crate_modules(code, depth, parent)
            uses.setdefault(parts[0], set()).update(exports.get(name, name) for name in named)
    return {module: (names & set(uses)) - {module} for module, names in uses.items()}


def check_resident_order(root=ROOT):
    """The modules of `resident` form no cycle, so each reads without its users."""
    uses = module_uses(root / CUDA_HOST / "resident", "crate::resident")
    try:
        order = tuple(TopologicalSorter(uses).static_order())
    except CycleError as error:
        cycle = " <- ".join(error.args[1])
        require(False, f"{CUDA_HOST}/resident: {cycle}; move the shared item to a lower module")
    print(f"CUDA resident: {len(order)} modules without a cycle")


def check_quote_ownership(root=ROOT, baseline=QUOTE_PRODUCTS):
    """Admission adds quotes up; the workspace that allocates a buffer works out its size."""
    path = root / CUDA_HOST / "loading/budget.rs"
    count = len(re.findall(r"(?<!fn )\b\w*mul\(|\s\*=?\s", strip_rust_non_code(path.read_text())))
    require(
        count <= baseline,
        f"{CUDA_HOST}/loading/budget.rs: {count} size products exceed the baseline {baseline}; "
        "quote the buffer beside its allocation",
    )
    require(
        count == baseline,
        f"{CUDA_HOST}/loading/budget.rs: size products fell to {count}; lower QUOTE_PRODUCTS",
    )
    print(f"CUDA quotes: admission holds {count} size products")


def check_node_views(root=ROOT, views=None):
    """Code reads an operator through its view instead of matching the graph's nodes itself."""
    host = root / CUDA_HOST
    code = {
        path.relative_to(host).as_posix(): strip_rust_non_code(path.read_text())
        for path in production_sources(host)
    }
    for operator, (view, baseline) in (views or NODE_VIEWS).items():
        mention = re.compile(rf"\bTensorOp::{operator}\b")
        count = sum(len(mention.findall(text)) for path, text in code.items() if path != view)
        require(
            count <= baseline,
            f"{CUDA_HOST}: {count} mentions of TensorOp::{operator} exceed the baseline "
            f"{baseline}; read the node through {view}",
        )
        require(
            count == baseline,
            f"{CUDA_HOST}: mentions of TensorOp::{operator} fell to {count}; lower NODE_VIEWS",
        )
        print(f"CUDA node views: {count} matches of {operator} outside {view}")


def is_lowered_home(relative):
    return relative == f"{LOWERED_HOME}.rs" or relative.startswith(f"{LOWERED_HOME}/")


def check_lowering_ownership(root=ROOT):
    """Only `resident/lowered` calls `attention_lowering::lower`, `recurrent_lowering::lower`,
    `dispatch32`, or reads `FUSED_RUN_ORDER` in production code."""
    host = root / CUDA_HOST
    violations = []
    for path in sorted(production_sources(host)):
        relative = path.relative_to(host).as_posix()
        if is_lowered_home(relative):
            continue
        code = TEST_IMPORT.sub("", strip_rust_non_code(path.read_text()))
        normalized = re.sub(r"\s*::\s*", "::", code)
        imports = [
            imported.partition("@")[0]
            for tree in re.findall(r"\buse\s+([^;]*);", normalized)
            for imported in use_paths(tree)
        ]
        for name, owner, direct_pattern, import_pattern in LOWERING_OWNERS:
            if relative == owner:
                if name == "FUSED_RUN_ORDER":
                    without_decl = FUSED_RUN_ORDER_DECL.sub("", normalized)
                    if direct_pattern.search(without_decl):
                        violations.append(f"{relative}: uses {name} outside its declaration")
                continue
            if direct_pattern.search(normalized) or any(
                import_pattern.search(imported) for imported in imports
            ):
                violations.append(f"{relative}: {name}")
    require(
        not violations,
        f"{CUDA_HOST}: {violations} call or import lowering primitives outside {LOWERED_HOME}; "
        "route capture and audit decisions through LoweredGraph",
    )
    print(f"CUDA lowering: lower/dispatch32/FUSED_RUN_ORDER stay inside {LOWERED_HOME}")


def check_graph_walks(root=ROOT):
    """Every capture visits the graph through `GraphWalk`; no other module walks it itself."""
    host = root / CUDA_HOST
    found = sorted(
        path.relative_to(host).as_posix()
        for path in production_sources(host)
        if path.relative_to(host).as_posix() != GRAPH_WALK
        and "QuantPairPlan::new(" in strip_rust_non_code(path.read_text())
    )
    require(
        not found,
        f"{CUDA_HOST}: {found} walk the graph themselves; use {GRAPH_WALK}",
    )
    print(f"CUDA graph walks: every capture walks through {GRAPH_WALK}")


def check_capture_literals(
    root=ROOT,
    constructors=CAPTURE_CONSTRUCTORS,
    outside=CAPTURE_LITERALS,
):
    """`Capture` is built through `BatchBuilder`'s constructors instead of hand-written literals."""
    host = root / CUDA_HOST
    home_count, outside_count = 0, 0
    for path in production_sources(host):
        relative = path.relative_to(host).as_posix()
        hits = len(CAPTURE_LITERAL_PATTERN.findall(strip_rust_non_code(path.read_text())))
        if relative == CAPTURE_HOME:
            home_count += hits
        else:
            outside_count += hits
    require(
        home_count <= constructors,
        f"{CUDA_HOST}/{CAPTURE_HOME}: {home_count} `Capture {{` literals exceed the baseline "
        f"{constructors}; reuse `BatchBuilder::batch_capture` or `BatchBuilder::lane_capture`",
    )
    require(
        home_count == constructors,
        f"{CUDA_HOST}/{CAPTURE_HOME}: `Capture {{` constructors fell to {home_count}; "
        "lower CAPTURE_CONSTRUCTORS",
    )
    require(
        outside_count <= outside,
        f"{CUDA_HOST}: {outside_count} hand-written `Capture {{` literals outside {CAPTURE_HOME} "
        f"exceed the baseline {outside}; build `Capture` through {CAPTURE_HOME}",
    )
    require(
        outside_count == outside,
        f"{CUDA_HOST}: hand-written `Capture {{` literals outside {CAPTURE_HOME} fell to "
        f"{outside_count}; lower CAPTURE_LITERALS",
    )
    print(
        f"CUDA capture literals: {home_count} constructors in {CAPTURE_HOME}, "
        f"{outside_count} literals outside"
    )


def check_sequence_record(root=ROOT):
    """Backends keep a sequence's capacity and tokens in `SequenceRecord`, not in fields again.

    A serialized struct is a checkpoint's wire format, which stays independent of the record.
    """
    owner = "crates/backend/executor/src/record.rs"
    copies = []
    for path in production_sources(root / "crates/backend"):
        name = path.relative_to(root).as_posix()
        text = strip_rust_non_code(path.read_text())
        for _, attributes, struct, fields in RUST_STRUCT.findall(text):
            if (
                name != owner
                and "Serialize" not in attributes
                and re.search(r"\bcapacity: usize\b", fields)
                and re.search(r":\s*Vec<u32>", fields)
            ):
                copies.append(f"{name}: {struct}")
    require(not copies, f"{sorted(copies)} repeat a sequence's record; hold a `SequenceRecord`")


def check_launcher_blindness(root=ROOT):
    """Launchers and tuning take shapes and buffers; only `resident` reads a model's graph."""
    host = root / CUDA_HOST
    seen = [
        path.relative_to(host).as_posix()
        for path in production_sources(host)
        if path.relative_to(host).with_suffix("").parts[0] in GRAPH_BLIND_LAYERS
        and GRAPH_TYPES.search(strip_rust_non_code(path.read_text()))
    ]
    require(
        not seen,
        f"{CUDA_HOST}: {sorted(seen)} read a model graph; enumerate shapes in `resident` instead",
    )


def check_crate_table(root=ROOT):
    """The layout chapter lists every workspace crate, and nothing else."""
    manifest = tomllib.loads((root / "Cargo.toml").read_text())
    members = {path for path in manifest["workspace"]["members"] if path.startswith("crates/")}
    chapter = (root / "docs/architecture/layout.md").read_text()
    listed = set(re.findall(r"^\| `(crates/[^`]+)` \|", chapter, re.MULTILINE))
    require(
        members == listed,
        f"docs/architecture/layout.md: crate table is missing {sorted(members - listed)} and lists "
        f"unknown {sorted(listed - members)}",
    )
    print(f"Layout chapter: {len(members)} crates listed")


def check_model_name_ratchet(root=ROOT, baseline=None):
    """Backend and engine code may only lose mentions of a model or family name."""
    baseline = MODEL_NAME_COUNTS if baseline is None else baseline
    present = {
        path.relative_to(root).as_posix()
        for layer in MODEL_NAME_LAYERS
        for path in (root / layer).glob("*/src")
    }
    require(
        present == set(baseline),
        f"MODEL_NAME_COUNTS must list exactly the backend and engine crates: missing "
        f"{sorted(present - set(baseline))}, gone {sorted(set(baseline) - present)}",
    )
    counts = {}
    for crate, allowed in baseline.items():
        count = sum(
            len(MODEL_NAME_PATTERN.findall(path.read_text()))
            for path in production_sources(root / crate)
        )
        counts[crate] = count
        require(
            count <= allowed,
            f"{crate}: {count} model or family names exceed the baseline {allowed}; declare the "
            "behavior in the provider (topology, StateRecipe, draft_graph) and keep the backend "
            "generic",
        )
        require(
            count == allowed,
            f"{crate}: model names fell to {count}; lower MODEL_NAME_COUNTS to hold the gain",
        )
    print(f"Model names: backends and engine hold at {sum(counts.values())}")


def check_dflash2_containment(root=ROOT, importers=None):
    """Only the draft entry point and the shrink-only list reach into the DFlash2 implementation."""
    importers = DFLASH2_IMPORTERS if importers is None else importers
    host = root / CUDA_HOST
    found = set()
    for path in production_sources(host):
        relative = path.relative_to(host).as_posix()
        if relative.startswith(DFLASH2_HOME) or relative in DFLASH2_ENTRY:
            continue
        if DFLASH2_REACH.search(strip_rust_non_code(path.read_text())):
            found.add(relative)
    new, stale = sorted(found - importers), sorted(importers - found)
    require(
        not new,
        f"{CUDA_HOST}: {new} reach into resident::block_draft; route draft work through the draft "
        "entry point or the program's declared state",
    )
    require(not stale, f"{CUDA_HOST}: {stale} no longer reach dflash2; drop them from the list")
    print("DFlash2: the implementation stays behind the draft entry point")


def signature_end(text, start):
    """Index of the `{` opening the body of the `fn` at `start`, or None for a declaration.

    A `;` ends a bodyless declaration only outside brackets, so array types such as `[T; N]` in a
    signature do not hide the function.
    """
    depth, index = 0, start
    while index < len(text):
        char = text[index]
        if char in "([<":
            depth += 1
        elif char in ")]" or (char == ">" and text[index - 1] != "-"):
            depth -= 1
        elif char == ";" and depth <= 0:
            return None
        elif char == "{" and depth <= 0:
            return index
        index += 1
    return None


def function_definitions(text):
    """Every `fn` in `text` (comments and literals already stripped) with signature and body."""
    definitions = []
    for match in re.finditer(r"\bfn (\w+)\b", text):
        open_brace = signature_end(text, match.end())
        if open_brace is None:
            continue
        depth, index = 0, open_brace
        while index < len(text):
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            if depth == 0:
                break
            index += 1
        definitions.append(
            (match.group(1), text[match.start() : open_brace], text[open_brace:index])
        )
    return definitions


def resident_functions(host):
    """Map `file:name` to (signature, body) for every resident function, in path order."""
    functions = {}
    for path in sorted(production_sources(host / "resident")):
        relative = path.relative_to(host).as_posix()
        for name, signature, body in function_definitions(strip_rust_non_code(path.read_text())):
            functions.setdefault(f"{relative}:{name}", (signature, body))
    return functions


def check_fusion_matchers(root=ROOT, dispatchers=None, functions=None):
    """New fusions are declared patterns; CUDA capture gains no hand-written matcher."""
    dispatchers = FUSION_DISPATCHERS if dispatchers is None else dispatchers
    functions = FUSION_MATCHER_FUNCTIONS if functions is None else functions
    host = root / CUDA_HOST
    defined = resident_functions(host)
    by_name = {}
    for key, (_, body) in defined.items():
        by_name.setdefault(key.rsplit(":", 1)[1], []).append(body)
    declared = {
        name for name, bodies in by_name.items() if all(DECLARED_RUN.search(b) for b in bodies)
    }
    checks = []
    for dispatcher, allowed in dispatchers.items():
        require(dispatcher in defined, f"{CUDA_HOST}: fusion dispatcher {dispatcher} is gone")
        tried = set(FUSION_CALL.findall(defined[dispatcher][1])) - declared
        checks.append((f"{dispatcher} matchers", tried, set(allowed)))
    for key, (_, body) in defined.items():
        if key in dispatchers:
            continue
        direct = sorted(set(FUSION_CALL.findall(body)) & FUSED_RUN_RECORDERS)
        require(
            not direct,
            f"{CUDA_HOST}: {key} calls fused-run recorder(s) {direct} directly; "
            f"route through {', '.join(sorted(dispatchers))}",
        )
    handwritten = {
        key
        for key, (signature, body) in defined.items()
        if key not in FUSION_DRIVERS
        and FUSION_MATCHER_NAME.fullmatch(key.rsplit(":", 1)[1])
        and FUSION_MATCHER_INPUT.search(signature)
        and not DECLARED_RUN.search(body)
    }
    checks.append(("hand-written graph matchers", handwritten, set(functions)))
    for kind, found, allowed in checks:
        require(
            not found - allowed,
            f"{CUDA_HOST}: new {kind} {sorted(found - allowed)}; declare the fusion as a "
            "FusedRun pattern or compiler FusionRule and record it from there",
        )
        require(
            not allowed - found,
            f"{CUDA_HOST}: {sorted(allowed - found)} left the {kind}; drop them from the list",
        )
    print("Fusion: CUDA capture adds no hand-written matcher")


def check_host_architecture_names(root=ROOT):
    host = root / CUDA_HOST
    for path in sorted(production_sources(host)):
        relative = path.relative_to(host).as_posix()
        if relative.startswith(ARCHITECTURE_CATALOGS):
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("//", 1)[0]
            require(
                '"sm_' not in code,
                f"{CUDA_HOST}/{relative}:{lineno}: ask contract::target::Arch, not its name",
            )
            require(
                ARCH_VARIANT_PATTERN.search(code) is None,
                f"{CUDA_HOST}/{relative}:{lineno}: "
                "ask contract::target::Arch capabilities, not Arch::Sm* variants",
            )
    kernels_src = root / "crates/backend/cuda-kernels/src"
    if not kernels_src.exists():
        print("CUDA host: only artifact catalogs name an architecture")
        return
    for path in sorted(production_sources(kernels_src)):
        relative = path.relative_to(kernels_src).as_posix()
        if relative == ARCH_VARIANT_WHITELIST_ALLOW:
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("//", 1)[0]
            require(
                ARCH_VARIANT_PATTERN.search(code) is None,
                f"crates/backend/cuda-kernels/src/{relative}:{lineno}: "
                "ask Arch capability methods in target.rs instead of matching Arch::Sm*",
            )
    print("CUDA host: only artifact catalogs name an architecture")


def check_workload_blindness(root=ROOT):
    for layer in WORKLOAD_BLIND_LAYERS:
        for path in sorted((root / layer).rglob("*.rs")):
            for lineno, line in enumerate(path.read_text().splitlines(), 1):
                require(
                    "WorkloadKind" not in line.split("//", 1)[0],
                    f"{path.relative_to(root)}:{lineno}: {layer} must not branch on WorkloadKind",
                )
    print("Workload meaning: execution layers do not branch on it")


def check_single_public_paths(member, source):
    """A facade must not expose both a module and individual items from that same module."""
    pub_mods = set()
    for match in re.finditer(r"^\s*pub\s+mod\s+([a-z0-9_]+)\s*;", source, re.M):
        pub_mods.add(match[1])
    for match in re.finditer(r"^\s*pub\s+use\s+([a-z0-9_:]+)\s*;", source, re.M):
        path = match[1]
        if path.split("::")[-1].islower():
            pub_mods.add(path)
    for match in re.finditer(r"^\s*pub\s+use\s+([a-z0-9_:]+)::\{([^}]+)\}\s*;", source, re.M):
        prefix = match[1]
        for item in match[2].split(","):
            name = item.strip().split(" as ")[0].strip()
            if name and name.islower() and "::" not in name:
                pub_mods.add(f"{prefix}::{name}")
    for mod_path in sorted(pub_mods):
        if re.search(rf"^\s*pub\s+use\s+{re.escape(mod_path)}::", source, re.M):
            raise SystemExit(f"{member}: double public path for module `{mod_path}` in lib.rs")


def check_kernel_catalog_declarations(root=ROOT):
    crates = root / "crates"
    if not crates.is_dir():
        return
    for path in sorted(production_sources(crates)):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(KERNEL_CATALOG_DECLARATIONS) or "/tests/" in relative:
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("//", 1)[0]
            for pattern, advice in KERNEL_CATALOG_TOKENS:
                require(pattern.search(code) is None, f"{relative}:{lineno}: {advice}")
            require(
                relative not in ADMISSION_SCRATCH_SOURCES
                or ADMISSION_SCRATCH_TOKENS.search(code) is None,
                f"{relative}:{lineno}: price attention scratch from the cells' declared formulas",
            )
            for workspace_path, pattern, advice in CATALOG_PRICED_WORKSPACES:
                require(
                    relative != workspace_path or pattern.search(code) is None,
                    f"{relative}:{lineno}: {advice}",
                )
    print("Kernel catalog: cells are declared once and never selected by framework")


def check_frontdoor_model_blindness(root=ROOT):
    frontdoor = root / "crates/service/frontdoor/src"
    if not frontdoor.is_dir():
        return
    for path in sorted(production_sources(frontdoor)):
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("//", 1)[0]
            for token in FRONTDOOR_FORBIDDEN_MODELS:
                require(
                    token not in code,
                    f"{path.relative_to(root)}:{lineno}: "
                    f"frontdoor must stay model-agnostic (found `{token}`)",
                )
    print("Frontdoor: HTTP adapters do not name specific models")


if __name__ == "__main__":
    check_crates()
    check_dependency_closure()
    check_crate_table()
    check_kernel_boundary()
    check_cuda_layering()
    check_launcher_blindness()
    check_resident_order()
    check_quote_ownership()
    check_node_views()
    check_lowering_ownership()
    check_sequence_record()
    check_graph_walks()
    check_capture_literals()
    check_model_name_ratchet()
    check_dflash2_containment()
    check_fusion_matchers()
    check_links()
    check_install_version()
    check_translations()
    check_sources()
    check_cuda_host_ratchet()
    check_host_architecture_names()
    check_workload_blindness()
    check_frontdoor_model_blindness()
    check_kernel_catalog_declarations()
