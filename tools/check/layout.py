"""Keep crate ownership, API facades, dependency direction, and local links coherent."""

import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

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
    "Tensor<": 1,
    ".partition(": 0,
    ".generics(": 0,
    "cuda_core": 0,
    "CudaGraph": 0,
    # Every remaining mention of cuTile; M6 ends when the host builds without it.
    "cutile": 5,
    # Host reach into the cuTile implementation rather than the shared runtime facade.
    "cuda_kernels::tile": 0,
}
# Artifact catalogs name the architectures they ship; everything else asks `Arch` what it can do.
ARCHITECTURE_CATALOGS = ("resident/attention_mma/",)
ARCH_VARIANT_WHITELIST_ALLOW = "contract/target.rs"
ARCH_VARIANT_PATTERN = re.compile(r"\bArch::Sm\d+")
# Workload meaning stays in `infer-workloads`; these layers execute programs and never branch on it.
WORKLOAD_BLIND_LAYERS = (CUDA_HOST, "crates/engine/runtime/src")
# Kernel cells are declared in catalogs and selected by their declared facts. Their framework
# is a diagnostic attribute, so no other production code may name a framework or a cell.
KERNEL_CATALOG_DECLARATIONS = (
    "crates/foundation/ir/src/kernel_catalog/",
    "crates/backend/cuda-kernels/src/contract/catalog.rs",
)
KERNEL_CATALOG_TOKENS = (
    (re.compile(r"\bKernelFramework\b"), "branch on declared facts, not on a cell's framework"),
    (re.compile(r"\bCellId::new\s*\("), "name cells only in a catalog declaration"),
    (re.compile(r"\bKernelCell::new\s*\("), "declare cells only in a catalog"),
    (re.compile(r"\bCellFamily::new\s*\("), "name cell families only in a catalog"),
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
    allowed = {host / "resident/small_gemm.rs"}
    for path in production_sources(host):
        if "#[cutile::module]" in path.read_text() and path not in allowed:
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
    check_kernel_boundary()
    check_links()
    check_sources()
    check_cuda_host_ratchet()
    check_host_architecture_names()
    check_workload_blindness()
    check_frontdoor_model_blindness()
    check_kernel_catalog_declarations()
