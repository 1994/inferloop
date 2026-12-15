#!/usr/bin/env python3
"""Inventory the Rust test corpus and hold the migration ratchet.

The test-layout plan (`docs/engineering/testing.md`) retires inline `#[test]`, `#[path]`
mounts, and standalone `tests.rs` / `*_tests.rs` / `*_check.rs` files: following Tokio's layout,
private unit tests live in `<module_dir>/tests/mod.rs` (plus `<topic>.rs` submodules) next to the
existing production module (`#[cfg(test)] mod tests;`), and public-API tests live under `tests/`.

This tool records the corpus in `tools/check/test-inventory.json` and enforces the invariants that
must hold while the migration proceeds:

* the `#[path = ...]` mounts only shrink, per crate and in total, until none are left;
* no new inline test entry may appear in a production file under `src/`;
* every remaining `#[path]` mount must resolve and be mounted exactly once;
* no new consumer of the CPU test executors or the `test-backends` feature may appear;
* a change in the collected total must be recorded with `--record`, so a migration that loses
  assertions cannot be mistaken for progress.

Run with `--record` to accept the current tree as the new baseline after a deliberate migration.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(__file__).with_name("test-inventory.json")
# A test entry, however it is spelled in this workspace.
TEST_ENTRY = re.compile(r"#\[(?:tokio::)?test\]")
# `#[path = "....rs"]` is how a module mounts a test file that lives outside `src/`.
PATH_MOUNT = re.compile(r'#\[\s*path\s*=\s*"([^"]+)"\s*\]')
# `[[test]] name = "..."` declares an integration target by hand.
TEST_TARGET = re.compile(r'\[\[test\]\][^\[]*?name\s*=\s*"([^"]+)"', re.DOTALL)
# Gating attributes that decide whether a case runs by default.
GATE = re.compile(
    r"#\[(?:cfg\(([^)]*)\)|ignore(?:\s*=\s*\"([^\"]*)\")?)[^\]]*\]",
    re.MULTILINE,
)
# Bare `#[ignore]` without a reason string, or `#[ignore = "..."]` with a reason.
IGNORE_ATTR = re.compile(r"#\[ignore(?:\s*=\s*\"([^\"]*)\")?\]")
# Allowed `<category>: <detail>` prefixes for every `#[ignore = "..."]` in the workspace.
IGNORE_CATEGORIES = (
    "attention-gate",
    "cuda-bench",
    "cuda-device",
    "cuda-model",
    "cuda-nvjpeg",
    "linux-numa",
    "postgres",
    "vision-package",
)
ALLOWED_TEST_ROOT_DIRS = frozenset({"integration", "device", "fixtures"})
ALLOWED_TEST_ROOT_FILES = frozenset({"integration.rs"})
EXECUTOR_PATTERNS = (
    "infer-backend-host",
    "infer_backend_host",
    "infer-backend-reference",
    "infer_backend_reference",
    "test-backends",
    "test_backends",
)
# The migration's own tooling names these on purpose; only real consumers are recorded.
EXECUTOR_SCAN_EXCLUDED = (
    "tools/check/test-inventory.py",
    "tools/check/test_test_inventory.py",
)
# Vendored environments and local acceptance output are not project sources, the same way
# `.gitignore` and the credential gate treat them.
SCAN_EXCLUDED_PREFIXES = ("artifacts/", "target/", "dist/")
SCAN_EXCLUDED_PARTS = ("site-packages", "node_modules")

# What each consumer needs the executor for, which decides where its assertions go when the
# executors are deleted. `plumbing` is build and feature wiring rather than a scene.
ROLE_RULES = (
    (r"^crates/testing/cpu/", "fixture"),
    (r"^crates/foundation/ir/", "plumbing"),
    (r"^crates/backend/kernel-api/Cargo\.toml$", "plumbing"),
    (r"^crates/backend/cuda/Cargo\.toml$", "plumbing"),
    (r"^tools/validation/", "protocol"),
    (r"^tools/check/", "plumbing"),
    (r"^tools/package/", "plumbing"),
    (r"^Cargo\.toml$", "plumbing"),
    (r"^tools/bench/cpu/", "benchmark"),
    (r"^crates/backend/cuda/examples/", "numeric"),
    (r"^crates/engine/runtime/", "protocol"),
    (r"^crates/service/frontdoor/", "protocol"),
    (r"^crates/diagnostics/diagnose/", "protocol"),
    (r"^crates/service/cli/", "service"),
)


def role(path):
    """The removal plan's classification for one consumer, or None if it needs a decision."""
    for pattern, name in ROLE_RULES:
        if re.search(pattern, path):
            return name
    return None


def crates(root=REPO_ROOT):
    found = {
        path
        for pattern in ("crates/*/*", "crates/testing/*/*", "tools/build", "tools/bench/cpu")
        for path in root.glob(pattern)
        if (path / "Cargo.toml").is_file()
    }
    return sorted(found)


def ignore_category(reason):
    """Return the validated category prefix for an `#[ignore = \"<cat>: <detail>\"]` reason."""
    if not reason or ":" not in reason:
        return None
    category, detail = reason.split(":", 1)
    if category in IGNORE_CATEGORIES and detail.strip():
        return category
    return None


def classify(relative):
    """Which layout a test file belongs to, in the plan's terms."""
    if relative.startswith("tests/"):
        return "tests"
    if relative.startswith("benches/"):
        return "benches"
    if "/tests/" in f"/{relative}":
        return "src_near"
    return "src_inline"


def uncommitted():
    """Repo-relative paths whose working-tree content is not what the index holds.

    Recording the corpus from a tree that still holds someone else's uncommitted tests was how a
    record came to describe 475 cases when the committed tree held 467. The record has to describe
    what is committed, so files that differ from the index are left out and reported.
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return set()
    return dirty_paths(result.stdout)


def dirty_paths(porcelain):
    """Paths whose working-tree content is not what the index holds.

    Porcelain's two status columns are the index and the worktree. A staged change (`M `) is what
    will be committed and counts; an edit after staging (`MM`), an unstaged edit (` M`) or an
    untracked file (`??`) does not, because the record must describe the branch rather than the
    checkout. Renames resolve to the new name.
    """
    paths = set()
    for line in porcelain.splitlines():
        if len(line) < 4:
            continue
        index, worktree = line[0], line[1]
        if index == "?" or worktree != " ":
            name = line[3:].strip()
            if " -> " in name:
                name = name.split(" -> ", 1)[1]
            paths.add(name.strip('"'))
    return paths


def scan_crate(root, dirty=frozenset(), key=None):
    entries = {"src_inline": 0, "src_near": 0, "tests": 0, "benches": 0}
    ignored = {}
    gated = {}
    mounts = []
    for directory in ("src", "tests", "benches", "examples"):
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.rs")):
            # Tests may scan a temporary crate outside the repository, which has no status.
            try:
                relative_repo = str(path.relative_to(REPO_ROOT))
            except ValueError:
                relative_repo = None
            if relative_repo is not None and relative_repo in dirty:
                scan_crate.skipped.add(relative_repo)
                continue
            text = path.read_text(errors="ignore")
            found = len(TEST_ENTRY.findall(text))
            relative = str(path.relative_to(root))
            if found:
                entries[classify(relative)] += found
                for match in GATE.finditer(text):
                    condition, reason = match.group(1), match.group(2)
                    if reason is not None:
                        category = ignore_category(reason) or reason
                        ignored[category] = ignored.get(category, 0) + 1
                    elif condition and ("target_os" in condition or "feature" in condition):
                        gated[condition] = gated.get(condition, 0) + 1
            mounts.extend(
                {"crate": key or root.name, "file": relative, "mount": mount}
                for mount in PATH_MOUNT.findall(text)
            )
    return entries, ignored, gated, mounts


scan_crate.skipped = set()


def crate_key(crate, root=REPO_ROOT):
    """The crate's path below `crates/` (or the repository), unique where directory names repeat.

    Two groups may each hold a crate of one directory name (`foundation/spi`, `service/spi`);
    keyed by that name alone, one would overwrite the other's count.
    """
    relative = crate.relative_to(root)
    if relative.parts[0] == "crates":
        relative = relative.relative_to("crates")
    return relative.as_posix()


def count_crates(root=REPO_ROOT, dirty=frozenset()):
    """Entries, ignore reasons, feature gates and path mounts of every crate under `root`."""
    inventory = {}
    mounts = []
    ignored = {}
    gated = {}
    for crate in crates(root):
        key = crate_key(crate, root)
        entries, crate_ignored, crate_gated, crate_mounts = scan_crate(crate, dirty, key)
        if sum(entries.values()):
            inventory[key] = entries
        for reason, count in crate_ignored.items():
            ignored[reason] = ignored.get(reason, 0) + count
        for condition, count in crate_gated.items():
            gated[condition] = gated.get(condition, 0) + count
        mounts.extend(crate_mounts)
    return inventory, ignored, gated, mounts


def collect():
    dirty = uncommitted()
    scan_crate.skipped = set()
    inventory, ignored, gated, mounts = count_crates(REPO_ROOT, dirty)
    totals = {
        key: sum(crate.get(key, 0) for crate in inventory.values())
        for key in ("src_inline", "src_near", "tests", "benches")
    }
    totals["src"] = totals["src_inline"] + totals["src_near"]
    totals["all"] = totals["src"] + totals["tests"] + totals["benches"]
    # Consumers are recorded by crate and by which patterns they mention, not by path: the
    # migration moves these files by design, and a relocated consumer is not a new dependency.
    consumers = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in (".rs", ".toml", ".sh", ".py"):
            continue
        relative = str(path.relative_to(REPO_ROOT))
        if relative in EXECUTOR_SCAN_EXCLUDED:
            continue
        if relative.startswith(SCAN_EXCLUDED_PREFIXES) or any(
            part in relative for part in SCAN_EXCLUDED_PARTS
        ):
            continue
        text = path.read_text(errors="ignore")
        patterns = sorted({p for p in EXECUTOR_PATTERNS if p in text})
        if not patterns:
            continue
        parts = Path(relative).parts
        crate = parts[2] if len(parts) > 2 and parts[0] == "crates" else parts[0]
        consumers.append(
            {"path": relative, "crate": crate, "patterns": patterns, "role": role(relative)}
        )
    return {
        "crates": inventory,
        "totals": totals,
        "ignored_categories": ignored,
        "gated": gated,
        "path_mounts": mounts,
        "executor_consumers": consumers,
    }


def check_mounts(inventory, root=REPO_ROOT):
    """Every mount resolves, and no file is mounted twice."""
    problems = []
    seen = {}
    for mount in inventory["path_mounts"]:
        owner = root / "crates" / mount["crate"]
        owner = owner if owner.is_dir() else None
        key = (mount["crate"], mount["file"], mount["mount"])
        seen[key] = seen.get(key, 0) + 1
        if owner is None:
            problems.append(f"{mount['crate']}: unknown crate")
            continue
        resolved = (owner / mount["file"]).parent / mount["mount"]
        if not resolved.is_file():
            problems.append(f"{mount['crate']}: {mount['file']} mounts missing {mount['mount']}")
    for key, count in seen.items():
        if count > 1:
            problems.append(f"{key[0]}: {key[1]} mounts {key[2]} {count} times")
    return problems


def check_orphans(root=REPO_ROOT):
    """Enforce Tokio-style `src/**/tests/` unit tests and integrated `tests/` modules.

    Under `src/`, private unit tests live inside `<existing_prod_dir>/tests/mod.rs` (plus topic
    submodules), never as standalone `tests.rs`, `*_tests.rs`, or `*_check.rs` files outside
    `tests/`, nor in phantom `tests/` directories without production `.rs` siblings. Every `tests/`
    directory and submodule must be mounted cleanly with `mod ...;` so no test case is orphaned.
    """

    def mod_decl(stem):
        return re.compile(rf"^(?:pub(?:\([^)]*\))?\s+)?mod\s+{re.escape(stem)}\s*;", re.MULTILINE)

    problems = []
    for crate in crates(root):
        for dir_name in ("src", "examples"):
            src = crate / dir_name
            if src.is_dir():
                tests_dirs = set()
                for path in sorted(src.rglob("*.rs")):
                    rel_parts = path.relative_to(src).parts
                    name = path.name
                    in_tests = "tests" in rel_parts[:-1]
                    if in_tests:
                        if name == "tests.rs" or name.endswith("_tests.rs"):
                            problems.append(
                                f"{crate.name}: {path.relative_to(crate)} uses legacy test naming "
                                "inside `tests/`; use `mod.rs` or topic filenames"
                            )
                        tests_idx = rel_parts.index("tests")
                        tests_dirs.add(src.joinpath(*rel_parts[: tests_idx + 1]))
                    elif name == "tests.rs" or name.endswith(("_tests.rs", "_check.rs")):
                        problems.append(
                            f"{crate.name}: {path.relative_to(crate)} must move into the owning "
                            "production module's `tests/` directory (`mod.rs` / `<topic>.rs`)"
                        )
                for td in sorted(tests_dirs):
                    mod_rs = td / "mod.rs"
                    if not mod_rs.is_file():
                        problems.append(
                            f"{crate.name}: {td.relative_to(crate)} must contain `mod.rs`"
                        )
                    parent = td.parent
                    prod_siblings = [
                        p
                        for p in parent.iterdir()
                        if p.is_file()
                        and p.suffix == ".rs"
                        and not (
                            p.name == "tests.rs" or p.name.endswith(("_tests.rs", "_check.rs"))
                        )
                    ]
                    leaf_prod = parent != src and (parent.parent / f"{parent.name}.rs").is_file()
                    if parent != src and not prod_siblings and not leaf_prod:
                        problems.append(
                            f"{crate.name}: {td.relative_to(crate)} has no production `.rs` "
                            "files in its parent directory; merge it into the owning module's "
                            "`tests/`"
                        )
                    if parent == src:
                        owners = [src / "lib.rs", src / "main.rs"]
                    else:
                        owners = [parent.parent / f"{parent.name}.rs", parent / "mod.rs"]
                    if not any(
                        o.is_file() and mod_decl("tests").search(o.read_text()) for o in owners
                    ):
                        problems.append(
                            f"{crate.name}: {td.relative_to(crate)} is not declared with "
                            "`mod tests;` by its parent module, so its cases never run"
                        )
                    for path in sorted(td.rglob("*.rs")):
                        if path == mod_rs:
                            continue
                        if path.name == "mod.rs":
                            sub_owners = [path.parent.parent / "mod.rs"]
                            stem = path.parent.name
                        else:
                            sub_owners = [
                                path.parent / "mod.rs",
                                path.parent.parent / f"{path.parent.name}.rs",
                            ]
                            stem = path.stem
                        if not any(
                            owner.is_file() and mod_decl(stem).search(owner.read_text())
                            for owner in sub_owners
                        ):
                            problems.append(
                                f"{crate.name}: {path.relative_to(crate)} is a submodule no "
                                f"module mounts (`{sub_owners[0].relative_to(crate)}`), so its "
                                "cases never run"
                            )
        for target in ("integration", "device"):
            base = crate / "tests" / target
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*.rs")):
                if path == base / "main.rs":
                    continue
                if path.name == "mod.rs":
                    parent = path.parent.parent
                    stem = path.parent.name
                else:
                    parent = path.parent
                    stem = path.stem
                owner = parent / ("main.rs" if parent == base else "mod.rs")
                if not owner.is_file() or not re.search(
                    rf"(?:pub\s+)?mod\s+{re.escape(stem)}\s*;", owner.read_text()
                ):
                    problems.append(
                        f"{crate.name}: {path.relative_to(crate)} is not declared in "
                        f"{owner.relative_to(crate)}, so its cases never run"
                    )
    return problems


def check_targets(root=REPO_ROOT):
    """Enforce one host integration target per crate with Cargo auto-discovery.

    Every crate with integration tests uses either `tests/integration.rs` (single file) or
    `tests/integration/main.rs` (multi-domain submodules), plus optional `tests/device/main.rs`
    and non-Rust `tests/fixtures/`. Cargo discovers those automatically, so `autotests = false`
    and hand-written `[[test]]` entries are not needed and may not drift from disk.
    """
    problems = []
    for crate in crates(root):
        manifest = crate / "Cargo.toml"
        text = manifest.read_text()
        declared = TEST_TARGET.findall(text)
        if re.search(r"^autotests\s*=\s*false", text, re.MULTILINE):
            problems.append(
                f"{crate.name}: remove `autotests = false` and rely on Cargo's standard "
                "`tests/integration.rs` or `tests/integration/main.rs` discovery"
            )
        if declared:
            problems.append(
                f"{crate.name}: remove redundant [[test]] declaration(s) {declared}; use "
                "Cargo's auto-discovered `tests/integration.rs` or `tests/integration/main.rs`"
            )
        tests = crate / "tests"
        if not tests.is_dir():
            continue
        has_file = (tests / "integration.rs").is_file()
        has_dir = (tests / "integration").is_dir()
        if has_file and has_dir:
            problems.append(
                f"{crate.name}: keep only one host integration target, not both "
                "`tests/integration.rs` and `tests/integration/`"
            )
        for child in sorted(tests.iterdir()):
            if child.is_file() and child.suffix == ".rs":
                if child.name not in ALLOWED_TEST_ROOT_FILES:
                    problems.append(
                        f"{crate.name}: tests/{child.name} creates an extra integration binary; "
                        "fold it into `tests/integration/main.rs` (or rename to "
                        "`tests/integration.rs` if it is the sole host target)"
                    )
            elif child.is_dir():
                if child.name not in ALLOWED_TEST_ROOT_DIRS:
                    problems.append(
                        f"{crate.name}: unexpected directory tests/{child.name}; use "
                        "`tests/integration/`, `tests/device/` or `tests/fixtures/`"
                    )
                elif child.name in ("integration", "device") and not (child / "main.rs").is_file():
                    problems.append(
                        f"{crate.name}: tests/{child.name}/ must contain `main.rs` so Cargo "
                        "discovers it as one integration target"
                    )
    return problems


def check_ignores(root=REPO_ROOT):
    """Every `#[ignore]` attribute must declare a known `<category>: <detail>` prefix."""
    problems = []
    for crate in crates(root):
        for directory in ("src", "tests", "benches", "examples"):
            base = crate / directory
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*.rs")):
                text = path.read_text(errors="ignore")
                for match in IGNORE_ATTR.finditer(text):
                    reason = match.group(1)
                    if ignore_category(reason) is None:
                        lineno = text.count("\n", 0, match.start()) + 1
                        label = "<bare #[ignore]>" if reason is None else repr(reason)
                        problems.append(
                            f"{crate.name}: {path.relative_to(crate)}:{lineno}: invalid "
                            f"#[ignore] {label}; prefix with one of "
                            f"{', '.join(IGNORE_CATEGORIES)} followed by `: <detail>`"
                        )
    return problems


def list_by_category(category, crate_filter=None, root=REPO_ROOT):
    """Return `(crate_name, rust_test_filter)` entries for ignored tests in `category`."""
    if category not in IGNORE_CATEGORIES:
        raise SystemExit(
            f"unknown ignore category {category!r}; choose from {', '.join(IGNORE_CATEGORIES)}"
        )
    entries = []
    block_re = re.compile(
        r"((?:\s*#\[[^\]]+\]\s*)+)\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*\(",
        re.MULTILINE,
    )
    for crate in crates(root):
        if crate_filter and crate_filter not in (crate.name, crate_key(crate, root)):
            continue
        for directory in ("src", "tests"):
            base = crate / directory
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*.rs")):
                text = path.read_text(errors="ignore")
                if "#[ignore" not in text:
                    continue
                rel = path.relative_to(base)
                parts = list(rel.with_suffix("").parts)
                if parts and parts[-1] in ("mod", "lib", "main"):
                    parts.pop()
                if directory == "tests" and parts and parts[0] in ("integration", "device"):
                    parts = parts[1:]
                prefix = "::".join(parts)
                for match in block_re.finditer(text):
                    attrs, fn_name = match.group(1), match.group(2)
                    if not TEST_ENTRY.search(attrs):
                        continue
                    ign = IGNORE_ATTR.search(attrs)
                    if ign and ignore_category(ign.group(1)) == category:
                        full = f"{prefix}::{fn_name}" if prefix else fn_name
                        entries.append((crate.name, full))
    return entries


def mount_growth(inventory, recorded):
    """`#[path]` test mounts only shrink: the layout plan ends with none."""

    def counts(mounts):
        per_crate = {}
        for mount in mounts:
            per_crate[mount["crate"]] = per_crate.get(mount["crate"], 0) + 1
        return per_crate

    before, after = counts(recorded["path_mounts"]), counts(inventory["path_mounts"])
    problems = [
        f"{crate}: #[path] test mounts grew to {count} from {before.get(crate, 0)}; declare the "
        "module with a plain `mod` next to the code it tests instead"
        for crate, count in sorted(after.items())
        if count > before.get(crate, 0)
    ]
    if len(inventory["path_mounts"]) > len(recorded["path_mounts"]):
        problems.append(
            f"#[path] test mounts grew to {len(inventory['path_mounts'])} from "
            f"{len(recorded['path_mounts'])}"
        )
    return problems


def regressions(inventory, recorded, root=REPO_ROOT):
    """The ratchet: what may not get worse while the migration proceeds."""
    problems = (
        check_mounts(inventory, root)
        + check_targets(root)
        + check_orphans(root)
        + check_ignores(root)
    )
    if inventory["totals"]["src_inline"] > recorded["totals"]["src_inline"]:
        problems.append(
            "inline test entries in src grew to "
            f"{inventory['totals']['src_inline']} from {recorded['totals']['src_inline']}; put "
            "cases in the module's `tests/` directory or an integration target instead"
        )
    for crate, entries in inventory["crates"].items():
        before = recorded["crates"].get(crate, {})
        if entries["src_inline"] > before.get("src_inline", 0):
            problems.append(f"{crate}: inline test entries in src grew")
    problems.extend(mount_growth(inventory, recorded))
    if inventory["totals"]["all"] < recorded["totals"]["all"]:
        problems.append(
            f"collected test entries fell to {inventory['totals']['all']} from "
            f"{recorded['totals']['all']}; a smaller corpus is not progress - record where each "
            "removed case went, or re-record deliberately"
        )

    def surface(consumers):
        """The dependency surface: which crate depends on which patterns.

        Counting files would flag the migration itself, because moving a block out of a source
        file turns one consumer into two without adding a dependency.
        """
        return {(consumer["crate"], tuple(consumer["patterns"])) for consumer in consumers}

    for consumer in inventory["executor_consumers"]:
        if consumer.get("role") is None:
            problems.append(
                f"{consumer['path']}: consumer of a CPU test executor with no removal role; add "
                "it to ROLE_RULES so the worklist stays complete"
            )
    before, after = (
        surface(recorded["executor_consumers"]),
        surface(inventory["executor_consumers"]),
    )
    for crate, patterns in sorted(after - before):
        examples = [
            consumer["path"]
            for consumer in inventory["executor_consumers"]
            if (consumer["crate"], tuple(consumer["patterns"])) == (crate, patterns)
        ][:3]
        problems.append(
            f"{crate}: new dependency on a CPU test executor via {', '.join(patterns)} "
            f"({', '.join(examples)})"
        )
    return problems


def render(inventory):
    lines = [
        "| crate | src inline | src near-test | tests/ | benches/ |",
        "|---|---:|---:|---:|---:|",
    ]
    for crate, entries in sorted(
        inventory["crates"].items(),
        key=lambda item: -(item[1]["src_inline"] + item[1]["src_near"]),
    ):
        lines.append(
            f"| {crate} | {entries['src_inline']} | {entries['src_near']} | "
            f"{entries['tests']} | {entries['benches']} |"
        )
    totals = inventory["totals"]
    lines.append(
        f"| **total** | **{totals['src_inline']}** | **{totals['src_near']}** | "
        f"**{totals['tests']}** | **{totals['benches']}** |"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="accept the tree as the baseline")
    parser.add_argument("--json", action="store_true", help="print the inventory")
    parser.add_argument("--table", action="store_true", help="print the per-crate table")
    parser.add_argument(
        "--list-category",
        choices=IGNORE_CATEGORIES,
        help="print `crate test_filter` lines for every ignored test in this category",
    )
    parser.add_argument(
        "--crate",
        default=None,
        help="limit --list-category to one crate directory name",
    )
    args = parser.parse_args()
    if args.list_category:
        for crate_name, test_filter in list_by_category(args.list_category, args.crate):
            print(f"{crate_name} {test_filter}")
        return 0
    inventory = collect()
    if args.json:
        print(json.dumps(inventory, indent=2, sort_keys=True))
    if args.table:
        print(render(inventory))
    if args.record:
        SNAPSHOT.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
        if scan_crate.skipped:
            print(
                f"skipped {len(scan_crate.skipped)} uncommitted test file(s); stage them to "
                f"include their cases: {sorted(scan_crate.skipped)}",
                file=sys.stderr,
            )
        print(
            f"recorded {inventory['totals']['all']} test entries "
            f"({inventory['totals']['src']} in src) and "
            f"{len(inventory['executor_consumers'])} executor consumers",
            file=sys.stderr,
        )
        return 0
    recorded = json.loads(SNAPSHOT.read_text())
    problems = regressions(inventory, recorded)
    if scan_crate.skipped:
        # A dirty tree legitimately holds fewer cases than the snapshot; say which files were left
        # out rather than reporting a lost corpus, because the loss is the tree's, not the branch's.
        problems = [
            f"{len(scan_crate.skipped)} uncommitted test file(s) are excluded from this count; "
            f"stage or commit them before judging the corpus: {sorted(scan_crate.skipped)}"
        ] + [problem for problem in problems if "fell to" not in problem]
    for problem in problems:
        print(problem, file=sys.stderr)
    if not args.json and not args.table and not problems:
        delta = inventory["totals"]["all"] - recorded["totals"]["all"]
        note = "" if delta == 0 else f"; {delta:+d} since the snapshot"
        print(
            f"{inventory['totals']['all']} test entries "
            f"({inventory['totals']['src_near']} src near-tests, "
            f"{inventory['totals']['src_inline']} inline){note}; ratchet holds"
        )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
