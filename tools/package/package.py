"""Cargo native-linker and cargo-zigbuild archive driver; target policy belongs to build.rs."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNEL_LIBRARIES = ROOT / "crates/backend/cuda-kernels/third_party"
# The downloads of a release, with the backend and features each must be built with. The Intel
# macOS package is built but left out: every Metal pipeline is compiled when the device opens, and
# `simdgroup_matrix` needs an Apple GPU, so it cannot load a model on an Intel Mac.
RELEASED = {
    "x86_64-unknown-linux-gnu.2.28": ("cuda", ["cuda"]),
    "aarch64-unknown-linux-gnu.2.28": ("cuda", ["cuda"]),
    "x86_64-pc-windows-msvc": ("cuda", ["cuda"]),
    "aarch64-apple-darwin": ("metal", []),
}


def run(command, **kwargs):
    print("+ " + " ".join(map(str, command)), flush=True)
    return subprocess.run(command, cwd=ROOT, check=True, **kwargs)


def output(command):
    return subprocess.check_output(command, cwd=ROOT, text=True, encoding="utf-8").strip()


def rust_host():
    return output(["rustc", "-vV"]).split("host: ", 1)[1].splitlines()[0]


def planner():
    # Same build.rs is both Cargo's build script and the packaging contract.
    source = ROOT / "build.rs"
    key = hashlib.sha256(
        source.read_bytes()
        + (ROOT / "tools/build/src/plan/mod.rs").read_bytes()
        + (ROOT / "tools/build/backend_cfg.rs").read_bytes()
        + output(["rustc", "-vV"]).encode()
    ).hexdigest()[:16]
    suffix = ".exe" if os.name == "nt" else ""
    binary = ROOT / "target/package" / f"build-contract-{key}{suffix}"
    if not binary.exists():
        binary.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=binary.parent) as temporary:
            staged = Path(temporary) / f"contract{suffix}"
            run(["rustc", "--edition", "2024", str(source), "-o", str(staged)])
            staged.replace(binary)
    return binary


def resolve(name="auto", target=None):
    return json.loads(output([str(planner()), "--plan", target or rust_host(), name]))


def is_windows(plan):
    return plan["target"].endswith("-windows-msvc")


def binary_name(plan):
    return "infer.exe" if is_windows(plan) else "infer"


def needs_zig(plan):
    # Windows builds only on Windows, with MSVC.
    return not (
        is_windows(plan)
        or (plan["target"].endswith("-apple-darwin") and platform.system() == "Darwin")
    )


def zigbuild_version():
    binary = shutil.which("cargo-zigbuild") or str(
        Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "bin/cargo-zigbuild"
    )
    try:
        return output([binary, "--version"])
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            "cargo-zigbuild is required for cross/package builds but was not found or failed "
            f"to run ({binary}): {error}. Run 'make setup-build' to install it, or use "
            "'make local-build' for a native build without Zig."
        ) from error


def zig_version():
    zig_bin = os.environ.get("CARGO_ZIGBUILD_ZIG_PATH", "zig")
    try:
        return output([zig_bin, "version"])
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            "zig is required for cross/package builds but was not found or failed to run "
            f"({zig_bin}): {error}. Install Zig (e.g. 'brew install zig' or "
            "'python3 -m pip install ziglang') or set CARGO_ZIGBUILD_ZIG_PATH; "
            "'make local-build' does not require Zig."
        ) from error


def preflight(plan):
    run([str(planner()), "--preflight", plan["zig_target"], rust_host()])
    if needs_zig(plan):
        zigbuild_version()
        zig_version()


def build_env(plan):
    return {**os.environ, "INFER_PACKAGE_BUILD": "1", "INFER_PACKAGE_TARGET": plan["zig_target"]}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cargo(action, plan):
    # Apple clang supports both macOS architectures. Use its native linker for cdylib
    # dependencies: Zig loses rustc's exported-symbols-list argument on this path.
    if action == "zigbuild" and not needs_zig(plan):
        action = "build"
    command = [
        "cargo",
        action,
        "--locked",
        "--target",
        plan["zig_target"] if action == "zigbuild" else plan["target"],
        "-p",
        "infer-cli",
        "--no-default-features",
    ]
    if plan["features"]:
        command.extend(["--features", ",".join(plan["features"])])
    return command


def target_validation(plan):
    """The validation a package run performs for its own target.

    The host suites (layout, policy, formatting, clippy and the workspace tests) run in the Rust
    and tools jobs of the same pipeline, so repeating them here would multiply the most expensive
    job by the number of package targets. A cross target still compiles its tests, because that is
    the only place it is checked; a host target is covered by the binary build and smoke below.
    """
    if plan["target"] == rust_host():
        return "host-target-build-and-smoke"
    run([*cargo("zigbuild", plan), "--tests", "--release"], env=build_env(plan))
    return "cross-cli-tests-compiled-not-executed"


def native():
    """`make local-build`: delegate native release build to the zero-dep Rust `infer-build`."""
    run(["cargo", "run", "--locked", "--quiet", "-p", "infer-build", "--", "local-build"])
    return "native-release-cli"


def test(plan):
    """`make test`: run the host checks and suites, plus a target test compile for cross targets."""
    run([sys.executable, "tools/check/layout.py"])
    run([sys.executable, "tools/check/policy.py"])
    run([sys.executable, "-m", "unittest", "discover", "-s", "tools/package", "-p", "test_*.py"])
    run(["cargo", "fmt", "--all", "--check"])
    if plan["target"] == rust_host():
        run([*cargo("clippy", plan), "--all-targets", "--", "-D", "warnings"], env=build_env(plan))
        run(cargo("test", plan), env=build_env(plan))
        return "native-cli-tests"
    run([*cargo("zigbuild", plan), "--tests", "--release"], env=build_env(plan))
    return "cross-cli-tests-compiled-not-executed"


def build(plan):
    result = run(
        [*cargo("zigbuild", plan), "--release", "--bin", "infer", "--message-format=json"],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=build_env(plan),
    )
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    binaries = [
        row["executable"]
        for row in rows
        if row.get("reason") == "compiler-artifact"
        and row.get("target", {}).get("name") == "infer"
        and row.get("executable")
    ]
    metadata = [
        Path(row["out_dir"]) / "infer-build.json"
        for row in rows
        if row.get("reason") == "build-script-executed"
        and (Path(row["out_dir"]) / "infer-build.json").is_file()
    ]
    if len(binaries) != 1 or len(metadata) != 1:
        raise ValueError("Cargo did not report exactly one binary and build.rs manifest")
    if json.loads(metadata[0].read_text()) != plan:
        raise ValueError("compiled build.rs contract differs from requested release")
    binary = Path(binaries[0])
    check_binary(binary, plan)
    return binary


def check_binary(binary, plan):
    with binary.open("rb") as stream:
        header = stream.read(64)
        if is_windows(plan):
            # The DOS header ends with the offset of the PE signature, which the machine follows.
            stream.seek(int.from_bytes(header[60:64], "little"))
            signature = stream.read(6)
    if is_windows(plan):
        if header[:2] != b"MZ" or signature[:4] != b"PE\0\0" or len(signature) < 6:
            raise ValueError("expected a PE executable")
        machine = int.from_bytes(signature[4:6], "little")
        expected = {"x86_64": 0x8664}[plan["arch"]]
    elif plan["backend"] == "cuda":
        if header[:6] != b"\x7fELF\x02\x01" or len(header) < 20:
            raise ValueError("expected a 64-bit little-endian ELF executable")
        machine = int.from_bytes(header[18:20], "little")
        expected = {"x86_64": 62, "aarch64": 183}[plan["arch"]]
    else:
        if header[:4] != b"\xcf\xfa\xed\xfe" or len(header) < 8:
            raise ValueError("expected a 64-bit little-endian Mach-O executable")
        machine = int.from_bytes(header[4:8], "little")
        expected = {"x86_64": 0x1000007, "aarch64": 0x100000C}[plan["arch"]]
    if machine != expected:
        raise ValueError("binary CPU architecture differs from release target")


def inspect_archive(archive, destination):
    """Reject traversal, links, duplicate files and checksum mismatches before smoke testing."""
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)) or any(
            not m.isfile() or Path(m.name).is_absolute() or ".." in Path(m.name).parts
            for m in members
        ):
            raise ValueError("archive must contain unique, relative regular files")
        roots = {Path(name).parts[0] for name in names}
        if len(roots) != 1:
            raise ValueError("archive must have exactly one package root")
        bundle.extractall(destination, filter="data")
    root = destination / roots.pop()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != 2:
        raise ValueError("unsupported package manifest schema")
    expected = manifest["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if set(expected) | {"manifest.json"} != actual:
        raise ValueError("archive file inventory differs from manifest")
    for name, checksum in expected.items():
        if digest(root / name) != checksum:
            raise ValueError(f"checksum mismatch: {name}")
    plan = resolve(manifest["platform"], manifest["zig_target"])
    if any(manifest[key] != value for key, value in plan.items()):
        raise ValueError("archive build contract mismatch")
    executable = f"bin/{binary_name(plan)}"
    if executable not in expected or not os.access(root / executable, os.X_OK):
        raise ValueError(f"missing executable {executable}")
    check_binary(root / executable, plan)
    return root, manifest


def smoke(root, plan):
    # Run outside the checkout: the installed CLI cannot rely on repository-relative assets.
    binary = root / "bin" / binary_name(plan)
    for argument in ("--version", "--help"):
        subprocess.run([binary, argument], cwd=root, check=True, stdout=subprocess.PIPE)


def verify(archive, model=None, golden=None):
    if not archive or not Path(archive).is_file():
        raise ValueError("PACKAGE_FILE must name an existing .tar.gz archive")
    with tempfile.TemporaryDirectory(prefix="infer-package-check-") as temporary:
        root, manifest = inspect_archive(Path(archive), Path(temporary))
        native = manifest["target"] == rust_host()
        if native:
            smoke(root, manifest)
        else:
            print("Cross-target archive: integrity/architecture verified; execution not attempted.")
        if model is not None:
            if not native:
                raise ValueError("GPU acceptance must run on the package target host")
            if not model or not golden or not Path(model).is_dir() or not Path(golden).is_file():
                raise ValueError("GPU acceptance requires MODEL directory and GOLDEN file")
            command = [
                str(root / "bin" / binary_name(manifest)),
                "--backend",
                manifest["backend"],
                # Golden files are F32 references; the KV cache on Metal is F16 by default.
                *(["--kv-cache-dtype", "f32"] if manifest["backend"] == "metal" else []),
                "verify",
                "--package",
                str(Path(model).resolve()),
                "--golden",
                str(Path(golden).resolve()),
            ]
            if manifest["platform"] == "linux-cuda":
                command = ["bash", "tools/bench/safe-run.sh", *command]
            run(command)
    print(f"Verified: {archive}", flush=True)


def copy_kernel_licenses(destination):
    """Copy the license of every library whose headers are compiled into the CUDA kernels."""
    destination.mkdir()
    for library in sorted(path for path in KERNEL_LIBRARIES.iterdir() if path.is_dir()):
        licenses = list(library.glob("LICENSE*"))
        if len(licenses) != 1:
            raise ValueError(f"{library} must hold exactly one license file")
        shutil.copy2(licenses[0], destination / f"{library.name}.txt")


def package(plan, out):
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    label = f"infer-{version}-{plan['zig_target']}-{plan['backend']}"
    final = out / label
    if final.exists():
        raise ValueError(f"refusing to overwrite existing release: {final}")
    validation = target_validation(plan)
    binary = build(plan)
    with tempfile.TemporaryDirectory(prefix=".package-", dir=out) as temporary:
        stage = Path(temporary) / label
        (stage / "bin").mkdir(parents=True)
        shutil.copy2(binary, stage / "bin" / binary_name(plan))
        for source in ("LICENSE", "THIRD_PARTY_NOTICES.md", "Cargo.lock"):
            shutil.copy2(ROOT / source, stage / Path(source).name)
        backend = plan["backend"]
        if backend == "cuda":
            copy_kernel_licenses(stage / "licenses")
        system = "64-bit Windows 10 or newer" if is_windows(plan) else "Linux with compatible libc"
        executable = f"bin/{binary_name(plan)}"
        requirements = (
            (
                f"{system}, an NVIDIA GPU, a driver that supports the CUDA version this package "
                "was built with (13.2 for published releases), and the cuBLAS library from a CUDA "
                "Toolkit or the active Python environment (`pip install nvidia-cublas`). Without "
                "it chat models run slower, and embedding models, speech output and models with "
                "encoders do not load."
            )
            if backend == "cuda"
            else (
                "a Mac with Apple silicon (M1 or newer). The binary is not signed with an Apple "
                "Developer ID or notarized: macOS blocks it if a browser downloaded the archive, "
                "until `xattr -d com.apple.quarantine bin/infer` removes the mark."
                if plan["arch"] == "aarch64"
                else "a Mac with Apple silicon. This Intel build cannot run models: the kernels "
                "need an Apple GPU."
            )
        )
        preview = (
            "Windows support is a preview: running models on a Windows GPU has not been verified. "
            "The GPU must use the WDDM or MCDM driver model.\n\n"
            if is_windows(plan)
            else ""
        )
        (stage / "README.md").write_text(
            f"# infer {version} ({plan['zig_target']}, {backend})\n\n"
            f"{preview}"
            f"Requirements: {requirements}\n"
            "Models, drivers and toolchains are not bundled.\n\n"
            f"```sh\n./{executable} --help\n"
            f"./{executable} --backend {backend} serve --package /path/to/model "
            "--listen 127.0.0.1:8080\n```\n\n"
            "See manifest.json for build provenance and file checksums. "
            "Package smoke tests do not certify GPU inference or performance.\n"
        )

        def optional_tool(probe):
            if needs_zig(plan):
                return probe()
            try:
                return probe()
            except ValueError:
                return "not-used"

        manifest = {
            **plan,
            "version": version,
            "rustc": output(["rustc", "-vV"]),
            "build_system": platform.platform(),
            "host_libc": platform.libc_ver(),
            "host": rust_host(),
            "cargo_zigbuild": optional_tool(zigbuild_version),
            "zig": optional_tool(zig_version),
            "commit": output(["git", "rev-parse", "HEAD"]),
            "dirty": bool(output(["git", "status", "--porcelain"])),
            "validation": [validation, "binary-architecture", "archive-integrity"],
            # The source checks this package relies on instead of repeating them per target: the
            # `commit` and `dirty` above are what tie the archive to their results.
            "source_checks": ["make check-rust", "make check-tools"],
            "smoke_executed": plan["target"] == rust_host(),
            "gpu_inference_accepted": False,
            "files": {
                p.relative_to(stage).as_posix(): digest(p)
                for p in sorted(stage.rglob("*"))
                if p.is_file()
            },
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        publication = Path(temporary) / "publication"
        publication.mkdir()
        archive = publication / f"{label}.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    bundle.add(
                        path, arcname=path.relative_to(stage.parent).as_posix(), recursive=False
                    )
        verify(archive)
        (publication / "SHA256SUMS").write_text(
            f"{digest(archive)}  {archive.name}\n", newline="\n"
        )
        shutil.copy2(stage / "manifest.json", publication / "manifest.json")
        publication.rename(final)
    print(f"Package: {final / archive.name}", flush=True)


def collect_release(tag, commit, downloads, out):
    """Check every package of a release against its tag and commit, then lay out its assets.

    Nothing is written unless all packages in `RELEASED` are present and valid.
    """
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    if tag != f"v{version}":
        raise ValueError(f"release tag {tag} must match the workspace version (v{version})")
    assets = []
    for target, (backend, features) in RELEASED.items():
        label = f"infer-{version}-{target}-{backend}"
        directory = downloads / f"infer-{target}" / label
        archive = directory / f"{label}.tar.gz"
        manifest = json.loads((directory / "manifest.json").read_text())
        expected = {
            "version": version,
            "zig_target": target,
            "backend": backend,
            "features": features,
            "commit": commit,
            "dirty": False,
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"{label}: {key} is {manifest.get(key)!r}, expected {value!r}")
        if (directory / "SHA256SUMS").read_text() != f"{digest(archive)}  {archive.name}\n":
            raise ValueError(f"{label}: checksum mismatch")
        assets += [
            (archive, archive.name),
            (directory / "SHA256SUMS", f"{label}.SHA256SUMS"),
            (directory / "manifest.json", f"{label}.manifest.json"),
        ]
    out.mkdir(parents=True)
    for source, name in assets:
        shutil.copy2(source, out / name)
        print(f"Release asset: {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["build", "test", "package", "verify", "accept", "native", "release"],
    )
    parser.add_argument("--platform", default="auto")
    parser.add_argument("--target", default="")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/packages")
    parser.add_argument("--archive")
    parser.add_argument("--model")
    parser.add_argument("--golden")
    parser.add_argument("--tag", help="release: the version tag")
    parser.add_argument("--commit", help="release: the commit every package must be built from")
    parser.add_argument("--downloads", type=Path, help="release: directory of the CI artifacts")
    args = parser.parse_args()
    if args.action in ("verify", "accept"):
        if args.action == "accept" and (not args.model or not args.golden):
            raise ValueError("GPU acceptance requires --model and --golden")
        verify(args.archive, args.model if args.action == "accept" else None, args.golden)
    elif args.action == "release":
        if not (args.tag and args.commit and args.downloads):
            raise ValueError("release requires --tag, --commit and --downloads")
        collect_release(args.tag, args.commit, args.downloads, args.out)
    elif args.action == "native":
        print(native())
    else:
        plan = resolve(args.platform, args.target)
        preflight(plan)
        if args.action == "package":
            package(plan, args.out)
        elif args.action == "build":
            print(build(plan))
        else:
            test(plan)


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as error:
        raise SystemExit(str(error)) from error
