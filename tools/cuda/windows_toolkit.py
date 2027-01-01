#!/usr/bin/env python3
"""Install the parts of a pinned CUDA Toolkit that a Windows build of `infer` needs.

NVIDIA publishes the Toolkit as one archive per component. The compiler and headers are a small
fraction of the full installer, need no administrator, and have published digests, so CI uses
them. They are also enough to build on a developer's machine.
"""

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
# Component, version and SHA-256 from `redistrib_13.2.0.json`, the release CI uses on Linux too.
COMPONENTS = (
    ("cuda_cccl", "13.2.27", "fb61bbca384ea9e5722f3b77cfdd635c916f33593d187562510ce14831aa629a"),
    ("cuda_crt", "13.2.51", "02892bd6bc7ec832c5fc6fc794491803166ee8455bd87d52976c4b195b76c8e7"),
    ("cuda_cudart", "13.2.51", "906b430b53e6396f7cbaa6874fbe7f9307a184e830b119a4ad3f58dc6e0165c6"),
    ("cuda_nvcc", "13.2.51", "a6bacac79adb923e310eb39f2b86d4d9e756c896d035dfead50c69403eca4661"),
    ("libcurand", "10.4.2.51", "6971672940449b6325690ae889a41eac2a00a447ce28f4a8fa3578a2e29c87bb"),
    ("libnvvm", "13.2.51", "ef2a24cf40f9394e2f13df5a8a7315c65325103006a53692cd12b8c48431e372"),
)
TIMEOUT_SECONDS = 60


def archive_url(component, version):
    name = f"{component}-windows-x86_64-{version}-archive.zip"
    return f"{BASE_URL}/{component}/windows-x86_64/{name}"


def extract(archive, destination):
    """Merge an archive into `destination` without its single top-level directory."""
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            relative = Path(*Path(member.filename).parts[1:])
            if member.is_dir() or not relative.parts:
                continue
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe path in {archive.name}: {member.filename}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)


def install(destination):
    """Unpack every component beside `destination`, then put the complete toolkit in place."""
    staged = destination.with_name(f"{destination.name}.partial")
    shutil.rmtree(staged, ignore_errors=True)
    with tempfile.TemporaryDirectory() as temporary:
        for component, version, expected in COMPONENTS:
            archive = Path(temporary) / f"{component}.zip"
            url = archive_url(component, version)
            with (
                urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response,
                archive.open("wb") as sink,
            ):
                shutil.copyfileobj(response, sink)
            with archive.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"{url}: SHA-256 {actual}, expected {expected}")
            extract(archive, staged)
            print(f"{component} {version}", flush=True)
    staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="the directory to use as CUDA_PATH")
    arguments = parser.parse_args()
    if (arguments.destination / "bin/nvcc.exe").is_file():
        print(f"{arguments.destination} already holds a toolkit")
        return 0
    if arguments.destination.exists():
        raise SystemExit(
            f"{arguments.destination} exists and is not a toolkit; name a new directory"
        )
    arguments.destination.parent.mkdir(parents=True, exist_ok=True)
    install(arguments.destination)
    return 0


if __name__ == "__main__":
    sys.exit(main())
