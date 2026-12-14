"""Exercise CI dependency setup without installing packages or using the network."""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
STEP = re.compile(
    r"^      - name: Install (?:media subprocesses \(ffmpeg, ffprobe\)"
    r"|CUDA build headers \(no GPU required\))\n"
    r"(?P<meta>(?:        (?!run:)\S[^\n]*\n)*)"
    r"        run: \|\n(?P<body>(?:          [^\n]*\n|\n)+)",
    re.MULTILINE,
)
FFMPEG_URL = re.compile(r"^      FFMPEG_URL: (\S+)$", re.MULTILINE)
STUB = r"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

name = Path(sys.argv[0]).name
args = sys.argv[1:]
with Path(os.environ["CASE_LOG"]).open("a") as log:
    log.write(json.dumps([name, *args]) + "\n")
failure = os.environ["CASE_FAILURE"]
if name in {"ffmpeg", "ffprobe"}:
    raise SystemExit(0)
if name == "timeout":
    raise SystemExit(subprocess.run(args[1:]).returncode)
if name == "curl":
    output = Path(args[args.index("--output") + 1])
    archive = os.environ.get("CASE_ARCHIVE")
    if archive is None:
        output.write_text("keyring")
    elif failure == "download":
        raise SystemExit(22)
    else:
        shutil.copyfile(archive, output)
elif name == "dpkg-query":
    print("cuda-crt-13-2=13.2.1")
elif name == "sudo" and args[0] == "sed":
    for path in args[3:]:
        data = subprocess.check_output(["/usr/bin/sed", "-e", args[2], path])
        Path(path).write_bytes(data)
elif name == "sudo" and args[0] == "apt-get":
    effective = Path(os.environ["CASE_EFFECTIVE"]).read_text()
    if ".archive.ubuntu.com" in effective or "https://archive.ubuntu.com/ubuntu" not in effective:
        raise SystemExit(91)
    if failure == "update" and "update" in args:
        raise SystemExit(9)
    if "install" in args and "--download-only" in args:
        stalled = Path(os.environ["CASE_LOG"]).with_name("stalled")
        if failure == "stall" and not stalled.exists():
            stalled.touch()
            raise SystemExit(124)
    elif "install" in args:
        if failure == "install":
            raise SystemExit(7)
        Path(os.environ["CASE_HEADER"]).touch()
elif name != "sudo" or args[0] != "dpkg":
    raise SystemExit(78)
"""


def setup_steps():
    source = WORKFLOW.read_text()
    found = {}
    for match in STEP.finditer(source):
        job = re.findall(r"^  ([a-z-]+):$", source[: match.start()], re.MULTILINE)[-1]
        found[job] = (match["meta"], textwrap.dedent(match["body"]))
    return found


def write_stub(path):
    path.write_text(f"#!{sys.executable}\n" + STUB)
    path.chmod(0o755)


def link_tools(binaries, names):
    for name in names:
        tool = shutil.which(name)
        if tool is not None:
            (binaries / name).symlink_to(tool)


def run_script(script, env):
    return subprocess.run(
        [shutil.which("bash"), "-euo", "pipefail", "-c", script],
        env=env,
        text=True,
        capture_output=True,
    )


def logged(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def release_archive(path, name):
    """Write a release tarball shaped like the pinned build: `<name>/bin/<tool>`."""
    stub = f"#!{sys.executable}\n{STUB}".encode()
    with tarfile.open(path, "w:xz") as bundle:
        for member in ["ffmpeg", "ffprobe", "ffplay"]:
            info = tarfile.TarInfo(f"{name}/bin/{member}")
            info.size = len(stub)
            info.mode = 0o755
            bundle.addfile(info, io.BytesIO(stub))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CiSetupTests(unittest.TestCase):
    def test_setup_deadlines_and_shell_syntax(self):
        steps = setup_steps()
        self.assertEqual(set(steps), {"rust", "cuda", "packages"})
        for job, (meta, script) in steps.items():
            with self.subTest(job=job):
                timeout = int(re.search(r"timeout-minutes: (\d+)", meta)[1])
                self.assertTrue(1 <= timeout <= 5)
                subprocess.run([shutil.which("bash"), "-n"], input=script, text=True, check=True)

    def test_apt_setup_failures_stalls_and_mirror_layouts(self):
        for job, (_, script) in setup_steps().items():
            if job == "rust":
                continue
            for layout in ["direct", "mirror-file"]:
                for case in ["missing", "update", "install", "stall"]:
                    with self.subTest(job=job, layout=layout, case=case):
                        self.run_apt_case(script, layout, case)

    def run_apt_case(self, script, layout, case):
        with tempfile.TemporaryDirectory(prefix="ci-setup-") as directory:
            root = Path(directory)
            binaries = root / "bin"
            binaries.mkdir()
            apt = root / "apt"
            (apt / "sources.list.d").mkdir(parents=True)
            sources = apt / "sources.list.d/ubuntu.sources"
            mirrors = apt / "apt-mirrors.txt"
            mirrors.write_text("http://us-east-2.ec2.archive.ubuntu.com/ubuntu\tpriority:1\n")
            uri = (
                "http://azure.archive.ubuntu.com/ubuntu"
                if layout == "direct"
                else "mirror+file:/etc/apt/apt-mirrors.txt"
            )
            sources.write_text(
                f"Types: deb\nURIs: {uri}\nSuites: noble\nSigned-By: ubuntu-keyring.gpg\n"
            )
            vendor = apt / "sources.list.d/vendor.list"
            vendor.write_text("deb https://example.invalid/ubuntu noble main\n")
            header = root / "host_config.h"
            log = root / "commands.log"
            log.touch()
            github_env = root / "github-env"
            github_env.touch()
            for name in ["sudo", "timeout", "curl", "dpkg-query"]:
                write_stub(binaries / name)
            link_tools(binaries, ["sort", "paste", "mkdir"])
            script = script.replace("/etc/apt/", f"{apt}/").replace(
                "/usr/local/cuda-13.2/include/crt/host_config.h", str(header)
            )
            env = dict(
                os.environ,
                PATH=str(binaries),
                HOME=str(root),
                CASE_HEADER=str(header),
                CASE_LOG=str(log),
                RUNNER_TEMP=str(root),
                GITHUB_ENV=str(github_env),
                CASE_EFFECTIVE=str(sources if layout == "direct" else mirrors),
                CASE_FAILURE=case,
            )
            result = run_script(script, env)
            self.assertEqual(
                result.returncode,
                {"install": 7, "update": 9}.get(case, 0),
                result.stdout + result.stderr + log.read_text(),
            )
            commands = logged(log)
            apt_calls = [
                args for name, *args in commands if name == "sudo" and args[0] == "apt-get"
            ]
            self.assertEqual(len(apt_calls), {"update": 1, "stall": 4}.get(case, 3))
            for args in apt_calls:
                self.assertIn("Acquire::Retries=1", args)
                self.assertIn("Acquire::http::Timeout=20", args)
                self.assertIn("DPkg::Lock::Timeout=60", args)
                self.assertIn(f"Dir::Cache::Archives={root}/apt-archives", args)
            # The timeout bounds downloads only: killing dpkg mid-unpack breaks every retry.
            for name, *args in commands:
                if name == "timeout" and "install" in args:
                    self.assertIn("--download-only", args)
            installs = [
                args for args in apt_calls if "install" in args and "--download-only" not in args
            ]
            self.assertEqual(len(installs), 0 if case == "update" else 1)
            self.assertTrue((root / "apt-archives/partial").is_dir())
            if case in {"missing", "stall"}:
                self.assertTrue(header.exists())
                self.assertIn("CUDA_TOOLKIT_CACHE_KEY=", github_env.read_text())
            else:
                self.assertFalse(github_env.read_text())
            self.assertEqual(vendor.read_text(), "deb https://example.invalid/ubuntu noble main\n")

    def test_ffmpeg_setup_cache_download_and_checksum(self):
        _, script = setup_steps()["rust"]
        url = FFMPEG_URL.search(WORKFLOW.read_text())[1]
        for case in ["cached", "missing", "mismatch", "download"]:
            with self.subTest(case=case):
                self.run_ffmpeg_case(script, url, case)

    def run_ffmpeg_case(self, script, url, case):
        with tempfile.TemporaryDirectory(prefix="ci-ffmpeg-") as directory:
            root = Path(directory)
            binaries = root / "bin"
            binaries.mkdir()
            write_stub(binaries / "curl")
            link_tools(binaries, ["sha256sum", "tar", "xz", "basename", "mkdir"])
            log = root / "commands.log"
            log.touch()
            github_path = root / "github-path"
            github_path.touch()
            archive = root / "release.tar.xz"
            digest = release_archive(archive, Path(url).name.removesuffix(".tar.xz"))
            installed = root / "ffmpeg/bin"
            if case == "cached":
                installed.mkdir(parents=True)
                for member in ["ffmpeg", "ffprobe"]:
                    write_stub(installed / member)
            env = dict(
                os.environ,
                PATH=str(binaries),
                HOME=str(root),
                RUNNER_TEMP=str(root),
                GITHUB_PATH=str(github_path),
                CASE_LOG=str(log),
                CASE_ARCHIVE=str(archive),
                CASE_FAILURE=case,
                FFMPEG_URL=url,
                FFMPEG_SHA256="0" * 64 if case == "mismatch" else digest,
            )
            result = run_script(script, env)
            commands = logged(log)
            if case in {"mismatch", "download"}:
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse((installed / "ffmpeg").exists())
                self.assertFalse(github_path.read_text())
                return
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr + log.read_text())
            curls = [args for name, *args in commands if name == "curl"]
            self.assertEqual(len(curls), 0 if case == "cached" else 1)
            if curls:
                self.assertIn(url, curls[0])
            self.assertEqual(github_path.read_text(), f"{installed}\n")
            self.assertEqual(
                sorted(path.name for path in installed.iterdir()), ["ffmpeg", "ffprobe"]
            )
            self.assertIn(["ffmpeg", "-version"], commands)
            self.assertIn(["ffprobe", "-version"], commands)


if __name__ == "__main__":
    unittest.main()
