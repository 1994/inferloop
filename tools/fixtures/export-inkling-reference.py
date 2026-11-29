"""Export an end-to-end Inkling 2 reference from llama.cpp: prompt tokens, greedy tokens, top-k.

The server is the independent reference for `docs/plans/engineering/inkling2.md` (K0): it is
started here on a GGUF artifact, queried with fixed raw prompts at temperature 0, and stopped.
The output records the artifact and llama.cpp identities beside the cases so a later comparison
can refuse a mismatched reference.
"""

import argparse
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Explain in one sentence why the sky is usually blue.",
    "1, 1, 2, 3, 5, 8, 13,",
    "Rust's ownership model guarantees memory safety because",
]
# Bytes hashed at each end of an artifact: identifies it without reading tens of gigabytes.
EDGE_BYTES = 1 << 24
READY_TIMEOUT_SECONDS = 900
REQUEST_TIMEOUT_SECONDS = 600


def artifact_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as handle:
        digest.update(handle.read(EDGE_BYTES))
        handle.seek(max(0, size - EDGE_BYTES))
        digest.update(handle.read(EDGE_BYTES))
    return {"name": path.name, "bytes": size, "edge_sha256": digest.hexdigest()}


def post(base: str, route: str, body: dict) -> dict:
    request = urllib.request.Request(
        base + route,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read())


def wait_ready(base: str, server: subprocess.Popen) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"llama-server exited with {server.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(1)
    raise SystemExit("llama-server did not become ready")


def case(base: str, prompt: str, tokens: int, top: int) -> dict:
    prompt_tokens = post(base, "/tokenize", {"content": prompt, "add_special": False})["tokens"]
    completion = post(
        base,
        "/completion",
        {
            "prompt": prompt_tokens,
            "n_predict": tokens,
            "temperature": 0,
            "top_k": 1,
            "n_probs": top,
            "post_sampling_probs": False,
            "cache_prompt": False,
            "return_tokens": True,
        },
    )
    steps = [
        {
            "token": step["id"],
            "logprob": step["logprob"],
            "top": [[entry["id"], entry["logprob"]] for entry in step["top_logprobs"]],
        }
        for step in completion["completion_probabilities"]
    ]
    return {
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "tokens": completion["tokens"],
        "text": completion["content"],
        "steps": steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="llama-server binary")
    parser.add_argument("--model", required=True, type=Path, help="GGUF artifact")
    parser.add_argument("--revision", required=True, help="llama.cpp source revision")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18490)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="one llama-server argument per use: --server-arg=--n-cpu-moe --server-arg=8",
    )
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    command = [
        str(args.server),
        "--model",
        str(args.model),
        "--port",
        str(args.port),
        "--ctx-size",
        "4096",
        "--parallel",
        "1",
        *args.server_arg,
    ]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        try:
            wait_ready(base, server)
            cases = [case(base, prompt, args.tokens, args.top) for prompt in PROMPTS]
        finally:
            server.terminate()
            server.wait(timeout=60)
    reference = {
        "reference": "llama.cpp",
        "revision": args.revision,
        "command": command[1:],
        "artifact": artifact_identity(args.model),
        "cases": cases,
    }
    args.output.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
