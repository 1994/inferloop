"""Check that device code compiled from two checkouts is byte-identical.

Needs nvcc (on `PATH` or under `CUDA_HOME`) and fails without it, so only the hosted CUDA gate runs
it. It guards the unit naming in `tools/cuda/nvcc_compile.py` against a toolkit that orders or
parses the front-end options differently. The fixture keeps an internal-linkage table that
survives optimization, which is what carries the unit's name into the fatbin.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "cuda"
SOURCE = """
namespace {
__device__ float table(unsigned index) {
    static const float values[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return values[index & 15u];
}
}  // namespace

extern "C" __global__ void decode(const unsigned* codes, float* out, unsigned count) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        out[index] = table(codes[index]);
    }
}
"""


def _load_compiler():
    spec = importlib.util.spec_from_file_location("nvcc_compile", TOOLS / "nvcc_compile.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["nvcc_compile"] = module
    spec.loader.exec_module(module)
    return module


def _nvcc() -> str:
    home = os.environ.get("CUDA_HOME")
    if home and (Path(home) / "bin" / "nvcc").is_file():
        return str(Path(home) / "bin" / "nvcc")
    found = shutil.which("nvcc")
    if found is None:
        raise RuntimeError("nvcc is required: put it on PATH or set CUDA_HOME")
    return found


def main() -> int:
    compiler = _load_compiler()
    nvcc = _nvcc()
    outputs = []
    with tempfile.TemporaryDirectory() as tmp:
        for checkout in ("first", "second/nested"):
            source = Path(tmp) / checkout / "unit.cu"
            source.parent.mkdir(parents=True)
            source.write_text(SOURCE)
            output = source.with_suffix(".fatbin")
            args = compiler.argparse.Namespace(
                nvcc=nvcc,
                target="unit",
                source=source,
                output=output,
                depfile=None,
                report=None,
                launcher="",
                allow_spill_bytes=0,
            )
            nvcc_args = ["-std=c++17", "-O3", "--fatbin", "-Xptxas=-v", "-arch=sm_80"]
            if compiler.run_compile(args, nvcc_args) != 0:
                return 1
            outputs.append(output.read_bytes())
    if outputs[0] != outputs[1]:
        print("fatbins built from two checkouts differ", file=sys.stderr)
        return 1
    print("fatbins built from two checkouts are identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
