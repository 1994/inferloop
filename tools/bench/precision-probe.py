#!/usr/bin/env python3
"""Generate tiny/clamped real-dim multi-precision checkpoints for 5090 probing,
run multi-precision diagnostic suites, and inspect sm_90 ptxas register spills.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIAGNOSE_PATH = Path(__file__).with_name("kernel-diagnose.py")

HEADER_ALIGN = 8
BLOCK_VALUES = 16384
INIT_STD = 0.02
FP8_BLOCK = 128

# Valid finite E4M3 codes around small positive/negative magnitudes (never 0x7f / 0xff NaN).
VALID_E4M3_CODES = bytes(
    [
        0x30,
        0x32,
        0x34,
        0x36,
        0x38,
        0x3A,
        0x3C,
        0x3E,
        0xB0,
        0xB2,
        0xB4,
        0xB6,
        0xB8,
        0xBA,
        0xBC,
        0xBE,
    ]
)

PRECISIONS = ("bf16", "f16", "f32", "fp8-channel", "fp8-block")
DEFAULT_SUITE = (
    ("bf16", False),
    ("f16", False),
    ("f32", False),
    ("fp8-channel", False),
    ("fp8-channel", True),
    ("fp8-block", False),
)

PTXAS_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem")
PTXAS_LMEM_RE = re.compile(r"(\d+)\s+bytes\s+lmem")


class ProbeGeometry(NamedTuple):
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    layers: int
    family: str = "qwen3"
    tied: bool = True
    num_experts: int = 0
    active_experts: int = 0
    moe_intermediate: int = 0
    vocab_size: int = 1024
    gdn_key_heads: int = 0
    gdn_value_heads: int = 0
    gdn_head_dim: int = 128
    gdn_conv_kernel: int = 4


PRESETS = {
    "qwen3-dense": ProbeGeometry(512, 4, 2, 128, 1536, 2, "qwen3", True),
    "qwen3-dense-real": ProbeGeometry(2048, 16, 4, 128, 6144, 2, "qwen3", False),
    "qwen3-moe": ProbeGeometry(512, 4, 2, 128, 1536, 2, "qwen3_moe", False, 8, 2, 512),
    "qwen3-moe-real": ProbeGeometry(2048, 16, 4, 128, 6144, 2, "qwen3_moe", False, 32, 4, 512),
    "qwen35-gdn-moe": ProbeGeometry(
        512,
        4,
        2,
        128,
        1536,
        2,
        "qwen3_5_moe",
        False,
        8,
        2,
        512,
        1024,
        4,
        8,
        128,
        4,
    ),
}


def geometry_from_config(config: dict, layers: int) -> ProbeGeometry:
    """Build a layer-clamped real-dimension ProbeGeometry from any HuggingFace config.json."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    hidden = int(text["hidden_size"])
    heads = int(text["num_attention_heads"])
    kv_heads = int(text.get("num_key_value_heads", heads))
    head_dim = int(text.get("head_dim", hidden // heads))
    intermediate = int(text["intermediate_size"])
    num_experts = int(text.get("num_experts", 0) or 0)
    active_experts = int(text.get("num_experts_per_tok", 0) or 0)
    moe_inter = int(text.get("moe_intermediate_size", 0) or 0)
    vocab = int(text.get("vocab_size", 1024))
    tied = bool(text.get("tie_word_embeddings", False))
    family = "qwen3_moe" if num_experts > 0 else "qwen3"
    return ProbeGeometry(
        hidden=hidden,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        intermediate=intermediate,
        layers=layers,
        family=family,
        tied=tied,
        num_experts=num_experts,
        active_experts=active_experts,
        moe_intermediate=moe_inter,
        vocab_size=vocab,
    )


def _tensor_specs(
    geom: ProbeGeometry, precision: str, fp8_kv: bool
) -> list[tuple[str, list[int], str]]:
    """Return [(tensor_name, shape, safetensors_dtype)] for the requested geometry and precision."""
    float_dt = {"bf16": "BF16", "f16": "F16", "f32": "F32"}.get(precision, "BF16")
    linear_dt = "F8_E4M3" if precision.startswith("fp8") else float_dt
    q_dim = geom.heads * geom.head_dim
    kv_dim = geom.kv_heads * geom.head_dim

    specs: list[tuple[str, list[int], str]] = [
        ("model.embed_tokens.weight", [geom.vocab_size, geom.hidden], float_dt),
        ("model.norm.weight", [geom.hidden], float_dt),
    ]
    if not geom.tied:
        specs.append(("lm_head.weight", [geom.vocab_size, geom.hidden], float_dt))

    for layer in range(geom.layers):
        prefix = f"model.layers.{layer}."
        specs.extend(
            [
                (f"{prefix}input_layernorm.weight", [geom.hidden], float_dt),
                (f"{prefix}post_attention_layernorm.weight", [geom.hidden], float_dt),
            ]
        )
        is_linear = geom.gdn_value_heads > 0 and (layer % 2 == 0)
        if is_linear:
            ksize = geom.gdn_key_heads * geom.gdn_head_dim
            vsize = geom.gdn_value_heads * geom.gdn_head_dim
            channels = 2 * ksize + vsize
            specs.extend(
                [
                    (f"{prefix}linear_attn.A_log", [geom.gdn_value_heads], "F32"),
                    (f"{prefix}linear_attn.dt_bias", [geom.gdn_value_heads], "F32"),
                    (
                        f"{prefix}linear_attn.conv1d.weight",
                        [channels, 1, geom.gdn_conv_kernel],
                        float_dt,
                    ),
                    (f"{prefix}linear_attn.norm.weight", [geom.gdn_head_dim], "F32"),
                ]
            )
            _append_linear(
                specs,
                f"{prefix}linear_attn.in_proj_qkv",
                [channels, geom.hidden],
                linear_dt,
                precision,
            )
            _append_linear(
                specs, f"{prefix}linear_attn.in_proj_z", [vsize, geom.hidden], linear_dt, precision
            )
            _append_linear(
                specs, f"{prefix}linear_attn.out_proj", [geom.hidden, vsize], linear_dt, precision
            )
            for proj in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
                if precision == "fp8-block" and (
                    geom.gdn_value_heads % FP8_BLOCK != 0 or geom.hidden % FP8_BLOCK != 0
                ):
                    specs.append(
                        (f"{prefix}{proj}.weight", [geom.gdn_value_heads, geom.hidden], float_dt)
                    )
                else:
                    _append_linear(
                        specs,
                        f"{prefix}{proj}",
                        [geom.gdn_value_heads, geom.hidden],
                        linear_dt,
                        precision,
                    )
        else:
            specs.extend(
                [
                    (f"{prefix}self_attn.q_norm.weight", [geom.head_dim], float_dt),
                    (f"{prefix}self_attn.k_norm.weight", [geom.head_dim], float_dt),
                ]
            )
            attn_linears = [
                ("self_attn.q_proj", [q_dim, geom.hidden]),
                ("self_attn.k_proj", [kv_dim, geom.hidden]),
                ("self_attn.v_proj", [kv_dim, geom.hidden]),
                ("self_attn.o_proj", [geom.hidden, q_dim]),
            ]
            for proj, shape in attn_linears:
                _append_linear(specs, f"{prefix}{proj}", shape, linear_dt, precision)

            if fp8_kv:
                specs.append((f"{prefix}self_attn.k_scale", [1], "F32"))
                specs.append((f"{prefix}self_attn.v_scale", [1], "F32"))

        if geom.num_experts > 0:
            specs.append((f"{prefix}mlp.gate.weight", [geom.num_experts, geom.hidden], float_dt))
            for expert in range(geom.num_experts):
                for proj, rows, cols in (
                    ("gate_proj", geom.moe_intermediate, geom.hidden),
                    ("up_proj", geom.moe_intermediate, geom.hidden),
                    ("down_proj", geom.hidden, geom.moe_intermediate),
                ):
                    _append_linear(
                        specs,
                        f"{prefix}mlp.experts.{expert}.{proj}",
                        [rows, cols],
                        linear_dt,
                        precision,
                    )
        else:
            for proj, rows, cols in (
                ("mlp.gate_proj", geom.intermediate, geom.hidden),
                ("mlp.up_proj", geom.intermediate, geom.hidden),
                ("mlp.down_proj", geom.hidden, geom.intermediate),
            ):
                _append_linear(specs, f"{prefix}{proj}", [rows, cols], linear_dt, precision)
    return specs


def _append_linear(
    specs: list[tuple[str, list[int], str]],
    base: str,
    shape: list[int],
    linear_dt: str,
    precision: str,
) -> None:
    specs.append((f"{base}.weight", shape, linear_dt))
    rows, cols = shape
    if precision == "fp8-channel":
        specs.append((f"{base}.weight_scale", [rows, 1], "F32"))
    elif precision == "fp8-block":
        if rows % FP8_BLOCK != 0 or cols % FP8_BLOCK != 0:
            raise ValueError(
                f"fp8-block requires shape {shape} of `{base}` to be multiples of {FP8_BLOCK}"
            )
        specs.append((f"{base}.weight_scale_inv", [rows // FP8_BLOCK, cols // FP8_BLOCK], "F32"))


def _dtype_bytes(dtype: str) -> int:
    return {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1}[dtype]


def _payload_block(dtype: str, is_scale: bool = False) -> bytes:
    if dtype == "F8_E4M3":
        return VALID_E4M3_CODES * (BLOCK_VALUES // len(VALID_E4M3_CODES))
    if is_scale:
        return struct.pack("<f", 1.0) * 1024
    rng = random.Random(7)
    vals = [rng.gauss(0.0, INIT_STD) for _ in range(BLOCK_VALUES)]
    if dtype == "F32":
        return struct.pack(f"<{len(vals)}f", *vals)
    if dtype == "F16":
        return struct.pack(f"<{len(vals)}e", *vals)
    return b"".join(struct.pack("<f", v)[2:] for v in vals)


def _quantization_config(precision: str, fp8_kv: bool) -> dict | None:
    if precision == "fp8-channel":
        cfg: dict = {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "format": "float-quantized",
                    "weights": {
                        "type": "float",
                        "symmetric": True,
                        "dynamic": False,
                        "num_bits": 8,
                        "strategy": "channel",
                    },
                    "input_activations": {
                        "type": "float",
                        "symmetric": True,
                        "dynamic": True,
                        "num_bits": 8,
                        "strategy": "token",
                    },
                    "targets": ["Linear"],
                }
            },
        }
        if fp8_kv:
            cfg["kv_cache_scheme"] = {
                "num_bits": 8,
                "type": "float",
                "strategy": "tensor",
                "dynamic": False,
                "symmetric": True,
            }
        return cfg
    if precision == "fp8-block":
        return {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
        }
    return None


def write_probe_checkpoint(
    dest: Path,
    source_dir: Path | None,
    geom: ProbeGeometry,
    precision: str,
    fp8_kv: bool = False,
) -> Path:
    """Write a complete Safetensors + config.json checkpoint ready for infer serve."""
    if precision not in PRECISIONS:
        raise ValueError(f"unsupported precision `{precision}`; expected one of {PRECISIONS}")
    if fp8_kv and precision != "fp8-channel":
        raise ValueError("--fp8-kv requires --precision fp8-channel")

    dest.mkdir(parents=True, exist_ok=True)
    source_cfg = {}
    if source_dir is not None:
        for item in source_dir.iterdir():
            if item.suffix in {".json", ".txt", ".model"} and item.name not in {
                "config.json",
                "model.safetensors.index.json",
            }:
                shutil.copy(item, dest / item.name)
        cfg_file = source_dir / "config.json"
        if cfg_file.is_file():
            source_cfg = json.loads(cfg_file.read_text())

    text_src = (
        source_cfg.get("text_config")
        if isinstance(source_cfg.get("text_config"), dict)
        else source_cfg
    )
    vocab_size = int(text_src.get("vocab_size", geom.vocab_size))
    geom = geom._replace(vocab_size=vocab_size)
    torch_dtype = {
        "bf16": "bfloat16",
        "f16": "float16",
        "f32": "float32",
    }.get(precision, "bfloat16")

    arch_name = {
        "qwen3_5_moe": "Qwen3_5MoeForCausalLM",
        "qwen3_moe": "Qwen3MoeForCausalLM",
    }.get(geom.family, "Qwen3ForCausalLM")
    cfg: dict = {
        "model_type": geom.family,
        "architectures": [arch_name],
        "vocab_size": vocab_size,
        "hidden_size": geom.hidden,
        "num_attention_heads": geom.heads,
        "num_key_value_heads": geom.kv_heads,
        "head_dim": geom.head_dim,
        "intermediate_size": geom.intermediate,
        "num_hidden_layers": geom.layers,
        "max_window_layers": geom.layers,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": geom.tied,
        "torch_dtype": torch_dtype,
        "rms_norm_eps": float(text_src.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(text_src.get("rope_theta", 1000000.0)),
    }
    if geom.gdn_value_heads > 0:
        cfg.update(
            {
                "layer_types": [
                    "linear_attention" if idx % 2 == 0 else "full_attention"
                    for idx in range(geom.layers)
                ],
                "linear_num_key_heads": geom.gdn_key_heads,
                "linear_num_value_heads": geom.gdn_value_heads,
                "linear_key_head_dim": geom.gdn_head_dim,
                "linear_value_head_dim": geom.gdn_head_dim,
                "linear_conv_kernel_dim": geom.gdn_conv_kernel,
                "attn_output_gate": False,
            }
        )
    if geom.num_experts > 0:
        cfg.update(
            {
                "num_experts": geom.num_experts,
                "num_experts_per_tok": geom.active_experts,
                "moe_intermediate_size": geom.moe_intermediate,
                "decoder_sparse_step": 1,
                "norm_topk_prob": True,
            }
        )
    quant_cfg = _quantization_config(precision, fp8_kv)
    if quant_cfg is not None:
        cfg["quantization_config"] = quant_cfg
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))

    specs = _tensor_specs(geom, precision, fp8_kv)
    header: dict = {}
    offset = 0
    for name, shape, dtype in specs:
        elems = math.prod(shape)
        byte_len = elems * _dtype_bytes(dtype)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + byte_len]}
        offset += byte_len

    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % HEADER_ALIGN)

    blocks = {
        ("BF16", False): _payload_block("BF16", False),
        ("F16", False): _payload_block("F16", False),
        ("F32", False): _payload_block("F32", False),
        ("F32", True): _payload_block("F32", True),
        ("F8_E4M3", False): _payload_block("F8_E4M3", False),
    }

    with (dest / "model.safetensors").open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for name, entry in header.items():
            dt = entry["dtype"]
            is_scale = name.endswith(("_scale", "_scale_inv"))
            block = blocks[(dt, is_scale)]
            remaining = entry["data_offsets"][1] - entry["data_offsets"][0]
            while remaining > 0:
                chunk = block[:remaining]
                out.write(chunk)
                remaining -= len(chunk)
    return dest


def parse_ptxas_output(text: str) -> list[dict]:
    """Parse `nvcc --ptxas-options=-v` kernel resource usage and register spills."""
    kernels: list[dict] = []
    current: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        entry_m = PTXAS_ENTRY_RE.search(line)
        if entry_m:
            current = {
                "kernel": entry_m.group(1),
                "arch": entry_m.group(2),
                "registers": 0,
                "smem_bytes": 0,
                "lmem_bytes": 0,
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
            }
            kernels.append(current)
            continue
        if current is None:
            continue
        spill_m = PTXAS_SPILL_RE.search(line)
        if spill_m:
            current["stack_bytes"] = int(spill_m.group(1))
            current["spill_stores"] = int(spill_m.group(2))
            current["spill_loads"] = int(spill_m.group(3))
        regs_m = PTXAS_REGS_RE.search(line)
        if regs_m:
            current["registers"] = int(regs_m.group(1))
        smem_m = PTXAS_SMEM_RE.search(line)
        if smem_m:
            current["smem_bytes"] = int(smem_m.group(1))
        lmem_m = PTXAS_LMEM_RE.search(line)
        if lmem_m:
            current["lmem_bytes"] = int(lmem_m.group(1))

    for k in kernels:
        k["has_spill"] = k["lmem_bytes"] > 0 or k["spill_stores"] > 0 or k["spill_loads"] > 0
    return kernels


def _resolve_nvcc_bin(requested: str) -> str:
    if requested != "nvcc" or shutil.which(requested) is not None:
        return requested
    for candidate in (Path("/opt/cuda/bin/nvcc"), Path("/usr/local/cuda/bin/nvcc")):
        if candidate.is_file():
            return str(candidate)
    return requested


def _run_ptxas(args: argparse.Namespace) -> int:
    all_kernels: list[dict] = []
    extra_flags = [*shlex.split(args.nvcc_flags), *args.nvcc_extra]
    nvcc_bin = _resolve_nvcc_bin(args.nvcc)
    sources = list(args.sources)
    if not sources:
        kernels_root = REPO_ROOT / "crates/backend/cuda-kernels/kernels"
        sources = sorted(str(p) for p in kernels_root.glob("*/*.cu"))
    shared_inc = REPO_ROOT / "crates/backend/kernel-api/include"
    kernels_inc = REPO_ROOT / "crates/backend/cuda-kernels/kernels"
    flashinfer_inc = REPO_ROOT / "crates/backend/cuda-kernels/third_party/flashinfer/include"
    for source in sources:
        src_flags = list(extra_flags)
        if "-O3" not in src_flags:
            src_flags.append("-O3")
        if shared_inc.is_dir() and str(shared_inc) not in src_flags:
            src_flags.extend(["-I", str(shared_inc)])
        if kernels_inc.is_dir() and str(kernels_inc) not in src_flags:
            src_flags.extend(["-I", str(kernels_inc)])
        if "flashinfer" in Path(source).name:
            for flag in ("-std=c++17", "--use_fast_math"):
                if flag not in src_flags:
                    src_flags.append(flag)
            if flashinfer_inc.is_dir() and str(flashinfer_inc) not in src_flags:
                src_flags.extend(["-I", str(flashinfer_inc)])
        else:
            for flag in ("--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"):
                if flag not in src_flags:
                    src_flags.append(flag)
        cmd = [
            nvcc_bin,
            f"-arch={args.arch}",
            "--ptxas-options=-v",
            "-cubin",
            "-o",
            "/dev/null",
            *src_flags,
            str(source),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            return proc.returncode
        parsed = parse_ptxas_output(proc.stderr + "\n" + proc.stdout)
        for item in parsed:
            item["source"] = str(source)
        all_kernels.extend(parsed)

    spills = [k for k in all_kernels if k["has_spill"]]
    print(json.dumps({"arch": args.arch, "kernels": all_kernels, "spills": len(spills)}, indent=2))
    if args.fail_on_spill and spills:
        return 2
    return 0


def _load_diagnose_module():
    spec = importlib.util.spec_from_file_location("kernel_diagnose", KERNEL_DIAGNOSE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEFAULT_METAL_KERNELS_DIR = REPO_ROOT / "crates/backend/metal/src/kernels"


def _extract_metal_fn(text: str, marker: str) -> str:
    """Extract the brace-delimited body starting near `marker`."""
    idx = text.find(marker)
    if idx == -1:
        return ""
    open_brace = text.find("{", idx)
    if open_brace == -1:
        return ""
    depth = 0
    for pos in range(open_brace, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace : pos + 1]
    return text[open_brace:]


class MetalAuditRule(NamedTuple):
    """Declarative static kernel-health audit rule for `.metal` shaders."""

    rule_id: str
    severity: str
    file: str
    description: str
    recommendation: str
    check_fn: Callable[[str], bool]


METAL_AUDIT_RULES: tuple[MetalAuditRule, ...] = (
    MetalAuditRule(
        rule_id="GQA_NO_KV_REUSE",
        severity="P0",
        file="attention.metal",
        description="GQA attention executes one threadgroup per query head without KV reuse.",
        recommendation="Add grouped `attention_gqa` sharing KV loads across GQA query heads.",
        check_fn=lambda src: "attention_gqa" in src,
    ),
    MetalAuditRule(
        rule_id="SCALAR_KV_LOAD",
        severity="P1",
        file="attention.metal",
        description="Decode attention loads KV elements scalarly instead of `vec<KV, 4>`.",
        recommendation="Vectorize KV cache loads with `vec<KV, 4>` in `attention_gqa`.",
        check_fn=lambda src: "vec<KV, 4>" in _extract_metal_fn(src, "kernel void attention_gqa"),
    ),
    MetalAuditRule(
        rule_id="DUPLICATE_ROPE_TRIG",
        severity="P1",
        file="attention.metal",
        description="`rope` computes `sin` and `cos` twice per conjugate pair.",
        recommendation="Dispatch one thread per pair and call `sincos(angle, sn)` once.",
        check_fn=lambda src: "sincos(" in _extract_metal_fn(src, "kernel void rope"),
    ),
    MetalAuditRule(
        rule_id="DOUBLE_STATE_READ",
        severity="P0",
        file="recurrent.metal",
        description=(
            "`delta` reads global `state[base+...]` twice per token instead of SRAM tiling."
        ),
        recommendation=(
            "Stage each `key_dim x tile_v` state tile into threadgroup `s_tile` once per run."
        ),
        check_fn=lambda src: (
            "s_tile" in _extract_metal_fn(src, "kernel void delta")
            and len(re.findall(r"\bstate\s*\[", _extract_metal_fn(src, "kernel void delta"))) <= 2
        ),
    ),
    MetalAuditRule(
        rule_id="SCALAR_NORM_TWO_PASS",
        severity="P1",
        file="norm.metal",
        description="`norm` reads global `x` twice scalarly instead of register-caching `float4`.",
        recommendation="Cache `float4` chunks in registers on pass 1 and reuse on pass 2.",
        check_fn=lambda src: (
            "float4" in _extract_metal_fn(src, "kernel void norm(")
            and "weight4" in _extract_metal_fn(src, "kernel void norm(")
        ),
    ),
    MetalAuditRule(
        rule_id="HALF_IDLE_GROUPED_STAGING",
        severity="P1",
        file="linear.metal",
        description="Grouped matrix staging gates `if(tid<OUTS)`, idling half the threadgroup.",
        recommendation="Have all 128 threads cooperate on grouped weight decoding/staging.",
        check_fn=lambda src: (
            re.search(
                r"\bif\s*\(\s*tid\s*<\s*OUTS\s*\)",
                _extract_metal_fn(src, "inline void matrix_tile"),
            )
            is None
        ),
    ),
    MetalAuditRule(
        rule_id="FULL_EXPERT_GRID_SCAN",
        severity="P1",
        file="moe.metal",
        description="Every expert threadgroup scans the full `s.rows*p.active` routing table.",
        recommendation="Use host/GPU bucketing or compacted expert offsets before matrix dispatch.",
        check_fn=lambda src: (
            re.search(
                r"\bfor\s*\(\s*uint\s+task\s*=\s*tid\s*;\s*task\s*<\s*total\s*;"
                r"\s*task\s*\+=\s*MMA_THREADS\s*\)",
                _extract_metal_fn(src, "kernel void expert_matrix"),
            )
            is None
        ),
    ),
)


def check_metal_kernels(kernels_dir: Path | None = None) -> dict:
    """Audit `.metal` shaders against `METAL_AUDIT_RULES` and summarize P0/P1 findings."""
    root = Path(kernels_dir) if kernels_dir is not None else DEFAULT_METAL_KERNELS_DIR
    findings: list[dict] = []
    passed = 0
    for rule in METAL_AUDIT_RULES:
        path = root / rule.file
        if not path.is_file():
            findings.append(
                {
                    "rule_id": rule.rule_id,
                    "severity": rule.severity,
                    "file": rule.file,
                    "description": f"Missing shader file `{rule.file}`",
                    "recommendation": rule.recommendation,
                }
            )
            continue
        source = path.read_text()
        if rule.check_fn(source):
            passed += 1
        else:
            findings.append(
                {
                    "rule_id": rule.rule_id,
                    "severity": rule.severity,
                    "file": rule.file,
                    "description": rule.description,
                    "recommendation": rule.recommendation,
                }
            )
    p0_count = sum(1 for item in findings if item["severity"] == "P0")
    p1_count = sum(1 for item in findings if item["severity"] == "P1")
    return {
        "kernels_dir": str(root),
        "rules_checked": len(METAL_AUDIT_RULES),
        "passed": passed,
        "p0_count": p0_count,
        "p1_count": p1_count,
        "findings": findings,
    }


def _render_metal_audit_markdown(report: dict) -> str:
    lines = [
        "# Metal Kernel Static Audit",
        "",
        f"- **Kernels dir**: `{report['kernels_dir']}`",
        f"- **Checks passed**: {report['passed']}/{report['rules_checked']} "
        f"(P0={report['p0_count']}, P1={report['p1_count']})",
    ]
    if report["findings"]:
        lines.extend(
            [
                "",
                "| Severity | Rule | File | Finding | Recommendation |",
                "|---|---|---|---|---|",
            ]
        )
        lines.extend(
            f"| {item['severity']} | `{item['rule_id']}` | `{item['file']}` | "
            f"{item['description']} | {item['recommendation']} |"
            for item in report["findings"]
        )
    return "\n".join(lines) + "\n"


def _cmd_check_metal(args: argparse.Namespace) -> int:
    report = check_metal_kernels(Path(args.kernels_dir) if args.kernels_dir else None)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_render_metal_audit_markdown(report), end="")
    if args.fail_on_p0 and report["p0_count"] > 0:
        return 2
    return 0


def _resolve_geometry(args: argparse.Namespace) -> ProbeGeometry:
    if args.from_config:
        cfg = json.loads(Path(args.from_config).read_text())
        return geometry_from_config(cfg, args.layers)
    return PRESETS[args.preset]._replace(layers=args.layers)


def _cmd_generate(args: argparse.Namespace) -> int:
    geom = _resolve_geometry(args)
    source_dir = Path(args.source) if args.source else None
    out = write_probe_checkpoint(Path(args.out), source_dir, geom, args.precision, args.fp8_kv)
    print(f"wrote {args.precision} probe checkpoint to {out}")
    return 0


def _parse_suite_item(token: str) -> tuple[str, bool]:
    if token == "fp8-channel-fp8-kv":
        return ("fp8-channel", True)
    if token == "fp8-channel-no-kv":
        return ("fp8-channel", False)
    return (token, False)


def _cmd_suite(args: argparse.Namespace) -> int:
    geom = _resolve_geometry(args)
    source_dir = Path(args.source)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    diagnose = _load_diagnose_module()

    cases = (
        [_parse_suite_item(t) for t in args.precisions] if args.precisions else list(DEFAULT_SUITE)
    )
    summary = []
    any_failed = False

    with tempfile.TemporaryDirectory(dir=work) as tmp_root:
        for idx, (precision, fp8_kv) in enumerate(cases):
            label = f"{precision}{'-fp8kv' if fp8_kv else ''}"
            ckpt = Path(tmp_root) / label
            write_probe_checkpoint(ckpt, source_dir, geom, precision, fp8_kv)
            case_work = work / label
            diag_args = [
                "run",
                "--binary",
                str(args.binary),
                "--package",
                str(ckpt),
                "--work",
                str(case_work),
                "--port",
                str(args.port + idx if args.port else 0),
                "--prompt-tokens",
                "64",
                "--decode-tokens",
                "16",
                "--concurrency",
                "2",
                "--fail-on-fallback",
            ]
            rc = diagnose.main(diag_args)
            report = json.loads((case_work / "report.json").read_text())
            p0_count = sum(
                1 for row in report.get("hotspots", []) if row["diagnosis"]["severity"] == "P0"
            ) + len(report.get("unprofiled_fallbacks", []))
            if rc != 0 or p0_count > 0:
                any_failed = True
            summary.append(
                {
                    "case": label,
                    "precision": precision,
                    "fp8_kv": fp8_kv,
                    "attention_profile": report.get("attention_profile", ""),
                    "p0_findings": p0_count,
                    "passed": rc == 0 and p0_count == 0,
                }
            )

    (work / "matrix.json").write_text(json.dumps(summary, indent=2))
    md_lines = [
        "# Multi-Precision Probe Matrix",
        "",
        "| Case | Precision | FP8 KV | Attention Profile | P0 Findings | Status |",
        "|---|---|---|---|---:|---|",
    ]
    md_lines.extend(
        f"| {item['case']} | {item['precision']} | {item['fp8_kv']} | "
        f"`{item['attention_profile']}` | {item['p0_findings']} | "
        f"{'PASS' if item['passed'] else 'FAIL'} |"
        for item in summary
    )
    (work / "matrix.md").write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))
    return 2 if any_failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate a tiny/clamped probe checkpoint")
    gen.add_argument("--out", required=True, help="Destination checkpoint directory")
    gen.add_argument("--source", help="Source model dir for tokenizer/vocab files")
    gen.add_argument("--from-config", help="Real config.json to preserve true dims")
    gen.add_argument("--preset", default="qwen3-dense", choices=sorted(PRESETS))
    gen.add_argument("--layers", type=int, default=2, help="Number of layers to keep")
    gen.add_argument("--precision", default="bf16", choices=PRECISIONS)
    gen.add_argument("--fp8-kv", action="store_true", help="Include kv_cache_scheme and k/v scales")

    suite = sub.add_parser("suite", help="Run kernel-diagnose across a full precision matrix")
    suite.add_argument("--binary", required=True, help="Path to infer binary")
    suite.add_argument("--source", required=True, help="Source model dir with tokenizer files")
    suite.add_argument("--work", required=True, help="Output directory for suite reports")
    suite.add_argument("--from-config", help="Real config.json to preserve true dims")
    suite.add_argument("--preset", default="qwen3-dense-real", choices=sorted(PRESETS))
    suite.add_argument("--layers", type=int, default=2, help="Number of layers to keep")
    suite.add_argument(
        "--precisions", nargs="*", help="Subset e.g. bf16 f16 fp8-channel-no-kv fp8-block"
    )
    suite.add_argument("--port", type=int, default=0, help="Starting port (0 chooses free port)")

    ptx = sub.add_parser("check-ptxas", help="Inspect sm_90 register/smem/spill stats via nvcc")
    ptx.add_argument(
        "sources",
        nargs="*",
        help=".cu kernel source files (defaults to all kernels/*.cu; put nvcc flags after --)",
    )
    ptx.add_argument("--arch", default="sm_90", help="Target SM architecture")
    ptx.add_argument("--nvcc", default="nvcc", help="nvcc executable path")
    ptx.add_argument("--nvcc-flags", default="", help="Quoted nvcc flags string, e.g. '-O3 -I inc'")
    ptx.add_argument(
        "--fail-on-spill", action="store_true", help="Exit non-zero if any kernel spills"
    )

    metal = sub.add_parser("check-metal", help="Audit .metal shaders for known P0/P1 anti-patterns")
    metal.add_argument(
        "--kernels-dir",
        help="Path to Metal kernels directory (defaults to crates/backend/metal/src/kernels)",
    )
    metal.add_argument("--json", action="store_true", help="Emit JSON output")
    metal.add_argument(
        "--fail-on-p0", action="store_true", help="Exit non-zero if any P0 anti-pattern is found"
    )

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        parsed_argv, remainder = raw_argv[:sep], raw_argv[sep + 1 :]
    else:
        parsed_argv, remainder = raw_argv, []

    args = parser.parse_args(parsed_argv)
    args.nvcc_extra = remainder
    if args.command == "generate":
        return _cmd_generate(args)
    if args.command == "suite":
        return _cmd_suite(args)
    if args.command == "check-metal":
        return _cmd_check_metal(args)
    return _run_ptxas(args)


if __name__ == "__main__":
    sys.exit(main())
