#!/usr/bin/env python3
"""Automated CUDA kernel diagnosis and roofline attribution for inferloop.

Collects or ingests node-level device timelines, prefill/slot event profiles,
`/native/v1/runtime` dispatch audits, and server tuning logs, then ranks
bottlenecks by roofline headroom (`actual_ms - theoretical_floor_ms`) and emits
deterministic root-cause classifications plus local RTX 5090 reproduction commands.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SAFE_RUN = REPO_ROOT / "tools/bench/safe-run.sh"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TUNING_RE = re.compile(r"infer::tuning: (.*?)(?: (?:shape|key|rows)=.*)?$")
HIT_RE = re.compile(r"table-cache|from_table=true")
MEASURED_RE = re.compile(r'source="?measured|searched')
BAD_TUNING_RE = re.compile(r"fallback|invalid|incomplete|budget exhausted|rejected", re.IGNORECASE)

# Peak hardware roofline specifications (dense F32-accumulate / memory bandwidth).
HARDWARE_PROFILES = (
    {
        "match_arch": "sm_90",
        "match_name": "H200",
        "label": "NVIDIA H200 (sm_90)",
        "sm_count": 132,
        "bw_gbps": 4800.0,
        "bf16_tflops": 989.0,
        "fp8_tflops": 1979.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "sm_90",
        "match_name": "H100",
        "label": "NVIDIA H100 (sm_90)",
        "sm_count": 132,
        "bw_gbps": 3350.0,
        "bf16_tflops": 989.0,
        "fp8_tflops": 1979.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "sm_100",
        "match_name": "B200",
        "label": "NVIDIA B200 (sm_100)",
        "sm_count": 148,
        "bw_gbps": 8000.0,
        "bf16_tflops": 2250.0,
        "fp8_tflops": 4500.0,
        "fp4_tflops": 9000.0,
    },
    {
        "match_arch": "sm_120",
        "match_name": "5090",
        "label": "NVIDIA RTX 5090 (sm_120)",
        "sm_count": 170,
        "bw_gbps": 1792.0,
        "bf16_tflops": 209.5,
        "fp8_tflops": 419.0,
        "fp4_tflops": 838.0,
    },
    {
        "match_arch": "sm_89",
        "match_name": "4090",
        "label": "NVIDIA RTX 4090 (sm_89)",
        "sm_count": 128,
        "bw_gbps": 1008.0,
        "bf16_tflops": 165.2,
        "fp8_tflops": 330.3,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "sm_89",
        "match_name": "L40",
        "label": "NVIDIA L40S (sm_89)",
        "sm_count": 142,
        "bw_gbps": 864.0,
        "bf16_tflops": 362.0,
        "fp8_tflops": 733.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "sm_80",
        "match_name": "A100",
        "label": "NVIDIA A100 (sm_80)",
        "sm_count": 108,
        "bw_gbps": 2039.0,
        "bf16_tflops": 312.0,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    # Apple Silicon unified-memory Metal profiles (ordered most-specific before base).
    {
        "match_arch": "metal",
        "match_name": "M4 Max",
        "label": "Apple M4 Max (Metal)",
        "sm_count": 40,
        "bw_gbps": 546.0,
        "bf16_tflops": 36.8,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M4 Pro",
        "label": "Apple M4 Pro (Metal)",
        "sm_count": 20,
        "bw_gbps": 273.0,
        "bf16_tflops": 18.4,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M4",
        "label": "Apple M4 (Metal)",
        "sm_count": 10,
        "bw_gbps": 120.0,
        "bf16_tflops": 9.2,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M3 Ultra",
        "label": "Apple M3 Ultra (Metal)",
        "sm_count": 80,
        "bw_gbps": 800.0,
        "bf16_tflops": 54.0,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M3 Max",
        "label": "Apple M3 Max (Metal)",
        "sm_count": 40,
        "bw_gbps": 400.0,
        "bf16_tflops": 28.4,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M3 Pro",
        "label": "Apple M3 Pro (Metal)",
        "sm_count": 18,
        "bw_gbps": 150.0,
        "bf16_tflops": 12.8,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M3",
        "label": "Apple M3 (Metal)",
        "sm_count": 10,
        "bw_gbps": 100.0,
        "bf16_tflops": 7.1,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M2 Ultra",
        "label": "Apple M2 Ultra (Metal)",
        "sm_count": 76,
        "bw_gbps": 800.0,
        "bf16_tflops": 54.4,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M2 Max",
        "label": "Apple M2 Max (Metal)",
        "sm_count": 38,
        "bw_gbps": 400.0,
        "bf16_tflops": 27.2,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M2 Pro",
        "label": "Apple M2 Pro (Metal)",
        "sm_count": 19,
        "bw_gbps": 200.0,
        "bf16_tflops": 13.6,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M2",
        "label": "Apple M2 (Metal)",
        "sm_count": 10,
        "bw_gbps": 100.0,
        "bf16_tflops": 7.2,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M1 Ultra",
        "label": "Apple M1 Ultra (Metal)",
        "sm_count": 64,
        "bw_gbps": 800.0,
        "bf16_tflops": 42.0,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M1 Max",
        "label": "Apple M1 Max (Metal)",
        "sm_count": 32,
        "bw_gbps": 400.0,
        "bf16_tflops": 21.2,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M1 Pro",
        "label": "Apple M1 Pro (Metal)",
        "sm_count": 16,
        "bw_gbps": 200.0,
        "bf16_tflops": 10.6,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    {
        "match_arch": "metal",
        "match_name": "M1",
        "label": "Apple M1 (Metal)",
        "sm_count": 8,
        "bw_gbps": 68.0,
        "bf16_tflops": 5.2,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
)

ARCH_DEFAULTS = {
    "metal": {
        "label": "Apple Silicon (Metal)",
        "sm_count": 10,
        "bw_gbps": 120.0,
        "bf16_tflops": 9.2,
        "fp8_tflops": 0.0,
        "fp4_tflops": 0.0,
    },
    "sm_90": {
        "label": "Hopper (sm_90)",
        "sm_count": 132,
        "bw_gbps": 3350.0,
        "bf16_tflops": 989.0,
        "fp8_tflops": 1979.0,
        "fp4_tflops": 0.0,
    },
    "sm_100": {
        "label": "Blackwell DC (sm_100)",
        "sm_count": 148,
        "bw_gbps": 8000.0,
        "bf16_tflops": 2250.0,
        "fp8_tflops": 4500.0,
        "fp4_tflops": 9000.0,
    },
    "sm_120": {
        "label": "Blackwell RTX (sm_120)",
        "sm_count": 170,
        "bw_gbps": 1792.0,
        "bf16_tflops": 209.5,
        "fp8_tflops": 419.0,
        "fp4_tflops": 838.0,
    },
}

FALLBACK_POINTERS = {
    "unbatched_fp8_expert": (
        "crates/backend/cuda/src/resident/batch.rs::dispatch32 & "
        "crates/backend/cuda-kernels/kernels/expert-ops/expert_ops.cu",
        "Route FP8 expert banks through batched expert-major kernels instead of Dispatch32::Row.",
    ),
    "unbatched_expert_row": (
        "crates/backend/cuda/src/resident/batch.rs::dispatch32",
        "Ensure ExpertLinear inputs are non-constant and expert storage supports batched dispatch.",
    ),
    "cublas_unavailable": (
        "crates/backend/cuda/src/device/cublaslt.rs::open_library",
        "Check libcublas.so.{13,12} availability and LD_LIBRARY_PATH on the target GPU host.",
    ),
    "cublaslt_unavailable": (
        "crates/backend/cuda/src/device/vendor_fp8.rs::load",
        "Check libcublasLt.so.{13,12} availability and LD_LIBRARY_PATH on the target GPU host.",
    ),
    "canonical_attention_profile": (
        "crates/service/cli/src/backend/cuda.rs::preflight & "
        "crates/backend/cuda/src/attention_profile.rs",
        "Verify fast_supported() and CLI attention profile selection did not degrade to canonical.",
    ),
    "attention_node_missing_states": (
        "crates/backend/cuda/src/resident/attention_mma/workspace.rs::node_eligible",
        "Inspect why attention node lacks KV states or lift node.states restriction.",
    ),
    "attention_geometry_or_arch_unsupported": (
        "crates/backend/cuda/src/resident/attention_mma/catalog.rs::supported",
        "Check head_dim (64/128/256), lane multiple (64), and FlashInfer prefill arch gate.",
    ),
    "missing_fp8_activation_quant": (
        "crates/backend/cuda/src/loading/bindings.rs::bind_activation",
        "Verify quantization_config sets dynamic token input_activations for FP8 GEMM.",
    ),
    "missing_fp4_activation_scale": (
        "crates/backend/cuda/src/loading/bindings.rs::bind_activation",
        "Check NVFP4 input_global_scale loading and sm_90 DecodedBf16 fallback behavior.",
    ),
    "chunked_recurrent_disabled": (
        "crates/backend/cuda/src/loading/mod.rs & "
        "crates/backend/cuda/src/resident/recurrent_prefill/budget.rs",
        "Verify chunked_recurrent eligibility for the loaded precision and GDN geometry.",
    ),
    "moe_chunked_recurrent_disabled": (
        "crates/backend/cuda/src/resident/recurrent_prefill/budget.rs::enabled",
        "MoE disables chunked GDN WY prefill and runs per-row delta; "
        "re-enable after parity checks.",
    ),
    "single_head_attention_fallback": (
        "crates/backend/metal/src/executor/dispatch_policy.rs & "
        "crates/backend/metal/src/kernels/attention.metal",
        "GQA attention fell back to per-head attention_scalar; check head_dim and Q/KV ratio.",
    ),
}

LAUNCH_BOUND_US = 15.0
NEAR_ROOFLINE_PCT = 65.0
LOW_UTIL_PCT = 30.0
MATERIAL_SHARE_PCT = 5.0
GLUE_SHARE_WARN_PCT = 15.0
FILLER_TEXT = "The quick brown fox jumps over the lazy dog. "

COMPUTE_ANCHOR_OPS = frozenset({"linear", "projection", "expert_linear", "attention", "delta"})
GLUE_OPS = frozenset(
    {
        "norm",
        "gated_norm",
        "unit_norm",
        "rope",
        "unary",
        "binary",
        "residual",
        "multiply",
        "silu",
        "sigmoid",
        "scale",
        "split",
        "gated_product",
        "softcap",
        "moe_route",
        "moe_combine",
    }
)


class ReadinessPolicy(NamedTuple):
    """Declarative roofline grading thresholds for one execution regime."""

    regime: str
    metric: str
    s_pct: float
    a_pct: float
    b_pct: float
    alt_bw_s: float | None = None
    alt_bw_a: float | None = None
    alt_bw_b: float | None = None

    def grade(self, row: dict) -> tuple[str, float, float]:
        """Return (grade, achieved_pct, target_a_pct) for `row`."""
        primary = float(row.get(self.metric, 0.0))
        bw = float(row.get("bw_util_pct", 0.0))
        best = primary
        if self.alt_bw_a is not None and bw > 0.0:
            # A compute-anchor op can still saturate bandwidth on low-AI shapes.
            if bw >= (self.alt_bw_s or 100.0):
                return ("S", bw, self.a_pct)
            if bw >= self.alt_bw_a:
                return ("A", bw, self.a_pct)
            if bw >= (self.alt_bw_b or 0.0) and primary < self.b_pct:
                return ("B", bw, self.a_pct)
            best = max(primary, bw if self.metric == "bw_util_pct" else primary)
        if best >= self.s_pct:
            return ("S", best, self.a_pct)
        if best >= self.a_pct:
            return ("A", best, self.a_pct)
        if best >= self.b_pct:
            return ("B", best, self.a_pct)
        return ("C", best, self.a_pct)


READINESS_POLICIES: dict[str, ReadinessPolicy] = {
    "memory": ReadinessPolicy("memory", "bw_util_pct", s_pct=75.0, a_pct=60.0, b_pct=40.0),
    "compute": ReadinessPolicy(
        "compute",
        "compute_util_pct",
        s_pct=65.0,
        a_pct=50.0,
        b_pct=30.0,
        alt_bw_s=75.0,
        alt_bw_a=60.0,
        alt_bw_b=40.0,
    ),
}


def classify_bound_regime(graph: str, op_name: str, has_roofline: bool) -> str:
    """Classify an op instance as `memory`, `compute`, or `unmodeled`."""
    if not has_roofline:
        return "unmodeled"
    is_decode = graph.startswith("slot_") or "decode" in graph.lower()
    if not is_decode and op_name in COMPUTE_ANCHOR_OPS:
        return "compute"
    return "memory"


def evaluate_readiness(rows: list[dict], unprofiled_fallbacks: list[dict] | None = None) -> dict:
    """Grade every hotspot against its regime policy and compute a top-level readiness verdict."""
    grade_counts: collections.Counter[str] = collections.Counter()
    per_graph_total: collections.Counter[str] = collections.Counter()
    per_graph_glue: collections.Counter[str] = collections.Counter()
    gaps: list[dict] = []

    for row in rows:
        graph = row.get("graph", "")
        op_name = row.get("op", "")
        per_graph_total[graph] += float(row.get("total_ms", 0.0))
        if op_name in GLUE_OPS:
            per_graph_glue[graph] += float(row.get("total_ms", 0.0))

        diag = row.get("diagnosis") or {}
        regime = classify_bound_regime(graph, op_name, bool(row.get("has_roofline")))
        policy = READINESS_POLICIES.get(regime)
        target_a = policy.a_pct if policy else 0.0

        if diag.get("severity") == "P0":
            grade = "FAIL"
        elif float(row.get("share_pct", 0.0)) < MATERIAL_SHARE_PCT:
            grade = "INFO"
        elif policy is not None:
            grade, _, _ = policy.grade(row)
        elif diag.get("class") == "LOW_UTILIZATION":
            grade = "C"
        else:
            grade = "INFO"

        floor_ms = float(row.get("floor_ms_per_replay", 0.0))
        replays = max(int(row.get("replays", 1)), 1)
        if policy is not None and floor_ms > 0.0:
            target_replay_ms = floor_ms / (target_a / 100.0)
            headroom_to_target = (
                max(float(row.get("ms_per_replay", 0.0)) - target_replay_ms, 0.0) * replays
            )
        else:
            headroom_to_target = float(row.get("headroom_ms", 0.0))

        row["bound_regime"] = regime
        row["readiness_grade"] = grade
        row["target_util_pct"] = round(target_a, 1)
        row["headroom_to_target_ms"] = round(headroom_to_target, 3)
        grade_counts[grade] += 1

        if grade in ("FAIL", "C", "B"):
            gaps.append(
                {
                    "graph": graph,
                    "op": op_name,
                    "grade": grade,
                    "regime": regime,
                    "share_pct": row.get("share_pct", 0.0),
                    "headroom_to_target_ms": row["headroom_to_target_ms"],
                    "reason": "; ".join(diag.get("reasons") or []),
                }
            )

    glue_warnings = []
    for graph, total_ms in sorted(per_graph_total.items()):
        if total_ms <= 0.0:
            continue
        glue_ms = per_graph_glue.get(graph, 0.0)
        glue_pct = glue_ms / total_ms * 100.0
        if glue_pct > GLUE_SHARE_WARN_PCT:
            glue_warnings.append(
                {
                    "graph": graph,
                    "glue_share_pct": round(glue_pct, 1),
                    "glue_ms": round(glue_ms, 3),
                }
            )

    gaps.sort(key=lambda item: (-item["headroom_to_target_ms"], -item["share_pct"]))
    has_fail = grade_counts["FAIL"] > 0 or bool(unprofiled_fallbacks)
    if has_fail:
        verdict = "BLOCKED"
    elif grade_counts["C"] > 0:
        verdict = "NEEDS_OPTIMIZATION"
    elif grade_counts["B"] > 0 or bool(glue_warnings):
        verdict = "NEEDS_POLISH"
    else:
        verdict = "READY"

    return {
        "verdict": verdict,
        "material_share_pct": MATERIAL_SHARE_PCT,
        "glue_warn_threshold_pct": GLUE_SHARE_WARN_PCT,
        "grade_counts": dict(grade_counts),
        "glue_warnings": glue_warnings,
        "top_gaps": gaps[:5],
    }


def resolve_hardware(
    runtime: dict | None,
    arch_override: str | None = None,
    bw_override: float | None = None,
    bf16_override: float | None = None,
    fp8_override: float | None = None,
) -> dict:
    """Resolve hardware roofline limits from runtime inspection and CLI overrides."""
    device = (runtime or {}).get("device") or {}
    name = device.get("name") or ""
    inferred_arch = "metal" if "apple" in name.lower() else "sm_90"
    raw_arch = arch_override or device.get("architecture") or inferred_arch
    norm_override = arch_override.replace("-", " ").lower() if arch_override else ""
    profile = None
    if norm_override:
        for candidate in HARDWARE_PROFILES:
            if candidate["match_name"].lower() == norm_override:
                profile = dict(candidate)
                break
        if profile is None and len(norm_override) >= 2:
            for candidate in HARDWARE_PROFILES:
                if norm_override in candidate["match_name"].lower():
                    profile = dict(candidate)
                    break
    if profile is None:
        for candidate in HARDWARE_PROFILES:
            if (
                candidate["match_arch"] == raw_arch
                and candidate["match_name"].lower() in name.lower()
            ):
                profile = dict(candidate)
                break
    if profile is None:
        profile = dict(
            ARCH_DEFAULTS.get(
                raw_arch,
                {
                    "label": f"Unknown ({raw_arch})",
                    "sm_count": 128,
                    "bw_gbps": 2000.0,
                    "bf16_tflops": 300.0,
                    "fp8_tflops": 600.0,
                    "fp4_tflops": 0.0,
                },
            )
        )
    profile["architecture"] = profile.get("match_arch", raw_arch)
    profile["device_name"] = name or profile["label"]
    if bw_override is not None:
        profile["bw_gbps"] = float(bw_override)
    if bf16_override is not None:
        profile["bf16_tflops"] = float(bf16_override)
    if fp8_override is not None:
        profile["fp8_tflops"] = float(fp8_override)
    return profile


def extract_model_geometry(config: dict | None) -> dict:
    """Extract layer counts, dimensions, MoE factors, and weight bytes per element."""
    if not config:
        return {}
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    hidden = int(text.get("hidden_size", 0) or 0)
    layers = int(text.get("num_hidden_layers", 0) or 0)
    heads = int(text.get("num_attention_heads", 0) or 0)
    kv_heads = int(text.get("num_key_value_heads", heads) or heads or 0)
    head_dim = int(text.get("head_dim", hidden // heads if hidden and heads else 128) or 128)
    intermediate = int(text.get("intermediate_size", 0) or 0)
    moe_intermediate = int(text.get("moe_intermediate_size", intermediate) or intermediate or 0)
    num_experts = int(text.get("num_experts", 0) or 0)
    active_experts = int(text.get("num_experts_per_tok", 0) or 0)
    vocab = int(text.get("vocab_size", 0) or 0)

    quant = config.get("quantization_config") or {}
    method = str(quant.get("quant_method", "")).lower()
    dtype_str = str(text.get("torch_dtype") or text.get("dtype") or "bfloat16").lower()
    weight_bytes = 2.0
    precision = "bf16"
    if method == "fp8":
        weight_bytes = 1.0
        precision = "fp8-block"
    elif method == "modelopt":
        weight_bytes = 0.5625
        precision = "nvfp4"
    elif method == "compressed-tensors":
        groups = (quant.get("config_groups") or {}).values()
        bits = [g.get("weights", {}).get("num_bits") for g in groups if isinstance(g, dict)]
        if 4 in bits:
            weight_bytes = 0.5625
            precision = "nvfp4"
        elif 8 in bits:
            weight_bytes = 1.0
            precision = "fp8-channel"
    elif "float32" in dtype_str:
        weight_bytes = 4.0
        precision = "f32"
    elif "bfloat16" in dtype_str:
        weight_bytes = 2.0
        precision = "bf16"
    elif "float16" in dtype_str:
        weight_bytes = 2.0
        precision = "f16"

    layer_types = text.get("layer_types") or []
    full_attn_layers = (
        sum(1 for item in layer_types if item == "full_attention") if layer_types else layers
    )
    gdn_layers = sum(1 for item in layer_types if item == "linear_attention") if layer_types else 0
    gdn_kh = int(text.get("linear_num_key_heads", 0) or 0)
    gdn_vh = int(text.get("linear_num_value_heads", 0) or 0)
    gdn_dim = int(text.get("linear_key_head_dim", 128) or 128)

    return {
        "hidden": hidden,
        "layers": layers,
        "full_attn_layers": max(full_attn_layers, 1) if layers else 0,
        "gdn_layers": gdn_layers,
        "gdn_key_heads": gdn_kh,
        "gdn_value_heads": gdn_vh,
        "gdn_dim": gdn_dim,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate": intermediate,
        "moe_intermediate": moe_intermediate,
        "num_experts": num_experts,
        "active_experts": active_experts,
        "vocab": vocab,
        "weight_bytes": weight_bytes,
        "precision": precision,
        "model_type": str(text.get("model_type") or config.get("model_type") or "unknown"),
    }


def estimate_op_work(
    op_name: str, geom: dict, tokens_per_replay: float, graph_name: str = ""
) -> tuple[float, float]:
    """Return estimated (bytes_moved, flops) per replay for `op_name` when geometry is known."""
    hidden = geom.get("hidden", 0)
    layers = max(geom.get("layers", 1), 1)
    if not hidden:
        return (0.0, 0.0)
    w_bytes = geom.get("weight_bytes", 2.0)
    t = max(tokens_per_replay, 1.0)
    heads = max(geom.get("heads", 1), 1)
    kv_heads = max(geom.get("kv_heads", 1), 1)
    head_dim = max(geom.get("head_dim", 128), 1)
    inter = geom.get("intermediate", hidden * 3)
    moe_inter = geom.get("moe_intermediate", inter)
    active = geom.get("active_experts", 0)
    experts = geom.get("num_experts", 0)
    attn_layers = max(geom.get("full_attn_layers", layers), 1)
    gdn_layers = max(geom.get("gdn_layers", 0), 0)

    vocab = max(geom.get("vocab", 0), 0)
    if op_name in ("linear", "projection"):
        # QKV + O (+ dense MLP when non-MoE) + LM head (+ active experts for timeline projection).
        q_dim = heads * head_dim
        kv_dim = kv_heads * head_dim
        attn_params = attn_layers * hidden * (2 * q_dim + 2 * kv_dim)
        gdn_params = (
            gdn_layers
            * hidden
            * (
                2 * max(geom.get("gdn_key_heads", 16), 1) * geom.get("gdn_dim", 128)
                + 2 * max(geom.get("gdn_value_heads", 32), 1) * geom.get("gdn_dim", 128)
            )
        )
        mlp_params = 0 if experts > 0 else layers * 3 * hidden * inter
        linear_params = attn_params + gdn_params + mlp_params
        lm_head_params = vocab * hidden
        total_params = linear_params + lm_head_params
        total_bytes = total_params * w_bytes
        total_flops = 2.0 * t * linear_params + 2.0 * lm_head_params
        if op_name == "projection" and active > 0:
            eff_experts = min(max(experts, 1), max(active * t, active))
            total_bytes += layers * eff_experts * 3 * hidden * moe_inter * w_bytes
            total_flops += layers * 2.0 * t * active * 3 * hidden * moe_inter
        return (total_bytes, total_flops)
    if op_name == "expert_linear" and active > 0:
        # 3 projections (gate, up, down) per active expert, amortized across unique experts touched.
        eff_experts = min(max(experts, 1), max(active * t, active))
        params_read = layers * eff_experts * 3 * hidden * moe_inter
        flops = layers * 2.0 * t * active * 3 * hidden * moe_inter
        return (params_read * w_bytes, flops)
    if op_name == "attention":
        # Approximate KV read for active prompt/decode span + Q/O traffic.
        ctx = max(t, 256.0) if graph_name.startswith("slot_") else max(t, 64.0)
        kv_bytes = attn_layers * 2.0 * ctx * kv_heads * head_dim * 2.0
        flops = attn_layers * 4.0 * t * ctx * heads * head_dim
        return (kv_bytes, flops)
    if op_name in ("delta", "recurrence") and gdn_layers > 0:
        vh = max(geom.get("gdn_value_heads", 32), 1)
        kh = max(geom.get("gdn_key_heads", 16), 1)
        dim = max(geom.get("gdn_dim", 128), 1)
        state_elems = gdn_layers * vh * dim * dim
        qkv_elems = gdn_layers * t * (2 * kh + vh) * dim
        # Read+write F32/BF16 recurrent state (~4B average across state read+write) + QKV.
        return ((state_elems * 4.0 * 2.0) + qkv_elems * 4.0, gdn_layers * t * 4.0 * vh * dim * dim)
    return (0.0, 0.0)


def parse_server_log(log_text: str) -> dict:
    """Summarize tuning hits, fallbacks, budget exhaustion, and load warnings from server log."""
    hits: collections.Counter[str] = collections.Counter()
    misses: collections.Counter[str] = collections.Counter()
    measured_count = 0
    warnings: list[str] = []

    for raw in ANSI_RE.sub("", log_text).splitlines():
        tuning_match = TUNING_RE.search(raw)
        if tuning_match:
            msg = tuning_match.group(1).strip()
            if HIT_RE.search(raw):
                hits[msg] += 1
            if MEASURED_RE.search(raw):
                measured_count += 1
            if BAD_TUNING_RE.search(raw):
                misses[msg] += 1
                warnings.append(raw.strip())
        elif "conservative fallback" in raw.lower() or "budget exhausted" in raw.lower():
            warnings.append(raw.strip())

    return {
        "tuning_hits": dict(hits),
        "tuning_misses": dict(misses),
        "measured_events": measured_count,
        "warnings": warnings[:50],
    }


def aggregate_events_jsonl(lines: list[str]) -> dict:
    """Aggregate INFER_CUDA_PREFILL_PROFILE JSONL lines by (graph, op)."""
    graphs = {}
    for line in lines:
        text = line.strip()
        if not text:
            continue
        event = json.loads(text)
        gname = str(event.get("graph", "unknown"))
        entry = graphs.setdefault(
            gname,
            {
                "replays": 0,
                "total_ms": 0.0,
                "tokens_sum": 0.0,
                "ops": collections.Counter(),
                "op_launches": collections.Counter(),
            },
        )
        entry["replays"] += 1
        entry["total_ms"] += float(event.get("total_ms", 0.0))
        entry["tokens_sum"] += float(event.get("tokens", 1) or 1)
        for op_name, ms in (event.get("by_op") or {}).items():
            entry["ops"][op_name] += float(ms)
        for seg in event.get("segments") or []:
            if isinstance(seg, list) and len(seg) >= 2:
                entry["op_launches"][str(seg[1])] += 1
    return graphs


def aggregate_timelines(timelines: dict | None) -> dict:
    """Aggregate `/native/v1/device/timelines` node segments into graph/op/variant stats."""
    if not timelines:
        return {}
    variants = timelines.get("variants") or []
    records = timelines.get("records") or []
    buckets = {}
    for record in records:
        sample = record.get("sample") or {}
        rows = float(sample.get("rows", 1) or 1)
        segments = sample.get("segments") or []
        if not segments:
            continue
        seen_graphs = set()
        for seg in segments:
            gname = str(seg.get("graph", "target"))
            phase = str(seg.get("phase", "other"))
            op = str(seg.get("op", "other")).lower()
            v_idx = seg.get("variant")
            v_name = (
                variants[v_idx]
                if isinstance(v_idx, int) and 0 <= v_idx < len(variants)
                else "unspecified"
            )
            dur_ms = float(seg.get("duration_ns", 0)) / 1e6
            key = (f"{phase}:{gname}", op, v_name)
            item = buckets.setdefault(
                key,
                {
                    "graph": f"{phase}:{gname}",
                    "op": op,
                    "variant": v_name,
                    "total_ms": 0.0,
                    "launches": 0,
                    "rows_sum": 0.0,
                    "samples": 0,
                },
            )
            item["total_ms"] += dur_ms
            item["launches"] += 1
            if (record.get("step"), gname) not in seen_graphs:
                item["samples"] += 1
                item["rows_sum"] += rows
                seen_graphs.add((record.get("step"), gname))
    return buckets


def _match_audit_entries(
    audit_entries: list[dict], op_name: str, graph_name: str = ""
) -> list[dict]:
    normalized = op_name.lower()
    op_matches = [
        entry
        for entry in audit_entries
        if entry.get("op", "").lower() == normalized
        or (
            normalized == "projection"
            and entry.get("op", "").lower() in ("linear", "expert_linear")
        )
    ]
    if not graph_name:
        return op_matches
    want_suffix = ":decode" if graph_name.startswith("slot_") else ":prefill"
    phase_matches = [
        entry for entry in op_matches if str(entry.get("graph", "")).endswith(want_suffix)
    ]
    if phase_matches:
        return phase_matches
    # Fall back cleanly when reading legacy unsuffixed ("target" / "draft") runtime audits.
    legacy = [entry for entry in op_matches if ":" not in str(entry.get("graph", ""))]
    return legacy or op_matches


def _repro_command(op_name: str, format_name: str, arch: str) -> str:
    if arch == "metal":
        return "python3 tools/bench/precision-probe.py check-metal --fail-on-p0 && make test-metal"
    fmt = format_name or "bf16"
    preset = "qwen3-moe-real" if "expert" in op_name else "qwen3-dense-real"
    if fmt in ("bf16", "f16", "f32", "fp8-channel", "fp8-block"):
        return (
            f"python3 tools/bench/precision-probe.py suite --binary target/release/infer "
            f"--preset {preset} --precisions {fmt} --work /tmp/probe-{fmt}"
        )
    if arch == "sm_90":
        return (
            "python3 tools/bench/precision-probe.py check-ptxas --arch sm_90 "
            "crates/backend/cuda-kernels/kernels/expert-ops/expert_ops.cu"
        )
    return "make test-cuda-hosted"


def classify_hotspot(
    row: dict,
    audit_matches: list[dict],
    log_summary: dict,
    hw: dict,
    vendor_libs: list[dict],
) -> dict:
    """Assign a deterministic 5-class diagnosis and concrete action to one hotspot row."""
    op_name = row["op"]
    arch = hw["architecture"]
    bw_util = row["bw_util_pct"]
    compute_util = row["compute_util_pct"]
    us_per_launch = row["us_per_launch"]

    missing_libs = [lib["name"] for lib in vendor_libs if not lib.get("available", True)]
    is_slot_step = row.get("graph", "").startswith("slot_")
    fallback_entries = [
        entry
        for entry in audit_matches
        if entry.get("fallback")
        and not (
            is_slot_step
            and entry.get("op") == "delta"
            and "chunked_recurrent" in (entry.get("reason") or "")
        )
    ]

    if fallback_entries:
        reasons = sorted({entry.get("reason") or "fallback" for entry in fallback_entries})
        primary_reason = reasons[0]
        pointer, action = FALLBACK_POINTERS.get(
            primary_reason,
            ("crates/backend/cuda/src/resident/", f"Inspect fallback reason `{primary_reason}`."),
        )
        cls = (
            "ARCH_GATED"
            if "arch" in primary_reason or "sm_120" in primary_reason
            else "BINDING_FALLBACK"
        )
        severity = "P1" if cls == "ARCH_GATED" else "P0"
        fmt = fallback_entries[0].get("format", "unknown")
        return {
            "class": cls,
            "severity": severity,
            "reasons": reasons,
            "source_pointer": pointer,
            "action": action,
            "repro_5090": _repro_command(op_name, fmt, arch),
        }

    variant = row.get("variant", "")
    if any(token in variant for token in ("fallback", "canonical", "per_row", "unquantized")):
        return {
            "class": "BINDING_FALLBACK",
            "severity": "P0",
            "reasons": [f"timeline_variant:{variant}"],
            "source_pointer": "crates/backend/cuda/src/resident/",
            "action": f"Device timeline recorded slow/fallback variant `{variant}`.",
            "repro_5090": _repro_command(op_name, "bf16", arch),
        }

    if missing_libs and op_name in ("linear", "projection"):
        libs_str = ", ".join(missing_libs)
        return {
            "class": "BINDING_FALLBACK",
            "severity": "P0",
            "reasons": [f"missing_vendor_library:{','.join(missing_libs)}"],
            "source_pointer": "crates/backend/cuda/src/device/{cublaslt,vendor_fp8}.rs",
            "action": f"Load missing vendor libraries ({libs_str}) to restore Tensor Core GEMMs.",
            "repro_5090": _repro_command(op_name, "fp8-channel", arch),
        }

    if log_summary.get("tuning_misses"):
        return {
            "class": "TUNING_MISS",
            "severity": "P0",
            "reasons": sorted(log_summary["tuning_misses"].keys())[:4],
            "source_pointer": "crates/backend/cuda/src/tuning/",
            "action": "Autotune reported fallback/budget exhaustion; inspect tuning table.",
            "repro_5090": "INFER_CUDA_TUNING_TABLE=/tmp/clean-tuning.json target/release/infer ...",
        }

    max_util = max(bw_util, compute_util)
    if max_util >= NEAR_ROOFLINE_PCT:
        return {
            "class": "NEAR_ROOFLINE",
            "severity": "OK",
            "reasons": [f"utilization={max_util:.1f}%"],
            "source_pointer": "-",
            "action": "Near hardware roofline; no immediate kernel change needed.",
            "repro_5090": "-",
        }

    if row["has_roofline"] and max_util < LOW_UTIL_PCT:
        if us_per_launch > 0.0 and us_per_launch < LAUNCH_BOUND_US:
            sub = f"launch_bound ({us_per_launch:.1f} us/launch)"
            action = "Kernel is launch-overhead bound; batch or fuse adjacent nodes/projections."
        else:
            sub = f"occupancy_or_tile_bound (bw={bw_util:.1f}%, compute={compute_util:.1f}%)"
            action = (
                "Kernel took fast binding but under-utilizes GPU; "
                "check grid blocks vs SMs, tile size, and smem/register spills."
            )
        fmt = audit_matches[0].get("format", "bf16") if audit_matches else "bf16"
        return {
            "class": "LOW_UTILIZATION",
            "severity": "P1",
            "reasons": [sub],
            "source_pointer": (
                "crates/backend/metal/src/executor/ & crates/backend/metal/src/kernels/"
                if arch == "metal"
                else "crates/backend/cuda/src/tuning/ & crates/backend/cuda-kernels/kernels/"
            ),
            "action": action,
            "repro_5090": _repro_command(op_name, fmt, arch),
        }

    unmodeled_low = not row["has_roofline"] and row["share_pct"] >= 20.0
    default_ptr = (
        "crates/backend/metal/src/executor/"
        if arch == "metal"
        else "crates/backend/cuda/src/resident/"
    )
    return {
        "class": "LOW_UTILIZATION" if unmodeled_low else "NEAR_ROOFLINE",
        "severity": "P2" if unmodeled_low else "OK",
        "reasons": [
            "unmodeled_roofline" if not row["has_roofline"] else f"utilization={max_util:.1f}%"
        ],
        "source_pointer": default_ptr,
        "action": "Provide config.json for exact roofline headroom or profile kernel grid/tiles.",
        "repro_5090": _repro_command(op_name, "bf16", arch),
    }


def analyze_artifacts(
    *,
    events_lines: list[str] | None = None,
    timelines: dict | None = None,
    runtime: dict | None = None,
    log_text: str = "",
    config: dict | None = None,
    arch_override: str | None = None,
    bw_override: float | None = None,
    bf16_override: float | None = None,
    fp8_override: float | None = None,
    probe_timing: dict | None = None,
) -> dict:
    """Produce a structured diagnosis report from collected artifacts."""
    hw = resolve_hardware(runtime, arch_override, bw_override, bf16_override, fp8_override)
    geom = extract_model_geometry(config)
    log_summary = parse_server_log(log_text)
    exec_profile = ((runtime or {}).get("execution_profile")) or {}
    audit_entries = exec_profile.get("kernel_dispatches") or []
    vendor_libs = exec_profile.get("vendor_libraries") or []

    rows: list[dict] = []
    if events_lines:
        graphs = aggregate_events_jsonl(events_lines)
        total_all_ms = sum(g["total_ms"] for g in graphs.values()) or 1e-9
        for gname, g in graphs.items():
            replays = max(g["replays"], 1)
            avg_tokens = g["tokens_sum"] / replays
            for op_name, op_ms in g["ops"].items():
                launches = max(g["op_launches"].get(op_name, 0), replays)
                ms_per_replay = op_ms / replays
                us_per_launch = (op_ms * 1000.0) / launches
                bytes_moved, flops = estimate_op_work(op_name, geom, avg_tokens, gname)
                rows.append(
                    _build_hotspot_row(
                        graph=gname,
                        op_name=op_name,
                        variant="see_dispatch_audit",
                        total_ms=op_ms,
                        share_pct=op_ms / total_all_ms * 100.0,
                        replays=replays,
                        launches=launches,
                        ms_per_replay=ms_per_replay,
                        us_per_launch=us_per_launch,
                        bytes_moved=bytes_moved,
                        flops=flops,
                        hw=hw,
                        geom=geom,
                        audit_entries=audit_entries,
                        log_summary=log_summary,
                        vendor_libs=vendor_libs,
                    )
                )
    elif timelines:
        buckets = aggregate_timelines(timelines)
        total_all_ms = sum(b["total_ms"] for b in buckets.values()) or 1e-9
        for b in buckets.values():
            samples = max(b["samples"], 1)
            avg_rows = b["rows_sum"] / samples
            bytes_moved, flops = estimate_op_work(b["op"], geom, avg_rows, b["graph"])
            rows.append(
                _build_hotspot_row(
                    graph=b["graph"],
                    op_name=b["op"],
                    variant=b["variant"],
                    total_ms=b["total_ms"],
                    share_pct=b["total_ms"] / total_all_ms * 100.0,
                    replays=samples,
                    launches=b["launches"],
                    ms_per_replay=b["total_ms"] / samples,
                    us_per_launch=(b["total_ms"] * 1000.0) / max(b["launches"], 1),
                    bytes_moved=bytes_moved,
                    flops=flops,
                    hw=hw,
                    geom=geom,
                    audit_entries=audit_entries,
                    log_summary=log_summary,
                    vendor_libs=vendor_libs,
                )
            )

    # Sort primarily by headroom_ms descending so biggest actionable wins come first.
    rows.sort(key=lambda item: (-item["headroom_ms"], -item["total_ms"]))

    # Also surface fallback audit entries even if no timing profile was captured.
    unprofiled_fallbacks = []
    if not rows:
        for entry in audit_entries:
            if entry.get("fallback"):
                reason = entry.get("reason") or "fallback"
                pointer, action = FALLBACK_POINTERS.get(
                    reason, ("crates/backend/cuda/src/resident/", f"Fix `{reason}`.")
                )
                unprofiled_fallbacks.append(
                    {
                        "graph": entry.get("graph", "target"),
                        "op": entry.get("op", "unknown"),
                        "format": entry.get("format", ""),
                        "variant": entry.get("variant", ""),
                        "count": entry.get("count", 0),
                        "class": "BINDING_FALLBACK",
                        "severity": "P0",
                        "reasons": [reason],
                        "source_pointer": pointer,
                        "action": action,
                        "repro_5090": _repro_command(
                            entry.get("op", ""), entry.get("format", "bf16"), hw["architecture"]
                        ),
                    }
                )

    readiness = evaluate_readiness(rows, unprofiled_fallbacks)

    compile_report = exec_profile.get("compile_report")

    return {
        "hardware": hw,
        "model": geom,
        "attention_profile": exec_profile.get("attention_profile", ""),
        "vendor_libraries": vendor_libs,
        "compile_report": compile_report,
        "kernel_dispatches": audit_entries,
        "probe_timing": probe_timing or {},
        "log_summary": log_summary,
        "readiness": readiness,
        "hotspots": rows,
        "unprofiled_fallbacks": unprofiled_fallbacks,
    }


def _build_hotspot_row(
    *,
    graph: str,
    op_name: str,
    variant: str,
    total_ms: float,
    share_pct: float,
    replays: int,
    launches: int,
    ms_per_replay: float,
    us_per_launch: float,
    bytes_moved: float,
    flops: float,
    hw: dict,
    geom: dict,
    audit_entries: list[dict],
    log_summary: dict,
    vendor_libs: list[dict],
) -> dict:
    has_roofline = bytes_moved > 0.0 and ms_per_replay > 0.0
    precision = geom.get("precision", "bf16")
    peak_tflops = (
        hw["fp8_tflops"] if "fp8" in precision and hw["fp8_tflops"] > 0 else hw["bf16_tflops"]
    )
    if "fp4" in precision and hw["fp4_tflops"] > 0:
        peak_tflops = hw["fp4_tflops"]

    bw_floor_ms = (bytes_moved / (hw["bw_gbps"] * 1e6)) if bytes_moved > 0 else 0.0
    compute_floor_ms = (flops / (peak_tflops * 1e9)) if flops > 0 and peak_tflops > 0 else 0.0
    floor_ms = max(bw_floor_ms, compute_floor_ms)
    headroom_ms = max(ms_per_replay - floor_ms, 0.0) * replays if has_roofline else total_ms * 0.1
    achieved_gbps = (bytes_moved / (ms_per_replay * 1e6)) if has_roofline else 0.0
    achieved_tflops = (flops / (ms_per_replay * 1e9)) if has_roofline else 0.0
    bw_util_pct = (achieved_gbps / hw["bw_gbps"] * 100.0) if has_roofline else 0.0
    compute_util_pct = (
        (achieved_tflops / peak_tflops * 100.0) if has_roofline and peak_tflops > 0 else 0.0
    )

    matches = _match_audit_entries(audit_entries, op_name, graph)
    resolved_variant = variant
    if resolved_variant == "see_dispatch_audit" and matches:
        resolved_variant = ", ".join(sorted({m.get("variant", "?") for m in matches}))

    row = {
        "graph": graph,
        "op": op_name,
        "variant": resolved_variant,
        "total_ms": round(total_ms, 3),
        "share_pct": round(share_pct, 1),
        "replays": replays,
        "launches": launches,
        "ms_per_replay": round(ms_per_replay, 3),
        "us_per_launch": round(us_per_launch, 2),
        "has_roofline": has_roofline,
        "floor_ms_per_replay": round(floor_ms, 3),
        "headroom_ms": round(headroom_ms, 3),
        "achieved_gbps": round(achieved_gbps, 1),
        "bw_util_pct": round(bw_util_pct, 1),
        "achieved_tflops": round(achieved_tflops, 2),
        "compute_util_pct": round(compute_util_pct, 1),
    }
    row["diagnosis"] = classify_hotspot(row, matches, log_summary, hw, vendor_libs)
    return row


def render_markdown(report: dict) -> str:
    """Render human- and agent-readable Markdown diagnosis report."""
    hw = report["hardware"]
    model = report["model"]
    lines = [
        "# Kernel Diagnosis Report",
        "",
        f"- **Device**: {hw['device_name']} (`{hw['architecture']}`, {hw['sm_count']} SMs, "
        f"{hw['bw_gbps']:.0f} GB/s, {hw['bf16_tflops']:.0f} BF16 / "
        f"{hw['fp8_tflops']:.0f} FP8 TFLOPS)",
        f"- **Model**: `{model.get('model_type', 'unknown')}` "
        f"precision=`{model.get('precision', '?')}` "
        f"layers={model.get('layers', '?')} hidden={model.get('hidden', '?')} "
        f"experts={model.get('num_experts', 0)}/{model.get('active_experts', 0)}",
        f"- **Attention profile**: `{report.get('attention_profile') or 'unknown'}`",
    ]
    if report["vendor_libraries"]:
        libs = ", ".join(
            f"{lib['name']}={'ok' if lib['available'] else 'MISSING'}"
            for lib in report["vendor_libraries"]
        )
        lines.append(f"- **Vendor libraries**: {libs}")
    timing = report.get("probe_timing") or {}
    if timing:
        lines.append(
            "- **Profiled probe timing** (overhead-perturbed, diagnostic only): "
            f"main={timing.get('main_wall_ms', 0.0):.1f} ms "
            f"(~{timing.get('main_ms_per_tok', 0.0):.2f} ms/tok), "
            f"batch={timing.get('batch_wall_ms', 0.0):.1f} ms"
        )

    readiness = report.get("readiness")
    if readiness:
        counts = ", ".join(f"{k}={v}" for k, v in sorted(readiness.get("grade_counts", {}).items()))
        verdict = readiness.get("verdict", "UNKNOWN")
        threshold_pct = readiness.get("glue_warn_threshold_pct", GLUE_SHARE_WARN_PCT)
        lines.extend(
            [
                "",
                "## Readiness Scorecard",
                "",
                f"- **Verdict**: `{verdict}` ({counts or 'no hotspots'})",
            ]
        )
        lines.extend(
            f"- **Glue overhead warning**: `{gw['graph']}` non-anchor glue ops consume "
            f"**{gw['glue_share_pct']:.1f}%** ({gw['glue_ms']:.2f} ms > "
            f"{threshold_pct:.0f}% threshold)"
            for gw in readiness.get("glue_warnings", [])
        )
        lines.extend(
            f"- **Gap [{gap['grade']}]** `{gap['graph']} {gap['op']}` ({gap['regime']}, "
            f"share={gap['share_pct']:.1f}%, gap-to-A={gap['headroom_to_target_ms']:.2f} ms): "
            f"{gap['reason']}"
            for gap in readiness.get("top_gaps", [])
        )

    compile_report = report.get("compile_report")
    if compile_report:
        precision = (compile_report.get("precision") or {}).get("compute", "?")
        total_nodes = compile_report.get("total_nodes", 0)
        planned_steps = compile_report.get("planned_steps", 0)
        fused_regions = compile_report.get("fused_regions", 0)
        absorbed_nodes = compile_report.get("absorbed_nodes", 0)
        track_a = compile_report.get("track_a_steps", 0)
        track_b = compile_report.get("track_b_steps", 0)
        fallback = compile_report.get("fallback_steps", 0)
        glue_pct = float(compile_report.get("glue_share_pct_tenths", 0)) / 10.0
        lines.extend(
            [
                "",
                "## Compiler Plan & Fusion Summary",
                "",
                f"- **Precision**: `{precision}` | **Nodes -> Steps**: "
                f"{total_nodes} -> {planned_steps} "
                f"({fused_regions} fused regions, {absorbed_nodes} absorbed)",
                f"- **Dispatch Tracks**: TrackA={track_a}, TrackB={track_b}, "
                f"ScalarFallback={fallback} (glue={glue_pct:.1f}%)",
            ]
        )
        regions = compile_report.get("regions") or []
        if regions:
            lines.extend(
                [
                    "",
                    "| Region Kind | Count | Absorbed Nodes | Track |",
                    "|---|---:|---:|---|",
                ]
            )
            lines.extend(
                f"| `{reg['kind']}` | {reg['count']} | {reg['absorbed_nodes']} | `{reg['track']}` |"
                for reg in regions
            )
        lines.extend(
            f"- **Compiler warning [`{warn['code']}`]**: {warn['message']}"
            for warn in compile_report.get("warnings") or []
        )

    if report["kernel_dispatches"]:
        lines.extend(
            [
                "",
                "## Kernel Dispatch Audit",
                "",
                "| Graph | Op | Format | Variant | Count | Fallback | Reason |",
                "|---|---|---|---|---:|---|---|",
            ]
        )
        lines.extend(
            f"| {entry['graph']} | {entry['op']} | {entry['format']} | `{entry['variant']}` | "
            f"{entry['count']} | {'YES' if entry['fallback'] else 'no'} | "
            f"{entry.get('reason') or '-'} |"
            for entry in report["kernel_dispatches"]
        )

    if report["hotspots"]:
        lines.extend(
            [
                "",
                "## Ranked Hotspots (by Roofline Headroom)",
                "",
                "| Class | Graph | Op | Variant | Total ms | Share | ms/replay | "
                "us/launch | BW% | Comp% | Headroom ms |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        lines.extend(
            f"| **{row['diagnosis']['severity']} {row['diagnosis']['class']}** | "
            f"{row['graph']} | {row['op']} | `{row['variant']}` | {row['total_ms']:.2f} | "
            f"{row['share_pct']:.1f}% | {row['ms_per_replay']:.3f} | "
            f"{row['us_per_launch']:.1f} | {row['bw_util_pct']:.1f}% | "
            f"{row['compute_util_pct']:.1f}% | {row['headroom_ms']:.2f} |"
            for row in report["hotspots"]
        )

        actionable = [r for r in report["hotspots"] if r["diagnosis"]["severity"] != "OK"]
        if actionable:
            lines.extend(["", "## Actionable Findings & 5090 Repro"])
            for idx, row in enumerate(actionable[:6], 1):
                diag = row["diagnosis"]
                lines.extend(
                    [
                        "",
                        f"### {idx}. [{diag['severity']}] {row['graph']} "
                        f"`{row['op']}` — {diag['class']}",
                        f"- **Reasons**: {', '.join(diag['reasons'])}",
                        f"- **Where**: `{diag['source_pointer']}`",
                        f"- **Next step**: {diag['action']}",
                        f"- **5090 local repro**: `{diag['repro_5090']}`",
                    ]
                )

    if report["unprofiled_fallbacks"]:
        lines.extend(["", "## Unprofiled Binding Fallbacks"])
        lines.extend(
            f"- **{item['severity']} {item['op']}** (`{item['format']}` -> "
            f"`{item['variant']}`, x{item['count']}): {', '.join(item['reasons'])} "
            f"| `{item['source_pointer']}`"
            for item in report["unprofiled_fallbacks"]
        )

    if report["log_summary"].get("warnings"):
        lines.extend(["", "## Tuning / Load Warnings"])
        lines.extend(f"- `{warn}`" for warn in report["log_summary"]["warnings"][:15])
    return "\n".join(lines) + "\n"


def _p0_count(report: dict) -> int:
    return sum(
        1 for row in report.get("hotspots", []) if row.get("diagnosis", {}).get("severity") == "P0"
    ) + len(report.get("unprofiled_fallbacks", []))


def compare_reports(base: dict, cand: dict) -> dict:
    """Compare baseline and candidate kernel-diagnose reports."""
    base_map = {(r["graph"], r["op"]): r for r in base.get("hotspots", [])}
    cand_map = {(r["graph"], r["op"]): r for r in cand.get("hotspots", [])}
    keys = sorted(set(base_map) | set(cand_map))
    deltas = []
    for key in keys:
        b = base_map.get(key)
        c = cand_map.get(key)
        b_ms = b["ms_per_replay"] if b else 0.0
        c_ms = c["ms_per_replay"] if c else 0.0
        speedup = (b_ms / c_ms) if b_ms > 0 and c_ms > 0 else None
        deltas.append(
            {
                "graph": key[0],
                "op": key[1],
                "base_variant": b["variant"] if b else "-",
                "cand_variant": c["variant"] if c else "-",
                "base_ms_per_replay": b_ms,
                "cand_ms_per_replay": c_ms,
                "delta_ms_per_replay": round(c_ms - b_ms, 3),
                "base_total_ms": b["total_ms"] if b else 0.0,
                "cand_total_ms": c["total_ms"] if c else 0.0,
                "speedup": round(speedup, 2) if speedup is not None else None,
                "base_class": b["diagnosis"]["class"] if b else "-",
                "cand_class": c["diagnosis"]["class"] if c else "-",
                "base_grade": b.get("readiness_grade", "-") if b else "-",
                "cand_grade": c.get("readiness_grade", "-") if c else "-",
                "base_bw_pct": b["bw_util_pct"] if b else 0.0,
                "cand_bw_pct": c["bw_util_pct"] if c else 0.0,
            }
        )
    return {
        "base_p0": _p0_count(base),
        "cand_p0": _p0_count(cand),
        "base_verdict": (base.get("readiness") or {}).get("verdict", "-"),
        "cand_verdict": (cand.get("readiness") or {}).get("verdict", "-"),
        "deltas": deltas,
    }


def render_compare_markdown(diff: dict) -> str:
    """Render comparison table between two diagnosis reports."""
    base_verdict = diff.get("base_verdict", "-")
    cand_verdict = diff.get("cand_verdict", "-")
    lines = [
        "# Kernel Diagnosis Comparison",
        "",
        f"- **P0 Fallbacks**: {diff.get('base_p0', 0)} -> {diff.get('cand_p0', 0)}",
        f"- **Readiness Verdict**: `{base_verdict}` -> `{cand_verdict}`",
        "",
        "| Graph | Op | Variant (base -> cand) | ms/replay (base -> cand) | "
        "Delta ms | Speedup | BW% (base -> cand) | Grade | Class |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for d in diff["deltas"]:
        sp = f"{d['speedup']:.2f}x" if d["speedup"] is not None else "-"
        delta = d.get("delta_ms_per_replay", d["cand_ms_per_replay"] - d["base_ms_per_replay"])
        lines.append(
            f"| {d['graph']} | {d['op']} | `{d['base_variant']}` -> `{d['cand_variant']}` | "
            f"{d['base_ms_per_replay']:.3f} -> {d['cand_ms_per_replay']:.3f} | "
            f"{delta:+.3f} | {sp} | "
            f"{d['base_bw_pct']:.1f}% -> {d['cand_bw_pct']:.1f}% | "
            f"{d.get('base_grade', '-')} -> {d.get('cand_grade', '-')} | "
            f"{d['base_class']} -> {d['cand_class']} |"
        )
    return "\n".join(lines) + "\n"


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"content-type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _wait_ready(proc: subprocess.Popen, base_url: str, timeout_s: int, log_path: Path) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
            raise RuntimeError(f"server exited with {proc.returncode}:\n{tail}")
        try:
            models = _http_json(f"{base_url}/v1/models", timeout=2.0)
            return str(models["data"][0]["id"])
        except (urllib.error.URLError, ConnectionError, TimeoutError, KeyError, IndexError):
            time.sleep(1.0)
    raise RuntimeError(f"server did not become ready within {timeout_s}s")


def _chat(base_url: str, model_id: str, prompt: str, max_tokens: int, timeout_s: float) -> dict:
    return _http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 7,
        },
        timeout=timeout_s,
    )


def _run_live(args: argparse.Namespace) -> int:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    port = args.port or _free_port()
    base_url = f"http://127.0.0.1:{port}"
    events_path = work / "prefill.events.jsonl"
    exec_path = work / "execution.jsonl"
    log_path = work / "server.log"

    cmd = [
        str(args.binary),
        "serve",
        "--package",
        str(args.package),
        "--listen",
        f"127.0.0.1:{port}",
        "--device-timing",
        "node",
        *args.extra,
    ]
    if args.safe_run and SAFE_RUN.is_file():
        cmd = [str(SAFE_RUN), "--memory-gib", str(args.memory_gib), *cmd]

    env = {k: v for k, v in os.environ.items() if not k.startswith("INFER_")}
    env["INFER_LOG"] = "info,infer::tuning=debug"
    env["INFER_CUDA_PREFILL_PROFILE"] = str(events_path)
    env["INFER_CUDA_EXECUTION_PROFILE"] = str(exec_path)

    probe_timing: dict = {}
    with log_path.open("w") as log_file:
        proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            model_id = _wait_ready(proc, base_url, args.startup_timeout, log_path)
            # Warmup + prompt prefill + single decode + concurrent decode.
            long_prompt = "Summarize: " + FILLER_TEXT * max(1, math.ceil(args.prompt_tokens / 10))
            _chat(base_url, model_id, "Warmup ping.", 8, args.request_timeout)
            t0 = time.monotonic()
            _chat(base_url, model_id, long_prompt, args.decode_tokens, args.request_timeout)
            main_ms = (time.monotonic() - t0) * 1000.0
            batch_ms = 0.0
            if args.concurrency > 1:
                t1 = time.monotonic()
                with ThreadPoolExecutor(args.concurrency) as pool:
                    list(
                        pool.map(
                            lambda i: _chat(
                                base_url,
                                model_id,
                                f"Batch {i}: " + FILLER_TEXT * 4,
                                max(16, args.decode_tokens // 2),
                                args.request_timeout,
                            ),
                            range(args.concurrency),
                        )
                    )
                batch_ms = (time.monotonic() - t1) * 1000.0
            probe_timing = {
                "main_wall_ms": round(main_ms, 2),
                "main_ms_per_tok": round(main_ms / max(args.decode_tokens, 1), 2),
                "batch_wall_ms": round(batch_ms, 2),
                "decode_tokens": args.decode_tokens,
                "concurrency": args.concurrency,
            }
            runtime = _http_json(f"{base_url}/native/v1/runtime", timeout=10.0)
            timelines = _http_json(
                f"{base_url}/native/v1/device/timelines?after=0&limit=64", timeout=10.0
            )
            diagnostics = _http_json(f"{base_url}/native/v1/diagnostics", timeout=10.0)
            observability = _http_json(f"{base_url}/native/v1/observability", timeout=10.0)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)

    (work / "runtime.json").write_text(json.dumps(runtime, indent=2))
    (work / "timelines.json").write_text(json.dumps(timelines, indent=2))
    (work / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    (work / "observability.json").write_text(json.dumps(observability, indent=2))

    cfg_path = Path(args.package) / "config.json"
    config = json.loads(cfg_path.read_text()) if cfg_path.is_file() else None
    if config is not None:
        (work / "model_config.json").write_text(json.dumps(config, indent=2))
    report = analyze_artifacts(
        events_lines=events_path.read_text().splitlines() if events_path.is_file() else None,
        timelines=timelines,
        runtime=runtime,
        log_text=log_path.read_text(errors="replace"),
        config=config,
        arch_override=args.arch,
        bw_override=args.hw_bw_gbps,
        bf16_override=args.hw_bf16_tflops,
        fp8_override=args.hw_fp8_tflops,
        probe_timing=probe_timing,
    )
    return _emit_outputs(report, work, args.compare, args.fail_on_fallback)


def _run_analyze(args: argparse.Namespace) -> int:
    work = Path(args.work) if args.work else None
    out_dir = Path(args.out or args.work or ".")
    out_dir.mkdir(parents=True, exist_ok=True)

    events_path = (
        Path(args.events) if args.events else (work / "prefill.events.jsonl" if work else None)
    )
    timelines_path = (
        Path(args.timelines) if args.timelines else (work / "timelines.json" if work else None)
    )
    runtime_path = Path(args.runtime) if args.runtime else (work / "runtime.json" if work else None)
    log_path = Path(args.log) if args.log else (work / "server.log" if work else None)
    cfg_path = Path(args.config) if args.config else None
    if cfg_path is None and work is not None:
        saved = work / "model_config.json"
        cfg_path = saved if saved.is_file() else work / "config.json"

    report = analyze_artifacts(
        events_lines=(
            events_path.read_text().splitlines() if events_path and events_path.is_file() else None
        ),
        timelines=(
            json.loads(timelines_path.read_text())
            if timelines_path and timelines_path.is_file()
            else None
        ),
        runtime=(
            json.loads(runtime_path.read_text())
            if runtime_path and runtime_path.is_file()
            else None
        ),
        log_text=log_path.read_text(errors="replace") if log_path and log_path.is_file() else "",
        config=json.loads(cfg_path.read_text()) if cfg_path and cfg_path.is_file() else None,
        arch_override=args.arch,
        bw_override=args.hw_bw_gbps,
        bf16_override=args.hw_bf16_tflops,
        fp8_override=args.hw_fp8_tflops,
    )
    return _emit_outputs(report, out_dir, args.compare, args.fail_on_fallback)


def _emit_outputs(
    report: dict, out_dir: Path, compare_path: str | None, fail_on_fallback: bool
) -> int:
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    md = render_markdown(report)
    if compare_path:
        base = json.loads(Path(compare_path).read_text())
        diff = compare_reports(base, report)
        (out_dir / "compare.json").write_text(json.dumps(diff, indent=2))
        md = md + "\n" + render_compare_markdown(diff)
    (out_dir / "report.md").write_text(md)
    print(md, end="")
    if fail_on_fallback:
        has_p0 = any(
            row["diagnosis"]["severity"] == "P0" for row in report.get("hotspots", [])
        ) or bool(report.get("unprofiled_fallbacks"))
        if has_p0:
            return 2
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    base = json.loads(Path(args.baseline).read_text())
    cand = json.loads(Path(args.candidate).read_text())
    diff = compare_reports(base, cand)
    md = render_compare_markdown(diff)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "compare.json").write_text(json.dumps(diff, indent=2))
        (out / "compare.md").write_text(md)
    print(md, end="")
    return 0


def _add_hw_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--arch", help="Override target architecture, e.g. sm_90 or sm_120")
    parser.add_argument("--hw-bw-gbps", type=float, help="Override memory bandwidth (GB/s)")
    parser.add_argument("--hw-bf16-tflops", type=float, help="Override BF16 peak TFLOPS")
    parser.add_argument("--hw-fp8-tflops", type=float, help="Override FP8 peak TFLOPS")
    parser.add_argument("--compare", help="Optional baseline report.json for regression diff")
    parser.add_argument(
        "--fail-on-fallback",
        action="store_true",
        help="Exit non-zero when any P0 binding/tuning fallback is found",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Serve a checkpoint with node timing and diagnose kernels")
    run_p.add_argument("--binary", required=True, help="Path to infer binary")
    run_p.add_argument("--package", required=True, help="Path to model package directory")
    run_p.add_argument("--work", required=True, help="Output directory for raw data and reports")
    run_p.add_argument("--port", type=int, default=0, help="Listen port (0 chooses a free port)")
    run_p.add_argument("--prompt-tokens", type=int, default=256, help="Approx probe prompt length")
    run_p.add_argument("--decode-tokens", type=int, default=48, help="Decode probe token count")
    run_p.add_argument("--concurrency", type=int, default=4, help="Concurrent decode probe lanes")
    run_p.add_argument("--startup-timeout", type=int, default=900, help="Server load timeout (s)")
    run_p.add_argument("--request-timeout", type=float, default=180.0, help="Probe timeout (s)")
    run_p.add_argument("--safe-run", action="store_true", help="Wrap server inside safe-run.sh")
    run_p.add_argument("--memory-gib", type=int, default=48, help="safe-run host memory cap (GiB)")
    run_p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra CLI flags")
    _add_hw_flags(run_p)

    ana_p = sub.add_parser("analyze", help="Analyze already captured logs/events/runtime files")
    ana_p.add_argument(
        "--work", help="Directory containing prefill.events.jsonl, runtime.json, etc."
    )
    ana_p.add_argument("--out", help="Output directory (defaults to --work or cwd)")
    ana_p.add_argument("--events", help="INFER_CUDA_PREFILL_PROFILE JSONL path")
    ana_p.add_argument("--timelines", help="Saved /native/v1/device/timelines JSON path")
    ana_p.add_argument("--runtime", help="Saved /native/v1/runtime JSON path")
    ana_p.add_argument("--log", help="Server stdout/stderr log path")
    ana_p.add_argument("--config", help="Model config.json path")
    _add_hw_flags(ana_p)

    cmp_p = sub.add_parser("compare", help="Compare two report.json outputs")
    cmp_p.add_argument("baseline", help="Baseline report.json")
    cmp_p.add_argument("candidate", help="Candidate report.json")
    cmp_p.add_argument("--out", help="Optional directory to write compare.{json,md}")

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run_live(args)
    if args.command == "analyze":
        return _run_analyze(args)
    return _run_compare(args)


if __name__ == "__main__":
    sys.exit(main())
