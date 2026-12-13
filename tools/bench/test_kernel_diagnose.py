"""Tests for tools/bench/kernel-diagnose.py."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "kernel_diagnose", Path(__file__).with_name("kernel-diagnose.py")
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class RooflineAndGeometryTest(unittest.TestCase):
    def test_resolves_h200_and_5090_profiles_with_overrides(self):
        h200 = module.resolve_hardware({"device": {"name": "NVIDIA H200", "architecture": "sm_90"}})
        self.assertEqual(h200["bw_gbps"], 4800.0)
        self.assertEqual(h200["sm_count"], 132)

        rtx5090 = module.resolve_hardware(
            {"device": {"name": "NVIDIA GeForce RTX 5090", "architecture": "sm_120"}},
            bw_override=1700.0,
        )
        self.assertEqual(rtx5090["bw_gbps"], 1700.0)
        self.assertEqual(rtx5090["sm_count"], 170)

    def test_extracts_fp8_moe_geometry_and_work(self):
        cfg = {
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 4096,
            "moe_intermediate_size": 512,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
            },
        }
        geom = module.extract_model_geometry(cfg)
        self.assertEqual(geom["precision"], "fp8-block")
        self.assertEqual(geom["weight_bytes"], 1.0)
        moved, flops = module.estimate_op_work("expert_linear", geom, 16.0)
        self.assertGreater(moved, 0.0)
        self.assertGreater(flops, 0.0)

        bf16_geom = module.extract_model_geometry(
            {"model_type": "qwen3_5", "text_config": {"hidden_size": 2560, "dtype": "bfloat16"}}
        )
        self.assertEqual(bf16_geom["precision"], "bf16")
        nvfp4_geom = module.extract_model_geometry(
            {
                "model_type": "qwen4_moe",
                "quantization_config": {"quant_method": "modelopt"},
                "text_config": {"hidden_size": 2048, "dtype": "bfloat16"},
            }
        )
        self.assertEqual(nvfp4_geom["precision"], "nvfp4")


class ClassificationAndRankingTest(unittest.TestCase):
    def _qwen4_config(self, fp8: bool = False) -> dict:
        cfg = {
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "moe_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "torch_dtype": "bfloat16",
        }
        if fp8:
            cfg["quantization_config"] = {
                "quant_method": "compressed-tensors",
                "config_groups": {"g0": {"format": "float-quantized", "weights": {"num_bits": 8}}},
            }
        return cfg

    def test_classifies_binding_fallback_and_ranks_by_headroom(self):
        runtime = {
            "device": {"name": "NVIDIA H200", "architecture": "sm_90"},
            "execution_profile": {
                "attention_profile": "canonical",
                "vendor_libraries": [
                    {"name": "cublas", "available": True},
                    {"name": "cublasLt", "available": True},
                ],
                "kernel_dispatches": [
                    {
                        "graph": "target",
                        "op": "expert_linear",
                        "format": "fp8-channel",
                        "variant": "expert:row_fallback",
                        "count": 12,
                        "fallback": True,
                        "reason": "unbatched_fp8_expert",
                    },
                    {
                        "graph": "target",
                        "op": "attention",
                        "format": "dense-kv",
                        "variant": "attn:canonical",
                        "count": 4,
                        "fallback": True,
                        "reason": "canonical_attention_profile",
                    },
                    {
                        "graph": "target",
                        "op": "linear",
                        "format": "fp8-channel",
                        "variant": "linear:fp8_channel_lt_or_mma",
                        "count": 16,
                        "fallback": False,
                    },
                ],
            },
        }
        events = [
            json.dumps(
                {
                    "graph": "prefill",
                    "tokens": 32,
                    "total_ms": 12.0,
                    "by_op": {"expert_linear": 9.0, "attention": 2.5, "linear": 0.5},
                    "segments": [
                        [0, "expert_linear", 0, 0.75],
                        [1, "attention", 0, 0.625],
                        [2, "linear", 0, 0.03],
                    ],
                }
            )
        ]
        report = module.analyze_artifacts(
            events_lines=events,
            runtime=runtime,
            config=self._qwen4_config(fp8=True),
        )
        top = report["hotspots"][0]
        self.assertEqual(top["op"], "expert_linear")
        self.assertEqual(top["diagnosis"]["class"], "BINDING_FALLBACK")
        self.assertEqual(top["diagnosis"]["severity"], "P0")
        self.assertIn("unbatched_fp8_expert", top["diagnosis"]["reasons"])
        self.assertIn("precision-probe.py", top["diagnosis"]["repro_5090"])

        md = module.render_markdown(report)
        self.assertIn("Kernel Diagnosis Report", md)
        self.assertIn("unbatched_fp8_expert", md)

    def test_detects_tuning_miss_and_near_roofline_and_compare(self):
        log = (
            "INFO infer::tuning: resident GEMM selected shape=[32,2048,2048] source=table-cache\n"
            "WARN infer::tuning: resident projection search budget exhausted: missing shapes\n"
        )
        parsed = module.parse_server_log(log)
        self.assertEqual(sum(parsed["tuning_hits"].values()), 1)
        self.assertEqual(sum(parsed["tuning_misses"].values()), 1)

        base = module.analyze_artifacts(
            events_lines=[
                json.dumps(
                    {
                        "graph": "slot_decode",
                        "tokens": 1,
                        "total_ms": 5.0,
                        "by_op": {"expert_linear": 4.5, "linear": 0.5},
                    }
                )
            ],
            runtime={"device": {"name": "NVIDIA H200", "architecture": "sm_90"}},
            log_text=log,
            config=self._qwen4_config(fp8=False),
        )
        self.assertEqual(base["hotspots"][0]["diagnosis"]["class"], "TUNING_MISS")

        # Fast candidate report with near-roofline utilization on H200 (4800 GB/s).
        cand = module.analyze_artifacts(
            events_lines=[
                json.dumps(
                    {
                        "graph": "slot_decode",
                        "tokens": 1,
                        "total_ms": 0.07,
                        "by_op": {"expert_linear": 0.05, "linear": 0.02},
                    }
                )
            ],
            runtime={"device": {"name": "NVIDIA H200", "architecture": "sm_90"}},
            config=self._qwen4_config(fp8=False),
        )
        self.assertEqual(cand["hotspots"][0]["diagnosis"]["class"], "NEAR_ROOFLINE")
        diff = module.compare_reports(base, cand)
        md = module.render_compare_markdown(diff)
        self.assertIn("Kernel Diagnosis Comparison", md)
        self.assertIn("expert_linear", md)

    def test_ingests_device_timelines_and_cli_analyze(self):
        timelines = {
            "variants": ["expert:row_fallback", "attn:flashinfer_bf16"],
            "records": [
                {
                    "step": 1,
                    "sample": {
                        "rows": 32,
                        "segments": [
                            {
                                "graph": "target",
                                "phase": "prefill",
                                "op": "Projection",
                                "variant": 0,
                                "duration_ns": 5_000_000,
                            },
                            {
                                "graph": "target",
                                "phase": "prefill",
                                "op": "Attention",
                                "variant": 1,
                                "duration_ns": 500_000,
                            },
                        ],
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "timelines.json").write_text(json.dumps(timelines))
            (work / "runtime.json").write_text(
                json.dumps({"device": {"name": "NVIDIA H200", "architecture": "sm_90"}})
            )
            rc = module.main(["analyze", "--work", str(work)])
            self.assertEqual(rc, 0)
            report = json.loads((work / "report.json").read_text())
            self.assertEqual(report["hotspots"][0]["diagnosis"]["class"], "BINDING_FALLBACK")
            self.assertTrue((work / "report.md").is_file())

    def test_phase_aware_audit_and_gdn_roofline_and_compare_p0(self):
        cfg = {
            "model_type": "qwen3_5_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "intermediate_size": 4096,
            "moe_intermediate_size": 512,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "vocab_size": 1024,
        }
        runtime = {
            "device": {"name": "NVIDIA RTX 5090", "architecture": "sm_120"},
            "execution_profile": {
                "attention_profile": "bf16",
                "kernel_dispatches": [
                    {
                        "graph": "target:prefill",
                        "op": "delta",
                        "format": "",
                        "variant": "delta:per_row",
                        "count": 3,
                        "fallback": True,
                        "reason": "chunked_recurrent_disabled",
                    },
                    {
                        "graph": "target:decode",
                        "op": "delta",
                        "format": "",
                        "variant": "delta:step",
                        "count": 3,
                        "fallback": False,
                    },
                    {
                        "graph": "target:decode",
                        "op": "attention",
                        "format": "dense-kv",
                        "variant": "attn:split_gqa_decode",
                        "count": 1,
                        "fallback": False,
                    },
                ],
            },
        }
        events = [
            json.dumps(
                {
                    "graph": "prefill",
                    "tokens": 64,
                    "total_ms": 20.0,
                    "by_op": {"delta": 18.0, "attention": 2.0},
                    "launches_by_op": {"delta": 3, "attention": 1},
                }
            ),
            json.dumps(
                {
                    "graph": "slot_decode",
                    "tokens": 1,
                    "total_ms": 2.0,
                    "by_op": {"delta": 1.0, "attention": 1.0},
                    "launches_by_op": {"delta": 3, "attention": 1},
                }
            ),
        ]
        base = module.analyze_artifacts(events_lines=events, runtime=runtime, config=cfg)
        rows = {(r["graph"], r["op"]): r for r in base["hotspots"]}
        self.assertEqual(rows[("prefill", "delta")]["diagnosis"]["class"], "BINDING_FALLBACK")
        self.assertNotEqual(
            rows[("slot_decode", "delta")]["diagnosis"]["class"], "BINDING_FALLBACK"
        )
        self.assertEqual(rows[("slot_decode", "attention")]["variant"], "attn:split_gqa_decode")
        self.assertGreater(rows[("prefill", "delta")]["bw_util_pct"], 0.0)

        cand_runtime = json.loads(json.dumps(runtime))
        cand_runtime["execution_profile"]["kernel_dispatches"][0] = {
            "graph": "target:prefill",
            "op": "delta",
            "format": "",
            "variant": "delta:chunked_wy",
            "count": 3,
            "fallback": False,
        }
        cand = module.analyze_artifacts(events_lines=events, runtime=cand_runtime, config=cfg)
        diff = module.compare_reports(base, cand)
        self.assertEqual(diff["base_p0"], 1)
        self.assertEqual(diff["cand_p0"], 0)
        self.assertEqual(diff["base_verdict"], "BLOCKED")
        md = module.render_compare_markdown(diff)
        self.assertIn("**P0 Fallbacks**: 1 -> 0", md)
        self.assertIn("**Readiness Verdict**:", md)

    def test_resolves_apple_silicon_metal_profiles_and_readiness_grades(self):
        m4 = module.resolve_hardware({"device": {"name": "Apple M4"}})
        self.assertEqual(m4["architecture"], "metal")
        self.assertEqual(m4["bw_gbps"], 120.0)
        m4_max = module.resolve_hardware({"device": {"name": "Apple M4 Max"}})
        self.assertEqual(m4_max["bw_gbps"], 546.0)

        rows = [
            {
                "graph": "slot_decode",
                "op": "linear",
                "total_ms": 8.0,
                "share_pct": 80.0,
                "replays": 1,
                "ms_per_replay": 8.0,
                "floor_ms_per_replay": 5.6,
                "bw_util_pct": 70.0,
                "compute_util_pct": 5.0,
                "has_roofline": True,
                "diagnosis": {"severity": "OK", "class": "NEAR_ROOFLINE", "reasons": []},
            },
            {
                "graph": "slot_decode",
                "op": "norm",
                "total_ms": 2.0,
                "share_pct": 20.0,
                "replays": 1,
                "ms_per_replay": 2.0,
                "floor_ms_per_replay": 0.0,
                "bw_util_pct": 0.0,
                "compute_util_pct": 0.0,
                "has_roofline": False,
                "diagnosis": {"severity": "OK", "class": "NEAR_ROOFLINE", "reasons": []},
            },
        ]
        readiness = module.evaluate_readiness(rows)
        self.assertEqual(rows[0]["readiness_grade"], "A")
        self.assertEqual(rows[0]["bound_regime"], "memory")
        self.assertEqual(readiness["verdict"], "NEEDS_POLISH")
        self.assertEqual(len(readiness["glue_warnings"]), 1)

        compute_row = {
            "graph": "prefill",
            "op": "attention",
            "total_ms": 10.0,
            "share_pct": 100.0,
            "replays": 1,
            "ms_per_replay": 10.0,
            "floor_ms_per_replay": 2.5,
            "bw_util_pct": 20.0,
            "compute_util_pct": 25.0,
            "has_roofline": True,
            "diagnosis": {"severity": "P1", "class": "LOW_UTILIZATION", "reasons": ["occupancy"]},
        }
        c_readiness = module.evaluate_readiness([compute_row])
        self.assertEqual(compute_row["readiness_grade"], "C")
        self.assertEqual(compute_row["bound_regime"], "compute")
        self.assertEqual(c_readiness["verdict"], "NEEDS_OPTIMIZATION")

    def test_analyze_and_render_compile_report(self):
        runtime = {
            "execution_profile": {
                "attention_profile": "bf16",
                "compile_report": {
                    "precision": {"compute": "Bf16"},
                    "total_nodes": 120,
                    "planned_steps": 80,
                    "fused_regions": 20,
                    "absorbed_nodes": 40,
                    "track_a_steps": 75,
                    "track_b_steps": 4,
                    "fallback_steps": 1,
                    "glue_share_pct_tenths": 45,
                    "regions": [
                        {
                            "kind": "norm_projection",
                            "count": 12,
                            "absorbed_nodes": 30,
                            "track": "TrackAAnchor",
                        }
                    ],
                    "warnings": [
                        {
                            "code": "SCALAR_FALLBACK",
                            "message": "1 step(s) fell back to unfused scalar execution",
                        }
                    ],
                },
            }
        }
        report = module.analyze_artifacts(events_lines=[], runtime=runtime, config={})
        self.assertEqual(report["compile_report"]["fused_regions"], 20)
        md = module.render_markdown(report)
        self.assertIn("Compiler Plan & Fusion Summary", md)
        self.assertIn("norm_projection", md)
        self.assertIn("SCALAR_FALLBACK", md)

    def test_resolve_m4_and_projection_recurrence_roofline(self):
        hw = module.resolve_hardware(None, arch_override="m4")
        self.assertEqual(hw["architecture"], "metal")
        self.assertEqual(hw["bw_gbps"], 120.0)
        cfg = {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 24,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "vocab_size": 248320,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": ["linear_attention"] * 18 + ["full_attention"] * 6,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_key_head_dim": 128,
        }
        geom = module.extract_model_geometry(cfg)
        proj_bytes, proj_flops = module.estimate_op_work("projection", geom, 1.0, "decode:target")
        rec_bytes, rec_flops = module.estimate_op_work("recurrence", geom, 1.0, "decode:target")
        self.assertGreater(proj_bytes, 1e9)
        self.assertGreater(proj_flops, 1e9)
        self.assertGreater(rec_bytes, 1e6)
        self.assertGreater(rec_flops, 1e6)


if __name__ == "__main__":
    unittest.main()
