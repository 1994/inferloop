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


if __name__ == "__main__":
    unittest.main()
