"""Tests for tools/bench/precision-probe.py."""

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "precision_probe", Path(__file__).with_name("precision-probe.py")
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def _read_safetensors_header(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hdr_len])
    end = max(entry["data_offsets"][1] for entry in header.values())
    assert len(raw) == 8 + hdr_len + end
    return header, raw[8 + hdr_len :]


class PrecisionProbeGeneratorTest(unittest.TestCase):
    def test_from_config_clamps_layers_but_preserves_real_dimensions(self):
        real_cfg = {
            "model_type": "qwen4_moe",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 12288,
            "moe_intermediate_size": 1024,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 64,
            "vocab_size": 151936,
            "tie_word_embeddings": False,
        }
        geom = module.geometry_from_config(real_cfg, layers=2)
        self.assertEqual(geom.layers, 2)
        self.assertEqual(geom.hidden, 4096)
        self.assertEqual(geom.num_experts, 128)
        self.assertEqual(geom.moe_intermediate, 1024)
        self.assertFalse(geom.tied)

    def test_fp8_channel_with_and_without_fp8_kv_matches_loader_contract(self):
        geom = module.PRESETS["qwen3-dense"]._replace(vocab_size=32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"vocab_size": 32}))
            (src / "tokenizer.json").write_text("{}")

            no_kv = module.write_probe_checkpoint(root / "no_kv", src, geom, "fp8-channel", False)
            cfg_no_kv = json.loads((no_kv / "config.json").read_text())
            self.assertNotIn("kv_cache_scheme", cfg_no_kv)
            self.assertEqual(cfg_no_kv["quantization_config"]["quant_method"], "compressed-tensors")
            hdr_no_kv, payload = _read_safetensors_header(no_kv / "model.safetensors")
            self.assertEqual(
                hdr_no_kv["model.layers.0.self_attn.q_proj.weight"]["dtype"], "F8_E4M3"
            )
            self.assertEqual(
                hdr_no_kv["model.layers.0.self_attn.q_proj.weight_scale"]["shape"],
                [geom.heads * geom.head_dim, 1],
            )
            self.assertNotIn("model.layers.0.self_attn.k_scale", hdr_no_kv)
            q_off = hdr_no_kv["model.layers.0.self_attn.q_proj.weight"]["data_offsets"]
            q_bytes = set(payload[q_off[0] : q_off[1]])
            self.assertFalse(q_bytes & {0x7F, 0xFF})

            with_kv = module.write_probe_checkpoint(
                root / "with_kv", src, geom, "fp8-channel", True
            )
            cfg_kv = json.loads((with_kv / "config.json").read_text())
            self.assertEqual(cfg_kv["quantization_config"]["kv_cache_scheme"]["strategy"], "tensor")
            hdr_kv, _ = _read_safetensors_header(with_kv / "model.safetensors")
            self.assertEqual(hdr_kv["model.layers.0.self_attn.k_scale"]["shape"], [1])
            self.assertEqual(hdr_kv["model.layers.0.self_attn.v_scale"]["dtype"], "F32")

    def test_fp8_block_and_moe_scale_inv_shapes(self):
        geom = module.ProbeGeometry(
            hidden=256,
            heads=2,
            kv_heads=2,
            head_dim=128,
            intermediate=256,
            layers=1,
            family="qwen3_moe",
            tied=False,
            num_experts=4,
            active_experts=2,
            moe_intermediate=256,
            vocab_size=64,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = module.write_probe_checkpoint(Path(tmp) / "fp8_block", None, geom, "fp8-block")
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["quantization_config"]["quant_method"], "fp8")
            self.assertEqual(cfg["quantization_config"]["weight_block_size"], [128, 128])
            hdr, _ = _read_safetensors_header(out / "model.safetensors")
            self.assertEqual(
                hdr["model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"]["shape"], [2, 2]
            )
            self.assertEqual(hdr["model.layers.0.mlp.gate.weight"]["dtype"], "BF16")

    def test_gdn_moe_preset_and_nested_source_vocab(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "tokenizer.json").write_text("{}")
            (src / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 2048}}))
            geom = module.PRESETS["qwen35-gdn-moe"]
            out = module.write_probe_checkpoint(root / "gdn_moe", src, geom, "fp8-block")
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["vocab_size"], 2048)
            self.assertEqual(cfg["layer_types"], ["linear_attention", "full_attention"])
            hdr, _ = _read_safetensors_header(out / "model.safetensors")
            self.assertIn("model.layers.0.linear_attn.A_log", hdr)
            self.assertEqual(hdr["model.layers.0.linear_attn.in_proj_a.weight"]["dtype"], "BF16")
            self.assertIn("model.layers.1.self_attn.q_proj.weight_scale_inv", hdr)


class PtxasParserTest(unittest.TestCase):
    def test_parses_clean_and_spilling_kernels(self):
        sample = """
ptxas info    : Compiling entry function 'expert_major_bf16' for 'sm_90'
ptxas info    : Function properties for expert_major_bf16
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 48 registers, 32768 bytes smem, 360 bytes cmem[0]
ptxas info    : Compiling entry function 'slow_spilling_kernel' for 'sm_90'
ptxas info    : Function properties for slow_spilling_kernel
    64 bytes stack frame, 32 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 128 registers, 128 bytes lmem, 49152 bytes smem
"""
        parsed = module.parse_ptxas_output(sample)
        self.assertEqual(len(parsed), 2)
        self.assertFalse(parsed[0]["has_spill"])
        self.assertEqual(parsed[0]["registers"], 48)
        self.assertEqual(parsed[0]["smem_bytes"], 32768)
        self.assertTrue(parsed[1]["has_spill"])
        self.assertEqual(parsed[1]["lmem_bytes"], 128)
        self.assertEqual(parsed[1]["spill_stores"], 32)

    def test_check_ptxas_accepts_dash_flags_after_double_dash(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nvcc = Path(tmp) / "fake_nvcc.py"
            fake_nvcc.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "assert '-O3' in sys.argv and '--fmad=false' in sys.argv\n"
                "assert any('kernel-api/include' in a for a in sys.argv)\n"
                "sys.stderr.write(\"ptxas info : Compiling entry function 'k' for 'sm_90'\\n\")\n"
                "sys.stderr.write('ptxas info : Used 32 registers, 0 bytes smem\\n')\n"
            )
            fake_nvcc.chmod(0o755)
            rc = module.main(
                [
                    "check-ptxas",
                    "dummy.cu",
                    "--nvcc",
                    str(fake_nvcc),
                    "--fail-on-spill",
                    "--",
                    "-O3",
                    "--fmad=false",
                ]
            )
            self.assertEqual(rc, 0)

    def test_check_ptxas_injects_flashinfer_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_nvcc = Path(tmp) / "fake_nvcc_fi.py"
            fake_nvcc.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "assert '-std=c++17' in sys.argv and '--use_fast_math' in sys.argv\n"
                "sys.stderr.write(\"ptxas info : Compiling entry function 'fi' for 'sm_90'\\n\")\n"
                "sys.stderr.write('ptxas info : Used 64 registers, 0 bytes smem\\n')\n"
            )
            fake_nvcc.chmod(0o755)
            rc = module.main(
                [
                    "check-ptxas",
                    "flashinfer_prefill.cu",
                    "--nvcc",
                    str(fake_nvcc),
                    "--arch",
                    "sm_90",
                ]
            )
            self.assertEqual(rc, 0)


class MetalKernelAuditTest(unittest.TestCase):
    def test_check_metal_flags_known_unoptimized_patterns(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "attention.metal").write_text(
                "kernel void rope() { float s=sin(a), c=cos(a); }\n"
                "kernel void attention() { float x = pool[base+d]; }\n"
            )
            (kdir / "recurrent.metal").write_text(
                "kernel void delta() {\n"
                "  for(uint i=0;i<d;i++) predicted+=state[base+i]*key[i];\n"
                "  for(uint i=0;i<d;i++) { float u=state[base+i]; state[base+i]=u; }\n"
                "}\n"
            )
            (kdir / "norm.metal").write_text(
                "kernel void norm() { float s=x[i]*x[i]; out[i]=x[i]*weight(w,i,1,0); }\n"
            )
            (kdir / "linear.metal").write_text("inline void matrix_tile() { if(tid<OUTS) {} }\n")
            (kdir / "moe.metal").write_text(
                "kernel void expert_matrix() { "
                "for(uint task=tid;task<total;task+=MMA_THREADS) {} }\n"
            )
            report = module.check_metal_kernels(kdir)
            self.assertEqual(report["p0_count"], 2)
            self.assertEqual(report["p1_count"], 5)
            self.assertEqual(
                module.main(["check-metal", "--kernels-dir", str(kdir), "--fail-on-p0"]),
                2,
            )

    def test_check_metal_passes_clean_shaders(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "attention.metal").write_text(
                "kernel void rope() { float sn; float c=sincos(angle, sn); }\n"
                "kernel void attention_gqa() { vec<KV, 4> kv = {}; }\n"
            )
            (kdir / "recurrent.metal").write_text(
                "kernel void delta() { threadgroup float s_tile[4096]; "
                "s_tile[0] = state[base]; state[base] = s_tile[0]; }\n"
            )
            (kdir / "norm.metal").write_text(
                "kernel void norm() { float4 vx; float4 vw = weight4(w, i, 1, 0); }\n"
            )
            (kdir / "linear.metal").write_text("inline void matrix_tile() { /* all threads */ }\n")
            (kdir / "moe.metal").write_text("kernel void expert_matrix() { /* bucketed */ }\n")
            report = module.check_metal_kernels(kdir)
            self.assertEqual(report["p0_count"], 0)
            self.assertEqual(report["p1_count"], 0)
            self.assertEqual(
                module.main(["check-metal", "--kernels-dir", str(kdir), "--fail-on-p0"]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
