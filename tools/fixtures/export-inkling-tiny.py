"""A reduced Inkling 2 looped model in the original checkpoint format, with Transformers goldens.

The model is `Inkling2LoopForCausalLM` at a few-layer scale that keeps every structural feature
of the published one: a loop with message gates, sliding and global attention with the relative
bias and sinks, dynamic convolutions on the global layer, block residuals, sigmoid routing with a
correction bias, softcapped experts and a vocabulary padded past the real one. Weights are rounded
to BF16 and stored under the checkpoint's own names (`model.llm.*`, interleaved `w13` experts,
stacked message queries), so the engine reads it like the published files. The golden records,
for every prefix of a fixed token sequence, the eager F32 logits and final hidden state.

    PYTHONPATH=<transformers>/src python3 tools/fixtures/export-inkling-tiny.py \\
        --transformers-revision <sha> --output examples/inkling2-tiny
"""

import argparse
import json
import platform
import re
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

PRODUCER = "tools/fixtures/export-inkling-tiny.py"
SEED = 20261202
TOKENS = [3, 17, 42, 5, 9, 33, 1, 27, 50, 12]
LAYERS = 6
BLOCK = 2
LOOP = (2, 4, 2)
GLOBAL_LAYERS = (3, 5)
TEXT = {
    "hidden_size": 64,
    "num_hidden_layers": LAYERS,
    "vocab_size": 72,
    "unpadded_vocab_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "swa_num_attention_heads": 2,
    "swa_num_key_value_heads": 1,
    "swa_head_dim": 32,
    "sliding_window_size": 4,
    "d_rel": 4,
    "rel_extent": 6,
    "log_scaling_n_floor": 4,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "conv_kernel_size": 4,
    "moe_intermediate_size": 32,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "route_scale": 8.0,
    "qk_l2_clip_threshold": 5.656854249492381,
    "rel_l2_clip_threshold": 8.0,
    "n_layers_per_attn_res_block": BLOCK,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "final_logit_softcapping": 30.0,
    "loop_layer_index_start": LOOP[0],
    "loop_layer_index_end": LOOP[1],
    "loop_num_passes": LOOP[2],
    "loop_gate_rank": 8,
    "max_position_embeddings": 64,
    "eos_token_id": None,
}

# Transformers names back to the checkpoint's, applied in order (the inverse of the loader's).
RENAMES = [
    (r"^model\.embed_tokens\.embed_norm\.", "embed_norm."),
    (r"^model\.embed_tokens\.", "embed."),
    (r"\.post_attention_convolution\.conv1d\.weight$", ".attn_sconv.weight"),
    (r"\.post_mlp_convolution\.conv1d\.weight$", ".mlp_sconv.weight"),
    (r"\.self_attn\.k_proj\.sconv\.conv1d\.weight$", ".attn.k_sconv.weight"),
    (r"\.self_attn\.v_proj\.sconv\.conv1d\.weight$", ".attn.v_sconv.weight"),
    (r"\.self_attn\.k_proj\.sconv\.static_weight$", ".attn.k_sconv.static_w"),
    (r"\.self_attn\.v_proj\.sconv\.static_weight$", ".attn.v_sconv.static_w"),
    (r"\.self_attn\.k_proj\.sconv\.weight_proj\.weight$", ".attn.k_sconv.weight_proj"),
    (r"\.self_attn\.v_proj\.sconv\.weight_proj\.weight$", ".attn.v_sconv.weight_proj"),
    (r"\.self_attn\.q_proj\.linear\.", ".attn.wq_du."),
    (r"\.self_attn\.k_proj\.linear\.", ".attn.wk_dv."),
    (r"\.self_attn\.v_proj\.linear\.", ".attn.wv_dv."),
    (r"\.self_attn\.q_proj\.norm\.", ".attn.q_l2_clip."),
    (r"\.self_attn\.relative_position_bias\.linear\.", ".attn.wr_du."),
    (r"\.self_attn\.relative_position_bias\.norm\.", ".attn.rel_l2_clip."),
    (r"\.self_attn\.relative_position_bias\.proj$", ".attn.rel_logits_proj.proj"),
    (r"\.self_attn\.o_proj\.linear\.", ".attn.wo_ud."),
    (r"\.self_attn\.o_proj\.gate_proj\.", ".attn.gate_attn."),
    (r"\.self_attn\.sink_proj\.", ".attn.attn_sink_proj."),
    (r"\.input_layernorm\.", ".attn_norm."),
    (r"\.post_attention_layernorm\.", ".mlp_norm."),
    (r"\.(q|k|v)_input_layernorm\.", r".\1_input_norm."),
    (r"\.mlp\.gate\.e_score_correction_bias$", ".mlp.gate.bias"),
    (r"\.q_message_gate\.", ".controllers.attn."),
    (r"\.k_message_gate\.", ".controllers.k."),
    (r"\.v_message_gate\.", ".controllers.v."),
    (r"\.mlp_message_gate\.", ".controllers.mlp."),
    (r"\.controllers\.(\w+)\.down_proj\.weight$", r".controllers.\1.down_weight"),
    (r"\.controllers\.(\w+)\.message_gate_proj\.weight$", r".controllers.\1.gain_weight"),
    (r"\.controllers\.(\w+)\.forget_gate_proj\.weight$", r".controllers.\1.forget_weight"),
    (r"^model\.", ""),
]


def bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(torch.bfloat16).to(torch.float32)


def native(model: Inkling2LoopForCausalLM, text: Inkling2LoopTextConfig) -> dict:
    """The model's parameters under the original checkpoint's names and layouts."""
    out = {}
    for name, value in model.state_dict().items():
        value = value.detach().to(torch.float32)
        if name == "lm_head.weight":
            padded = torch.zeros(text.vocab_size, text.hidden_size)
            padded[: value.shape[0]] = value
            out["model.llm.unembed.weight"] = padded
            continue
        if name == "model.message_input.query":
            # [layers, (q, k, v, mlp), hidden] -> [(q, mlp) per layer] and [(k, v) per layer].
            out["model.llm.middle_cycle_cross_pass_queries"] = value[:, [0, 3]].flatten(0, 1)
            out["model.llm.middle_cycle_cross_pass_kv_queries"] = value[:, 1:3].flatten(0, 1)
            continue
        if match := re.fullmatch(r"model\.layers\.(\d+)\.attention_input\.query", name):
            out[f"model.llm.attn_res.attn_queries.{int(match[1]) - 1}"] = value
            continue
        if match := re.fullmatch(r"model\.layers\.(\d+)\.mlp_input\.query", name):
            out[f"model.llm.attn_res.mlp_queries.{match[1]}"] = value
            continue
        if name == "model.final_input.query":
            out["model.llm.attn_res.output_query"] = value
            continue
        if name.endswith(".mlp.experts.gate_up_proj"):
            # [experts, (gate, up) halves, hidden] -> rows interleaved gate, up.
            experts, rows, hidden = value.shape
            value = value.view(experts, 2, rows // 2, hidden).transpose(1, 2).reshape(value.shape)
            out["model.llm." + name[len("model.") :].replace("gate_up_proj", "w13_weight")] = value
            continue
        if name.endswith(".mlp.experts.down_proj"):
            out["model.llm." + name[len("model.") :].replace("down_proj", "w2_weight")] = value
            continue
        renamed = name
        for pattern, replacement in RENAMES:
            renamed = re.sub(pattern, replacement, renamed)
        out["model.llm." + renamed] = value
    return {key: value.to(torch.bfloat16).contiguous() for key, value in out.items()}


def config_json(text: Inkling2LoopTextConfig) -> dict:
    local = [layer for layer in range(LAYERS) if layer not in GLOBAL_LAYERS]
    keys = [
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "unpadded_vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "swa_num_attention_heads",
        "swa_num_key_value_heads",
        "swa_head_dim",
        "sliding_window_size",
        "d_rel",
        "rel_extent",
        "log_scaling_n_floor",
        "log_scaling_alpha",
        "rms_norm_eps",
        "qk_l2_clip_threshold",
        "rel_l2_clip_threshold",
        "mlp_gate_softcap",
        "mlp_up_softcap",
        "final_logit_softcapping",
        "route_scale",
        "n_layers_per_attn_res_block",
        "n_routed_experts",
        "num_experts_per_tok",
    ]
    body = {key: getattr(text, key) for key in keys}
    body.update(
        model_type="inkling2_loop_text",
        model_max_length=TEXT["max_position_embeddings"],
        local_layer_ids=local,
        sconv_kernel_size=TEXT["conv_kernel_size"],
        n_shared_experts=0,
        intermediate_size=TEXT["moe_intermediate_size"],
        loop_config={
            "core_start": LOOP[0],
            "core_end": LOOP[1],
            "num_passes": LOOP[2],
            "gate_rank": TEXT["loop_gate_rank"],
            "is_varloop": False,
        },
    )
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": body,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformers-revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    layer_types = [
        "hybrid" if layer in GLOBAL_LAYERS else "hybrid_sliding" for layer in range(LAYERS)
    ]
    text = Inkling2LoopTextConfig(**TEXT, layer_types=layer_types)
    text._attn_implementation = "eager"
    model = Inkling2LoopForCausalLM(text).eval().float()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            scale = 1.0 if ("query" in name or "scale" in name or "norm" in name) else 0.2
            parameter.copy_(bf16(torch.randn_like(parameter) * scale))
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.copy_(bf16(torch.randn_like(buffer) * 0.3))
    prefixes = []
    with torch.no_grad():
        for end in range(1, len(TOKENS) + 1):
            ids = torch.tensor([TOKENS[:end]])
            output = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            last = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            prefixes.append(
                {
                    "tokens": TOKENS[:end],
                    "logits": output.logits[0, -1].tolist(),
                    "hidden": [last[-1].tolist()],
                }
            )
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(
        native(model, text), str(args.output / "model.safetensors"), metadata={"format": "pt"}
    )
    (args.output / "config.json").write_text(json.dumps(config_json(text), indent=2) + "\n")
    golden = {
        "producer": PRODUCER,
        "reference": "transformers Inkling2LoopForCausalLM, eager F32 with exact BF16 weights",
        "revision": args.transformers_revision,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "seed": SEED,
        "prefixes": prefixes,
    }
    (args.output / "golden.json").write_text(json.dumps(golden) + "\n")


if __name__ == "__main__":
    main()
