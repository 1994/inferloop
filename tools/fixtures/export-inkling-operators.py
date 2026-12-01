"""Operator golden for Inkling 2 from the Transformers modules themselves.

Each case runs one `transformers.models.inkling2_loop` module (or its attention function) on
seeded random parameters and inputs in float32 and records what the matching IR operator receives
and must return, token by token. The modules are the independent side: the scalar references in
`infer-reference-ops` share nothing with them but the operator contract (plan K2 in
`docs/plans/engineering/inkling2.md`). No model weights are read.

    PYTHONPATH=<transformers>/src python3 tools/fixtures/export-inkling-operators.py \\
        --transformers-revision <sha> --output examples/inkling-operators/golden.json
"""

import argparse
import json
import platform
from pathlib import Path

import torch
from torch import nn
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

PRODUCER = "tools/fixtures/export-inkling-operators.py"
SEED = 20261201
TOKENS = 7
HIDDEN = 16
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 8
RANK = 3
KERNEL = 4
EXPERTS = 16
ACTIVE = 4
# Positions past the log-scale floor, so the gain is not 1.
FAR_POSITIONS = [0, 7, 8191, 8192, 20000, 65535, 1 << 20]


def rows(tensor: torch.Tensor) -> list[list[float]]:
    """One flat row per token: the IR operators run one token at a time."""
    return tensor.detach().float().reshape(tensor.shape[0], -1).tolist()


def flat(tensor: torch.Tensor) -> list[float]:
    return tensor.detach().float().reshape(-1).tolist()


def config() -> Inkling2LoopTextConfig:
    text = Inkling2LoopTextConfig(
        hidden_size=HIDDEN,
        d_rel=RANK,
        n_routed_experts=EXPERTS,
        num_experts_per_tok=ACTIVE,
    )
    text._attn_implementation = "eager"
    return text


def randomize(module: nn.Module, scale: float = 0.5) -> nn.Module:
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn_like(parameter) * scale)
    return module.float()


def short_conv() -> dict:
    module = randomize(inkling.Inkling2LoopShortConvolution(HIDDEN, KERNEL, 0, 0))
    x = torch.randn(1, TOKENS, HIDDEN)
    out = module(x)[0]
    return {
        "channels": HIDDEN,
        "kernel": KERNEL,
        "weight": flat(module.conv1d.weight.squeeze(1)),
        "inputs": rows(x[0]),
        "outputs": rows(out),
    }


def dynamic_conv() -> dict:
    channels = KV_HEADS * HEAD_DIM
    module = randomize(
        inkling.Inkling2LoopDynamicShortConvolution(channels, HIDDEN, KV_HEADS, KERNEL, 0, 0)
    )
    x = torch.randn(1, TOKENS, channels)
    source = torch.randn(1, TOKENS, HIDDEN)
    out = module(x, source)[0]
    return {
        "channels": channels,
        "heads": KV_HEADS,
        "kernel": KERNEL,
        "static": flat(module.static_weight),
        "dynamic": rows(module.weight_proj(source)[0]),
        "inputs": rows(x[0]),
        "outputs": rows(out),
    }


def depth_mix(text: Inkling2LoopTextConfig) -> dict:
    queries = 3
    module = randomize(inkling.Inkling2LoopBlockAttentionResidual(text, num_queries=queries), 1.0)
    blocks = torch.randn(1, TOKENS, 2, HIDDEN) * 3
    partial = torch.randn(1, TOKENS, HIDDEN)
    mixes = module(blocks, partial)
    return {
        "queries": queries,
        "hidden": HIDDEN,
        "epsilon": 1e-6,
        "weight": flat(module.query),
        "sources": [rows(blocks[0, :, index]) for index in range(2)] + [rows(partial[0])],
        "outputs": [rows(mix[0]) for mix in mixes],
    }


def head_clips(text: Inkling2LoopTextConfig) -> tuple[list[dict], dict]:
    threshold = text.qk_l2_clip_threshold
    # Spread head norms across the threshold so some heads clip and others pass.
    x = (
        torch.randn(len(FAR_POSITIONS), HEADS, HEAD_DIM)
        * torch.tensor([1.0, 4.0, 8.0, 16.0])[None, :, None]
    )
    positions = torch.tensor(FAR_POSITIONS)[None, :]
    scaled = randomize(inkling.Inkling2LoopScaledL2Clip(HEADS, HEAD_DIM, threshold), 1.0)
    logged = randomize(inkling.Inkling2LoopLogScaledL2Clip(text, HEADS, HEAD_DIM, threshold), 1.0)
    plain = inkling.Inkling2LoopL2Clip(threshold)
    common = {"heads": HEADS, "head_dim": HEAD_DIM, "threshold": threshold}
    log = {"alpha": text.log_scaling_alpha, "floor": float(text.log_scaling_n_floor)}
    return [
        common | {"scale": None, "log_scale": None, "outputs": rows(plain(x))},
        common
        | {"scale": flat(scaled.scale), "log_scale": None, "outputs": rows(scaled(x[None])[0])},
        common
        | {
            "scale": flat(logged.scale),
            "log_scale": log,
            "outputs": rows(logged(x[None], positions)[0]),
        },
    ], {"positions": FAR_POSITIONS, "inputs": rows(x)}


def unit_norm() -> dict:
    x = torch.randn(TOKENS, KV_HEADS, HEAD_DIM) * 3
    out = inkling.Inkling2LoopUnweightedRMSNorm(eps=1e-6)(x)
    return {"head_dim": HEAD_DIM, "epsilon": 1e-6, "inputs": rows(x), "outputs": rows(out)}


def softcaps() -> list[dict]:
    x = torch.linspace(-120.0, 120.0, 41)[None, :]
    return [
        {"cap": cap, "input": flat(x), "output": flat(inkling.Inkling2LoopSoftcap(cap)(x))}
        for cap in (1.0, 4.0, 25.0, 30.0)
    ]


class Grouping(nn.Module):
    """The attributes `eager_attention_forward` reads from its calling layer."""

    def __init__(self) -> None:
        super().__init__()
        self.num_key_value_groups = HEADS // KV_HEADS
        self.training = False


def attention(
    text: Inkling2LoopTextConfig, tokens: int, window: int | None, extent: int, logged: bool
) -> dict:
    bias = randomize(inkling.Inkling2LoopRelativePositionBias(text, HEADS, extent, logged), 1.0)
    sink = randomize(nn.Linear(HIDDEN, HEADS, bias=False), 1.0)
    hidden = torch.randn(1, tokens, HIDDEN)
    q = torch.randn(1, HEADS, tokens, HEAD_DIM)
    k = torch.randn(1, KV_HEADS, tokens, HEAD_DIM)
    v = torch.randn(1, KV_HEADS, tokens, HEAD_DIM)
    positions = torch.arange(tokens)[None, :]
    distance = positions[0][:, None] - positions[0][None, :]
    allowed = distance >= 0
    if window is not None:
        allowed &= distance < window
    mask = torch.zeros(tokens, tokens).masked_fill(~allowed, float("-inf"))[None, None]
    states = bias.norm(bias.linear(hidden).view(1, tokens, HEADS, -1), positions)
    sinks = sink(hidden).transpose(1, 2).unsqueeze(-1)
    out, _ = inkling.eager_attention_forward(
        Grouping(),
        q,
        k,
        v,
        mask,
        scaling=HEAD_DIM**-0.5,
        position_bias=bias(hidden, distance, positions),
        sinks=sinks,
    )
    return {
        "query_heads": HEADS,
        "kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "window": window,
        "rank": RANK,
        "extent": extent,
        "bank": flat(bias.proj),
        "query": rows(q[0].transpose(0, 1)),
        "key": rows(k[0].transpose(0, 1)),
        "value": rows(v[0].transpose(0, 1)),
        "relative": rows(states[0]),
        "sinks": rows(sinks[0, :, :, 0].transpose(0, 1)),
        "outputs": rows(out[0]),
    }


def route(text: Inkling2LoopTextConfig) -> dict:
    router = randomize(inkling.Inkling2LoopTopKRouter(text), 1.0)
    with torch.no_grad():
        router.e_score_correction_bias.copy_(torch.randn(EXPERTS) * 0.3)
    x = torch.randn(TOKENS, HIDDEN)
    logits, weights, indices = router(x)
    return {
        "experts": EXPERTS,
        "active": ACTIVE,
        "scale": text.route_scale,
        "bias": flat(router.e_score_correction_bias),
        "logits": rows(logits),
        "ids": indices.tolist(),
        "weights": rows(weights),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformers-revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    text = config()
    clips, clip_inputs = head_clips(text)
    golden = {
        "producer": PRODUCER,
        "reference": "transformers.models.inkling2_loop",
        "revision": args.transformers_revision,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "seed": SEED,
        "short_conv": short_conv(),
        "dynamic_conv": dynamic_conv(),
        "depth_mix": depth_mix(text),
        "head_clip": clip_inputs | {"cases": clips},
        "unit_norm": unit_norm(),
        "softcap": softcaps(),
        # Sliding: the window and the bias extent bound different distances.
        "attention": [
            attention(text, 9, 5, 3, False),
            attention(text, 9, None, 6, True),
        ],
        "route": route(text),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(golden) + "\n")


if __name__ == "__main__":
    main()
