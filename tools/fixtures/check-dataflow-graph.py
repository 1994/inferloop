"""Execute an exported dataflow graph on real weights and compare it with a llama.cpp reference.

The graph comes from `cargo run -p infer-models --example config-graph -- <config.json>`; each node
runs with the operator semantics of `infer-reference-ops`, one token at a time with explicit KV and
convolution states, so the check exercises the provider's topology and weight naming rather than
any engine kernel. Weights are read straight from the safetensors checkpoint: a slot
`<p>.experts.<e>.<bank>` views expert `e` of the stored bank, NVFP4 and MXFP8 banks are
dequantized per expert when a token routes to it, and the vocabulary tables bind their leading
rows. The reference is `tools/fixtures/export-inkling-reference.py`'s output; the check reports, per
prompt, whether the greedy tokens agree and how far the reference's top log-probabilities move.

    python3 tools/fixtures/check-dataflow-graph.py --graph graph.json --checkpoint <dir> \\
        --prefix model.llm. --reference llamacpp-q8_0-reference.json --tokens 8

A GGUF package reads through the slot map `cargo run -p infer-models --example gguf-slots` writes
(`--gguf model.gguf --slots slots.json`, with llama.cpp's `gguf-py` importable): stored tensors are
dequantized with llama.cpp's own decoder and the adapter's layout transforms are undone, so the
graph runs on exactly the weights the GGUF reference used.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
CLIP_EPSILON = 1e-6
NORMALIZE_EPSILON = 1e-20


class Weights:
    """Slot -> float32 tensor on `device`, with expert banks dequantized on demand."""

    def __init__(self, checkpoint: Path, prefix: str, device: str) -> None:
        self.prefix, self.device = prefix, device
        self.files = {}
        for path in sorted(checkpoint.glob("*.safetensors")):
            handle = safe_open(str(path), framework="pt", device="cpu")
            self.files.update(dict.fromkeys(handle.keys(), handle))
        self.cache = {}

    def raw(self, name: str) -> torch.Tensor:
        return self.files[name].get_tensor(name)

    def dense(self, slot: str, shape: list[int]) -> torch.Tensor:
        if slot not in self.cache:
            tensor = self.raw(self.prefix + slot).to(self.device, torch.float32)
            if list(tensor.shape) != shape:
                # Padded vocabulary tables bind their leading rows.
                if tensor.shape[1:] != tuple(shape[1:]) or tensor.shape[0] < shape[0]:
                    raise SystemExit(f"{slot}: stored {tuple(tensor.shape)}, graph {shape}")
                tensor = tensor[: shape[0]]
            self.cache[slot] = tensor.reshape(shape)
        return self.cache[slot]

    def expert(self, slot: str, expert: int) -> torch.Tensor:
        """Expert `expert` of the bank a per-expert slot names."""
        head, rest = slot.rsplit(".experts.", 1)
        bank = f"{self.prefix}{head}.experts.{rest.split('.', 1)[1]}"
        # Not cached: every expert of every layer in float32 would not fit beside the model.
        weight = self.files[bank].get_slice(bank)[expert].to(self.device)
        scale = self.files[bank + "_scale"].get_slice(bank + "_scale")[expert].to(self.device)
        if bank + "_amax" in self.files:
            lut = torch.tensor(E2M1, device=self.device)
            codes = weight.to(torch.uint8).long()
            values = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).flatten(-2)
            values = values.view(*scale.shape, 16) * scale.float()[..., None]
            amax = self.raw(bank + "_amax")[expert].float()
            denominator = self.raw(bank + "_outer_scale_denominator").float()[0]
            values = values * (amax / denominator).to(self.device)
        else:
            values = weight.float().view(*scale.shape, 32)
            values = values * torch.exp2(scale.float() - 127)[..., None]
        return values.reshape(weight.shape[0], -1)


class GgufWeights:
    """Slot -> float32 tensor from a GGUF file through the adapter's slot map."""

    def __init__(self, path: Path, slots: dict, prefix: str, device: str) -> None:
        import gguf

        self.gguf, self.slots, self.prefix, self.device = gguf, slots, prefix, device
        self.tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(str(path)).tensors}
        self.cache = {}

    def decode(self, name: str, index: int | None = None) -> torch.Tensor:
        tensor = self.tensors[name]
        data = tensor.data if index is None else tensor.data[index]
        values = self.gguf.quants.dequantize(data, tensor.tensor_type)
        return torch.from_numpy(values.astype("float32")).to(self.device)

    def dense(self, slot: str, shape: list[int]) -> torch.Tensor:
        if slot not in self.cache:
            meta = self.slots[self.prefix + slot]
            values = self.decode(meta["source"]).reshape(-1)
            transform = meta["transform"]
            if transform:
                rows, columns = transform["rows"], transform["columns"]
                stored = values.view(columns, rows)
                if transform["kind"] == "transposed":
                    values = stored.T
                elif transform["kind"] == "flipped_transposed":
                    values = stored.T.flip(0)
                else:
                    raise SystemExit(f"{slot}: transform {transform['kind']} is not checked here")
            values = values.reshape(meta["shape"])
            if list(values.shape) != shape:
                values = values[: shape[0]]  # padded vocabulary tables bind their leading rows
            self.cache[slot] = values.reshape(shape).contiguous()
        return self.cache[slot]

    def expert(self, slot: str, expert: int) -> torch.Tensor:
        head, rest = slot.rsplit(".experts.", 1)
        bank = self.slots[f"{self.prefix}{head}.experts.{rest.split('.', 1)[1]}"]
        return self.decode(bank["source"], expert).reshape(bank["shape"][1], -1)


def unit_rms(x: torch.Tensor, width: int, epsilon: float) -> torch.Tensor:
    groups = x.view(-1, width)
    return (groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + epsilon)).flatten()


class Graph:
    def __init__(self, graph: dict, weights: Weights) -> None:
        self.graph, self.weights = graph, weights
        self.specs = {spec["id"]: spec for spec in graph["tensors"]}
        self.states = {}

    def operand(self, values: dict, tensor: int) -> torch.Tensor:
        if tensor in values:
            return values[tensor]
        spec = self.specs[tensor]
        return self.weights.dense(spec["storage"]["Weight"]["slot"], spec["shape"])

    def slot(self, tensor: int) -> str:
        return self.specs[tensor]["storage"]["Weight"]["slot"]

    def step(self, token: int, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        values = {}
        for node in self.graph["nodes"]:
            op = node["op"]
            name, fields = (op, {}) if isinstance(op, str) else next(iter(op.items()))
            outputs = self.run(name, fields, node, values, token, position)
            values.update(zip(node["outputs"], outputs, strict=True))
        return values[self.graph["hidden"]], values[self.graph["logits"]]

    def run(self, name, fields, node, values, token, position):
        inputs = node["inputs"]
        if name == "ExpertLinear":
            return [self.expert_linear(fields, inputs, values)]
        x = [self.operand(values, tensor) for tensor in inputs]
        state = node["states"][0] if node["states"] else None
        if name == "Embedding":
            return [x[0][token]]
        if name == "Linear":
            return [x[1].reshape(-1, x[0].numel()) @ x[0]]
        if name == "Norm":
            weight = x[1].flatten() + fields["offset"]
            normed = unit_rms(x[0], fields["head_dim"], fields["epsilon"]).view(
                -1, fields["head_dim"]
            )
            return [(normed * weight).flatten()]
        if name == "UnitNorm":
            return [torch.cat([unit_rms(v, fields["head_dim"], fields["epsilon"]) for v in x])]
        if name == "GatedUpdate":
            value, message, forget, gain = x
            return [value - torch.tanh(forget) * value + torch.tanh(gain) * message]
        if name in ("Add", "Subtract", "Multiply"):
            return [
                {"Add": torch.add, "Subtract": torch.sub, "Multiply": torch.mul}[name](x[0], x[1])
            ]
        if name == "Sigmoid":
            return [torch.sigmoid(x[0])]
        if name == "Softcap":
            return [torch.tanh(x[0] / fields["cap"]) * fields["cap"]]
        if name == "SoftcapGlu":
            pairs = x[0].view(-1, 2, fields["run"])
            gate, up = pairs[:, 0].flatten(), pairs[:, 1].flatten()
            capped_gate = torch.tanh(gate / fields["gate_cap"]) * fields["gate_cap"]
            capped_up = torch.tanh(up / fields["up_cap"]) * fields["up_cap"]
            return [capped_gate * torch.sigmoid(gate) * capped_up]
        if name == "Concat":
            return [torch.cat(x)]
        if name == "Split":
            rows = x[0].view(fields["heads"], -1)
            bounds = torch.tensor(fields["widths"]).cumsum(0).tolist()
            starts = [0, *bounds[:-1]]
            return [rows[:, a:b].flatten() for a, b in zip(starts, bounds, strict=True)]
        if name == "HeadClip":
            return [self.head_clip(fields, x, position)]
        if name == "DepthMix":
            return self.depth_mix(fields, x)
        if name == "ShortConv":
            return [self.short_conv(fields, x, state)]
        if name == "Attention":
            return [self.attention(fields, x, state, position)]
        if name == "MoeRoute":
            return [self.route(fields, x)]
        if name == "MoeCombine":
            active, hidden = fields["active"], fields["hidden"]
            return [(x[0].view(active, hidden) * x[1][active:, None]).sum(0)]
        raise SystemExit(f"no interpreter for {name}")

    def head_clip(self, fields, x, position):
        heads = x[0].view(fields["heads"], fields["head_dim"])
        if fields["scaled"]:
            heads = heads * x[1].view_as(heads)
        norm = heads.norm(dim=-1, keepdim=True)
        heads = heads * (fields["threshold"] / (norm + CLIP_EPSILON)).clamp(max=1.0)
        if fields["log_scale"]:
            log = fields["log_scale"]
            heads = heads * (1.0 + log["alpha"] * math.log(max((position + 1) / log["floor"], 1.0)))
        return heads.flatten()

    def depth_mix(self, fields, x):
        hidden = fields["hidden"]
        queries = x[0].view(fields["queries"], hidden)
        sources = torch.stack([unit_rms(source, hidden, fields["epsilon"]) for source in x[1:]])
        weights = torch.softmax(queries @ sources.T / math.sqrt(hidden), dim=-1)
        return list(weights @ sources)

    def short_conv(self, fields, x, state):
        channels, kernel, heads = fields["channels"], fields["kernel"], fields["dynamic_heads"]
        history = self.states.setdefault(
            state, torch.zeros(kernel - 1, channels, device=x[0].device)
        )
        window = torch.cat([history, x[0][None]])  # oldest first, current last
        if heads is None:
            taps = x[1].view(channels, kernel).T  # oldest first
            total, count = (window * taps).sum(0), kernel
        else:
            fixed = x[1].view(kernel, channels).flip(0)  # stored by backward distance
            token = x[2].view(heads, kernel).flip(1).T.repeat_interleave(channels // heads, dim=1)
            total, count = (window * (fixed + token)).sum(0), 2 * kernel
        self.states[state] = window[1:]
        return (total + x[0]) / math.sqrt(count + 1)

    def attention(self, fields, x, state, position):
        heads, kv, dim = fields["query_heads"], fields["kv_heads"], fields["head_dim"]
        keys, values = self.states.setdefault(state, ([], []))
        keys.append(x[1].view(kv, dim))
        values.append(x[2].view(kv, dim))
        window = fields["window"]
        start = 0 if window is None else max(0, position + 1 - window)
        k = torch.stack(keys[start:]).repeat_interleave(heads // kv, dim=1)  # [t, heads, dim]
        v = torch.stack(values[start:]).repeat_interleave(heads // kv, dim=1)
        q = x[0].view(heads, dim)
        scores = torch.einsum("hd,thd->ht", q, k) / math.sqrt(dim)
        index = 3
        if fields["bias"]:
            rank, extent = fields["bias"]["rank"], fields["bias"]["extent"]
            states, bank = x[3].view(heads, rank), x[4].view(rank, extent)
            distance = torch.arange(position, start - 1, -1, device=q.device)
            profile = states @ bank  # [heads, extent]
            inside = distance < extent
            bias = torch.zeros_like(scores)
            bias[:, inside] = profile[:, distance[inside]]
            scores = scores + bias
            index = 5
        if fields["sinks"]:
            scores = torch.cat([scores, x[index].view(heads, 1)], dim=-1)
            probs = torch.softmax(scores, dim=-1)[:, :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
        return torch.einsum("ht,thd->hd", probs, v).flatten()

    def route(self, fields, x):
        active = fields["active"]
        scoring = fields.get("scoring", "Softmax")
        if scoring == "Softmax":
            raise SystemExit("softmax routing is not part of this check")
        scores = torch.sigmoid(x[0])
        chosen = torch.topk(scores + x[1], active).indices
        weights = scores[chosen]
        if fields["normalize"]:
            weights = weights / (weights.sum() + NORMALIZE_EPSILON)
        return torch.cat([chosen.float(), weights * scoring["Sigmoid"]["scale"]])

    def expert_linear(self, fields, inputs, values):
        active, width = fields["active"], fields["input"]
        x, routes = values[inputs[0]], values[inputs[1]]
        rows = []
        for rank in range(active):
            expert = int(routes[rank])
            slot = self.slot(inputs[2 + expert])
            source = x[rank * width : (rank + 1) * width] if fields["routed_input"] else x
            rows.append(self.weights.expert(slot, expert) @ source)
        return torch.cat(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="safetensors checkpoint directory")
    parser.add_argument("--gguf", type=Path, help="GGUF file, read through --slots")
    parser.add_argument("--slots", type=Path, help="slot map from the gguf-slots example")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--cases", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    graph = json.loads(args.graph.read_text())
    if args.gguf:
        slots = json.loads(args.slots.read_text())
        weights = GgufWeights(args.gguf, slots, args.prefix, args.device)
    else:
        weights = Weights(args.checkpoint, args.prefix, args.device)
    reference = json.loads(args.reference.read_text())
    report = []
    with torch.no_grad():
        for case in reference["cases"][: args.cases]:
            runner = Graph(graph, weights)
            tokens = list(case["prompt_tokens"])
            for position, token in enumerate(tokens[:-1]):
                runner.step(token, position)
            generated, drift = [], []
            for step in range(args.tokens):
                position = len(tokens) - 1
                _, logits = runner.step(tokens[-1], position)
                logprobs = torch.log_softmax(logits.double(), dim=-1)
                expected = case["steps"][step]
                drift.append(
                    max(abs(float(logprobs[token]) - logprob) for token, logprob in expected["top"])
                )
                choice = int(torch.argmax(logits))
                generated.append(choice)
                tokens.append(expected["token"])  # follow the reference to keep comparing
            matches = sum(
                a == b for a, b in zip(generated, case["tokens"][: len(generated)], strict=True)
            )
            report.append(
                {
                    "prompt": case["prompt"],
                    "greedy_matches": f"{matches}/{len(generated)}",
                    "generated": generated,
                    "reference": case["tokens"][: len(generated)],
                    "max_top_logprob_drift": [round(d, 4) for d in drift],
                }
            )
            print(json.dumps(report[-1]), flush=True)


if __name__ == "__main__":
    main()
