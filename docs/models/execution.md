# 15. Loading and execution

English | [简体中文](../zh/models/execution.md)

## 15.1 Loading

```text
ModelPackage::open_with(registry) → WeightLoadPlan → load_weights / WeightTarget
    → backend assemble / compile → Engine admission / schedule
    → prefill chunks / incremental decode → workload postprocess
```

The common loader validates the configuration, the shard index, the safetensors headers, and the binding and shape of every parameter. It produces a `WeightLoadPlan` that describes source and target precision, residency and the staging budget. `WeightTarget` owns device allocation and upload synchronization; the common loader never holds a device handle. `inspect-package` pre-checks only weight residency. The full budget is decided by the backend's preflight and by admission.

- **Memory mapping.** Safetensors shards are opened as read-only mmaps. Opening validates only the header, and payloads are read as needed; an upload borrows the mapped bytes directly. Do not modify a weight file in place while the package is open. Replace it with a rename. The staging budget still conservatively counts both input and conversion buffers.
- **Packages split into components.** If the root has no `config.json`, `PackageSource` picks the one subdirectory that a registered provider claims as the model. The tokenizer and template are looked up in the root first, then in that component directory.
- **Cleanup on failure.** Handles already created are released when IO, allocation or upload fails or a value is not finite. Immutable weights can be shared; mutable resources are rebuilt every time.

## 15.2 Package format

A package has at least `config.json` and `model.safetensors`, or an index with all its shards. `tokenizer.json` with `tokenizer_config.json` or `chat_template.jinja` enables the text API, and `generation_config.json` supplies sampling defaults and EOS. An optional `readouts.safetensors` enables projection workloads:

| Tensor | Shape |
|---|---|
| `embedding.weight` | `[embedding_dim, hidden_size]` |
| `rank.weight` / `rank.bias` | `[1, hidden_size]` / `[1]` |
| `decision.weight` / `decision.bias` | `[decision_channels, hidden_size]` / `[decision_channels]` |

These extra embedding, rank and decision projections run in the CPU workload postprocess; the device supplies only the hidden state. For GGUF and MLX packages, see [Weight and KV encodings](weight-formats.md) *(Chinese)*.

## 15.3 Precision

The dtype a weight is stored in is not the dtype of intermediate results. A model provider declares a `PrecisionPolicy`, for example `[nvfp4, bf16]`, which is resolved against the device's capabilities at load time. The backend then chooses the precision of activations, accumulation, KV and recurrent state from the policy and the execution configuration. Converting NVFP4 to BF16 while loading does not restore the original precision, and uses more memory.

## 15.4 Prefill and decode

- The compiled graph gives the activation shape of one token. The backend extends it to the rows of a chunk and reuses scratch memory by lifetime slot.
- Stateless nodes process all rows at once. Attention writes KV first, then reads by absolute position under the causal mask. Convolution and delta rules advance row by row within their own channel or head.
- The LM head computes only the last row of the final output or of a prefix boundary. Generate keeps one hidden row; a Full readout keeps the history and is quoted separately.
- With prefixes enabled, a chunk is cut at page boundaries, and the KV and recurrent snapshots must line up.
- All tokens, frontiers and page needs are validated before submission. On failure, page tables and leases roll back, and copy pins are held until the device fence.

Operators cover embedding, RMSNorm and QK norm, partial RoPE and MRoPE, GQA with attention gates, causal convolution, GatedDeltaNet, gated norm, SwiGLU, residuals, the LM head and MoE. `python3 tools/check/coverage.py` lists which backend covers which operator.

## 15.5 MoE

The graph contains routing, the projections of the chosen experts and their weighted sum. Routing stays on the GPU and only the top-k experts are computed, but all expert weights stay resident: top-k reduces computation, not residency in proportion. Top-k normalization can be switched, and shared experts, sigmoid gates and layers with a plain MLP are supported. Experts may be separate matrices or a merged expert bank, in BF16, per-channel or per-block FP8, or raw GGUF blocks. There is no expert offload to the CPU and no expert parallelism.

When the full weights do not fit one GPU, the implementation is validated with a model that keeps the computation structure and the real attention head size but shrinks the layers, hidden size, vocabulary and number of experts, and is compared with an independent reference. `examples/qwen-moe-*` and `examples/qwen-next-moe-*` are such models. `tools/fixtures/export-moe-golden.py` generates their golden output with an F32 eager forward pass in Transformers, and the `cuda-moe-check` example checks them on a device. They give a repeatable regression test for correctness, and say nothing about the capacity, long-context behavior or performance of a large model.
