# 16. Adding a model

English | [简体中文](../zh/models/adding-a-model.md)

This guide takes you from a checkpoint to a pull request that adds support for its architecture. It is written for someone who has not worked on inferloop before.

Most models need one Rust file and no kernel: you describe the model, and the scheduler, KV cache, compiler, backends and APIs work from that description. Adding a model does not change `runtime`, `scheduler`, `frontdoor`, `compiler` or the backends' scheduling code. If you find yourself editing one of those, or adding a branch on a model name there, stop and open an issue first.

**Steps:** [decide what you need](#161-decide-what-you-need) · [read the checkpoint](#162-read-the-checkpoint) · [write the family](#163-write-the-family) · [map the weights](#164-map-the-weights) · [tokenizer and input](#165-tokenizer-chat-and-media-input) · [GGUF and MLX](#166-gguf-and-mlx) · [operators and kernels](#167-operators-and-kernels) · [test](#168-test) · [validate on a GPU](#169-validate-on-a-gpu) · [open the pull request](#1610-pull-request-checklist)

## The pieces

```text
config.json ── ModelProvider::import ──→ ImportedModel (ModelIr)         infer-model-providers
ModelIr ────── ModelProvider::graph ───→ DataflowGraph                   infer-model-recipes
checkpoint ─── weight hooks / adapters → canonical weight slots          infer-models (package layer)
graph ──────── compiler → backend ─────→ kernels chosen by capability    no model names from here on
```

| What | Where |
|---|---|
| The contract you implement: `ModelProvider`, `ImportedModel` | [crates/foundation/spi/src/model.rs](../../crates/foundation/spi/src/model.rs) |
| One registration for all formats: `ModelFamily`, `FormatSupport` | [crates/model/package/src/providers/family.rs](../../crates/model/package/src/providers/family.rs) |
| Builder for the model description: `ModelSpec`, `BackboneGeometry` | [crates/model/providers/src/spec.rs](../../crates/model/providers/src/spec.rs) |
| Layer and position types: `Mixer`, `FeedForward`, `PositionSpec`, `Topology` | [crates/foundation/ir/src](../../crates/foundation/ir/src/lib.rs), in `model.rs` and `topology.rs` |
| Graph recipes: `decoder`, `encoder`, `block_residual`, `hyper_connection` | [crates/model/recipes/src/lib.rs](../../crates/model/recipes/src/lib.rs) |
| List of built-in families: `builtin_families()` | [crates/model/providers/src/registry.rs](../../crates/model/providers/src/registry.rs) |
| Registry and collision checks: `ModelRegistry` | [crates/model/package/src/providers/registry.rs](../../crates/model/package/src/providers/registry.rs) |
| Tokenizer, chat templates, tool dialects, image and video input | [crates/model/input/src/lib.rs](../../crates/model/input/src/lib.rs) |

Families to learn from:

| Family | Read it for |
|---|---|
| **[acme-family.rs](../../crates/model/providers/examples/acme-family.rs)** | **The smallest complete family.** CI compiles it. Start here |
| [qwen.rs](../../crates/model/providers/src/qwen.rs) | Decoder, hybrid, MoE, vision, embedding variant, MTP head, GGUF and MLX |
| [gemma.rs](../../crates/model/providers/src/gemma.rs) | A bidirectional embedding encoder with a vision tower and GGUF |
| [inkling.rs](../../crates/model/providers/src/inkling.rs) | An unusual topology (looped block residuals) and its GGUF adapter |

## 16.1 Decide what you need

Get `config.json` and the reference implementation, usually in Transformers, and answer these in order. Stop at the first that applies.

1. **Is the architecture already claimed?** Compare the `architectures` and `model_type` of the configuration with the lists in `architectures()` of the families above. A fine-tune of a supported model should simply load:

   ```sh
   cargo run -p infer-cli -- inspect-model --config /path/to/config.json
   ```

2. **Is it a variant of an existing family?** The same layers with another head, or one more configuration field, belongs in that family. Extend its `import` and its `architectures()` list; do not copy the family.
3. **Is it a new combination of known parts?** If every layer is attention, linear attention (Gated DeltaNet), a dense or MoE feed-forward block and RMSNorm, in an arrangement that a recipe already lowers, write a new family and **no kernel**. This is the usual case.
4. **Does it connect layers in a new way?** Write a new recipe in `crates/model/recipes` from existing `TensorOp`s.
5. **Does it need mathematics that no operator has?** Then it needs a new operator, with a CPU reference and kernels. See [16.7](#167-operators-and-kernels), and open an issue before you start.

What a `ModelSpec` can describe:

| Axis | Options | API |
|---|---|---|
| Backbone (required) | Causal decoder or hybrid. Layer state is derived from each `Mixer`; `.with_state(...)` overrides it for a special topology | `ModelSpec::causal(id, geometry)` |
| | Bidirectional encoder. Has no KV state and cannot tie embeddings | `ModelSpec::bidirectional(id, geometry)` |
| Task head (at least one, can be combined) | Text generation; binds `lm_head.weight`, or reuses `embed_tokens` when tied | `.with_language_model(tied_embeddings)` |
| | Embedding, with its default pooling (`Pooling::Last` for causal models, `Pooling::Mean` for encoders). Without a language-model head no `lm_head` is bound | `.with_embedding(dim, pooling)` |
| | Rerank or decision | `.with_head(Head::Rank)`, `.with_head(Head::Decision)` |
| Optional | Images and video | `.with_modality_plan(plan)`, or `.with_ple_encoder(topology)` |
| | A speculative draft head, together with `draft_graph()` | `.with_speculation(DraftHead { .. })` |
| | Precision, device requirements, layer topology | `.with_precision(..)`, `.with_requirements(..)`, `.with_topology(..)` |

How existing models use it:

| Model | Backbone | Heads | Recipe |
|---|---|---|---|
| Qwen3, Qwen3.5, Qwen3-VL | `causal` | `.with_language_model(tied)`, plus `.with_modality_plan` for vision | `decoder::lower` |
| Qwen4 | `causal` with `Topology::HyperConnection` | `.with_language_model(tied)` | `hyper_connection::lower` |
| Qwen3-Embedding (`Qwen3Model`) | `causal` | `.with_embedding(None, Pooling::Last)` | `decoder::lower` |
| EmbeddingGemma 2 | `bidirectional` | `.with_ple_encoder(topology).with_embedding(Some(dim), Pooling::Mean)` | `encoder::lower` |
| Inkling 2 | `causal` with a block-residual topology | `.with_language_model(false)` | `block_residual::lower` |

## 16.2 Read the checkpoint

Collect four things before you write code:

- **Every field of `config.json`.** Sort them into fields you model, fields that do not affect inference, and fields that change the computation but that you will not support. The last group must be refused with an error. A field that is silently ignored gives plausible but wrong output, and that is the most expensive mistake in this work.
- **Tensor names and shapes.** List them from the index or the headers, without loading the weights:

  ```sh
  python3 - /path/to/model.safetensors <<'PY'
  import json, struct, sys
  with open(sys.argv[1], "rb") as file:
      header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
  for name, tensor in sorted(header.items()):
      if name != "__metadata__":
          print(tensor["dtype"], tensor["shape"], name)
  PY
  ```

- **The forward pass** of the reference: where the norms are, the rotary fraction and theta, QK norm, gates, scales, the activation, and whether anything accumulates in F32.
- **Text assets:** `tokenizer.json`, the chat template, and the EOS and sampling defaults in `generation_config.json`.

## 16.3 Write the family

Run the example first. It registers a decoder and its embedding variant next to the built-in families, and prints the graph and the tensors the recipe binds:

```sh
cargo run -p infer-model-providers --example acme-family
```

```text
Decoder with [LanguageModel]: 21 nodes
  [1024, 64] model.embed_tokens.weight
  [64] model.layers.0.input_layernorm.weight
  [64, 64] model.layers.0.self_attn.q_proj.weight
  ...
  [1024, 64] lm_head.weight
```

Copy it to `crates/model/providers/src/<family>.rs`, make the family struct `pub(crate)`, delete `main` and `CONFIG`, import `BackboneGeometry` and `ModelSpec` from `crate`, and replace its parts:

- **`metadata()`** names the provider and its SPI version. Choose an ID and a name that no other family uses; the built-in IDs are the `ProviderId` values in `crates/model/providers/src`.
- **`architectures()`** lists the exact `architectures` and `model_type` values you can import and run completely. There are no wildcards, and two families claiming one value is an error at registration.
- **`import()`** parses the configuration into a `BackboneGeometry` and builds a `ModelSpec`. Treat fields as optional where exporters differ or write `null`. Return `Error::invalid` for a malformed configuration and `Error::unsupported` for one you do not model.
- **`graph()`** calls a recipe:

  ```rust
  fn graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
      decoder::lower(model)
  }
  ```

- **`generation_policy()`** is optional and supplies sampling presets for the family's modes. Package defaults come first, then these presets, then the request.

Then register it once. Declare the module in [lib.rs](../../crates/model/providers/src/lib.rs), then import the family and add it to `builtin_families()` in [registry.rs](../../crates/model/providers/src/registry.rs):

```rust
Arc::new(AcmeFamily),
```

That one line installs Safetensors, GGUF and MLX support together. To keep a family in your own program instead, call `registry.register_family(Arc::new(AcmeFamily))` on a `builtin_registry()` and open packages with `ModelPackage::open_with(&registry, root, ModelId::ONE)`. Registration checks every name before it writes, so a conflict leaves the registry unchanged.

A provider holds no device memory, schedules nothing and does not depend on a concrete backend.

## 16.4 Map the weights

Recipes bind **canonical slots** such as `layers.0.self_attn.q_proj.weight`. Compare the names and shapes the example prints with the list from step 16.2. If they agree, there is nothing to do. If not, override a hook of `ModelProvider`; never rename in a backend:

| Hook | Default | Override when |
|---|---|---|
| `weight_prefixes()` | `["model.", ""]` | The backbone is stored under another prefix, such as `language_model.` |
| `anchor_slot()` | `embed_tokens.weight` | Another tensor has to decide which prefix is in use |
| `weight_source(slot, prefix)` | `prefix + slot`, with `lm_head.weight` at the root | One slot has an unusual name |
| `stored_tensor_name(canonical)` | `None` | Checkpoints spell a tensor differently. Consulted only when the canonical name is missing |
| `padded_rows(slot)` | `false` | A table is padded past the vocabulary size |

Then check the bindings of a real package. This reads headers only, needs no GPU and reports missing tensors and wrong shapes:

```sh
cargo run -p infer-cli -- inspect-package --package /path/to/model
```

The package layer also reads supported FP8, NVFP4 and MXFP8 layouts, so a quantized checkpoint normally needs no code in the family. [Weight and KV encodings](weight-formats.md) *(Chinese)* lists the layouts.

## 16.5 Tokenizer, chat and media input

- A package with `tokenizer.json` gets the text routes, and one with a chat template gets Chat Completions. Usually there is nothing to write.
- A new tool-call dialect, chat behavior or image preprocessor goes in [crates/model/input](../../crates/model/input/src/lib.rs). The HTTP layer must not name a model; `tools/check/layout.py` enforces this.
- For vision, describe the tower in a `ModalityPlan` with its placeholder tokens. A tower with the shape that `ModalityEncoder` describes needs no backend change. See [Multimodal input](multimodal.md).

## 16.6 GGUF and MLX

Every family must state its position on each container; not answering does not compile. Starting with `Unsupported` and a real reason is fine:

```rust
fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
    FormatSupport::Unsupported("not mapped: no GGUF conversion has been validated")
}
```

To add GGUF, implement `GgufArchitecture` in `crates/model/providers/src/<family>/gguf.rs` and return it from `FormatSupport::Adapters(&[...])`. The platform parses the container, the tokenizer and the quantized blocks. The adapter does three things:

1. `config()` builds the same Hugging Face configuration that `import` reads, from the `{arch}.*` metadata. Take the layer counts from `LayerPlan`. A missing `output.weight` means tied embeddings.
2. `tensor()` maps each stored name to a canonical slot. Try `common_block_field` first, then your own names, and state what llama.cpp's converter did to the values. Every stored tensor needs a destination.
3. `validate()` refuses a conversion that cannot be undone while loading.

A vision projector (`mmproj`) is a `GgufProjector`, and the architecture must also return `true` from `accepts_vision()`. An MLX layout is a static `MlxLayout` with its renames. Whether a backend can run a format is declared separately in `BackendDescription::formats`: Metal runs MLX, CUDA does not.

These examples inspect a GGUF file without a GPU:

```sh
cargo run -p infer-model-providers --example gguf-config  -- model.gguf   # the synthesized configuration
cargo run -p infer-model-providers --example gguf-package -- model.gguf   # slots by format
cargo run -p infer-model-providers --example gguf-graph   -- model.gguf   # the graph
```

## 16.7 Operators and kernels

**You need no kernel when the graph uses only existing `TensorOp`s.** Backends choose kernels by operator, shape, dtype and device capability, never by model. Check the coverage:

```sh
python3 tools/check/coverage.py
```

It prints how many operators the CPU reference, CUDA and Metal implement, and its source lists the gaps (`UNSUPPORTED`) and the variants a backend refuses. An operator that one backend lacks means the model fails to load there with an explicit error. Say so in the pull request.

**If the model works but one sequence of operators is slow,** do not match the pattern by hand in a backend. Add a fused pattern to `infer_ir::FusedRun`. Its meaning is the composition of the nodes it covers, so the CPU reference does not change, and a backend without a kernel for it still runs the nodes one by one.

**If you really need new mathematics,** one change contains all of this:

1. The `TensorOp` in [dataflow.rs](../../crates/foundation/ir/src/dataflow.rs), with its shape rules.
2. An independent CPU reference in [crates/testing/cpu/reference-ops](../../crates/testing/cpu/reference-ops/src/lib.rs). It is the definition of correct.
3. Kernels for CUDA and Metal. Put elementwise mathematics in `crates/backend/kernel-api/include/infer_math.h`, which both call. A new CUDA kernel is a fatbin target in [CMakeLists.txt](../../crates/backend/cuda-kernels/CMakeLists.txt); the build tracks its headers.
4. An entry in `UNSUPPORTED` in [coverage.py](../../tools/check/coverage.py), with the reason, for a backend that does not implement it yet.

[Backend contracts](../backends/overview.md) and the [CUDA](../backends/cuda.md) and [Metal](../backends/metal.md) chapters *(Chinese)* cover kernels in detail.

## 16.8 Test

Start with tests that need no GPU and no download. Put them in [crates/model/providers/tests/integration](../../crates/model/providers/tests/integration/main.rs); [model_family.rs](../../crates/model/providers/tests/integration/model_family.rs) has examples to copy.

| Test | What it proves |
|---|---|
| Import and graph, for each variant | `BackboneKind`, heads, default pooling, state, modalities and the weight slots of `graph()` |
| Refusals | Malformed and unmodelled configurations return `InvalidInput` or `Unsupported` |
| Registry | `builtin_registry()` still builds without a conflict and resolves your names. Update the expected families in `builtin_registry_registers_every_family_without_conflicts` |
| Each GGUF or MLX adapter | Synthesized configuration, tensor mapping and validation. List the test in `COVERAGE` in [support_matrix.rs](../../crates/model/providers/tests/integration/support_matrix.rs); an adapter without a test fails that gate |

Then make a **tiny golden fixture**: a random model with the real structure and a few narrow layers, run through the reference implementation in F32. Copy the closest exporter, [export-qwen-golden.py](../../tools/fixtures/export-qwen-golden.py) or [export-moe-golden.py](../../tools/fixtures/export-moe-golden.py). [examples/qwen-hybrid-tiny](../../examples/qwen-hybrid-tiny/README.md) shows the result and how to set up the Python environment. Keep it to a few kilobytes and give norms, gates and scales values that are not trivial, so that an omission shows. Keep the provenance fields the exporters write (script, library versions, seed); `tools/check/golden-provenance.py` requires them.

Run what CI runs:

```sh
cargo test -p infer-model-providers
make check-tools
make check-rust
```

`make check-rust` compares the tests with a recorded [inventory](../engineering/testing.md). If it reports a difference, stage your new files with `git add` and run `python3 tools/check/test-inventory.py --record`.

## 16.9 Validate on a GPU

Work from small to large, and do not start on speed before the numbers are right.

1. **The tiny fixture.** The golden file is an F32 reference, so run Metal with an F32 KV cache instead of its F16 default:

   ```sh
   target/release/infer --backend metal --kv-cache-dtype f32 verify --package examples/<fixture> \
     --golden examples/<fixture>/golden.json --atol 0.000002 --rtol 0.00002
   ```

   If it differs, compare layer by layer and find the first layer that does. Do not widen the tolerance to make it pass. CUDA computes in BF16 and its recurrent kernels refuse very small heads, so a tiny fixture may not load there; check CUDA with the real checkpoint below.
2. **The real checkpoint.** Serve it, and compare greedy output with the reference for several prompts, including one longer than a prefill chunk and one that ends exactly on a page boundary. Small differences in BF16 can make long outputs diverge after hundreds of tokens; a difference in the first few is a bug.
3. **Behavior under load.** Run several clients at once, repeat a prompt to use the prefix cache, and cancel a request midway. `/health` must stay ready.
4. **GGUF.** Compare a BF16 GGUF with the Safetensors weights tensor by tensor and check that greedy output agrees, before you test quantized files.
5. **Quality.** Score a small set of questions against the reference engine. The [methodology](../performance/methodology.md) explains how to decide that quality has not dropped.
6. **Performance.** Measure throughput, time to first token and time per token at 1, 8 and 16 users with a release build, and compare with another engine under the same conditions. `infer diagnose --help` shows how to find slow kernels. If numbers are poor, check whether the expected fusions matched; the [new-model checklist](../performance/cuda-tuning.md#284-新模型检查表) *(Chinese)* lists them. Report cases that are slower, too.

No GPU for one backend, or for any? Open the pull request anyway and state exactly what did not run. CPU tests and a successful compile are not evidence of GPU support, and the README lists only what has been run.

## 16.10 Pull request checklist

- [ ] The family claims only architectures it imports and runs completely, and refuses configurations it does not model.
- [ ] No model name outside `crates/model` and its tests.
- [ ] Each container format has an adapter with a test, or a reason why not.
- [ ] Import, graph and refusal tests, and a tiny golden fixture with the script that generates it.
- [ ] `make check-tools` and `make check-rust` pass.
- [ ] GPU results per backend: hardware, driver, checkpoint and revision, precision, and agreement with the reference.
- [ ] Performance: what you measured and how, including cases that are slower; or what could not be measured.
- [ ] The model and weight tables in the [README](../../README.md#models-and-formats) match what was run, per backend and per format.
- [ ] No full weights, credentials or local paths in the commits.

See [CONTRIBUTING](../../CONTRIBUTING.md) for the general workflow and [Quality gates](../engineering/quality-gates.md) for every check.
