# 新增模型家族接入指南（ModelFamily + 能力规格）

本文说明如何在不修改 `runtime`、`scheduler`、`frontdoor`、`compiler` 或后端调度代码的前提下，接入一个新的模型家族。

核心设计原则是把模型接入收口成 **一个注册入口 + 两组正交的可选能力**：

- **唯一注册入口**：实现 `infer_spi::ModelProvider` 与 `infer_models::ModelFamily`，在 `ModelRegistry` 注册**这一处**即可同时挂接 HF/Safetensors、GGUF（含 mmproj）与 MLX 适配。
- **按推理能力声明**：使用强类型 Builder（`GenerateSpec` / `EmbeddingSpec`）声明模型能力，由平台自动推导 `BackboneKind`、`Head`、`StateRequirement` 并运行全量校验，避免手拼裸 `ModelIr` 漏配字段。
- **格式与硬件解耦**：模型侧只声明“我认识哪些权重格式”（均为可选能力，不实现即不支持）；某个硬件后端能不能跑该格式由 `BackendProvider::formats()` 决定（例如 `MetalBackend::FORMATS` 包含 `Mlx`，`CudaBackend::FORMATS` 不包含 `Mlx`，CUDA 加载 MLX 会在开包前直接拒绝）。

相关代码位置：

| 内容 | 位置 |
|---|---|
| 核心扩展契约（`ModelProvider` / `ImportedModel`） | [crates/foundation/spi/src/model.rs](../../crates/foundation/spi/src/model.rs) |
| 统一家族入口（`ModelFamily`） | [crates/model/package/src/providers/family.rs](../../crates/model/package/src/providers/family.rs) |
| 强类型能力 Builder（`GenerateSpec` / `EmbeddingSpec`） | [crates/model/package/src/providers/spec.rs](../../crates/model/package/src/providers/spec.rs) |
| 统一注册表（`ModelRegistry`） | [crates/model/package/src/providers/registry.rs](../../crates/model/package/src/providers/registry.rs) |
| 生成模型参考（Qwen：Decoder / Hybrid / Multimodal / GGUF / MLX） | [crates/model/package/src/providers/qwen/mod.rs](../../crates/model/package/src/providers/qwen/mod.rs) |
| 循环拓扑参考（Inkling 2：`BlockResidual` + 自定义状态 + GGUF） | [crates/model/package/src/providers/inkling.rs](../../crates/model/package/src/providers/inkling.rs) |
| 向量编码参考（EmbeddingGemma 2：`EmbeddingSpec` + PLE Vision + GGUF） | [crates/model/package/src/providers/embedding_gemma2.rs](../../crates/model/package/src/providers/embedding_gemma2.rs) |
| 模型输入准备（Tokenizer / Chat / Tool / Image / Video） | [crates/model/input/src/lib.rs](../../crates/model/input/src/lib.rs) |

---

## 1. 能力矩阵：不同模型需要填什么？

接入新模型时，先确认它具备哪些**推理能力**和**权重格式**，按表勾选即可：

| 维度 | 能力 | 接入方式 | 平台自动提供 / 强制校验 |
|---|---|---|---|
| **推理能力（必选其一）** | 文本/自回归生成（Generate） | 用 `GenerateSpec::new(id, geometry, tied_embeddings)` | 自动推导 `Decoder`/`Hybrid`、挂 `Head::LanguageModel`、按 `Mixer` 自动推导 `AttentionKv`/`LinearAttention`/`Conv` 状态；`graph()` 复用 `infer_model_recipes::decoder::lower` |
| **推理能力（必选其一）** | 双向向量编码（Embedding） | 用 `EmbeddingSpec::new(id, geometry)` | 强制 `BackboneKind::Encoder`、挂 `Head::Embedding`、清空 KV 状态、关闭 `tied_embeddings`；`graph()` 复用 `infer_model_recipes::encoder::lower` |
| **附加推理能力（可选）** | 重排 / 决策（Rerank / Decision） | 在 Builder 上追加 `.with_head(Head::Rank)` / `.with_head(Head::Decision)` | `NativeWorkloads` 按 `ModelIr.heads` 自动接管规划与打分 |
| **附加推理能力（可选）** | 多模态视觉/视频（Multimodal） | Generate 调 `.with_modality_plan(plan)`；PLE Encoder 调 `.with_ple_encoder(topo)` | 自动登记 `ModelIr.modalities`、累加 `media_features`、并在 `.build()` 校验编码器几何 |
| **附加推理能力（可选）** | 推测解码草稿头（MTP / Speculation） | 调 `.with_speculation(DraftHead { .. })` 并覆盖 `draft_graph()` | `draft_layers` 与 `speculation` 同步更新，防止漂移 |
| **附加推理能力（可选）** | 模型卡默认采样预设 | 覆盖 `ModelProvider::generation_policy()` | `infer-model-input` 自动按「包默认 → 家族模式预设 → 请求覆盖」三层解析 |
| **权重格式（默认支持）** | HF Safetensors（FP32/BF16/FP16/FP8/NVFP4） | `ModelProvider` 自带；按需覆盖 `weight_prefixes()` / `anchor_slot()` / `weight_source()` / `padded_rows()` | `QuantizedPackage` / `ModelPackage` 自动绑定与预算预检 |
| **权重格式（可选）** | GGUF（含 mmproj 视觉投影） | 实现 `GgufArchitecture`（可选 `GgufProjector`），从 `ModelFamily::gguf_architectures()` / `gguf_projectors()` 返回 | 注册家族时自动并入 `ModelRegistry::gguf()`；冲突时原子回滚 |
| **权重格式（可选）** | MLX 仿射量化 | 实现 `MlxArchitecture`，从 `ModelFamily::mlx_architectures()` 返回 | 注册家族时自动并入 `ModelRegistry::mlx()`；仅在声明支持 `Mlx` 的后端（如 Metal）执行 |

---

## 2. 范例 A：接入生成模型（Generate）

新建 `crates/model/package/src/providers/acme.rs`：

```rust
use crate::providers::family::ModelFamily;
use crate::providers::spec::{BackboneGeometry, GenerateSpec};
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{DataflowGraph, FeedForward, Mixer, ModelIr, PositionSpec, Rotary};
use infer_model_recipes::decoder::lower;
use infer_spi::{ImportedModel, ModelProvider, ProviderMetadata, SPI_VERSION};
use serde::Deserialize;
use std::num::NonZeroU64;

const PROVIDER: ProviderId = ProviderId::from_nonzero(match NonZeroU64::new(5) {
    Some(id) => id,
    None => NonZeroU64::MIN,
});

#[derive(Deserialize)]
struct AcmeConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
}

pub struct AcmeProvider;

impl ModelProvider for AcmeProvider {
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata {
            id: PROVIDER,
            name: "acme-hf-config".into(),
            spi_version: SPI_VERSION,
        }
    }

    fn architectures(&self) -> &'static [&'static str] {
        // HF `architectures` 与 `model_type` 都列出，配置里命中任一即可路由。
        &["acme", "AcmeForCausalLM"]
    }

    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        let cfg: AcmeConfig =
            serde_json::from_slice(config).map_err(|e| Error::invalid(e.to_string()))?;
        let mixers = vec![
            Mixer::Attention {
                query_heads: cfg.num_attention_heads,
                kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                sliding_window: None,
                output_gate: false,
                qk_norm: true,
            };
            cfg.num_hidden_layers
        ];
        let geometry = BackboneGeometry {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            max_sequence: cfg.max_position_embeddings,
            mixers,
            feed_forward: FeedForward::Dense {
                intermediate: cfg.intermediate_size,
            },
            position: PositionSpec::Rotary(Rotary {
                rope_theta: 10_000.0,
                rotary_fraction: 1.0,
                multimodal_sections: Vec::new(),
                interleaved: false,
            }),
            norm_epsilon: cfg.rms_norm_eps,
        };
        // 自动推导 BackboneKind::Decoder、Head::LanguageModel 与每层 AttentionKv 状态并做全量校验。
        GenerateSpec::new(id, geometry, cfg.tie_word_embeddings).build()
    }

    fn graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        lower(model)
    }
}

// 仅支持 HF Safetensors 时空实现即可；要支持 GGUF / MLX 就覆盖对应方法返回 adapter。
impl ModelFamily for AcmeProvider {}
```

如果该家族还包含以下扩展，只需在同一处追加链式调用或方法，无需改动任何其他 crate：

- **Hybrid（注意力 + 线性注意力）**：在 `mixers` 中混入 `Mixer::LinearAttention { .. }`，`GenerateSpec` 会自动将 `backbone` 设为 `BackboneKind::Hybrid` 并推导每层 `LinearAttention` + `Conv` 状态。
- **自定义拓扑**（例如循环层 `BlockResidual`）：使用 `.with_topology(topology).with_state(custom_state)`，参考 [inkling.rs](../../crates/model/package/src/providers/inkling.rs)。
- **量化精度偏好**：调 `.with_precision(PrecisionPolicy::Preferred(vec![PrecisionPlan::nvfp4_block(), PrecisionPlan::bf16()]))`。
- **多模态视觉/视频**：调 `.with_modality_plan(ModalityPlan { modality, placeholder_tokens, encoder })`，`GenerateSpec::build()` 会自动校验编码器几何并设置 `media_features`。
- **推测解码草稿头**：调 `.with_speculation(DraftHead { prefix, layers, fusion })` 并实现 `draft_graph()`。

---

## 3. 范例 B：接入向量编码 / 重排模型（Embedding / Rerank）

```rust
use crate::providers::family::ModelFamily;
use crate::providers::spec::{BackboneGeometry, EmbeddingSpec};
use infer_core::{ModelId, Result};
use infer_ir::{DataflowGraph, Head, ModelIr};
use infer_model_recipes::encoder::lower;
use infer_spi::{ImportedModel, ModelProvider, ProviderMetadata};

impl ModelProvider for AcmeEmbedProvider {
    fn metadata(&self) -> ProviderMetadata { /* ... */ }
    fn architectures(&self) -> &'static [&'static str] {
        &["acme_embed", "AcmeEmbedModel"]
    }

    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        let geometry: BackboneGeometry = parse_embed_geometry(config)?;
        // 强制 BackboneKind::Encoder、Head::Embedding、state = []、tied_embeddings = false。
        EmbeddingSpec::new(id, geometry)
            .with_embedding_dim(768)
            // 如果同时支持 cross-encoder 重排，直接追加 Head::Rank：
            .with_head(Head::Rank)
            .build()
    }

    fn graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        lower(model)
    }
}

impl ModelFamily for AcmeEmbedProvider {}
```

带 PLE 投影与视觉编码的完整范例见 [embedding_gemma2.rs](../../crates/model/package/src/providers/embedding_gemma2.rs)。

---

## 4. 可选格式能力：挂接 GGUF 与 MLX

权重格式适配与模型家族绑定在同一个 `ModelFamily` 上，不需要去修改任何全局静态数组：

```rust
impl ModelFamily for AcmeProvider {
    fn gguf_architectures(&self) -> &'static [&'static dyn GgufArchitecture] {
        const ADAPTERS: &[&dyn GgufArchitecture] = &[&gguf::ACME_GGUF];
        ADAPTERS
    }

    fn gguf_projectors(&self) -> &'static [&'static dyn GgufProjector] {
        const PROJECTORS: &[&dyn GgufProjector] = &[&gguf::ACME_VISION];
        PROJECTORS
    }

    fn mlx_architectures(&self) -> &'static [&'static dyn MlxArchitecture] {
        const ADAPTERS: &[&dyn MlxArchitecture] = &[&mlx::ACME_MLX];
        ADAPTERS
    }
}
```

- 一旦声明支持 GGUF，编译器强制你完整实现 `GgufArchitecture`（`name` / `config` / `tensor` / `validate`）；
- 一旦声明支持 MLX，编译器强制你完整实现 `MlxArchitecture`（`model_type` / `stored_name` / `transform`）；
- 平台/硬件兼容性由后端的 `BackendProvider::formats()` 独立门控：例如 CUDA 未声明 `CheckpointFormat::Mlx`，即使家族挂了 `MlxArchitecture`，在 CUDA 上打开 MLX 包也会在加载前显式返回 `Unsupported`，无需给模型层写平台条件编译。

---

## 5. 注册（唯一一处）

- **内置家族**：在 [registry.rs](../../crates/model/package/src/providers/registry.rs) 的 `builtin_families()` 数组里加一行 `Arc::new(AcmeProvider)` 即可，HF、GGUF、MLX 全部自动完成注册。
- **外部/自定义组合根**：

```rust
use infer_core::ModelId;
use infer_models::{ModelPackage, ModelRegistry, QuantizedPackage};
use std::sync::Arc;

let mut registry = ModelRegistry::builtin();
registry.register_family(Arc::new(AcmeProvider))?;
let package = ModelPackage::open_with(&registry, root, ModelId::ONE)?;
let quantized = QuantizedPackage::open_with(&registry, root, ModelId::ONE)?;
```

`register_family` 先完成全部冲突校验（HF 架构名、GGUF 架构/投影名、MLX `model_type`）再写入，任何冲突都会原子失败而不污染已有注册项。

---

## 6. 权重命名与输入扩展

- **HF 权重命名**：通用包层不假设模型前缀，通过 `ModelProvider` 的 4 个钩子声明：
  - `weight_prefixes()`：候选前缀，从最具体到最宽（默认 `&["model.", ""]`）；
  - `anchor_slot()`：用于探测命中哪个前缀的锚点槽位（默认 `"embed_tokens.weight"`）；
  - `weight_source(slot, prefix)`：把图里的 canonical slot 映射为 HF 张量名（`lm_head.weight` 默认在包根，其余加 `prefix`）；
  - `padded_rows(slot)`：词表/unembed 权重是否按对齐填充了额外尾行。
- **输入准备与工具方言**：如果新家族引入了新的 chat 模板行为、工具调用方言或编码器图像预处理，只扩展 [crates/model/input](../../crates/model/input/src/lib.rs)（不依赖权重容器）；`frontdoor` 通过 `infer-model-input` 消费模型无关接口，禁止在 HTTP 层写具体模型分支（由 `tools/check/layout.py` 强制检查）。

---

## 7. 验证清单

1. **导入与图构建单测**（无需权重）：在 `crates/model/package/src/providers/<family>/tests.rs` 验证 `import()` 产出的 `BackboneKind`、`heads`、`state`、`modalities` 与 `graph()` 权重槽数量；同时验证非法/未建模配置返回 `InvalidInput`/`Unsupported`。
2. **注册表完整性测试**：`ModelRegistry::try_builtin()` 必须零冲突通过，并覆盖 `resolve`、GGUF 与 MLX 路由。
3. **元数据预检**：
   ```sh
   cargo run -p infer-cli -- inspect-model --config path/to/config.json --index path/to/model.safetensors.index.json
   cargo run -p infer-cli -- inspect-package --package path/to/package
   ```
4. **门禁与真机验收**：
   - 运行 `make check-tools` 与 `make check-rust`（注意更新 `tools/check/test-inventory.json`）；
   - 按 [模型执行](model-execution.md) 与 [硬件与模型调优指南](tuning-new-hardware-and-models.md) 完成 Metal / CUDA 真机数值与性能验收。

---

## 8. 边界与约束

- 只认领你能完整导入和执行的架构；`architectures()` 是静态列表，不支持通配，重叠在注册期拒绝。
- 配置字段默认按可选/`null` 处理，避免被不同导出器的空字段打断。
- provider 不持有设备内存、不编排调度、不直接依赖具体后端；后端按 IR 能力、形状和 `BackendFormats` 自主选择 kernel，不支持的算子或格式必须显式报错。
- 动态加载（C ABI/WASM）与独立分发属于后续工作，见 [ADR-0003](../adr/0003-model-providers.md) 与 [Backend 能力与扩展](../architecture/backends.md)。
