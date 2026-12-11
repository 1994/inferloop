# 新增模型家族接入指南（ModelFamily + 正交 ModelSpec）

本文说明如何在不修改 `runtime`、`scheduler`、`frontdoor`、`compiler` 或后端调度代码的前提下，接入一个新的模型系列（及其全部衍生品：生成、混合、多模态、向量编码、重排）。

核心设计原则：**一个系列一个 `ModelFamily` 入口 + 三组完全正交的能力轴**。

- **唯一注册入口（`ModelFamily`）**：按模型系列组织（如 `providers/qwen/` 统一承接 Qwen3 / Qwen3.5 / Qwen4 / Qwen-VL / Qwen-Embedding，`providers/gemma/` 统一承接 Gemma / EmbeddingGemma），在 `ModelRegistry` 注册**这一处**即自动挂齐 HF/Safetensors、GGUF（含 mmproj）与 MLX 适配。
- **骨架与任务头正交（`ModelSpec`）**：**掩码与状态方向**（`ModelSpec::causal` vs `ModelSpec::bidirectional`）与 **任务头**（`.with_language_model` / `.with_embedding` / `.with_head(Head::Rank)`）完全解耦，既覆盖“因果生成”“双向向量”，也原生覆盖“因果无 `lm_head` 向量”（如 `Qwen3-Embedding`、`Qwen3-VL-Embedding`）。
- **格式与硬件解耦**：模型侧只声明“我认识哪些权重格式”（可选能力，不实现即不支持）；某个硬件后端能不能跑该格式由 `BackendProvider::formats()` 决定（例如 `MetalBackend::FORMATS` 包含 `Mlx`，`CudaBackend::FORMATS` 不包含 `Mlx`，CUDA 加载 MLX 会在开包前直接拒绝）。

相关代码位置：

| 内容 | 位置 |
|---|---|
| 核心扩展契约（`ModelProvider` / `ImportedModel`） | [crates/foundation/spi/src/model.rs](../../crates/foundation/spi/src/model.rs) |
| 统一家族入口（`ModelFamily`） | [crates/model/package/src/providers/family.rs](../../crates/model/package/src/providers/family.rs) |
| 正交模型规格 Builder（`ModelSpec`） | [crates/model/package/src/providers/spec.rs](../../crates/model/package/src/providers/spec.rs) |
| 统一注册表（`ModelRegistry`） | [crates/model/package/src/providers/registry.rs](../../crates/model/package/src/providers/registry.rs) |
| Qwen 系列参考（Decoder / Hybrid / VL / Qwen3-Embedding / Qwen4 / GGUF / MLX） | [crates/model/package/src/providers/qwen.rs](../../crates/model/package/src/providers/qwen.rs) |
| Gemma 系列参考（双向 PLE Encoder / Gemma4 Vision / GGUF） | [crates/model/package/src/providers/gemma.rs](../../crates/model/package/src/providers/gemma.rs) |
| Inkling 系列参考（循环 `BlockResidual` 拓扑 / 自定义状态 / GGUF） | [crates/model/package/src/providers/inkling.rs](../../crates/model/package/src/providers/inkling.rs) |
| 执行图配方（`decoder` / `encoder` / `block_residual`） | [crates/model/recipes/src/lib.rs](../../crates/model/recipes/src/lib.rs) |
| 模型输入准备（Tokenizer / Chat / Tool / Image / Video） | [crates/model/input/src/lib.rs](../../crates/model/input/src/lib.rs) |

---

## 1. 正交能力矩阵：一个系列内的全部衍生品如何落位

| 轴 | 选项 | API | 平台自动提供 / 强制校验 |
|---|---|---|---|
| **轴 1：骨架（必选）** | 因果 Decoder / Hybrid | `ModelSpec::causal(id, geometry)` | 按 `Mixer` 自动推导 `Decoder`/`Hybrid` 及每层 `AttentionKv`/`LinearAttention`/`Conv` 状态（特殊拓扑可用 `.with_state(...)` 覆盖） |
| **轴 1：骨架（必选）** | 双向 Encoder | `ModelSpec::bidirectional(id, geometry)` | 强制 `BackboneKind::Encoder`、无 KV 状态、禁止 `tied_embeddings` |
| **轴 2：任务头（至少选一项，可组合）** | 文本生成（有 `lm_head`） | `.with_language_model(tied_embeddings)` | 挂 `Head::LanguageModel`；`decoder::lower` 绑定 `lm_head.weight`（或复用 `embed_tokens`） |
| **轴 2：任务头（至少选一项，可组合）** | 向量编码（Embedding） | `.with_embedding(embedding_dim, default_pooling)` | 挂 `Head::Embedding` 并把 `default_pooling`（如因果模型 `Pooling::Last`、双向模型 `Pooling::Mean`）直通 `/v1/embeddings`；不含 `LanguageModel` 时 `decoder::lower` 自动省去 `lm_head` |
| **轴 2：任务头（至少选一项，可组合）** | 重排 / 决策 | `.with_head(Head::Rank)` / `.with_head(Head::Decision)` | `NativeWorkloads` 按 `ModelIr.heads` 自动接管规划与打分 |
| **轴 3：增强能力（可选）** | 多模态视觉/视频 | `.with_modality_plan(plan)` 或 `.with_ple_encoder(topo)` | 自动登记 `ModelIr.modalities`、累加 `media_features`、并在 `.build()` 校验编码器几何 |
| **轴 3：增强能力（可选）** | 推测解码草稿头 | `.with_speculation(DraftHead { .. })` + `draft_graph()` | `draft_layers` 与 `speculation` 锁步同步，防止漂移 |
| **轴 3：增强能力（可选）** | 精度偏好 / 设备要求 / 采样预设 | `.with_precision(...)` / `.with_requirements(...)` / `generation_policy()` | 加载期按设备能力自动解析精度；采样按「包默认 → 家族模式 → 请求覆盖」三层解析 |
| **权重格式（可选能力）** | HF Safetensors（默认）/ GGUF / MLX | `ModelFamily::gguf_architectures()` / `gguf_projectors()` / `mlx_architectures()` | 一次注册全部自动并入 `ModelRegistry`；硬件执行由 `BackendProvider::formats()` 独立门控 |

典型衍生品映射一目了然：

| 模型衍生品 | 骨架 | 任务头 | 执行配方 |
|---|---|---|---|
| **Qwen3 / Qwen3.5 / Qwen4 / Qwen-VL** | `ModelSpec::causal` | `.with_language_model(tied)`（+ `.with_modality_plan`） | `decoder::lower` |
| **Qwen3-Embedding (`Qwen3Model`)** | `ModelSpec::causal` | `.with_embedding(None, Pooling::Last)`（无 `lm_head`） | `decoder::lower` |
| **EmbeddingGemma 2** | `ModelSpec::bidirectional` | `.with_ple_encoder(topo).with_embedding(Some(dim), Pooling::Mean)` | `encoder::lower` |
| **Inkling 2** | `ModelSpec::causal` | `.with_language_model(false).with_topology(BlockResidual)` | `block_residual::lower` |

---

## 2. 范例：在一个系列内同时接入生成 + 向量衍生品

新建 `crates/model/package/src/providers/acme.rs`（系列较大时建 `providers/acme/mod.rs`）：

```rust
use crate::providers::family::ModelFamily;
use crate::providers::spec::{BackboneGeometry, ModelSpec};
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{DataflowGraph, FeedForward, Mixer, ModelIr, Pooling, PositionSpec, Rotary};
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
    #[serde(default)]
    architectures: Vec<String>,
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
        // 同一系列下的生成版与向量版由同一个 Family 统一认领，内部按 `architectures` 分流。
        &["acme", "AcmeForCausalLM", "AcmeModel"]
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
        // 共享骨架解析，仅按衍生品类型挂载不同任务头：
        let spec = ModelSpec::causal(id, geometry);
        if cfg.architectures.iter().any(|a| a == "AcmeModel") {
            // 因果向量模型：无 lm_head，/v1/embeddings 默认走 Pooling::Last
            spec.with_embedding(None, Pooling::Last).build()
        } else {
            // 自回归生成模型：挂 Head::LanguageModel 与 lm_head
            spec.with_language_model(cfg.tie_word_embeddings).build()
        }
    }

    fn graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        // `decoder::lower` 会自动根据 `model.heads` 决定是否绑定 `lm_head.weight`。
        lower(model)
    }
}

// 仅支持 HF Safetensors 时空实现即可；要支持 GGUF / MLX 就覆盖对应方法返回 adapter。
impl ModelFamily for AcmeProvider {}
```

双向编码器（如 `EmbeddingGemma 2`）的写法完全对称，把起点换成 `ModelSpec::bidirectional(id, geometry)` 并在 `graph()` 调用 `infer_model_recipes::encoder::lower(model)`，参考 [gemma.rs](../../crates/model/package/src/providers/gemma.rs)。

---

## 3. 可选格式能力：挂接 GGUF 与 MLX

权重格式适配直接挂在同一个 `ModelFamily` 上，不再修改任何全局数组：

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

    fn mlx_architectures(&self) -> &'static [&'static MlxLayout] {
        const LAYOUTS: &[&MlxLayout] = &[&mlx::ACME_MLX];
        LAYOUTS
    }
}

// MLX 布局是数据，不写代码：照抄 `mlx_lm.models.<model_type>` 的 `sanitize`。
pub static ACME_MLX: MlxLayout = MlxLayout {
    model_type: "acme",
    renames: &[],                        // 规范名前缀 → 存储名前缀，第一条命中生效
    root: "",                            // 没有命中任何改名时加的前缀
    plus_one_norms: &[],                 // 转换器存成 `1 + w` 的一维 norm 的后缀
    stacked_experts: Some("switch_mlp"), // mlx_lm 把路由专家堆叠到的模块；不堆叠时为 None
};
```

- 声明支持 GGUF 时，编译器强制完整实现 `GgufArchitecture`（`name` / `config` / `tensor` / `validate`）；
- 声明支持 MLX 时，填一个 `MlxLayout`：改名、norm 加 1、专家堆叠都是数据。堆叠的专家库（data、scales、biases）由平台按专家切成视图绑定，家族不写绑定代码；
- 平台兼容性由后端的 `BackendProvider::formats()` 独立门控：例如 CUDA 未声明 `CheckpointFormat::Mlx`，即使家族声明了 `MlxLayout`，在 CUDA 上打开 MLX 包也会在加载前显式返回 `Unsupported`，无需给模型层写平台条件编译。

---

## 4. 注册（唯一一处）

- **内置家族**：在 [registry.rs](../../crates/model/package/src/providers/registry.rs) 的 `builtin_families()` 里追加 `Arc::new(AcmeProvider)`，HF、GGUF、MLX 一次全部注册。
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

`register_family` 先校验全部 HF/GGUF/MLX 名称冲突再写入，冲突时原子回滚不污染已有注册项。

---

## 5. 权重命名与输入扩展

- **HF 权重命名**：通用包层不假设前缀，由 `ModelProvider` 的 5 个钩子声明：`weight_prefixes()`、`anchor_slot()`、`weight_source(slot, prefix)`、`padded_rows(slot)`，以及 `stored_tensor_name(canonical)`。最后一个钩子只在包里找不到规范名时才会被查询，用于检查点给同一个张量起了不同名字的情况（例如 Qwen3-Omni 把视觉 merger 存为 `ln_q`/`mlp.0`/`mlp.2`/`merger_list`）。这样改名只发生在包这一层，backend 始终按规范名读取。
- **分组件目录的包**：根目录没有 `config.json`、各子目录各带一份配置时，`PackageSource` 会选出唯一一个被已注册 provider 认领的组件作为模型，配置、量化元数据和分片都从该组件目录读取；tokenizer、chat 模板和预处理配置先在根目录找，再到该组件目录找。若有多个组件被认领，打开时报错并列出它们的名字。
- **输入准备与工具方言**：新的 chat 模板行为、工具方言或视觉预处理器扩展在轻量 crate [crates/model/input](../../crates/model/input/src/lib.rs)；`frontdoor` 通过 `infer-model-input` 消费模型无关接口，禁止在 HTTP 层写具体模型分支（由 `tools/check/layout.py` 强制门禁）。

---

## 6. 验证清单

1. **导入与图构建单测**（无需权重）：验证每个衍生品变体（生成 / 向量 / 多模态）产出的 `BackboneKind`、`heads`、`default_pooling()`、`state`、`modalities` 与 `graph()` 权重槽；验证非法或未建模配置返回 `InvalidInput`/`Unsupported`。
2. **注册表完整性测试**：`ModelRegistry::try_builtin()` 必须零冲突通过，覆盖 `resolve`、GGUF 与 MLX 路由。
3. **元数据预检**：
   ```sh
   cargo run -p infer-cli -- inspect-model --config path/to/config.json --index path/to/model.safetensors.index.json
   cargo run -p infer-cli -- inspect-package --package path/to/package
   ```
4. **算子覆盖**：模型尽量只用已有的 `TensorOp`，这样第一天就能在所有后端上正确运行（组合优先，见[降低新模型接入成本](../plans/engineering/model-integration.md)）。确实需要新算子时，必须同时提供 CPU 参考（`crates/testing/cpu/reference-ops`）；还没实现它的后端要登记在 `tools/check/coverage.py` 的 `UNSUPPORTED` 里。`python3 tools/check/coverage.py` 会打印每个后端的覆盖数，并拒绝未登记的缺口。新算子的逐元素数学（激活、截断、门控之类）写进 `crates/backend/kernel-api/include/infer_math.h`，CUDA 和 Metal 的 kernel 都调用它，只各自写索引、归约和启动；CUDA kernel 引用它时要在 `tools/cuda/kernels.json` 的 `includes` 里登记，头文件改动后必须重新生成 PTX。组合出的节点序列如果是热点，不要在后端 capture 里手写模式匹配，而是在 `infer_ir::FusedRun` 里加一种融合模式：它的语义就是被覆盖节点的组合，CPU 参考不用改，各后端通过 `FusedRun::at` 识别，有对应 kernel 就融合，没有就逐节点执行。
5. **门禁与真机验收**：
   - 运行 `make check-tools` 与 `make check-rust`（更新 `tools/check/test-inventory.json`）；
   - 按 [模型执行](model-execution.md) 与 [硬件与模型调优指南](tuning-new-hardware-and-models.md) 完成 Metal / CUDA 真机数值与性能验收。

---

## 7. 边界与约束

- 只认领能完整导入和执行的架构；`architectures()` 为静态列表，不支持通配，重叠在注册期拒绝。
- 配置字段默认按可选/`null` 处理，避免被不同导出器的空字段打断。
- provider 不持有设备内存、不编排调度、不直接依赖具体后端；后端按 IR 能力、形状和 `BackendFormats` 自主选择 kernel，不支持的算子或格式必须显式报错。
- 动态加载（C ABI/WASM）与独立分发属于后续工作，见 [ADR-0003](../adr/0003-model-providers.md) 与 [Backend 能力与扩展](../architecture/backends.md)。
