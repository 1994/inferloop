# 第 16 章 接入新模型

[English](../../models/adding-a-model.md) | 简体中文

本章说明如何在不修改 `runtime`、`scheduler`、`frontdoor`、`compiler` 或后端调度代码的前提下，接入一个新的模型系列（及其全部衍生品：生成、混合、多模态、向量编码、重排）。

设计原则：一个模型系列一个 `ModelFamily` 入口，加三组相互正交的能力轴。

- **唯一注册入口（`ModelFamily`）**：按模型系列组织（如 `providers/qwen/` 统一承接 Qwen3 / Qwen3.5 / Qwen4 / Qwen-VL / Qwen-Embedding，`providers/gemma/` 统一承接 Gemma / EmbeddingGemma），在 `ModelRegistry` 注册**这一处**即自动挂齐 HF/Safetensors、GGUF（含 mmproj）与 MLX 适配。
- **骨架与任务头正交（`ModelSpec`）**：**掩码与状态方向**（`ModelSpec::causal` vs `ModelSpec::bidirectional`）与 **任务头**（`.with_language_model` / `.with_embedding` / `.with_head(Head::Rank)`）完全解耦，既覆盖“因果生成”“双向向量”，也原生覆盖“因果无 `lm_head` 向量”（如 `Qwen3-Embedding`、`Qwen3-VL-Embedding`）。
- **格式与硬件解耦**：模型侧对每种权重格式都表态：注册适配器，或写明不支持的理由；某个硬件后端能不能跑该格式由 `BackendDescription::formats` 决定（例如 `MetalBackend::FORMATS` 包含 `Mlx`，`CudaBackend::FORMATS` 不包含 `Mlx`，CUDA 加载 MLX 会在开包前直接拒绝）。

相关代码位置：

| 内容 | 位置 |
|---|---|
| 核心扩展契约（`ModelProvider` / `ImportedModel`） | [crates/foundation/spi/src/model.rs](../../../crates/foundation/spi/src/model.rs) |
| 统一家族入口（`ModelFamily`） | [crates/model/package/src/providers/family.rs](../../../crates/model/package/src/providers/family.rs) |
| 正交模型规格 Builder（`ModelSpec`） | [crates/model/providers/src/spec.rs](../../../crates/model/providers/src/spec.rs) |
| 统一注册表（`ModelRegistry`） | [crates/model/package/src/providers/registry.rs](../../../crates/model/package/src/providers/registry.rs) |
| Qwen 系列参考（Decoder / Hybrid / VL / Qwen3-Embedding / Qwen4 / GGUF / MLX） | [crates/model/providers/src/qwen.rs](../../../crates/model/providers/src/qwen.rs) |
| Gemma 系列参考（双向 PLE Encoder / Gemma4 Vision / GGUF） | [crates/model/providers/src/gemma.rs](../../../crates/model/providers/src/gemma.rs) |
| Inkling 系列参考（循环 `BlockResidual` 拓扑 / 自定义状态 / GGUF） | [crates/model/providers/src/inkling.rs](../../../crates/model/providers/src/inkling.rs) |
| 执行图配方（`decoder` / `encoder` / `block_residual`） | [crates/model/recipes/src/lib.rs](../../../crates/model/recipes/src/lib.rs) |
| 模型输入准备（Tokenizer / Chat / Tool / Image / Video） | [crates/model/input/src/lib.rs](../../../crates/model/input/src/lib.rs) |

## 接入流程

从零开始时按以下顺序进行，逐步命令与说明见[英文指南](../../models/adding-a-model.md)：

1. **判断能否复用。** 先对照 `config.json` 的 `architectures` / `model_type` 与已有家族的 `architectures()`；同一系列的变体扩展原家族，已有零件的新组合写新家族而不写 kernel，只有现有 `TensorOp` 表达不了的数学才需要新算子。
2. **读 checkpoint。** 列出全部配置字段、张量名与形状、参考实现的前向细节和文本资产。影响计算但不支持的字段必须报错，不能忽略。
3. **写家族。** 从可编译的最小范例 [acme-family.rs](../../../crates/model/providers/examples/acme-family.rs) 复制，运行 `cargo run -p infer-model-providers --example acme-family` 查看图与绑定的张量。
4. **核对权重**：`cargo run -p infer-cli -- inspect-package --package <path>`，只读 header，不需要 GPU。
5. **测试**：导入、图与拒绝路径的单测，加上由参考实现导出的微型 golden。
6. **真机验收**：先对齐数值，再看质量，最后测性能；没有硬件时在 PR 中写明未执行的检查。

## 16.1 正交能力矩阵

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
| **权重格式（逐项表态）** | HF Safetensors（默认）/ GGUF / MLX | `ModelFamily::gguf_architectures()` / `gguf_projectors()` / `mlx_architectures()` | 一次注册全部自动并入 `ModelRegistry`；硬件执行由 `BackendDescription::formats` 独立门控 |

典型衍生品：

| 模型衍生品 | 骨架 | 任务头 | 执行配方 |
|---|---|---|---|
| **Qwen3 / Qwen3.5 / Qwen4 / Qwen-VL** | `ModelSpec::causal` | `.with_language_model(tied)`（+ `.with_modality_plan`） | `decoder::lower` |
| **Qwen3-Embedding (`Qwen3Model`)** | `ModelSpec::causal` | `.with_embedding(None, Pooling::Last)`（无 `lm_head`） | `decoder::lower` |
| **EmbeddingGemma 2** | `ModelSpec::bidirectional` | `.with_ple_encoder(topo).with_embedding(Some(dim), Pooling::Mean)` | `encoder::lower` |
| **Inkling 2** | `ModelSpec::causal` | `.with_language_model(false).with_topology(BlockResidual)` | `block_residual::lower` |

## 16.2 一个 provider 的核心

`import` 把 HF 配置解析成共享骨架几何，再按衍生品挂任务头；`graph` 调用配方。下例同时认领生成版与向量版（配置结构与 `metadata` 等样板省略，完整可编译的写法见 [acme-family.rs](../../../crates/model/providers/examples/acme-family.rs)）：

```rust
impl ModelProvider for AcmeProvider {
    fn architectures(&self) -> &'static [&'static str] {
        &["acme", "AcmeForCausalLM", "AcmeModel"]
    }

    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        let cfg: AcmeConfig = serde_json::from_slice(config).map_err(|e| Error::invalid(e.to_string()))?;
        let geometry = BackboneGeometry {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            max_sequence: cfg.max_position_embeddings,
            mixers: vec![cfg.attention_mixer(); cfg.num_hidden_layers],
            feed_forward: FeedForward::Dense { intermediate: cfg.intermediate_size },
            position: PositionSpec::Rotary(cfg.rotary()),
            norm_epsilon: cfg.rms_norm_eps,
        };
        let spec = ModelSpec::causal(id, geometry);
        if cfg.architectures.iter().any(|a| a == "AcmeModel") {
            spec.with_embedding(None, Pooling::Last).build()        // 无 lm_head 的向量模型
        } else {
            spec.with_language_model(cfg.tie_word_embeddings).build()
        }
    }

    fn graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        infer_model_recipes::decoder::lower(model)                  // 按 model.heads 决定是否绑定 lm_head
    }
}

// 每种容器都要表态：给出适配器，或写明为什么没有。不表态不能编译。
impl ModelFamily for AcmeProvider {
    fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
        FormatSupport::Unsupported("not mapped: no GGUF conversion has been validated")
    }
    fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector> {
        FormatSupport::Unsupported("text-only family: it has no vision encoder to project")
    }
    fn mlx_architectures(&self) -> FormatSupport<MlxLayout> {
        FormatSupport::Unsupported("not mapped: no MLX conversion has been validated")
    }
}
```

双向编码器把起点换成 `ModelSpec::bidirectional`，并调用 `encoder::lower`。

## 16.3 GGUF 与 MLX

格式适配挂在同一个 `ModelFamily` 上：`gguf_architectures()`、`gguf_projectors()` 与 `mlx_architectures()` 都必须实现，返回 `FormatSupport::Adapters(...)` 或带理由的 `FormatSupport::Unsupported(...)`，不修改任何全局列表。空适配器列表与空理由在注册时就会被拒绝。`ModelRegistry::support_matrix()` 由这些声明枚举出“provider × 适配器角色”的全部条目（只用 `register` 注册的 provider 在每个角色上都记为不支持），“有意不支持”与“漏了”因此可以区分。适配器的写法见[权重与 KV 编码](../../models/weight-formats.md)。后端能否执行该格式由 `BackendDescription::formats` 独立决定，模型层不写平台条件编译。

## 16.4 注册

- **内置家族**：家族实现在 `infer-model-providers`；在其 [registry.rs](../../../crates/model/providers/src/registry.rs) 的 `builtin_families()` 里追加 `Arc::new(AcmeProvider)`，HF、GGUF、MLX 一次全部注册。`infer-models` 只读包、不认识任何家族：打开包一律显式传入注册表（`open_with`/`open_in`），没有隐式使用内置注册表的入口。
- **外部/自定义组合根**：

```rust
use infer_core::ModelId;
use infer_model_providers::builtin_registry;
use infer_models::{ModelPackage, QuantizedPackage};
use std::sync::Arc;

let mut registry = builtin_registry()?;
registry.register_family(Arc::new(AcmeProvider))?;
let package = ModelPackage::open_with(&registry, root, ModelId::ONE)?;
let quantized = QuantizedPackage::open_with(&registry, root, ModelId::ONE)?;
```

`register_family` 先校验全部 HF/GGUF/MLX 名称冲突再写入，冲突时原子回滚不污染已有注册项。

## 16.5 权重命名与输入扩展

- **HF 权重命名**：通用包层不假设前缀，由 `ModelProvider` 的 5 个钩子声明：`weight_prefixes()`、`anchor_slot()`、`weight_source(slot, prefix)`、`padded_rows(slot)`，以及 `stored_tensor_name(canonical)`。最后一个钩子只在包里找不到规范名时才会被查询，用于检查点给同一个张量起了不同名字的情况（例如 Qwen3-Omni 把视觉 merger 存为 `ln_q`/`mlp.0`/`mlp.2`/`merger_list`）。这样改名只发生在包这一层，backend 始终按规范名读取。
- **输入准备与工具方言**：新的 chat 模板行为、工具方言或视觉预处理器扩展在轻量 crate [crates/model/input](../../../crates/model/input/src/lib.rs)；`frontdoor` 通过 `infer-model-input` 消费模型无关接口，禁止在 HTTP 层写具体模型分支（由 `tools/check/layout.py` 强制门禁）。

## 16.6 验证清单

1. **导入与图构建单测**（无需权重）：验证每个衍生品变体（生成 / 向量 / 多模态）产出的 `BackboneKind`、`heads`、`default_pooling()`、`state`、`modalities` 与 `graph()` 权重槽；验证非法或未建模配置返回 `InvalidInput`/`Unsupported`。
2. **注册表完整性测试**：`infer_model_providers::builtin_registry()` 必须零冲突通过，覆盖 `resolve`、GGUF 与 MLX 路由。
3. **支持矩阵门禁**：每个注册的 GGUF / MLX 适配器都要有覆盖配置合成、张量映射与校验的测试，并在 `crates/model/providers/tests/integration/support_matrix.rs` 的 `COVERAGE` 里登记测试文件与测试函数：该文件必须以字符串字面量写出适配器的键，并声明一个未被 `#[ignore]` 的同名 `#[test]` 函数，删掉或忽略这个用例都会让门禁失败。每个 `AdapterSupport::Adapter` 的 GGUF 架构仍需 BF16 GGUF 与 safetensors 逐张量对照、greedy 输出一致的真机验收。
4. **元数据预检**：
   ```sh
   cargo run -p infer-cli -- inspect-model --config path/to/config.json --index path/to/model.safetensors.index.json
   cargo run -p infer-cli -- inspect-package --package path/to/package
   ```
5. **算子覆盖**：模型尽量只用已有的 `TensorOp`，这样第一天就能在所有后端上正确运行（组合优先）。确实需要新算子时，必须同时提供 CPU 参考（`crates/testing/cpu/reference-ops`）；还没实现它的后端要登记在 `tools/check/coverage.py` 的 `UNSUPPORTED` 里。`python3 tools/check/coverage.py` 会打印每个后端的覆盖数，并拒绝未登记的缺口。新算子的逐元素数学（激活、截断、门控之类）写进 `crates/backend/kernel-api/include/infer_math.h`，CUDA 和 Metal 的 kernel 都调用它，只各自写索引、归约和启动；新的 CUDA kernel 在 `crates/backend/cuda-kernels/CMakeLists.txt` 中登记 fatbin 目标，头文件依赖由构建自动跟踪。组合出的节点序列如果是热点，不要在后端 capture 里手写模式匹配，而是在 `infer_ir::FusedRun` 里加一种融合模式：它的语义就是被覆盖节点的组合，CPU 参考不用改，各后端通过 `FusedRun::at` 识别，有对应 kernel 就融合，没有就逐节点执行。
6. **门禁与真机验收**：
   - 运行 `make check-tools` 与 `make check-rust`（更新 `tools/check/test-inventory.json`）；
   - 按 [CUDA 性能与调优](../../performance/cuda-tuning.md#284-新模型检查表) 完成真机数值与性能验收。

## 16.7 边界

- 只认领能完整导入和执行的架构；`architectures()` 为静态列表，不支持通配，重叠在注册期拒绝。
- 配置字段默认按可选/`null` 处理，避免被不同导出器的空字段打断。
- provider 不持有设备内存、不编排调度、不直接依赖具体后端；后端按 IR 能力、形状和 `BackendFormats` 自主选择 kernel，不支持的算子或格式必须显式报错。
- 注册在组合根显式完成，内置列表编译进产物；动态加载（C ABI / WASM）不在当前范围。
