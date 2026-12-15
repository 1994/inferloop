//! Inkling 2 looped decoders (`inkling2_loop`): a sparse-MoE transformer whose middle layers run
//! several passes with shared weights, hybrid sliding/global attention with a learned relative
//! position bias instead of rotary positions, and block attention residuals.
//!
//! The model IR describes the executed layer applications: each pass over the looped layers is
//! its own mixer with its own KV and convolution states, while the passes share weights. The
//! block-residual wiring travels in [`Topology::BlockResidual`], which the shared recipe lowers.
pub mod gguf;

use crate::spec::{BackboneGeometry, ModelSpec};
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{
    BlockResidual, DType, FeedForward, GateUpRows, LogScale, Loop, MessageQueries, Mixer, ModelIr,
    PositionSpec, StateKind, StateRequirement, Topology,
};
use infer_model_recipes::block_residual::lower;
use infer_models::MlxLayout;
use infer_models::gguf::{GgufArchitecture, GgufProjector};
use infer_models::{FormatSupport, ModelFamily};
use infer_spi::{ImportedModel, ModelProvider, ProviderMetadata, SPI_VERSION};
use serde::Deserialize;
use std::num::NonZeroU64;

/// This provider's identity, after the Llama provider's.
const PROVIDER: ProviderId = ProviderId::from_nonzero(match NonZeroU64::new(3) {
    Some(id) => id,
    None => NonZeroU64::MIN,
});
/// States of one layer application: its KV and four short-convolution windows.
const STATES_PER_APPLICATION: usize = 5;
/// Maximum layer count accepted from a configuration.
const MAX_HIDDEN_LAYERS: usize = 1024;

#[derive(Deserialize)]
struct InklingConfig {
    model_type: String,
    text_config: TextConfig,
}

#[derive(Deserialize)]
struct TextConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    model_max_length: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    swa_num_attention_heads: usize,
    swa_num_key_value_heads: usize,
    swa_head_dim: usize,
    sliding_window_size: usize,
    local_layer_ids: Vec<usize>,
    rel_extent: usize,
    d_rel: usize,
    rms_norm_eps: f32,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    log_scaling_alpha: f32,
    log_scaling_n_floor: f32,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    final_logit_softcapping: f32,
    route_scale: f32,
    /// Row order of the stored fused gate-up experts; GGUF stores them in halves.
    #[serde(default)]
    gate_up_rows: GateUpRows,
    /// Grouping of the stored message queries; GGUF stores one tensor per looped layer.
    #[serde(default)]
    message_queries: MessageQueries,
    sconv_kernel_size: usize,
    n_layers_per_attn_res_block: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: usize,
    intermediate_size: usize,
    loop_config: LoopConfig,
}

#[derive(Deserialize)]
struct LoopConfig {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    #[serde(default)]
    is_varloop: bool,
}

/// Inkling 2 looped models under their published configuration.
pub struct InklingProvider;

fn validate(config: &InklingConfig) -> Result<()> {
    let text = &config.text_config;
    let looped = &text.loop_config;
    let block = text.n_layers_per_attn_res_block;
    if config.model_type != "inkling2_loop" {
        return Err(Error::invalid(format!(
            "unsupported Inkling model type {}",
            config.model_type
        )));
    }
    if text.num_hidden_layers == 0
        || text.num_hidden_layers > MAX_HIDDEN_LAYERS
        || block == 0
        || text
            .local_layer_ids
            .iter()
            .any(|&layer| layer >= text.num_hidden_layers)
        || text.unpadded_vocab_size == 0
        || text.unpadded_vocab_size > text.vocab_size
        || text.sconv_kernel_size < 2
    {
        return Err(Error::invalid(
            "invalid Inkling layer or vocabulary geometry",
        ));
    }
    if looped.is_varloop {
        return Err(Error::unsupported("Inkling variable loop counts"));
    }
    if text.n_shared_experts != 0 {
        return Err(Error::unsupported("Inkling shared experts"));
    }
    Ok(())
}

/// One mixer per executed layer application.
fn mixer(text: &TextConfig, layer: usize) -> Mixer {
    if text.local_layer_ids.contains(&layer) {
        Mixer::Attention {
            query_heads: text.swa_num_attention_heads,
            kv_heads: text.swa_num_key_value_heads,
            head_dim: text.swa_head_dim,
            sliding_window: Some(text.sliding_window_size),
            output_gate: true,
            qk_norm: false,
            sparse_indexer: None,
        }
    } else {
        Mixer::Attention {
            query_heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            sliding_window: None,
            output_gate: true,
            qk_norm: false,
            sparse_indexer: None,
        }
    }
}

/// KV and the four short-convolution windows of one layer application: keys, values, after
/// attention and after the MLP, in the order the recipe binds them.
fn application_state(
    text: &TextConfig,
    application: usize,
    mixer: &Mixer,
) -> Result<Vec<StateRequirement>> {
    let Mixer::Attention {
        kv_heads, head_dim, ..
    } = *mixer
    else {
        return Err(Error::invariant("Inkling mixers are attention"));
    };
    let overflow = || Error::invalid("Inkling state shape overflow");
    let width = kv_heads.checked_mul(head_dim).ok_or_else(overflow)?;
    let window = text.sconv_kernel_size - 1;
    let mut states = vec![StateRequirement {
        layer: application,
        kind: StateKind::AttentionKv,
        dtype: DType::Bf16,
        elements: width.checked_mul(2).ok_or_else(overflow)?,
        per_token: true,
    }];
    for channels in [width, width, text.hidden_size, text.hidden_size] {
        states.push(StateRequirement {
            layer: application,
            kind: StateKind::Conv,
            dtype: DType::F32,
            elements: channels.checked_mul(window).ok_or_else(overflow)?,
            per_token: false,
        });
    }
    Ok(states)
}

const fn topology(text: &TextConfig) -> BlockResidual {
    let looped = &text.loop_config;
    BlockResidual {
        layers: text.num_hidden_layers,
        layers_per_block: text.n_layers_per_attn_res_block,
        looped: Some(Loop {
            start: looped.core_start,
            end: looped.core_end,
            passes: looped.num_passes,
            gate_rank: looped.gate_rank,
        }),
        conv_kernel: text.sconv_kernel_size,
        relative_rank: text.d_rel,
        head_clip: text.qk_l2_clip_threshold,
        relative_clip: text.rel_l2_clip_threshold,
        log_scale: LogScale {
            alpha: text.log_scaling_alpha,
            floor: text.log_scaling_n_floor,
        },
        expert_softcaps: [text.mlp_gate_softcap, text.mlp_up_softcap],
        logit_softcap: text.final_logit_softcapping,
        route_scale: text.route_scale,
        gate_up_rows: text.gate_up_rows,
        message_queries: text.message_queries,
    }
}

fn import_config(id: ModelId, bytes: &[u8]) -> Result<ImportedModel> {
    let config: InklingConfig =
        serde_json::from_slice(bytes).map_err(|error| Error::invalid(error.to_string()))?;
    validate(&config)?;
    let text = &config.text_config;
    let topology = topology(text);
    // Rejects loop bounds before they size the schedule.
    let applications = topology.applications().count();
    topology.validate(applications)?;
    let mixers: Vec<Mixer> = topology
        .applications()
        .map(|application| mixer(text, application.layer))
        .collect();
    let mut state = Vec::with_capacity(mixers.len() * STATES_PER_APPLICATION);
    for (application, mixer) in mixers.iter().enumerate() {
        state.extend(application_state(text, application, mixer)?);
    }
    let geometry = BackboneGeometry {
        // The unembedding is padded past the real vocabulary; only these rows are logits.
        vocab_size: text.unpadded_vocab_size,
        hidden_size: text.hidden_size,
        max_sequence: text.model_max_length,
        mixers,
        feed_forward: FeedForward::Moe {
            experts: text.n_routed_experts,
            active: text.num_experts_per_tok,
            intermediate: text.intermediate_size,
            normalize_topk: true,
            shared_intermediate: None,
            dense_layers: Vec::new(),
            dense_intermediate: 0,
        },
        position: PositionSpec::Relative {
            relative_extent: text.rel_extent,
        },
        norm_epsilon: text.rms_norm_eps,
    };
    // The vision tower and the MTP draft are later stages; text serving ignores them.
    ModelSpec::causal(id, geometry)
        .with_language_model(false)
        .with_topology(Topology::BlockResidual(topology))
        .with_state(state)
        .build()
}

impl ModelProvider for InklingProvider {
    fn graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        lower(model)
    }
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata {
            id: PROVIDER,
            name: "inkling2-hf-config".into(),
            spi_version: SPI_VERSION,
        }
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["inkling2_loop", "Inkling2LoopForConditionalGeneration"]
    }
    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        import_config(id, config)
    }
    fn weight_prefixes(&self) -> &'static [&'static str] {
        &["model.llm."]
    }
    fn anchor_slot(&self) -> &'static str {
        "embed.weight"
    }
    fn padded_rows(&self, slot: &str) -> bool {
        // Both vocabulary tables are stored rounded up past the real vocabulary.
        slot == "embed.weight" || slot == "unembed.weight"
    }
}

impl ModelFamily for InklingProvider {
    fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
        FormatSupport::Adapters(&[&gguf::INKLING2_LOOP])
    }
    fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector> {
        FormatSupport::Unsupported("text-only family: it has no vision encoder to project")
    }
    fn mlx_architectures(&self) -> FormatSupport<MlxLayout> {
        FormatSupport::Unsupported(
            "not mapped: no MLX checkpoint of this family has been converted and validated",
        )
    }
}

#[cfg(test)]
mod tests;
