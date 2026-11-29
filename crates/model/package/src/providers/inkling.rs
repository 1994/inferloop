//! Inkling 2 looped decoders (`inkling2_loop`): a sparse-MoE transformer whose middle layers run
//! several passes with shared weights, hybrid sliding/global attention with a learned relative
//! position bias instead of rotary positions, and block attention residuals.
//!
//! The model IR describes the executed layer applications: each pass over the looped layers is
//! its own mixer with its own KV and convolution states, while the passes share weights. The
//! execution graph needs operators the IR does not have yet (see
//! `docs/plans/engineering/inkling2.md`), so [`InklingProvider::graph`] rejects the model by name.
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{
    BackboneKind, DType, FeedForward, Head, Mixer, Modality, ModelIr, PositionSpec, StateKind,
    StateRequirement,
};
use infer_spi::{ImportedModel, ModelProvider, ProviderMetadata, SPI_VERSION};
use serde::Deserialize;
use std::num::NonZeroU64;

/// This provider's identity, after the Llama provider's.
const PROVIDER: ProviderId = ProviderId::from_nonzero(match NonZeroU64::new(3) {
    Some(id) => id,
    None => NonZeroU64::MIN,
});
/// Maximum layer count accepted from a configuration.
const MAX_HIDDEN_LAYERS: usize = 1024;
/// Short convolutions per layer application: keys, values, after attention and after the MLP.
const CONVOLUTIONS: usize = 4;
/// What the execution graph still lacks, in the plan's order.
const MISSING_OPERATORS: &str = "relative-bias attention with sinks, block depth mixing, \
    per-head L2 clipping, dynamic short convolution, softcap, sigmoid expert routing";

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
    rms_norm_eps: f32,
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
    #[serde(default)]
    is_varloop: bool,
}

/// Inkling 2 looped models under their published configuration.
pub struct InklingProvider;

impl LoopConfig {
    /// Decoder layer applied at each step, in execution order: the leading layers, every pass
    /// over the looped layers, then the trailing layers.
    fn schedule(&self, layers: usize) -> impl Iterator<Item = usize> + use<> {
        let (start, end, passes) = (self.core_start, self.core_end, self.num_passes);
        (0..start)
            .chain((0..passes).flat_map(move |_| start..end))
            .chain(end..layers)
    }
}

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
        || looped.num_passes == 0
        || looped.core_start == 0
        || looped.core_start >= looped.core_end
        || looped.core_end > text.num_hidden_layers
        || !looped.core_start.is_multiple_of(block)
        || !looped.core_end.is_multiple_of(block)
        || text
            .local_layer_ids
            .iter()
            .any(|&layer| layer >= text.num_hidden_layers)
        || text.unpadded_vocab_size == 0
        || text.unpadded_vocab_size > text.vocab_size
        || text.sconv_kernel_size < 2
    {
        return Err(Error::invalid(
            "invalid Inkling layer, loop or vocabulary geometry",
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
        }
    } else {
        Mixer::Attention {
            query_heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            sliding_window: None,
            output_gate: true,
            qk_norm: false,
        }
    }
}

/// KV and the four short-convolution windows of one layer application.
fn application_state(
    text: &TextConfig,
    application: usize,
    mixer: &Mixer,
) -> Result<[StateRequirement; 2]> {
    let Mixer::Attention {
        kv_heads, head_dim, ..
    } = *mixer
    else {
        return Err(Error::invariant("Inkling mixers are attention"));
    };
    let width = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| Error::invalid("Inkling KV shape overflow"))?;
    let window = text.sconv_kernel_size - 1;
    // Keys and values convolve their projections; the other two convolve the hidden state.
    let convolved = width
        .checked_mul(2)
        .and_then(|kv| {
            text.hidden_size
                .checked_mul(CONVOLUTIONS - 2)?
                .checked_add(kv)
        })
        .and_then(|channels| channels.checked_mul(window))
        .ok_or_else(|| Error::invalid("Inkling convolution state overflow"))?;
    Ok([
        StateRequirement {
            layer: application,
            kind: StateKind::AttentionKv,
            dtype: DType::Bf16,
            elements: width
                .checked_mul(2)
                .ok_or_else(|| Error::invalid("Inkling KV shape overflow"))?,
            per_token: true,
        },
        StateRequirement {
            layer: application,
            kind: StateKind::Conv,
            dtype: DType::F32,
            elements: convolved,
            per_token: false,
        },
    ])
}

fn import_config(id: ModelId, bytes: &[u8]) -> Result<ImportedModel> {
    let config: InklingConfig =
        serde_json::from_slice(bytes).map_err(|error| Error::invalid(error.to_string()))?;
    validate(&config)?;
    let text = &config.text_config;
    let mixers: Vec<Mixer> = text
        .loop_config
        .schedule(text.num_hidden_layers)
        .map(|layer| mixer(text, layer))
        .collect();
    let mut state = Vec::with_capacity(mixers.len() * 2);
    for (application, mixer) in mixers.iter().enumerate() {
        state.extend(application_state(text, application, mixer)?);
    }
    let model = ModelIr {
        id,
        backbone: BackboneKind::Decoder,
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
        norm_weight_offset: 0.0,
        heads: vec![Head::LanguageModel],
        // The vision tower and the MTP draft are later stages; text serving ignores them.
        modalities: vec![Modality::Text],
        state,
        tied_embeddings: false,
        media_features: 0,
    };
    model.validate()?;
    Ok(ImportedModel::new(model, 0))
}

impl ModelProvider for InklingProvider {
    fn graph(&self, _model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        Err(Error::unsupported(format!(
            "Inkling 2 execution needs operators not implemented yet: {MISSING_OPERATORS}"
        )))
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
}

#[cfg(test)]
mod tests;
