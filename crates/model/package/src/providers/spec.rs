//! Orthogonal model specification builder for assembling validated [`ImportedModel`] descriptions.
//!
//! Real-world model families decouple **backbone masking/state** (causal decoder/hybrid vs.
//! bidirectional encoder) from **task heads** (language modeling, embedding, rerank, decision) and
//! **optional capabilities** (multimodal encoders, speculation, custom topology, precision).
//!
//! For example:
//! - Qwen3 / Qwen3.5 / Qwen4 / Gemma 3 & 4: `ModelSpec::causal(..).with_language_model(..)`
//! - Qwen3-Embedding (`Qwen3Model`): `ModelSpec::causal(..).with_embedding(None, Pooling::Last)`
//! - `EmbeddingGemma` 2: `ModelSpec::bidirectional(..).with_ple_encoder(..).with_embedding(Some(dim), Pooling::Mean)`
use infer_core::{Error, ModelId, Result};
use infer_ir::{
    BackboneKind, CapabilityRequirements, DType, FeedForward, Head, Mixer, Modality, ModelIr,
    PleEncoder, PleNgram, Pooling, PositionSpec, StateKind, StateRequirement, Topology,
};
use infer_model_input::vision::validate as validate_vision;
use infer_spi::{DraftHead, ImportedModel, ModalityPlan, PrecisionPolicy};

/// Number of key/value tensors stored per attention KV slot.
const KV_PAIR: usize = 2;

/// Number of key/query projections contributing to linear-attention convolution channels.
const QK_PAIR: usize = 2;

/// Derive standard per-layer state requirements from a causal decoder or hybrid mixer schedule.
///
/// Attention layers require per-token `AttentionKv` (`BF16`, `2 * kv_heads * head_dim` elements);
/// linear-attention layers require fixed `LinearAttention` (`F32`) and `Conv` (`BF16`) states.
///
/// # Errors
/// Returns an invalid-input error on dimension overflow or an empty convolution kernel, and an
/// unsupported error for [`Mixer::Recurrent`] whose state contract must be supplied explicitly.
pub fn derive_decoder_state(mixers: &[Mixer]) -> Result<Vec<StateRequirement>> {
    let mut state = Vec::with_capacity(mixers.len());
    for (layer, mixer) in mixers.iter().enumerate() {
        match *mixer {
            Mixer::Attention {
                kv_heads,
                head_dim,
                sparse_indexer,
                ..
            } => {
                let elements = kv_heads
                    .checked_mul(head_dim)
                    .and_then(|v| v.checked_mul(KV_PAIR))
                    .ok_or_else(|| Error::invalid("KV shape overflow"))?;
                state.push(StateRequirement {
                    layer,
                    kind: StateKind::AttentionKv,
                    dtype: DType::Bf16,
                    elements,
                    per_token: true,
                });
                if let Some(indexer) = sparse_indexer {
                    indexer.validate()?;
                    let pooled_per_token = indexer.head_dim / indexer.compress_ratio;
                    state.push(StateRequirement {
                        layer,
                        kind: StateKind::SparseIndex,
                        dtype: DType::Bf16,
                        elements: pooled_per_token.max(1),
                        per_token: true,
                    });
                }
            }
            Mixer::LinearAttention {
                key_heads,
                value_heads,
                key_dim,
                value_dim,
                conv_kernel,
                ..
            } => {
                let recurrent = value_heads
                    .checked_mul(key_dim)
                    .and_then(|v| v.checked_mul(value_dim))
                    .ok_or_else(|| Error::invalid("linear state shape overflow"))?;
                state.push(StateRequirement {
                    layer,
                    kind: StateKind::LinearAttention,
                    dtype: DType::F32,
                    elements: recurrent,
                    per_token: false,
                });
                let channels = key_heads
                    .checked_mul(key_dim)
                    .and_then(|v| v.checked_mul(QK_PAIR))
                    .and_then(|v| {
                        value_heads
                            .checked_mul(value_dim)
                            .and_then(|w| v.checked_add(w))
                    })
                    .ok_or_else(|| Error::invalid("convolution shape overflow"))?;
                let conv_width = conv_kernel
                    .checked_sub(1)
                    .ok_or_else(|| Error::invalid("empty convolution kernel"))?;
                let conv = channels
                    .checked_mul(conv_width)
                    .ok_or_else(|| Error::invalid("convolution state overflow"))?;
                state.push(StateRequirement {
                    layer,
                    kind: StateKind::Conv,
                    dtype: DType::Bf16,
                    elements: conv,
                    per_token: false,
                });
            }
            Mixer::Recurrent { .. } => {
                return Err(Error::unsupported(
                    "Mixer::Recurrent requires an explicit state requirement list",
                ));
            }
        }
    }
    Ok(state)
}

/// Shared backbone geometry required by every transformer family.
#[derive(Debug, Clone)]
pub struct BackboneGeometry {
    /// Vocabulary size exposed by token embeddings (and logits when a language-model head exists).
    pub vocab_size: usize,
    /// Residual stream width.
    pub hidden_size: usize,
    /// Maximum supported sequence length in tokens.
    pub max_sequence: usize,
    /// Per-layer mixer schedule (attention, linear attention, or recurrent).
    pub mixers: Vec<Mixer>,
    /// Feed-forward block geometry (dense or `MoE`).
    pub feed_forward: FeedForward,
    /// Position encoding contract (rotary or relative).
    pub position: PositionSpec,
    /// `RMSNorm` epsilon.
    pub norm_epsilon: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Masking {
    Causal,
    Bidirectional,
}

/// Orthogonal builder separating backbone masking/state from task heads and optional capabilities.
///
/// Start from [`ModelSpec::causal`] or [`ModelSpec::bidirectional`], attach one or more task heads
/// ([`Self::with_language_model`], [`Self::with_embedding`], [`Self::with_head`]), attach any
/// optional topology/modality/speculation/precision capabilities, and finalize with [`Self::build`].
#[derive(Debug, Clone)]
pub struct ModelSpec {
    id: ModelId,
    masking: Masking,
    geometry: BackboneGeometry,
    backbone: Option<BackboneKind>,
    tied_embeddings: bool,
    norm_weight_offset: f32,
    heads: Vec<Head>,
    embedding_dim: Option<usize>,
    default_pooling: Option<Pooling>,
    modalities: Vec<Modality>,
    modality_plans: Vec<ModalityPlan>,
    state: Option<Vec<StateRequirement>>,
    topology: Option<Topology>,
    ple: Option<PleNgram>,
    media_features: usize,
    requirements: CapabilityRequirements,
    precision: PrecisionPolicy,
    speculation: Option<DraftHead>,
    draft_layers: usize,
}

impl ModelSpec {
    /// Start a causal backbone specification (`Decoder` or `Hybrid` when linear attention is present).
    ///
    /// Automatically derives per-layer `AttentionKv`, `LinearAttention`, and `Conv` state
    /// requirements from `geometry.mixers` unless overridden via [`Self::with_state`].
    #[must_use]
    pub fn causal(id: ModelId, geometry: BackboneGeometry) -> Self {
        Self::new(id, Masking::Causal, geometry)
    }

    /// Start a bidirectional encoder backbone specification (`BackboneKind::Encoder`, stateless).
    #[must_use]
    pub fn bidirectional(id: ModelId, geometry: BackboneGeometry) -> Self {
        Self::new(id, Masking::Bidirectional, geometry)
    }

    fn new(id: ModelId, masking: Masking, geometry: BackboneGeometry) -> Self {
        Self {
            id,
            masking,
            geometry,
            backbone: None,
            tied_embeddings: false,
            norm_weight_offset: 0.0,
            heads: Vec::new(),
            embedding_dim: None,
            default_pooling: None,
            modalities: vec![Modality::Text],
            modality_plans: Vec::new(),
            state: None,
            topology: None,
            ple: None,
            media_features: 0,
            requirements: CapabilityRequirements::default(),
            precision: PrecisionPolicy::default(),
            speculation: None,
            draft_layers: 0,
        }
    }

    /// Override the derived [`BackboneKind`] (for example to force `Hybrid` or `Decoder`).
    #[must_use]
    pub const fn with_backbone(mut self, backbone: BackboneKind) -> Self {
        self.backbone = Some(backbone);
        self
    }

    /// Attach a language-model generation head ([`Head::LanguageModel`]).
    #[must_use]
    pub fn with_language_model(mut self, tied_embeddings: bool) -> Self {
        self.tied_embeddings = tied_embeddings;
        self.push_head(Head::LanguageModel);
        self
    }

    /// Attach a dense vector embedding head ([`Head::Embedding`]) with optional output projection
    /// width and the model's recommended default token [`Pooling`] strategy.
    ///
    /// Works identically on causal backbones (e.g. Qwen3-Embedding with `Pooling::Last` and no
    /// `lm_head`) and bidirectional encoders (e.g. `EmbeddingGemma` with `Pooling::Mean`).
    #[must_use]
    pub fn with_embedding(
        mut self,
        embedding_dim: Option<usize>,
        default_pooling: Pooling,
    ) -> Self {
        if let Some(dim) = embedding_dim {
            self.embedding_dim = Some(dim);
        }
        self.default_pooling = Some(default_pooling);
        self.push_head(Head::Embedding);
        self
    }

    /// Declare an additional serving [`Head`] (such as [`Head::Rank`] or [`Head::Decision`]).
    #[must_use]
    pub fn with_head(mut self, head: Head) -> Self {
        self.push_head(head);
        self
    }

    fn push_head(&mut self, head: Head) {
        if !self.heads.contains(&head) {
            self.heads.push(head);
        }
    }

    /// Set the additive offset applied to normalization weights (for example `1.0` on Qwen hybrid).
    #[must_use]
    pub const fn with_norm_weight_offset(mut self, offset: f32) -> Self {
        self.norm_weight_offset = offset;
        self
    }

    /// Supply an explicit per-layer [`StateRequirement`] schedule for non-standard topologies.
    #[must_use]
    pub fn with_state(mut self, state: Vec<StateRequirement>) -> Self {
        self.state = Some(state);
        self
    }

    /// Attach a custom inter-layer [`Topology`] beyond a plain residual stack.
    #[must_use]
    pub fn with_topology(mut self, topology: Topology) -> Self {
        self.topology = Some(topology);
        self
    }

    /// Attach a standalone per-layer n-gram embedding ([`PleNgram`]) capability.
    #[must_use]
    pub fn with_ple(mut self, ple: PleNgram) -> Self {
        self.ple = Some(ple);
        self
    }

    /// Attach a projection-only per-layer embedding ([`PleEncoder`]) topology.
    ///
    /// Automatically sets `embedding_dim` from `topology.embedding_dim` and registers
    /// [`Modality::Image`] whenever `topology.vision` is present.
    #[must_use]
    pub fn with_ple_encoder(mut self, topology: PleEncoder) -> Self {
        self.embedding_dim = Some(topology.embedding_dim);
        if topology.vision.is_some() && !self.modalities.contains(&Modality::Image) {
            self.modalities.push(Modality::Image);
        }
        self.topology = Some(Topology::PleEncoder(topology));
        self
    }

    /// Declare an additional input [`Modality`] without attaching an encoder plan.
    #[must_use]
    pub fn with_input_modality(mut self, modality: Modality) -> Self {
        if !self.modalities.contains(&modality) {
            self.modalities.push(modality);
        }
        self
    }

    /// Attach a non-text [`ModalityPlan`] (placeholder tokens and optional encoder geometry).
    ///
    /// Automatically registers the modality in [`ModelIr::modalities`] and accumulates any
    /// deepstack `media_features` declared by the encoder.
    #[must_use]
    pub fn with_modality_plan(mut self, plan: ModalityPlan) -> Self {
        if !self.modalities.contains(&plan.modality) {
            self.modalities.push(plan.modality.clone());
        }
        if let Some(encoder) = &plan.encoder {
            self.media_features = self.media_features.max(encoder.deepstack_layers.len());
        }
        self.modality_plans.push(plan);
        self
    }

    /// Set device [`CapabilityRequirements`] checked before weight binding.
    #[must_use]
    pub fn with_requirements(mut self, requirements: CapabilityRequirements) -> Self {
        self.requirements = requirements;
        self
    }

    /// Set the storage/compute [`PrecisionPolicy`] resolved against device capabilities.
    #[must_use]
    pub fn with_precision(mut self, precision: PrecisionPolicy) -> Self {
        self.precision = precision;
        self
    }

    /// Attach a speculative [`DraftHead`], keeping `draft_layers` synchronized with `head.layers`.
    #[must_use]
    pub fn with_speculation(mut self, head: DraftHead) -> Self {
        self.draft_layers = head.layers;
        self.speculation = Some(head);
        self
    }

    /// Validate all geometry, head, modality encoder, and state invariants, producing [`ImportedModel`].
    ///
    /// # Errors
    /// Returns an invalid-input or unsupported error if no task head was attached, if a
    /// bidirectional encoder declares KV state or tied unembedding weights, or if any encoder,
    /// derived state, or IR invariant fails validation.
    pub fn build(self) -> Result<ImportedModel> {
        if self.heads.is_empty() {
            return Err(Error::invalid(
                "model specification must declare at least one serving head",
            ));
        }
        for plan in &self.modality_plans {
            if let Some(encoder) = &plan.encoder {
                validate_vision(encoder)?;
            }
        }
        let (backbone, state) = match self.masking {
            Masking::Causal => {
                let has_linear = self
                    .geometry
                    .mixers
                    .iter()
                    .any(|mixer| matches!(mixer, Mixer::LinearAttention { .. }));
                let backbone = self.backbone.unwrap_or(if has_linear {
                    BackboneKind::Hybrid
                } else {
                    BackboneKind::Decoder
                });
                let state = if let Some(explicit) = self.state {
                    explicit
                } else {
                    let mut derived = derive_decoder_state(&self.geometry.mixers)?;
                    if let Some(ple) = &self.ple {
                        let streams = match &self.topology {
                            Some(Topology::HyperConnection(hc)) => hc.streams,
                            _ => 1,
                        };
                        let elements = streams
                            .checked_mul(self.geometry.hidden_size)
                            .and_then(|dim| dim.checked_mul(ple.conv_history()))
                            .ok_or_else(|| Error::invalid("PLE convolution state overflow"))?;
                        derived.push(StateRequirement {
                            layer: ple.layer,
                            kind: StateKind::Conv,
                            dtype: DType::F32,
                            elements,
                            per_token: false,
                        });
                    }
                    derived
                };
                (backbone, state)
            }
            Masking::Bidirectional => {
                if self.tied_embeddings {
                    return Err(Error::invalid(
                        "bidirectional encoder cannot declare tied language-model embeddings",
                    ));
                }
                if self.state.as_ref().is_some_and(|s| !s.is_empty()) {
                    return Err(Error::invalid(
                        "bidirectional encoder cannot declare recurrent/KV layer states",
                    ));
                }
                (self.backbone.unwrap_or(BackboneKind::Encoder), Vec::new())
            }
        };
        let model = ModelIr {
            id: self.id,
            backbone,
            vocab_size: self.geometry.vocab_size,
            hidden_size: self.geometry.hidden_size,
            max_sequence: self.geometry.max_sequence,
            mixers: self.geometry.mixers,
            feed_forward: self.geometry.feed_forward,
            position: self.geometry.position,
            norm_epsilon: self.geometry.norm_epsilon,
            norm_weight_offset: self.norm_weight_offset,
            heads: self.heads,
            modalities: self.modalities,
            state,
            tied_embeddings: self.tied_embeddings,
            media_features: self.media_features,
            embedding_dim: self.embedding_dim,
            default_pooling: self.default_pooling,
            topology: self.topology,
            ple: self.ple,
        };
        model.validate()?;
        let mut imported = ImportedModel::new(model, self.draft_layers);
        imported.requirements = self.requirements;
        imported.precision = self.precision;
        imported.speculation = self.speculation;
        imported.modalities = self.modality_plans;
        Ok(imported)
    }
}
