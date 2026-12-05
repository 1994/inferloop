//! Typed capability builders for assembling validated [`ImportedModel`] descriptions.
//!
//! Model providers describe what a family can do through a capability-specific builder
//! ([`GenerateSpec`] for autoregressive decoders/hybrids, [`EmbeddingSpec`] for bidirectional
//! encoders) instead of hand-assembling raw [`ModelIr`] fields. Each builder enforces the
//! invariants of its capability, derives standard per-layer state requirements from [`Mixer`]
//! geometry, and runs [`ModelIr::validate`] on [`build`](GenerateSpec::build).
use infer_core::{Error, ModelId, Result};
use infer_ir::{
    BackboneKind, CapabilityRequirements, DType, FeedForward, Head, Mixer, Modality, ModelIr,
    PleEncoder, PositionSpec, StateKind, StateRequirement, Topology,
};
use infer_model_input::vision::validate as validate_vision;
use infer_spi::{DraftHead, ImportedModel, ModalityPlan, PrecisionPolicy};

/// Number of key/value tensors stored per attention KV slot.
const KV_PAIR: usize = 2;

/// Number of key/query projections contributing to linear-attention convolution channels.
const QK_PAIR: usize = 2;

/// Derive standard per-layer state requirements from a decoder or hybrid mixer schedule.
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
                kv_heads, head_dim, ..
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

/// Shared backbone geometry required by both generative and encoder models.
#[derive(Debug, Clone)]
pub struct BackboneGeometry {
    /// Vocabulary size exposed by token embeddings (and logits for generative models).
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

/// Capability builder for autoregressive generative models (decoder and hybrid backbones).
///
/// Automatically derives [`BackboneKind`] (`Hybrid` when any mixer is linear attention, otherwise
/// `Decoder`), registers [`Head::LanguageModel`], and computes [`StateRequirement`] from the
/// supplied mixers unless overridden via [`Self::with_state`].
#[derive(Debug, Clone)]
pub struct GenerateSpec {
    id: ModelId,
    geometry: BackboneGeometry,
    tied_embeddings: bool,
    backbone: Option<BackboneKind>,
    norm_weight_offset: f32,
    heads: Vec<Head>,
    modalities: Vec<Modality>,
    modality_plans: Vec<ModalityPlan>,
    state: Option<Vec<StateRequirement>>,
    topology: Option<Topology>,
    media_features: usize,
    requirements: CapabilityRequirements,
    precision: PrecisionPolicy,
    speculation: Option<DraftHead>,
    draft_layers: usize,
}

impl GenerateSpec {
    /// Start a generative model specification from its required backbone geometry.
    #[must_use]
    pub fn new(id: ModelId, geometry: BackboneGeometry, tied_embeddings: bool) -> Self {
        Self {
            id,
            geometry,
            tied_embeddings,
            backbone: None,
            norm_weight_offset: 0.0,
            heads: vec![Head::LanguageModel],
            modalities: vec![Modality::Text],
            modality_plans: Vec::new(),
            state: None,
            topology: None,
            media_features: 0,
            requirements: CapabilityRequirements::default(),
            precision: PrecisionPolicy::default(),
            speculation: None,
            draft_layers: 0,
        }
    }

    /// Override the derived [`BackboneKind`] (`Decoder` vs `Hybrid`).
    #[must_use]
    pub const fn with_backbone(mut self, backbone: BackboneKind) -> Self {
        self.backbone = Some(backbone);
        self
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

    /// Declare an additional serving [`Head`] (such as `Head::Rank` or `Head::Decision`).
    #[must_use]
    pub fn with_head(mut self, head: Head) -> Self {
        if !self.heads.contains(&head) {
            self.heads.push(head);
        }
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

    /// Validate all geometry, modality encoders, and state invariants, producing [`ImportedModel`].
    ///
    /// # Errors
    /// Returns an invalid-input or unsupported error if any encoder, derived state, or IR invariant
    /// fails validation.
    pub fn build(self) -> Result<ImportedModel> {
        for plan in &self.modality_plans {
            if let Some(encoder) = &plan.encoder {
                validate_vision(encoder)?;
            }
        }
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
        let state = match self.state {
            Some(explicit) => explicit,
            None => derive_decoder_state(&self.geometry.mixers)?,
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
            embedding_dim: None,
            topology: self.topology,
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

/// Capability builder for bidirectional encoder models (embedding and rerank workloads).
///
/// Enforces [`BackboneKind::Encoder`], registers [`Head::Embedding`], keeps per-token KV state
/// empty, and disables tied language-model unembedding weights.
#[derive(Debug, Clone)]
pub struct EmbeddingSpec {
    id: ModelId,
    geometry: BackboneGeometry,
    norm_weight_offset: f32,
    embedding_dim: Option<usize>,
    heads: Vec<Head>,
    modalities: Vec<Modality>,
    topology: Option<Topology>,
    requirements: CapabilityRequirements,
    precision: PrecisionPolicy,
}

impl EmbeddingSpec {
    /// Start an encoder/embedding model specification from its required backbone geometry.
    #[must_use]
    pub fn new(id: ModelId, geometry: BackboneGeometry) -> Self {
        Self {
            id,
            geometry,
            norm_weight_offset: 0.0,
            embedding_dim: None,
            heads: vec![Head::Embedding],
            modalities: vec![Modality::Text],
            topology: None,
            requirements: CapabilityRequirements::default(),
            precision: PrecisionPolicy::default(),
        }
    }

    /// Set the projected output embedding width when it differs from `hidden_size`.
    #[must_use]
    pub const fn with_embedding_dim(mut self, dim: usize) -> Self {
        self.embedding_dim = Some(dim);
        self
    }

    /// Set the additive offset applied to normalization weights.
    #[must_use]
    pub const fn with_norm_weight_offset(mut self, offset: f32) -> Self {
        self.norm_weight_offset = offset;
        self
    }

    /// Declare an additional serving [`Head`] (for example [`Head::Rank`] on a cross-encoder).
    #[must_use]
    pub fn with_head(mut self, head: Head) -> Self {
        if !self.heads.contains(&head) {
            self.heads.push(head);
        }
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

    /// Validate all encoder invariants and produce [`ImportedModel`].
    ///
    /// # Errors
    /// Returns an invalid-input error if any dimension or IR invariant fails validation.
    pub fn build(self) -> Result<ImportedModel> {
        let model = ModelIr {
            id: self.id,
            backbone: BackboneKind::Encoder,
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
            state: Vec::new(),
            tied_embeddings: false,
            media_features: 0,
            embedding_dim: self.embedding_dim,
            topology: self.topology,
        };
        model.validate()?;
        let mut imported = ImportedModel::new(model, 0);
        imported.requirements = self.requirements;
        imported.precision = self.precision;
        Ok(imported)
    }
}
