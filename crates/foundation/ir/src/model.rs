use crate::{DType, Modality, PleNgram, Pooling, Topology};
use infer_core::{Error, ModelId, Result};
use serde::{Deserialize, Serialize};

/// Which key head each value head of a gated-delta layer reads.
///
/// It matters when value heads outnumber key heads, and it is a weight layout: every value-side tensor (the value rows of the fused input
/// projection, the gate, `a`/`b`, `A_log`, `dt_bias`, the value convolution channels and the
/// output projection's columns) is stored in this order, so the recurrence only has to look its
/// key up the same way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueHeadOrder {
    /// Value head `v` reads key head `v / (value_heads / key_heads)`: each key head's value
    /// heads are adjacent, as Hugging Face checkpoints store them.
    #[default]
    Grouped,
    /// Value head `v` reads key head `v % key_heads`: the key heads repeat, as llama.cpp's
    /// converter stores them for broadcasting.
    Tiled,
}

impl ValueHeadOrder {
    /// How many adjacent value heads share one key head, so value head `v` reads key head
    /// `v / key_run % key_heads` in either order.
    #[must_use]
    pub const fn key_run(self, key_heads: usize, value_heads: usize) -> usize {
        match self {
            Self::Grouped if key_heads > 0 => value_heads / key_heads,
            Self::Grouped | Self::Tiled => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackboneKind {
    Encoder,
    Decoder,
    EncoderDecoder,
    Hybrid,
    Recurrent,
    Multimodal,
}
/// Block-pooled sparse attention indexer parameters attached to a causal attention layer.
///
/// Sequences up to `budget` tokens attend densely over every causal position; beyond `budget`,
/// complete blocks of `compress_ratio` raw indexer keys are mean-pooled, RMS-normalized, rotated
/// at the block's opening position, and scored against `query_heads` indexer queries to select
/// the top `budget / compress_ratio` blocks plus any incomplete trailing tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseIndexer {
    /// Number of indexer query heads (for example, 4).
    pub query_heads: usize,
    /// Number of indexer key heads (must currently be 1).
    pub kv_heads: usize,
    /// Width of each indexer query/key head (for example, 128).
    pub head_dim: usize,
    /// Consecutive token keys pooled into one index block (must be > 1 and divide `budget`).
    pub compress_ratio: usize,
    /// Maximum attended key tokens before sparse block selection engages (for example, 2048).
    pub budget: usize,
    /// Whether `q_proj` and `k_proj` are stored as one fused `index_qk_proj.weight` matrix.
    #[serde(default)]
    pub fused_qk: bool,
}

impl SparseIndexer {
    /// Validate indexer geometry invariants.
    ///
    /// # Errors
    /// Rejects zero dimensions, unsupported key-head counts, or budgets not divisible by
    /// `compress_ratio`.
    pub fn validate(&self) -> Result<()> {
        if self.query_heads == 0
            || self.kv_heads != 1
            || self.head_dim == 0
            || self.compress_ratio <= 1
            || self.budget < self.compress_ratio
            || !self.budget.is_multiple_of(self.compress_ratio)
        {
            return Err(Error::invalid("invalid sparse attention indexer geometry"));
        }
        Ok(())
    }

    /// Number of top-scoring complete blocks selected once causal history exceeds `budget`.
    #[must_use]
    pub const fn top_blocks(&self) -> usize {
        self.budget / self.compress_ratio
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mixer {
    Attention {
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        output_gate: bool,
        qk_norm: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sparse_indexer: Option<SparseIndexer>,
    },
    LinearAttention {
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        conv_kernel: usize,
        #[serde(default)]
        value_order: ValueHeadOrder,
    },
    Recurrent {
        state_width: usize,
    },
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeedForward {
    Dense {
        intermediate: usize,
    },
    Moe {
        experts: usize,
        active: usize,
        intermediate: usize,
        #[serde(default)]
        normalize_topk: bool,
        #[serde(default)]
        shared_intermediate: Option<usize>,
        #[serde(default)]
        dense_layers: Vec<usize>,
        #[serde(default)]
        dense_intermediate: usize,
    },
}
/// How token positions reach the model.
///
/// Untagged, so a serialized rotary spec from before relative positions existed still reads back
/// as [`Self::Rotary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PositionSpec {
    /// Rotary embeddings, which a recipe records as `Rope` nodes.
    Rotary(Rotary),
    /// Positions enter only through the model's own graph operators, as a relative bias over at
    /// most `relative_extent` backward tokens; the model has no rotary tables.
    Relative { relative_extent: usize },
}
/// Rotary position embedding parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rotary {
    pub rope_theta: f64,
    pub rotary_fraction: f64,
    /// Temporal, height and width sections of a multimodal rotary embedding; empty for 1-D.
    pub multimodal_sections: Vec<usize>,
    pub interleaved: bool,
}
impl PositionSpec {
    /// The rotary parameters, or `None` for a model without rotary embeddings.
    #[must_use]
    pub const fn rotary(&self) -> Option<&Rotary> {
        match self {
            Self::Rotary(rotary) => Some(rotary),
            Self::Relative { .. } => None,
        }
    }

    /// Multimodal rotary sections; empty when positions are 1-D or not rotary.
    #[must_use]
    pub fn multimodal_sections(&self) -> &[usize] {
        self.rotary()
            .map_or(&[], |rotary| rotary.multimodal_sections.as_slice())
    }

    fn valid(&self) -> bool {
        match self {
            Self::Rotary(rotary) => {
                rotary.rope_theta.is_finite()
                    && rotary.rope_theta > 0.0
                    && rotary.rotary_fraction.is_finite()
                    && (0.0..=1.0).contains(&rotary.rotary_fraction)
            }
            Self::Relative { relative_extent } => *relative_extent > 0,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateKind {
    AttentionKv,
    SparseIndex,
    LinearAttention,
    Recurrent,
    Ssm,
    Conv,
    Speculation,
    Multimodal,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateRequirement {
    pub layer: usize,
    pub kind: StateKind,
    pub dtype: DType,
    pub elements: usize,
    pub per_token: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Head {
    LanguageModel,
    Embedding,
    Rank,
    Decision,
    Classification,
    Reward,
    LateInteraction,
    Audio,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelIr {
    pub id: ModelId,
    pub backbone: BackboneKind,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub max_sequence: usize,
    pub mixers: Vec<Mixer>,
    pub feed_forward: FeedForward,
    pub position: PositionSpec,
    pub norm_epsilon: f32,
    pub norm_weight_offset: f32,
    pub heads: Vec<Head>,
    pub modalities: Vec<Modality>,
    pub state: Vec<StateRequirement>,
    pub tied_embeddings: bool,
    /// Leading decoder layers whose output adds one per-token media feature, in layer order
    /// (vision deepstack); zero for families without them.
    #[serde(default)]
    pub media_features: usize,
    /// Output embedding width when the model projects hidden states to a different embedding
    /// space; `None` means the embedding width equals [`Self::hidden_size`].
    #[serde(default)]
    pub embedding_dim: Option<usize>,
    /// Default token pooling strategy for embedding workloads when callers omit an explicit
    /// pooling mode (`None` defaults to [`Pooling::Mean`]; causal embedding models such as
    /// Qwen3-Embedding declare [`Pooling::Last`]).
    #[serde(default)]
    pub default_pooling: Option<Pooling>,
    /// Wiring between layer applications beyond a plain residual stream, when the family has it.
    #[serde(default)]
    pub topology: Option<Topology>,
    /// Optional Per-Layer N-gram Embedding (PLE / Engram) capability, orthogonal to topology.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple: Option<PleNgram>,
}
impl ModelIr {
    /// Width of one embedding vector produced by this model.
    #[must_use]
    pub const fn embedding_width(&self) -> usize {
        match self.embedding_dim {
            Some(dim) => dim,
            None => self.hidden_size,
        }
    }

    /// Effective default pooling mode for embedding requests that do not specify one.
    #[must_use]
    pub const fn default_pooling(&self) -> Pooling {
        match self.default_pooling {
            Some(pooling) => pooling,
            None => Pooling::Mean,
        }
    }

    /// Multimodal vision geometry attached to an encoder topology, when present.
    #[must_use]
    pub const fn encoder_vision(&self) -> Option<&crate::PleVision> {
        match self.topology.as_ref() {
            Some(Topology::PleEncoder(encoder)) => encoder.vision.as_ref(),
            _ => None,
        }
    }

    /// Derive invariant model-family structural traits for load-time compilation and dispatch.
    #[must_use]
    pub fn traits(&self) -> ModelTraits {
        let mut attention_layers = 0;
        let mut linear_attention_layers = 0;
        let mut recurrent_layers = 0;
        let mut sparse_attention_layers = 0;
        let mut has_sliding_window = false;
        let mut has_qk_norm = false;
        let mut has_output_gate = false;
        let mut max_gqa_ratio = 0;

        for mixer in &self.mixers {
            match mixer {
                Mixer::Attention {
                    query_heads,
                    kv_heads,
                    sliding_window,
                    output_gate,
                    qk_norm,
                    sparse_indexer,
                    ..
                } => {
                    attention_layers += 1;
                    has_sliding_window |= sliding_window.is_some();
                    has_qk_norm |= *qk_norm;
                    has_output_gate |= *output_gate;
                    if sparse_indexer.is_some() {
                        sparse_attention_layers += 1;
                    }
                    if let Some(ratio) = query_heads.checked_div(*kv_heads) {
                        max_gqa_ratio = max_gqa_ratio.max(ratio);
                    }
                }
                Mixer::LinearAttention { .. } => linear_attention_layers += 1,
                Mixer::Recurrent { .. } => recurrent_layers += 1,
            }
        }

        let rotary = match &self.position {
            PositionSpec::Relative { .. } => RotaryMode::Relative,
            PositionSpec::Rotary(rotary) if rotary.multimodal_sections.is_empty() => {
                RotaryMode::Standard1D
            }
            PositionSpec::Rotary(_) => RotaryMode::Multimodal,
        };

        ModelTraits {
            backbone: self.backbone.clone(),
            attention_layers,
            linear_attention_layers,
            recurrent_layers,
            sparse_attention_layers,
            has_sliding_window,
            has_qk_norm,
            has_output_gate,
            feed_forward: if matches!(self.feed_forward, FeedForward::Moe { .. }) {
                FeedForwardKind::Moe
            } else {
                FeedForwardKind::Dense
            },
            norm_weights: if self.norm_weight_offset == 0.0 {
                NormWeightMode::Unit
            } else {
                NormWeightMode::Offset
            },
            rotary,
            max_gqa_ratio,
        }
    }

    /// # Errors
    /// Returns an invalid-input or invariant error if dimensions, identities, ranges, or ownership are inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 2
            || self.hidden_size == 0
            || self.embedding_dim == Some(0)
            || self.max_sequence == 0
            || self.mixers.is_empty()
            || self.heads.is_empty()
        {
            return Err(Error::invalid(
                "invalid model dimensions or empty layers/heads",
            ));
        }
        if !self.norm_weight_offset.is_finite()
            || !self.norm_epsilon.is_finite()
            || self.norm_epsilon <= 0.0
            || !self.position.valid()
        {
            return Err(Error::invalid(
                "invalid normalization or position parameters",
            ));
        }
        for mixer in &self.mixers {
            match mixer {
                Mixer::Attention {
                    query_heads,
                    kv_heads,
                    head_dim,
                    sliding_window,
                    sparse_indexer,
                    ..
                } => {
                    if *query_heads == 0
                        || *kv_heads == 0
                        || *head_dim == 0
                        || !query_heads.is_multiple_of(*kv_heads)
                        || *sliding_window == Some(0)
                    {
                        return Err(Error::invalid("invalid attention dimensions"));
                    }
                    if let Some(indexer) = sparse_indexer {
                        indexer.validate()?;
                    }
                }
                Mixer::LinearAttention {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    conv_kernel,
                    ..
                } if [*key_heads, *value_heads, *key_dim, *value_dim, *conv_kernel]
                    .contains(&0)
                    || !value_heads.is_multiple_of(*key_heads) =>
                {
                    return Err(Error::invalid("invalid linear attention dimensions"));
                }
                Mixer::Recurrent { state_width: 0 } => {
                    return Err(Error::invalid("empty recurrent state"));
                }
                _ => {}
            }
        }
        match &self.feed_forward {
            FeedForward::Dense { intermediate: 0 } => return Err(Error::invalid("empty FFN")),
            FeedForward::Moe {
                experts,
                active,
                intermediate,
                shared_intermediate,
                dense_layers,
                dense_intermediate,
                ..
            } if *experts == 0
                || *active == 0
                || active > experts
                || *intermediate == 0
                || *shared_intermediate == Some(0)
                || dense_layers.iter().any(|layer| *layer >= self.mixers.len())
                || (!dense_layers.is_empty() && *dense_intermediate == 0) =>
            {
                return Err(Error::invalid("invalid MoE"));
            }
            _ => {}
        }
        if self.media_features > self.mixers.len() {
            return Err(Error::invalid("media features exceed the decoder layers"));
        }
        for state in &self.state {
            if state.layer >= self.mixers.len() || state.elements == 0 {
                return Err(Error::invalid("invalid state requirement"));
            }
        }
        if let Some(ple) = &self.ple {
            ple.validate(self.mixers.len())?;
        }
        match &self.topology {
            Some(Topology::BlockResidual(block)) => block.validate(self.mixers.len()),
            Some(Topology::PleEncoder(encoder)) => encoder.validate(self.mixers.len()),
            Some(Topology::HyperConnection(hc)) => hc.validate(self.mixers.len()),
            None => Ok(()),
        }
    }
}

/// Feed-forward family variant derived from [`ModelIr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeedForwardKind {
    Dense,
    Moe,
}

/// Normalization weight offset convention derived from [`ModelIr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormWeightMode {
    Unit,
    Offset,
}

/// Position-encoding flavor derived from [`ModelIr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RotaryMode {
    Relative,
    Standard1D,
    Multimodal,
}

/// Structural invariant summary derived from [`ModelIr`] at compile and dispatch time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelTraits {
    pub backbone: BackboneKind,
    pub attention_layers: usize,
    pub linear_attention_layers: usize,
    pub recurrent_layers: usize,
    pub sparse_attention_layers: usize,
    pub has_sliding_window: bool,
    pub has_qk_norm: bool,
    pub has_output_gate: bool,
    pub feed_forward: FeedForwardKind,
    pub norm_weights: NormWeightMode,
    pub rotary: RotaryMode,
    pub max_gqa_ratio: usize,
}
