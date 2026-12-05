//! Decoder structure beyond one mixer and one feed-forward per layer.
//!
//! [`crate::ModelIr::mixers`] lists the executed layer applications. A family whose layers read
//! more than the previous layer's output, or whose layers run more than once, describes that wiring
//! here so its recipe can build the graph from the model alone.
use crate::LogScale;
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// How the executed layer applications connect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Topology {
    BlockResidual(BlockResidual),
    PleEncoder(PleEncoder),
    HyperConnection(HyperConnection),
}

/// Multi-stream hyper-connection residual topology (e.g. `Qwen4` / `qwen4exp`).
///
/// The decoder maintains `streams` parallel residual streams of width `hidden_size`. Before each
/// sublayer (attention / linear-attention and feed-forward), a low-rank dynamic mixer collapses
/// the streams to one `[hidden_size]` input and emits per-stream scatter weights; after the
/// sublayer, its output is scattered back into all `streams` residual streams. The final head
/// collapses the streams with a dedicated mixer instead of a scalar output norm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperConnection {
    /// Parallel residual streams (`hc_count`, must be greater than 1).
    pub streams: usize,
    /// Bottleneck dimension of the per-sublayer stream gate (`hc_low_rank`).
    pub low_rank: usize,
    /// Whether `hc_*_down` and `hc_*_inject` are stored as one fused `[low_rank + streams, streams * hidden]` matrix.
    #[serde(default = "default_true")]
    pub fused_down_inject: bool,
    /// Whether linear-attention `in_proj_qkv` + `in_proj_z` and `in_proj_b` + `in_proj_a` are fused.
    #[serde(default = "default_true")]
    pub fused_linear_projections: bool,
    /// Optional Engram / Per-Layer N-gram Embedding (PLE) module injected before one layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple: Option<PleNgram>,
    /// Optional Qwen Sparse Attention (QSA) token budget on full-attention layers.
    /// Dense causal attention is exact up to `budget` tokens; sequences exceeding `budget`
    /// require sparse indexer selection and must fail explicitly if dense-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse_attention_budget: Option<usize>,
}

const fn default_true() -> bool {
    true
}

/// Per-layer n-gram hash embedding (Engram / PLE) injected into one hyper-connection layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleNgram {
    /// Zero-based layer index where PLE is injected.
    pub layer: usize,
    /// Maximum n-gram order (`>= 2`, e.g. `3` for bigrams and trigrams).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`n_heads = (ngram_size - 1) * heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Embedding width of each gathered table row (`ple_head_dim`, e.g. `128`).
    pub head_dim: usize,
    /// Depthwise causal conv kernel size (dilated by `ngram_size`).
    pub conv_kernel: usize,
    /// Token id that resets the n-gram predecessor window.
    pub eos_token_id: u32,
    /// Stand-in token id used for non-text / image positions when hashing.
    pub image_token_id: u32,
    /// 64-bit hash multipliers, length `ngram_size`.
    pub layer_multipliers: Vec<u64>,
    /// Table row offsets per hash head, length `n_heads`.
    pub head_offsets: Vec<u32>,
    /// Hash moduli per hash head, length `n_heads`.
    pub head_vocab_sizes: Vec<u32>,
}

/// Maximum n-gram window supported by `PleNgram` (matches `MAX_PLE_NGRAM`).
pub const MAX_PLE_NGRAM: usize = 8;

impl PleNgram {
    /// Total number of hash heads gathered per token: `(ngram_size - 1) * heads_per_ngram`.
    #[must_use]
    pub const fn n_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Concatenated PLE embedding width per token: `n_heads() * head_dim`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.n_heads() * self.head_dim
    }

    /// Number of historical frames retained by the dilated causal convolution: `(conv_kernel - 1) * ngram_size`.
    #[must_use]
    pub const fn conv_history(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.ngram_size
    }

    /// Minimum number of rows required in `per_layer_token_embd.weight`.
    #[must_use]
    pub fn min_table_rows(&self) -> usize {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(&offset, &size)| offset as usize + size as usize)
            .max()
            .unwrap_or(0)
    }

    /// Compute the `n_heads()` table row indices for `token` given its preceding tokens
    /// `prev_oldest_first` (at most `ngram_size - 1` predecessors; missing entries before sequence
    /// start or at/before `eos_token_id` are replaced with `eos_token_id`).
    ///
    /// Matches `llm_graph_input_qwen4exp_ple::set_input` in llama.cpp.
    pub fn row_indices(&self, token: u32, prev_oldest_first: &[u32], out: &mut [u32]) {
        let eos = self.eos_token_id;
        let n_gram = self.ngram_size;
        let per_gram = self.heads_per_ngram;
        let mut ctx = [eos; MAX_PLE_NGRAM];
        ctx[0] = token;
        let mut cut = false;
        for step in 1..n_gram.min(ctx.len()) {
            let prev = if cut || step > prev_oldest_first.len() {
                None
            } else {
                Some(prev_oldest_first[prev_oldest_first.len() - step])
            };
            match prev {
                Some(tok) if tok != eos => ctx[step] = tok,
                _ => {
                    cut = true;
                    ctx[step] = eos;
                }
            }
        }
        for order in 2..=n_gram {
            let mut mixed = u64::from(ctx[0]).wrapping_mul(self.layer_multipliers[0]);
            for (&tok, &mult) in ctx[1..order].iter().zip(&self.layer_multipliers[1..order]) {
                mixed ^= u64::from(tok).wrapping_mul(mult);
            }
            let base = (order - 2) * per_gram;
            for group in 0..per_gram {
                let head = base + group;
                let vocab = u64::from(self.head_vocab_sizes[head]);
                let offset = u64::from(self.head_offsets[head]);
                let row = (mixed % vocab) + offset;
                if let Some(slot) = out.get_mut(head) {
                    *slot = u32::try_from(row).unwrap_or(u32::MAX);
                }
            }
        }
    }

    /// # Errors
    /// Rejects malformed n-gram dimensions, out-of-range layer index, or mismatched hash tables.
    pub fn validate(&self, layers: usize) -> Result<()> {
        let n_heads = self.n_heads();
        if self.layer >= layers
            || self.ngram_size < 2
            || self.ngram_size > MAX_PLE_NGRAM
            || self.heads_per_ngram == 0
            || self.head_dim == 0
            || self.conv_kernel < 2
            || n_heads == 0
            || self.layer_multipliers.len() != self.ngram_size
            || self.head_offsets.len() != n_heads
            || self.head_vocab_sizes.len() != n_heads
            || self.head_vocab_sizes.contains(&0)
            || self
                .head_offsets
                .iter()
                .zip(&self.head_vocab_sizes)
                .any(|(&off, &sz)| off.checked_add(sz).is_none())
        {
            return Err(Error::invalid("invalid PLE n-gram topology"));
        }
        Ok(())
    }
}

impl HyperConnection {
    /// # Errors
    /// Rejects invalid stream count, low-rank dimension, sparse budget, or PLE specification.
    pub fn validate(&self, layers: usize) -> Result<()> {
        if layers == 0
            || self.streams <= 1
            || self.low_rank == 0
            || self.sparse_attention_budget == Some(0)
        {
            return Err(Error::invalid("invalid hyper-connection topology"));
        }
        if let Some(ple) = &self.ple {
            ple.validate(layers)?;
        }
        Ok(())
    }
}

/// Vision encoder geometry attached to a multimodal PLE encoder (e.g. `EmbeddingGemma` 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PleVision {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub max_soft_tokens: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
    pub image_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

impl PleVision {
    /// # Errors
    /// Rejects zero or non-finite vision encoder geometry parameters.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.head_dim == 0
            || self.patch_size == 0
            || self.pooling_kernel_size == 0
            || self.position_embedding_size == 0
            || self.max_soft_tokens == 0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
        {
            return Err(Error::invalid("invalid PLE vision encoder geometry"));
        }
        Ok(())
    }
}

/// A bidirectional transformer encoder with projection-only per-layer embeddings (PLE),
/// post-sublayer norms, value unit normalization, per-layer scalars and an output embedding
/// projection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PleEncoder {
    /// Scale multiplied into token embeddings before layer 0 and the PLE projection.
    pub embed_scale: f32,
    /// Scale multiplied into the PLE projection output before its shared `RMSNorm`.
    pub ple_scale: f32,
    /// Width of each layer's per-layer embedding slice.
    pub ple_dim: usize,
    /// Per-layer rotary frequency base (distinct for sliding vs full attention layers).
    pub layer_rope_thetas: Vec<f64>,
    /// Attention score scale (`1.0` when Q, K and V are RMS-normalized).
    pub attention_scale: f32,
    /// Output embedding width produced by `embedding_projection`.
    pub embedding_dim: usize,
    /// Optional attached multimodal vision encoder geometry (absent for text-only checkpoints).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<PleVision>,
}

impl PleEncoder {
    /// # Errors
    /// Rejects invalid scales, dimensions, or a rotary base table that does not match `layers`.
    pub fn validate(&self, layers: usize) -> Result<()> {
        if layers == 0
            || self.ple_dim == 0
            || self.embedding_dim == 0
            || self.layer_rope_thetas.len() != layers
            || !self.embed_scale.is_finite()
            || self.embed_scale <= 0.0
            || !self.ple_scale.is_finite()
            || self.ple_scale <= 0.0
            || !self.attention_scale.is_finite()
            || self.attention_scale <= 0.0
            || self
                .layer_rope_thetas
                .iter()
                .any(|theta| !(theta.is_finite() && *theta > 0.0))
        {
            return Err(Error::invalid("invalid PLE encoder topology"));
        }
        if let Some(vision) = &self.vision {
            vision.validate()?;
        }
        Ok(())
    }
}

/// A decoder with block attention residuals.
///
/// Every sublayer reads a learned softmax mix of the states that closed earlier blocks and the
/// running sum of the current block, instead of the residual stream alone.
///
/// Attention uses clipped heads, a hidden-state conditioned relative bias, sinks and residual short
/// convolutions; the feed-forward is a sigmoid-routed mixture of softcapped `SwiGLU` experts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockResidual {
    /// Stored decoder layers; with a loop, the applications outnumber them.
    pub layers: usize,
    /// A block closes before every layer whose index is a multiple of this.
    pub layers_per_block: usize,
    pub looped: Option<Loop>,
    /// Taps of every short convolution.
    pub conv_kernel: usize,
    /// Relative-bias states per head.
    pub relative_rank: usize,
    /// L2 clip threshold of query and key heads.
    pub head_clip: f32,
    /// L2 clip threshold of the relative-bias states.
    pub relative_clip: f32,
    /// Position gain of the global layers' queries and relative states.
    pub log_scale: LogScale,
    /// Softcaps of the expert gate and up projections.
    pub expert_softcaps: [f32; 2],
    pub logit_softcap: f32,
    /// Factor on the renormalized expert weights.
    pub route_scale: f32,
    /// How the stored fused gate-up projection orders its rows.
    #[serde(default)]
    pub gate_up_rows: GateUpRows,
    /// How the stored message queries are grouped.
    #[serde(default)]
    pub message_queries: MessageQueries,
}

/// Row order of a stored fused gate-up expert projection: a weight layout, so the graph splits
/// the projection the way the rows are stored instead of the loader moving them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateUpRows {
    /// Gate and up rows alternate, gate first.
    #[default]
    Interleaved,
    /// All gate rows, then all up rows.
    Halves,
}

/// Grouping of the stored message queries of a loop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageQueries {
    /// Two tensors of `2 * looped layers` rows: query and MLP queries of each layer, then its
    /// key and value queries.
    #[default]
    Stacked,
    /// One `[4, hidden]` tensor per looped layer: query, key, value and MLP queries.
    PerLayer,
}

/// Layers `start..end` run `passes` times with shared weights. Every pass after the first restarts
/// from the state before the loop and reads messages from the previous pass through gates of
/// rank `gate_rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Loop {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub gate_rank: usize,
}

/// One executed application of a stored layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Application {
    pub layer: usize,
    /// Pass over the loop, zero outside it.
    pub pass: usize,
}

impl BlockResidual {
    /// Every layer application in execution order: the layers before the loop, each pass over
    /// the loop, then the layers after it.
    pub fn applications(&self) -> impl Iterator<Item = Application> + use<> {
        let layers = self.layers;
        let (start, end, passes) = self.looped.map_or((layers, layers, 1), |looped| {
            (looped.start, looped.end, looped.passes)
        });
        let once = |layer| Application { layer, pass: 0 };
        (0..start)
            .map(once)
            .chain(
                (0..passes).flat_map(move |pass| {
                    (start..end).map(move |layer| Application { layer, pass })
                }),
            )
            .chain((end..layers).map(once))
    }

    /// # Errors
    /// Rejects block, loop or clip parameters that cannot describe `applications` executed
    /// layer applications.
    pub fn validate(&self, applications: usize) -> Result<()> {
        let finite = [
            self.head_clip,
            self.relative_clip,
            self.log_scale.alpha,
            self.log_scale.floor,
            self.expert_softcaps[0],
            self.expert_softcaps[1],
            self.logit_softcap,
            self.route_scale,
        ];
        let block = self.layers_per_block;
        let looped_ok = self.looped.is_none_or(|looped| {
            looped.start > 0
                && looped.start < looped.end
                && looped.end <= self.layers
                && looped.passes > 0
                && looped.gate_rank > 0
                && looped.start.is_multiple_of(block)
                && looped.end.is_multiple_of(block)
        });
        if self.layers == 0
            || block == 0
            || self.conv_kernel < 2
            || self.relative_rank == 0
            || !looped_ok
            || finite
                .iter()
                .any(|value| !(value.is_finite() && *value > 0.0))
            || self.applications().count() != applications
        {
            return Err(Error::invalid("invalid block-residual topology"));
        }
        Ok(())
    }
}
