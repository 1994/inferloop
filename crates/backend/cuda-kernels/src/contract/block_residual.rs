//! The block-residual decoder family (`Topology::BlockResidual`, Inkling 2).
//!
//! Softcap, subtraction, concatenation, unit RMS norm, per-head L2 clip, depth mix, residual short
//! convolution, sigmoid routing and attention with a relative bias and sinks.
use super::attention::KvCache;
use super::buffer::{Bf16, Buffer};
use super::kernels::CONV_HISTORY;
use super::recording::Recording;
use infer_core::{Error, Result};

/// Depth-mix sources one launch takes.
pub const MAX_DEPTH_SOURCES: usize = 8;
/// Operands of a gated update: x, message, forget and gain.
pub const GATED_UPDATE_OPERANDS: usize = 4;
/// Most sources one unit-norm launch concatenates.
pub const MAX_UNIT_NORM_SOURCES: usize = 2;
/// Most head clips one launch takes: an attention's query, key and relative-bias clips.
pub const MAX_HEAD_CLIPS: usize = 3;
/// Most short convolutions one launch takes: an attention's key and value convolutions.
pub const MAX_SHORT_CONVS: usize = 2;
/// Relative-bias extent the attention entry's shared profile holds.
pub const MAX_EXTENT: usize = 2048;
/// Experts of one routing row: the entry runs one thread per expert.
pub const MAX_EXPERTS: usize = 1024;
/// Queries one decode depth-mix launch reads its sources for: a looped layer's four message
/// queries.
pub const MAX_MIX_QUERIES: usize = 4;
/// Widest row the depth-mix entry keeps in registers: eight values per thread of 1024.
pub const MAX_DEPTH_HIDDEN: usize = 8192;
/// Largest head dimension the attention entry keeps in one warp's registers.
pub const MAX_HEAD_DIM: usize = 256;
/// Taps of the residual short convolution.
pub const SHORT_CONV_TAPS: usize = 4;
/// Fields of one decode lane's metadata row.
const METADATA_FIELDS: usize = 4;
/// Prefill metadata: base, count and offset.
const PREFILL_FIELDS: usize = 3;

/// How a launch's rows map to token positions in the resident metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// Each row is a decode lane with its own metadata row; a negative position marks it idle.
    Lanes,
    /// The rows are one sequence's prompt chunk, described by `[base, count, offset]`.
    Prefill,
}

impl Rows {
    /// The kernels' code for this rule.
    #[must_use]
    pub const fn rule(self) -> i32 {
        match self {
            Self::Lanes => 0,
            Self::Prefill => 1,
        }
    }

    /// Check that `metadata` describes `rows` rows under this rule.
    /// # Errors
    /// Rejects metadata too short for the rows.
    pub fn check(self, metadata: Buffer<'_, i32>, rows: usize) -> Result<()> {
        let needed = match self {
            Self::Lanes => rows.checked_mul(METADATA_FIELDS),
            Self::Prefill => Some(PREFILL_FIELDS),
        };
        if needed.is_none_or(|needed| metadata.len() < needed) {
            return Err(Error::invalid("metadata does not cover the launch rows"));
        }
        Ok(())
    }
}

/// Positions of one launch's rows: the metadata and how to read it.
#[derive(Clone, Copy, Debug)]
pub struct Positions<'a> {
    pub metadata: Buffer<'a, i32>,
    pub rows: Rows,
}

/// The log-position gain `1 + alpha * ln(max((position + 1) / floor, 1))` and the positions of
/// the rows it scales.
#[derive(Clone, Copy, Debug)]
pub struct LogGain<'a> {
    pub alpha: f32,
    pub floor: f32,
    pub positions: Positions<'a>,
}

/// Attention geometry and the relative bias of one node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BiasedAttention {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    /// Sliding window, or zero for global attention.
    pub window: usize,
    pub rank: usize,
    pub extent: usize,
    /// Rows of one KV block.
    pub block: usize,
    /// Table entries per lane when rows are lanes.
    pub table_stride: usize,
}

/// Per-row operands of one biased attention launch.
#[derive(Clone, Copy, Debug)]
pub struct AttentionOperands<'a> {
    pub out: Buffer<'a, f32>,
    pub query: Buffer<'a, f32>,
    pub cache: KvCache<'a>,
    pub relative: Buffer<'a, f32>,
    pub bank: Buffer<'a, f32>,
    pub sinks: Buffer<'a, f32>,
    pub table: Buffer<'a, i32>,
}

/// Operands of one residual short convolution.
#[derive(Clone, Copy, Debug)]
pub struct ShortConvOperands<'a> {
    pub out: Buffer<'a, f32>,
    /// Oldest, middle and newest history, `[lanes, channels]` for lanes, `[channels]` for prefill.
    pub history: [Buffer<'a, f32>; CONV_HISTORY],
    pub x: Buffer<'a, f32>,
    /// `[channels, 4]` static taps, or `[4, channels]` when `taps` adds per-row ones.
    pub weight: Buffer<'a, f32>,
    /// Per-row `[rows, heads, 4]` taps and their head count.
    pub taps: Option<(Buffer<'a, f32>, usize)>,
}

/// One head clip of a [`BlockResidual::head_clip`] launch over `[rows, heads * dim]` rows.
#[derive(Clone, Copy, Debug)]
pub struct HeadClip<'a> {
    pub out: Buffer<'a, f32>,
    pub x: Buffer<'a, f32>,
    /// `[heads, dim]` learned scale.
    pub scale: Option<Buffer<'a, f32>>,
    pub heads: usize,
    pub dim: usize,
    pub threshold: f32,
    pub log_scale: Option<LogGain<'a>>,
}

/// One convolution of a [`BlockResidual::short_conv`] launch.
#[derive(Clone, Copy, Debug)]
pub struct ShortConv<'a> {
    pub operands: ShortConvOperands<'a>,
    pub channels: usize,
}

fn unsupported(method: &str) -> Error {
    Error::unsupported(format!("{method} is not provided by this kernel source"))
}

/// The RMS norm a depth mix applies to its own rows: `mix / rms(mix) * (weight + offset)`.
#[derive(Clone, Copy, Debug)]
pub struct MixNorm<'a> {
    /// `[hidden]` scale.
    pub weight: Buffer<'a, f32>,
    pub epsilon: f32,
    pub offset: f32,
}

/// The block-residual decoder kernels of one device. Every launch records without waiting.
pub trait BlockResidual: Send + Sync {
    /// `cap * tanh(x / cap)`.
    /// # Errors
    /// Rejects mismatched lengths or a non-positive cap.
    fn softcap(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        _x: Buffer<'_, f32>,
        _cap: f32,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::softcap"))
    }

    /// The softcapped gated linear unit of `x`, which stores `run` gates then their `run` ups,
    /// repeatedly: `softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap)` per output.
    /// # Errors
    /// Rejects an `x` that is not twice `out` in whole runs, or caps that are not positive.
    fn softcap_glu(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        _x: Buffer<'_, f32>,
        _run: usize,
        _caps: [f32; 2],
    ) -> Result<()> {
        Err(unsupported("BlockResidual::softcap_glu"))
    }

    /// `a - b`.
    /// # Errors
    /// Rejects mismatched lengths.
    fn subtract(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        _a: Buffer<'_, f32>,
        _b: Buffer<'_, f32>,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::subtract"))
    }

    /// Each of `rows` rows of `a` followed by the same row of `b`.
    /// # Errors
    /// Rejects operands that are not whole rows.
    fn concat(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        _a: Buffer<'_, f32>,
        _b: Buffer<'_, f32>,
        _rows: usize,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::concat"))
    }

    /// Columns `offset .. offset + out.len() / rows` of each `stride`-wide row of `x`.
    /// # Errors
    /// Rejects a column range outside the rows.
    fn split_columns(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        _x: Buffer<'_, f32>,
        _stride: usize,
        _offset: usize,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::split_columns"))
    }

    /// BF16 columns `offset .. offset + out.len() / rows` of each `stride`-wide row of `x`.
    /// # Errors
    /// Rejects a column range outside the rows.
    fn split_columns_bf16(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, Bf16>,
        _x: Buffer<'_, Bf16>,
        _stride: usize,
        _offset: usize,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::split_columns_bf16"))
    }

    /// Each `width` group of `sources` scaled to unit root mean square, each of `rows` rows of
    /// the first source followed by the same row of the next.
    /// # Errors
    /// Rejects no or more than `MAX_UNIT_NORM_SOURCES` sources, or operands that are not whole
    /// rows of whole groups.
    fn unit_norm(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        _sources: &[Buffer<'_, f32>],
        _rows: usize,
        _width: usize,
        _epsilon: f32,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::unit_norm"))
    }

    /// `x - tanh(forget) * x + tanh(gain) * message`, elementwise.
    /// # Errors
    /// Rejects mismatched lengths.
    fn gated_update(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        [_x, _message, _forget, _gain]: [Buffer<'_, f32>; GATED_UPDATE_OPERANDS],
    ) -> Result<()> {
        Err(unsupported("BlockResidual::gated_update"))
    }

    /// Up to [`MAX_HEAD_CLIPS`] independent head clips of the same rows in one launch: each scales
    /// its rows' heads by the learned scale when it has one, clips each head's L2 norm to its
    /// threshold, and with a log gain multiplies by `1 + alpha * ln(max((position + 1) / floor,
    /// 1))`.
    /// # Errors
    /// Rejects no clips or more than the entry takes, clips over different rows, or extents that
    /// disagree.
    fn head_clip(&self, _recording: &Recording<'_>, _clips: &[HeadClip<'_>]) -> Result<()> {
        Err(unsupported("BlockResidual::head_clip"))
    }

    /// The mixes of `sources` (each `[rows, hidden]`, scaled to unit RMS) by each query (`query`
    /// holds their rows back to back) into `outs`, in query order, a few decode rows reading the
    /// sources once per [`MAX_MIX_QUERIES`] queries; with `norm` and one query, the RMS norm of
    /// each mixed row instead of the mix itself. An output may alias a source.
    /// # Errors
    /// Rejects more sources than the entry takes, a norm over several queries, rows wider than
    /// [`MAX_DEPTH_HIDDEN`], or extents that disagree.
    fn depth_mix(
        &self,
        _recording: &Recording<'_>,
        _outs: &[Buffer<'_, f32>],
        _query: Buffer<'_, f32>,
        _sources: &[Buffer<'_, f32>],
        _epsilon: f32,
        _norm: Option<MixNorm<'_>>,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::depth_mix"))
    }

    /// Up to [`MAX_SHORT_CONVS`] independent residual short convolutions of the same rows in one
    /// launch, each advancing its own history.
    /// # Errors
    /// Rejects no convolutions or more than the entry takes, convolutions over different rows,
    /// extents that disagree with the geometry, or metadata that misses rows.
    fn short_conv(
        &self,
        _recording: &Recording<'_>,
        _convolutions: &[ShortConv<'_>],
        _positions: Positions<'_>,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::short_conv"))
    }

    /// Sigmoid routing of `[rows, experts]` logits into `[rows, 2 * active]` ids and weights. With
    /// `positions`, a row that is not a real token gets id -1 and weight zero, which expert-major
    /// projections skip; without, every row is routed.
    /// # Errors
    /// Rejects more experts than the entry holds, or extents that disagree.
    #[expect(
        clippy::too_many_arguments,
        reason = "One argument per operand of the entry"
    )]
    fn sigmoid_route(
        &self,
        _recording: &Recording<'_>,
        _out: Buffer<'_, f32>,
        _logits: Buffer<'_, f32>,
        _bias: Buffer<'_, f32>,
        _active: usize,
        _normalize: bool,
        _scale: f32,
        _positions: Option<Positions<'_>>,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::sigmoid_route"))
    }

    /// Attention of each row over the paged cache with the relative bias and sinks. The cache
    /// already holds the rows' own keys and values.
    /// # Errors
    /// Rejects a geometry the entry cannot index, or operands that disagree with it.
    fn attention(
        &self,
        _recording: &Recording<'_>,
        _plan: BiasedAttention,
        _operands: AttentionOperands<'_>,
        _positions: Positions<'_>,
    ) -> Result<()> {
        Err(unsupported("BlockResidual::attention"))
    }
}
