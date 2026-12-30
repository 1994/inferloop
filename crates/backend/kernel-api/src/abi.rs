//! Device kernel ABI shared by every backend.
//!
//! Each dense dataflow kernel receives two parameter blocks: its operator arguments, fixed when a
//! node is prepared, and a [`RowSpan`] that changes with every dispatch. Both are flat records of
//! 32-bit scalars, so their layout is identical in Rust, MSL, CUDA and HIP. [`header`] renders the
//! C declarations; a backend compiles its kernel sources against that text instead of mirroring
//! field orders or binding slots by hand.
//!
//! Buffer bindings follow one convention for all kernels, named by [`Binding`]. Stored weights are
//! read through [`StorageEncoding`], packed per input slot into an `encodings` word.
mod codebooks;
mod lowering;
mod sampling;

use infer_core::{Error, Result};
use infer_ir::{AffineFormat, DType, GroupedIntFormat};
use std::fmt::Write as _;

pub use codebooks::{CODEBOOK_HEADER, codebook_header};
pub use lowering::{EXPERT_BANK_SLOT, EXPERT_SCALE_SLOT, NodeArgs, PageGeometry};
pub use sampling::{SAMPLE_DRAFT_TOKENS, SAMPLE_RESULT_WORDS, SampleMode, SampleStatus};

/// Bits one input slot's [`StorageEncoding`] occupies in a packed `encodings` word.
pub const ENCODING_BITS: u32 = 5;
/// Mask selecting one slot's encoding after shifting it to the low bits.
pub const ENCODING_MASK: u32 = (1 << ENCODING_BITS) - 1;
/// Input buffer slots a dataflow kernel can bind (`x`, `w`, `v`, `z`, `bias`, `u`).
pub const INPUT_SLOTS: usize = 6;

/// A 32-bit scalar that may appear in a kernel parameter block.
pub trait AbiScalar: Copy {
    /// The type name in the rendered C declarations.
    const C_TYPE: &'static str;
    /// The scalar's bit pattern as one parameter word.
    fn word(self) -> u32;
}
impl AbiScalar for u32 {
    const C_TYPE: &'static str = "infer_u32";
    fn word(self) -> u32 {
        self
    }
}
impl AbiScalar for f32 {
    const C_TYPE: &'static str = "float";
    fn word(self) -> u32 {
        self.to_bits()
    }
}

/// Declares parameter blocks: the Rust struct, its word image, and its C declaration, from one
/// field list so the three cannot drift apart.
macro_rules! parameter_blocks {
    ($(
        $(#[$meta:meta])*
        $name:ident {
            $( $(#[$field_meta:meta])* $field:ident: $ty:ty ),* $(,)?
        }
    )*) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Clone, Copy, Default)]
            #[repr(C)]
            pub struct $name {
                $( $(#[$field_meta])* pub $field: $ty, )*
            }
            impl PartialEq for $name {
                fn eq(&self, other: &Self) -> bool {
                    self.words() == other.words()
                }
            }
            impl Eq for $name {}
            impl $name {
                /// Parameter words in declaration order.
                pub const WORDS: usize = [$(stringify!($field)),*].len();
                /// The block as the words a kernel reads, in declaration order.
                #[must_use]
                pub fn words(&self) -> [u32; Self::WORDS] {
                    [$( AbiScalar::word(self.$field) ),*]
                }
                fn declare(out: &mut String) {
                    out.push_str(concat!("typedef struct ", stringify!($name), " {\n"));
                    $(
                        out.push_str("  ");
                        out.push_str(<$ty as AbiScalar>::C_TYPE);
                        out.push_str(concat!(" ", stringify!($field), ";\n"));
                    )*
                    out.push_str(concat!("} ", stringify!($name), ";\n"));
                }
            }
        )*
        fn declare_blocks(out: &mut String) {
            $( $name::declare(out); )*
        }
    };
}

parameter_blocks! {
    /// The token rows one dispatch covers and how they group into sequences.
    ///
    /// `first_row` selects the first input row the kernel reads (the LM head reads only the last
    /// row of a chunk); `runs` counts the [`RunInfo`] entries: maximal groups of consecutive rows
    /// of one sequence.
    RowSpan {
        rows: u32,
        first_row: u32,
        runs: u32,
    }
    /// Where one token row sits in its sequence.
    ///
    /// Holds its position, token id, the offset of its sequence's page table within the bound
    /// page-table buffer, and its run.
    RowInfo {
        position: u32,
        token: u32,
        pages: u32,
        run: u32,
    }
    /// Consecutive rows of one sequence.
    ///
    /// Recurrent kernels advance them in order through the state that the run's entry of the
    /// state table addresses.
    RunInfo {
        first_row: u32,
        rows: u32,
    }
    /// Token embedding gather: `width` values per token from the table in input slot 0.
    EmbeddingArgs {
        width: u32,
        encodings: u32,
    }
    /// Dense projection: `outputs` values per row from `inputs` activations and the
    /// `[outputs, inputs]` weight in slot 1.
    LinearArgs {
        inputs: u32,
        outputs: u32,
        encodings: u32,
    }
    /// RMS norm over `head_dim` groups of a `width`-wide row, scaled by `weight + offset`.
    NormArgs {
        width: u32,
        head_dim: u32,
        epsilon: f32,
        offset: f32,
        encodings: u32,
    }
    /// Affine layer normalization over a `width`-wide row, using scale slot 1 and bias slot 2.
    LayerNormArgs {
        width: u32,
        epsilon: f32,
        encodings: u32,
    }
    /// Per-column bias addition (`out[t] = x[t] + bias[t % width]`) using bias slot 1.
    BiasArgs {
        width: u32,
        encodings: u32,
    }
    /// Optional residual addition of externally encoded media features (`active != 0`) at level
    /// `index`.
    MediaFeatureArgs {
        width: u32,
        active: u32,
        index: u32,
    }
    /// Half-head paired 2D axial rotary embedding reading per-row `cos` (slot 1) and `sin` (slot 2).
    VisionRopeArgs {
        width: u32,
        head_dim: u32,
    }
    /// Three-axis multimodal rotary embedding reading `[t, h, w]` positions (slot 1) and per-pair
    /// axis indices (slot 2).
    MropeArgs {
        width: u32,
        head_dim: u32,
        rotary_dim: u32,
        theta: f32,
    }
    /// One output of a head-interleaved split: `part_width` values per head at `offset` within
    /// each `source_width`-wide head group; the output row holds `width` values.
    SplitArgs {
        width: u32,
        source_width: u32,
        offset: u32,
        part_width: u32,
    }
    /// Rotary embedding of the first `rotary_dim` dimensions of each `head_dim` head.
    RopeArgs {
        width: u32,
        head_dim: u32,
        rotary_dim: u32,
        theta: f32,
    }
    /// Appends `kv_width` key and value values per row into a paged pool of `pool_pages` pages of
    /// `page_tokens` rows; values start after all key pages.
    KvAppendArgs {
        kv_width: u32,
        page_tokens: u32,
        pool_pages: u32,
    }
    /// Causal grouped-query attention over the paged pool; `window` zero means unbounded.
    AttentionArgs {
        width: u32,
        query_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        window: u32,
        page_tokens: u32,
        pool_pages: u32,
        /// Rank of the relative bias: per-head states in slot 3 times the `[rank, extent]` bank
        /// in slot 4 add a score term at backward distances below `extent`; zero for none.
        rank: u32,
        extent: u32,
        /// Nonzero when slot 5 holds one sink logit per query head, joining each softmax
        /// denominator without a value.
        sinks: u32,
        encodings: u32,
    }
    /// Causal depthwise convolution with `SiLU` over `taps` inputs per channel; state keeps the
    /// last `taps - 1` inputs.
    ConvArgs {
        channels: u32,
        taps: u32,
        encodings: u32,
    }
    /// Gated delta-rule recurrence. Value head `h` reads key head `h / key_run % key_heads`.
    DeltaArgs {
        width: u32,
        key_heads: u32,
        value_heads: u32,
        key_dim: u32,
        value_dim: u32,
        key_run: u32,
        encodings: u32,
    }
    /// RMS norm per `head_dim` group, scaled by the weight in slot 2 and gated by the
    /// [`UnaryFunction`] `gate` of slot 1.
    GatedNormArgs {
        width: u32,
        head_dim: u32,
        epsilon: f32,
        encodings: u32,
        gate: u32,
    }
    /// Elementwise activation selected by a [`UnaryFunction`] code.
    UnaryArgs {
        width: u32,
        function: u32,
    }
    /// Elementwise combination selected by a [`BinaryFunction`] code.
    BinaryArgs {
        width: u32,
        function: u32,
    }
    /// Row-wise concatenation of two inputs into a `width`-wide output row.
    ConcatArgs {
        width: u32,
    }
    /// Elementwise product of the [`UnaryFunction`] `activation` of slot 0 with slot 1.
    GatedProductArgs {
        width: u32,
        activation: u32,
    }
    /// Top-`active` routing over `experts` scores per row.
    ///
    /// Each row's output holds the chosen expert ids (as exact floats, best first, ties to the
    /// lower id) then their weights. Softmax scoring (`sigmoid` zero) chooses by score and weighs
    /// by probability, normalized over the chosen experts when `normalize` is nonzero. Sigmoid
    /// scoring chooses by `sigmoid(score) + bias` (the bias in slot 1) and weighs by the sigmoid,
    /// normalized over the chosen experts when `normalize` is nonzero, times `scale`.
    MoeRouteArgs {
        experts: u32,
        active: u32,
        normalize: u32,
        sigmoid: u32,
        scale: f32,
        encodings: u32,
    }
    /// One projection per routed expert.
    ///
    /// Slot 0 binds the activation (`active` rows of `inputs` values when `routed` is nonzero,
    /// else one shared row), slot 1 the routes, and slot 2 the expert bank: the node's `experts`
    /// matrices of `[outputs, inputs]` concatenated in order. When `scaled` is nonzero, slot 3
    /// binds one F32 per expert that multiplies its outputs; lowering leaves it zero and a
    /// backend that binds the bank's output scales sets it.
    ExpertLinearArgs {
        inputs: u32,
        outputs: u32,
        experts: u32,
        active: u32,
        routed: u32,
        scaled: u32,
        encodings: u32,
    }
    /// Sum of the `active` expert rows of `hidden` values, each weighted by its route
    /// probability.
    MoeCombineArgs {
        active: u32,
        hidden: u32,
    }
    /// Each `width`-wide row of slot 0 times either that row's single value in slot 1 (`scalar == 0`)
    /// or slot 1's single constant weight value (`scalar != 0`, decoded using `encodings`).
    ScaleArgs {
        width: u32,
        scalar: u32,
        encodings: u32,
    }
    /// Plain-greedy readout of one `vocab`-wide logits row.
    ///
    /// Output words `2 * slot` and `2 * slot + 1` receive the lowest index of the largest value
    /// in F32 total order (as `u32` bits) and 1.0 when every value is finite, else 0.0.
    GreedyTokenArgs {
        vocab: u32,
        slot: u32,
    }
    /// Elementwise multiplication by a fixed scalar `scale`.
    ScaleConstArgs {
        width: u32,
        scale: f32,
    }
    /// RMS normalization per `head_dim` group without a learned scale weight.
    ///
    /// With several inputs (`sources` of them, `width / sources` values each per row) each row's
    /// output concatenates the inputs' normalizations in input order.
    UnitNormArgs {
        width: u32,
        head_dim: u32,
        epsilon: f32,
        sources: u32,
    }
    /// Residual depthwise causal convolution, `(conv(x) + x) / divisor` per channel.
    ///
    /// The convolution covers a `window` of inputs, the state keeping the last `window - 1`.
    /// Static weights `[channels,
    /// window]` sit in slot 1. With `heads` nonzero, slot 1 holds static taps `[window, channels]`
    /// and slot 2 each row's per-token taps `[heads, window]`, summed per tap. `divisor` is
    /// `sqrt(taps + 1)`, counting the window once per weight source.
    ShortConvArgs {
        channels: u32,
        window: u32,
        heads: u32,
        divisor: f32,
        encodings: u32,
    }
    /// Query `query` of a depth mix.
    ///
    /// The softmax-weighted sum of the RMS-normalized `sources` (`hidden` values per row each,
    /// reached through the address table in slot 1) scored by that query's row of the
    /// `[queries, hidden]` weights in slot 0.
    DepthMixArgs {
        hidden: u32,
        sources: u32,
        query: u32,
        epsilon: f32,
        encodings: u32,
    }
    /// Per-head L2 clip to `threshold`.
    ///
    /// Heads are first scaled elementwise by slot 1 when `scaled`; `alpha` nonzero multiplies the
    /// result by `1 + alpha * ln(max(1, (position + 1) / floor))`.
    HeadClipArgs {
        width: u32,
        head_dim: u32,
        threshold: f32,
        scaled: u32,
        alpha: f32,
        floor: f32,
        encodings: u32,
    }
    /// `tanh(x / cap) * cap` elementwise.
    SoftcapArgs {
        width: u32,
        cap: f32,
    }
    /// Softcapped gated linear unit.
    ///
    /// Per output, `softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap)`, where each input row
    /// repeats `run` gates then their `run` ups.
    SoftcapGluArgs {
        width: u32,
        run: u32,
        gate_cap: f32,
        up_cap: f32,
    }
    /// Gated update `x - tanh(forget) * x + tanh(gain) * message`.
    ///
    /// The slots hold `[x, message, forget, gain]`.
    GatedUpdateArgs {
        width: u32,
    }
    /// Bidirectional grouped-query encoder attention over packed sequence runs; `window` zero means
    /// unbounded, otherwise attends within `|q - k| <= window`.
    BidirectionalAttentionArgs {
        width: u32,
        query_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        window: u32,
        scale: f32,
    }
    /// Broadcast a `[hidden]` vector across `streams` contiguous copies `[streams * hidden]`.
    StreamBroadcastArgs {
        hidden: u32,
        streams: u32,
    }
    /// RMS normalization of `streams` slices of `head_dim` each with per-element scale weights
    /// `[streams * head_dim]` in slot 1 (decoded using `encodings`).
    GroupedRmsNormArgs {
        streams: u32,
        head_dim: u32,
        epsilon: f32,
        encodings: u32,
    }
    /// Stream-gated mean over `streams` slices of `hidden`: slot 0 is `[streams * hidden]`, slot 1
    /// is `[streams * hidden]` pre-sigmoid gates.
    StreamGateMeanArgs {
        streams: u32,
        hidden: u32,
    }
    /// Stream-gated residual scatter-add: slot 0 is residual `[streams * hidden]`, slot 1 is
    /// update `[hidden]`, slot 2 is `[streams]` pre-sigmoid gates.
    StreamScatterAddArgs {
        streams: u32,
        hidden: u32,
    }
    /// Copy host-staged per-layer embedding rows of `width` floats from slot 0 to output.
    PleEmbedArgs {
        width: u32,
    }
    /// Engram per-stream signed-sqrt gated value: slot 0 is normalized keys `[streams * hidden]`,
    /// slot 1 is normalized query `[streams * hidden]`, slot 2 is value `[hidden]`.
    PleGateArgs {
        streams: u32,
        hidden: u32,
    }
    /// Causal dilated depthwise 1D convolution with `SiLU` activation.
    ///
    /// Runs over `channels` channels, `taps` taps, and `dilation` stride. Slot 0 is input
    /// `[channels]`, slot 1 is weight `[channels, taps]` (decoded using `encodings`), state is
    /// `[channels, (taps - 1) * dilation]`.
    DilatedConvArgs {
        channels: u32,
        taps: u32,
        dilation: u32,
        encodings: u32,
    }
    /// Causal 1D convolution (dense or grouped/depthwise) over streaming frame chunks.
    CausalConv1dArgs {
        frames: u32,
        in_channels: u32,
        out_channels: u32,
        taps: u32,
        dilation: u32,
        groups: u32,
        has_bias: u32,
        encodings: u32,
    }
    /// Causal 1D transposed convolution with `taps = stride` or `taps = 2 * stride`.
    CausalConvTranspose1dArgs {
        frames: u32,
        in_channels: u32,
        out_channels: u32,
        taps: u32,
        stride: u32,
        has_prev: u32,
        has_bias: u32,
        encodings: u32,
    }
    /// Periodic `SnakeBeta` activation: `x + sin^2(x * exp(alpha)) / (exp(beta) + eps)`.
    SnakeBetaArgs {
        frames: u32,
        channels: u32,
        eps: f32,
        encodings: u32,
    }
    /// Multi-codebook embedding mean across `quantizers` groups of width `hidden`.
    CodebookEmbedArgs {
        frames: u32,
        quantizers: u32,
        codebook_size: u32,
        hidden: u32,
    }
    /// Residual addition with per-channel scale: `out[t, c] = x[t, c] + y[t, c] * scale[c]`.
    LayerScaleAddArgs {
        frames: u32,
        channels: u32,
    }
    /// Clamp audio waveform samples to `[min_val, max_val]`.
    ClampAudioArgs {
        count: u32,
        min_val: f32,
        max_val: f32,
    }
    /// Block-draft residual addition and `RMSNorm` into `state` (stream) and `out` (normed).
    DraftAddNormArgs {
        width: u32,
        epsilon: f32,
    }
    /// Block-draft dynamic two-tap grouped convolution over one proposal block.
    DraftConvArgs {
        hidden: u32,
        group_size: u32,
        groups: u32,
        block: u32,
        side: u32,
        coeff_stride: u32,
    }
    /// Stores block-draft keys or values into one sequence's sliding-window ring buffer.
    DraftRingStoreArgs {
        heads: u32,
        head_dim: u32,
        ring_rows: u32,
    }
    /// Block-draft grouped-query attention over a sliding-window BF16 ring buffer.
    DraftBlockAttnArgs {
        kv_heads: u32,
        group: u32,
        head_dim: u32,
        block: u32,
        ring_rows: u32,
        window: u32,
        causal: u32,
        base: u32,
    }
    /// First-stage block-wise top-`k` candidate reduction over proposal logits.
    DraftTopPartialArgs {
        vocab: u32,
        top_block: u32,
        top_k: u32,
        blocks: u32,
    }
    /// Final top-`k` candidate merge across partial block reductions.
    DraftTopFinishArgs {
        merged: u32,
        top_k: u32,
    }
    /// Greedy bigram-scored lattice walk selecting one draft block of tokens.
    DraftSelectWalkArgs {
        rank: u32,
        top_k: u32,
        block: u32,
        anchor: u32,
        pred_encoding: u32,
        succ_encoding: u32,
    }
    /// One logits row's token decision for the sampling kernel; build it with
    /// [`SampleRow::draw`], [`SampleRow::verify`] or [`SampleRow::skip`].
    ///
    /// `mode` is a [`SampleMode`] code. A zero `temperature` selects the greatest logit; otherwise
    /// the row keeps the `top_k` greatest logits (zero keeps every token), then applies `min_p`
    /// and `top_p` in host sampling's order. `uniform_*` holds the draw's F64 uniform in `[0, 1)`
    /// as low and high words; a verify row reads it as the acceptance draw of `candidate`, and
    /// `correction_*` as the draw from the residual distribution. `support` counts the tokens of
    /// the distribution `candidate` was drawn from, in the row's draft block of
    /// [`SAMPLE_DRAFT_TOKENS`] token ids and as many F32 probabilities; zero puts all of that
    /// distribution on the candidate.
    SampleRow {
        mode: u32,
        candidate: u32,
        top_k: u32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        uniform_low: u32,
        uniform_high: u32,
        correction_low: u32,
        correction_high: u32,
        support: u32,
    }
}

/// Buffer binding slots shared by all dataflow kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    /// First node input; inputs occupy slots `0..INPUT_SLOTS`.
    Input0,
    Input1,
    Input2,
    Input3,
    Input4,
    Input5,
    /// The node's recurrent or attention state.
    State,
    /// The node's output.
    Output,
    /// The operator parameter block.
    Args,
    /// The KV page tables of the dispatch's sequences, concatenated.
    PageTable,
    /// The dispatch's [`RowInfo`] table, one entry per row.
    Rows,
    /// The dispatch's [`RowSpan`].
    Span,
    /// The dispatch's [`RunInfo`] table, one entry per run. Recurrent kernels then bind, at the
    /// state slot, one device address per run instead of a state buffer.
    Runs,
}
impl Binding {
    /// Every binding in slot order.
    pub const ALL: [Self; 13] = [
        Self::Input0,
        Self::Input1,
        Self::Input2,
        Self::Input3,
        Self::Input4,
        Self::Input5,
        Self::State,
        Self::Output,
        Self::Args,
        Self::PageTable,
        Self::Rows,
        Self::Span,
        Self::Runs,
    ];
    /// The slot index a kernel declares for this binding.
    #[must_use]
    pub const fn slot(self) -> u32 {
        self as u32
    }
    /// The input binding for node input `index`.
    ///
    /// # Errors
    /// Rejects an index outside `0..INPUT_SLOTS`.
    pub fn input(index: usize) -> Result<Self> {
        Self::ALL
            .get(index)
            .copied()
            .filter(|_| index < INPUT_SLOTS)
            .ok_or_else(|| Error::unsupported("node input exceeds the kernel ABI input slots"))
    }
    const fn macro_name(self) -> &'static str {
        match self {
            Self::Input0 => "INFER_BIND_INPUT0",
            Self::Input1 => "INFER_BIND_INPUT1",
            Self::Input2 => "INFER_BIND_INPUT2",
            Self::Input3 => "INFER_BIND_INPUT3",
            Self::Input4 => "INFER_BIND_INPUT4",
            Self::Input5 => "INFER_BIND_INPUT5",
            Self::State => "INFER_BIND_STATE",
            Self::Output => "INFER_BIND_OUTPUT",
            Self::Args => "INFER_BIND_ARGS",
            Self::PageTable => "INFER_BIND_PAGE_TABLE",
            Self::Rows => "INFER_BIND_ROWS",
            Self::Span => "INFER_BIND_SPAN",
            Self::Runs => "INFER_BIND_RUNS",
        }
    }
}

/// How a kernel decodes one stored input element to F32.
///
/// Dense encodings decode element by element; a grouped-integer encoding stores whole GGML blocks
/// per matrix row and an affine encoding whole MLX groups, decoded by the kernels that read the
/// tensor as a matrix (projections and embeddings).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StorageEncoding {
    #[default]
    F32,
    Bf16,
    F16,
    Grouped(GroupedIntFormat),
    Affine(AffineFormat),
}
impl StorageEncoding {
    /// Codes of the dense encodings; grouped formats follow in [`GroupedIntFormat::ALL`] order.
    const DENSE: [Self; 3] = [Self::F32, Self::Bf16, Self::F16];
    /// Every encoding in code order.
    fn all() -> impl Iterator<Item = Self> {
        Self::DENSE
            .into_iter()
            .chain(GroupedIntFormat::ALL.into_iter().map(Self::Grouped))
            .chain(AffineFormat::ALL.into_iter().map(Self::Affine))
    }
    /// The encoding code kernels compare against.
    #[must_use]
    pub fn code(self) -> u32 {
        Self::all()
            .zip(0u32..)
            .find_map(|(encoding, code)| (encoding == self).then_some(code))
            .unwrap_or(ENCODING_MASK)
    }
    /// Whether elements decode independently, so any kernel can read this storage.
    #[must_use]
    pub const fn is_dense(self) -> bool {
        !matches!(self, Self::Grouped(_) | Self::Affine(_))
    }
    /// The encoding for a stored dtype.
    ///
    /// # Errors
    /// Rejects dtypes no dense kernel decodes.
    pub fn from_dtype(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::Bf16 => Ok(Self::Bf16),
            DType::F16 => Ok(Self::F16),
            _ => Err(Error::unsupported(
                "dense kernels decode only F32, BF16 and F16 storage",
            )),
        }
    }
    /// Packs per-slot encodings into one `encodings` word.
    ///
    /// # Errors
    /// Rejects more encodings than input slots.
    pub fn pack(encodings: &[Self]) -> Result<u32> {
        if encodings.len() > INPUT_SLOTS {
            return Err(Error::unsupported(
                "node input exceeds the kernel ABI input slots",
            ));
        }
        Ok(encodings
            .iter()
            .zip(0u32..)
            .fold(0, |word, (encoding, slot)| {
                word | encoding.code() << (slot * ENCODING_BITS)
            }))
    }
    /// The encoding of input `slot` in a packed `encodings` word.
    ///
    /// # Errors
    /// Rejects a slot outside the input slots or an unknown code.
    pub fn unpack(encodings: u32, slot: usize) -> Result<Self> {
        let shift = u32::try_from(slot)
            .ok()
            .filter(|_| slot < INPUT_SLOTS)
            .and_then(|slot| slot.checked_mul(ENCODING_BITS))
            .ok_or_else(|| Error::invalid("encoding slot outside the kernel ABI input slots"))?;
        let code = encodings >> shift & ENCODING_MASK;
        Self::all()
            .find(|encoding| encoding.code() == code)
            .ok_or_else(|| Error::invalid("unknown storage encoding code"))
    }
    fn macro_name(self) -> String {
        match self {
            Self::F32 => "INFER_ENCODING_F32".into(),
            Self::Bf16 => "INFER_ENCODING_BF16".into(),
            Self::F16 => "INFER_ENCODING_F16".into(),
            Self::Grouped(format) => format!("INFER_ENCODING_{}", format.label().to_uppercase()),
            Self::Affine(format) => format!("INFER_ENCODING_{}", format.label().to_uppercase()),
        }
    }
}

/// Activation computed by a unary kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryFunction {
    Silu,
    Sigmoid,
    GeluTanh,
    GeluErf,
}
impl UnaryFunction {
    const ALL: [Self; 4] = [Self::Silu, Self::Sigmoid, Self::GeluTanh, Self::GeluErf];
    /// The function code kernels compare against.
    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }
    const fn macro_name(self) -> &'static str {
        match self {
            Self::Silu => "INFER_UNARY_SILU",
            Self::Sigmoid => "INFER_UNARY_SIGMOID",
            Self::GeluTanh => "INFER_UNARY_GELU_TANH",
            Self::GeluErf => "INFER_UNARY_GELU_ERF",
        }
    }
}

/// Combination computed by a binary kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryFunction {
    Add,
    Multiply,
    Subtract,
}
impl BinaryFunction {
    const ALL: [Self; 3] = [Self::Add, Self::Multiply, Self::Subtract];
    /// The function code kernels compare against.
    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }
    const fn macro_name(self) -> &'static str {
        match self {
            Self::Add => "INFER_BINARY_ADD",
            Self::Multiply => "INFER_BINARY_MULTIPLY",
            Self::Subtract => "INFER_BINARY_SUBTRACT",
        }
    }
}

fn define(out: &mut String, name: &str, value: u32) {
    // Writing to a String cannot fail.
    let _ = writeln!(out, "#define {name} {value}u");
}

/// Scalar element math shared by every backend's kernels, valid MSL and CUDA C++.
///
/// Runtime-compiled backends prepend it after [`header`]; ahead-of-time CUDA kernels include the
/// same file from `include/`, so an operator's per-element arithmetic has one definition.
pub const MATH_HEADER: &str = include_str!("../include/infer_math.h");

/// Block-quantized weight decoders shared by every backend's kernels, valid MSL and CUDA C++.
///
/// Runtime-compiled backends prepend it after [`CODEBOOK_HEADER`], which it requires;
/// ahead-of-time CUDA kernels include the same file from `include/`, so a format's decoding has
/// one definition. Each backend keeps its own indexing, launch shape and reductions.
pub const FORMATS_HEADER: &str = include_str!("../include/infer_formats.h");

/// C declarations of the kernel ABI, valid MSL, CUDA C++ and HIP C++.
#[must_use]
pub fn header() -> String {
    let mut out = String::from(
        "// Generated by infer-kernel-api; do not edit.\n\
         #ifndef INFER_ABI_H\n#define INFER_ABI_H\n\
         #ifdef __METAL_VERSION__\ntypedef uint infer_u32;\n\
         #else\n#include <stdint.h>\ntypedef uint32_t infer_u32;\n#endif\n",
    );
    for binding in Binding::ALL {
        define(&mut out, binding.macro_name(), binding.slot());
    }
    define(&mut out, "INFER_ENCODING_BITS", ENCODING_BITS);
    define(&mut out, "INFER_ENCODING_MASK", ENCODING_MASK);
    for encoding in StorageEncoding::all() {
        define(&mut out, &encoding.macro_name(), encoding.code());
    }
    for function in UnaryFunction::ALL {
        define(&mut out, function.macro_name(), function.code());
    }
    for function in BinaryFunction::ALL {
        define(&mut out, function.macro_name(), function.code());
    }
    for mode in SampleMode::ALL {
        define(&mut out, mode.macro_name(), mode.code());
    }
    for status in SampleStatus::ALL {
        define(&mut out, status.macro_name(), status.code());
    }
    define(&mut out, "INFER_SAMPLE_RESULT_WORDS", SAMPLE_RESULT_WORDS);
    define(&mut out, "INFER_SAMPLE_DRAFT_TOKENS", SAMPLE_DRAFT_TOKENS);
    declare_blocks(&mut out);
    out.push_str("#endif\n");
    out
}

#[cfg(test)]
mod tests;
