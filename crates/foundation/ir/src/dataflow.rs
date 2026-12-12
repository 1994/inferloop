use crate::{DType, StateKind, ValueHeadOrder};
use infer_core::{Error, OpId, Result, TensorId};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, collections::BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorStorage {
    Weight { slot: String },
    Activation,
    State { layer: usize, kind: StateKind },
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub id: TensorId,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub storage: TensorStorage,
}
impl TensorSpec {
    /// # Errors
    /// Returns an invalid-input error if multiplying the dimensions overflows.
    pub fn elements(&self) -> Result<usize> {
        self.shape.iter().try_fold(1usize, |n, d| {
            n.checked_mul(*d)
                .ok_or_else(|| Error::invalid("dataflow shape overflow"))
        })
    }
}
/// One token invocation. Sequence position is supplied by the owning state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TensorOp {
    Embedding,
    Linear,
    Norm {
        epsilon: f32,
        offset: f32,
        head_dim: usize,
    },
    Split {
        widths: Vec<usize>,
        heads: usize,
    },
    /// The inputs end to end.
    Concat,
    Rope {
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f64,
    },
    /// Attention over keys and values. Causal decoder attention reads the owning state's KV
    /// cache; bidirectional encoder attention attends across the sequence directly with no KV
    /// state. Inputs are query, key and value rows, then the relative-bias states and bank when
    /// `bias` is set, then one sink logit per query head when `sinks` is set.
    Attention {
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
        #[serde(default)]
        bias: Option<RelativeBias>,
        /// Each head's softmax also covers its sink logit, whose value is zero: the sink only
        /// absorbs probability mass.
        #[serde(default)]
        sinks: bool,
        /// Bidirectional encoder attention (no causal mask; attends within `|q - k| <= window`
        /// when `window` is set, or over every token in the sequence otherwise).
        #[serde(default)]
        bidirectional: bool,
        /// Explicit score scale; `None` uses `1 / sqrt(head_dim)`.
        #[serde(default)]
        scale: Option<f32>,
        /// Optional block-pooled sparse indexer over causal KV blocks.
        /// When set, the node takes three additional inputs (`indexer_q`, `indexer_k_raw`,
        /// `indexer_k_norm_weight`) and a second state binding (`StateKind::SparseIndex`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sparse: Option<SparseAttention>,
    },
    Conv {
        channels: usize,
        kernel: usize,
    },
    Delta {
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        #[serde(default)]
        value_order: ValueHeadOrder,
    },
    GatedNorm {
        head_dim: usize,
        epsilon: f32,
    },
    /// Stable top-k routing, encoded as [expert ids, weights]; `scoring` says how router logits
    /// become weights and which inputs follow them.
    MoeRoute {
        experts: usize,
        active: usize,
        normalize: bool,
        #[serde(default)]
        scoring: RouteScoring,
    },
    /// Selected expert matrices; inputs are activation, routes, then one matrix per expert.
    ExpertLinear {
        experts: usize,
        active: usize,
        input: usize,
        output: usize,
        routed_input: bool,
    },
    MoeCombine {
        active: usize,
        hidden: usize,
    },
    Silu,
    /// Tanh-approximated GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
    GeluTanh,
    /// Exact GELU `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluErf,
    /// Layer normalization of each row over its whole width with the biased variance:
    /// `(x - mean) / sqrt(variance + epsilon) * weight + bias`. Inputs are the rows, then the
    /// `[width]` weight and bias.
    LayerNorm {
        epsilon: f32,
    },
    /// Adds a learned `[width]` vector to every row. Inputs are the rows, then the vector.
    Bias,
    Sigmoid,
    Multiply,
    Scale,
    /// Elementwise multiplication by a fixed scalar constant.
    ScaleConst {
        scale: f32,
    },
    Add,
    /// The first input minus the second.
    Subtract,
    /// The message-gate update `x - tanh(forget) * x + tanh(gain) * message` of the inputs
    /// `[x, message, forget, gain]`, elementwise and rounded after each operation in that order.
    GatedUpdate,
    /// Depthwise causal convolution with a residual: `(conv(x) + x) / sqrt(taps + 1)`, where
    /// `taps` counts the kernel once for static weights and twice when per-token weights are
    /// added. The state holds each channel's previous `kernel - 1` inputs, oldest first.
    ///
    /// Static weights are `[channels, kernel]`, oldest tap first (the last tap weights the
    /// current input). With `dynamic_heads`, the inputs are the activation, static weights
    /// `[kernel, channels]` and per-token weights `[heads, kernel]`, both indexed by backward
    /// distance (tap 0 weights the current input); a head's weights apply to its
    /// `channels / heads` consecutive channels.
    ShortConv {
        channels: usize,
        kernel: usize,
        dynamic_heads: Option<usize>,
    },
    /// Softmax mix of RMS-normalized sources by learned queries. Inputs are the queries
    /// `[queries, hidden]` and then one or more sources of `hidden` values; the outputs are one
    /// mix per query: `sum_s softmax_s(q . n_s / sqrt(hidden)) * n_s` with `n_s` the source
    /// scaled to unit root mean square (no weight).
    DepthMix {
        queries: usize,
        hidden: usize,
        epsilon: f32,
    },
    /// Per-head L2 clip: each head (first multiplied elementwise by a learned `[heads,
    /// head_dim]` scale, the second input, when `scaled`) is shrunk to norm `threshold` when
    /// longer, as `x * min(threshold / (|x| + 1e-6), 1)`, then multiplied by `log_scale` at the
    /// token's position when set.
    HeadClip {
        heads: usize,
        head_dim: usize,
        threshold: f32,
        scaled: bool,
        log_scale: Option<LogScale>,
    },
    /// RMS normalization of each `head_dim` group without a weight. Inputs are one or more
    /// tensors of whole groups; the output is their normalized values concatenated in input
    /// order.
    UnitNorm {
        head_dim: usize,
        epsilon: f32,
    },
    /// `cap * tanh(x / cap)`.
    Softcap {
        cap: f32,
    },
    /// The softcapped gated linear unit of one gate-and-up projection output: per output `p`,
    /// `softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap)`, rounded after each operation in
    /// that order. The input stores `run` gate values, then their `run` up values, repeatedly
    /// (`run = 1` interleaves the pairs); the output has half the input's values.
    SoftcapGlu {
        gate_cap: f32,
        up_cap: f32,
        run: usize,
    },
    /// Adds per-token media feature `index` (for example a vision deepstack level) to a lane
    /// whose embedding came from media; every other lane passes through unchanged.
    MediaFeature {
        index: usize,
    },
    /// Broadcasts one `[hidden]` vector into `streams` identical residual streams `[streams * hidden]`.
    StreamBroadcast {
        streams: usize,
    },
    /// Per-stream RMS normalization over `streams` adjacent groups of `head_dim` values, each
    /// scaled by `(weight + offset)` (`weight` shape `[streams * head_dim]`).
    GroupedRmsNorm {
        streams: usize,
        head_dim: usize,
        epsilon: f32,
        #[serde(default)]
        offset: f32,
    },
    /// Hyper-connection pre-sublayer collapse: inputs `[xn: streams * hidden, gate: streams * hidden]`,
    /// output `[hidden]` = `(1 / streams) * sum_s xn[s] * sigmoid(gate[s])`.
    StreamGateMean {
        streams: usize,
    },
    /// Hyper-connection post-sublayer scatter-add: inputs `[res: streams * hidden, block: hidden, inject: streams]`,
    /// output `[streams * hidden]` = `res[s] + 2 * sigmoid(inject[s]) * block`.
    StreamScatterAdd {
        streams: usize,
    },
    /// Host-staged per-layer n-gram embedding (Engram / PLE) lookup output of width `width`.
    PleEmbed {
        width: usize,
    },
    /// Per-stream Engram gate: inputs `[key: streams * hidden, query: streams * hidden, value: hidden]`,
    /// output `[streams * hidden]` = `value * sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))` where
    /// `s[c] = dot(key[c], query[c]) / sqrt(hidden)`.
    PleGate {
        streams: usize,
        hidden: usize,
    },
    /// Depthwise causal dilated 1-D convolution followed by `SiLU`. Inputs are `[x: channels, weight: channels * kernel]`,
    /// state `StateKind::Conv` holds `(kernel - 1) * dilation` historical frames per channel (oldest first).
    DilatedConv {
        channels: usize,
        kernel: usize,
        dilation: usize,
    },
    /// Causal 1-D convolution (`groups = 1` full, `groups = channels` depthwise, or grouped).
    /// Inputs are `[x: in_channels, weight: out_channels * (in_channels / groups) * kernel, bias: out_channels]`;
    /// state `StateKind::Conv` holds `(kernel - 1) * dilation` historical input frames (oldest first).
    CausalConv1d {
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        dilation: usize,
        groups: usize,
    },
    /// Causal 1-D transposed convolution with `kernel == stride` or `kernel == 2 * stride`.
    /// Inputs are `[x: in_channels, weight: in_channels * out_channels * kernel, bias: out_channels]`;
    /// state `StateKind::Conv` holds one previous input frame when `kernel == 2 * stride`.
    CausalTransConv1d {
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
    },
    /// Channel-wise `SnakeBeta` activation: `x + sin(x * exp(alpha))^2 / (exp(beta) + 1e-9)`.
    /// Inputs are `[x: channels, alpha: channels, beta: channels]`.
    SnakeBeta,
}
impl TensorOp {
    /// Stable snake-case name of the operator, for profiles, traces and censuses.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Linear => "linear",
            Self::Norm { .. } => "norm",
            Self::Split { .. } => "split",
            Self::Rope { .. } => "rope",
            Self::Attention { .. } => "attention",
            Self::Conv { .. } => "conv",
            Self::Delta { .. } => "delta",
            Self::GatedNorm { .. } => "gated_norm",
            Self::Silu => "silu",
            Self::GeluTanh => "gelu_tanh",
            Self::GeluErf => "gelu_erf",
            Self::LayerNorm { .. } => "layer_norm",
            Self::Bias => "bias",
            Self::Sigmoid => "sigmoid",
            Self::Multiply => "multiply",
            Self::Scale => "scale",
            Self::ScaleConst { .. } => "scale_const",
            Self::MoeRoute { .. } => "moe_route",
            Self::ExpertLinear { .. } => "expert_linear",
            Self::MoeCombine { .. } => "moe_combine",
            Self::Add => "add",
            Self::MediaFeature { .. } => "media_feature",
            Self::ShortConv { .. } => "short_conv",
            Self::DepthMix { .. } => "depth_mix",
            Self::HeadClip { .. } => "head_clip",
            Self::UnitNorm { .. } => "unit_norm",
            Self::Softcap { .. } => "softcap",
            Self::Concat => "concat",
            Self::Subtract => "subtract",
            Self::GatedUpdate => "gated_update",
            Self::SoftcapGlu { .. } => "softcap_glu",
            Self::StreamBroadcast { .. } => "stream_broadcast",
            Self::GroupedRmsNorm { .. } => "grouped_rms_norm",
            Self::StreamGateMean { .. } => "stream_gate_mean",
            Self::StreamScatterAdd { .. } => "stream_scatter_add",
            Self::PleEmbed { .. } => "ple_embed",
            Self::PleGate { .. } => "ple_gate",
            Self::DilatedConv { .. } => "dilated_conv",
            Self::CausalConv1d { .. } => "causal_conv1d",
            Self::CausalTransConv1d { .. } => "causal_trans_conv1d",
            Self::SnakeBeta => "snake_beta",
        }
    }
    #[must_use]
    pub const fn operation(&self, lm_head: bool) -> crate::Operation {
        use crate::Operation as O;
        match self {
            Self::Embedding => O::TokenEmbedding,
            Self::Linear if lm_head => O::LmHead,
            Self::Linear => O::MatMul,
            Self::Norm { .. } => O::RmsNorm,
            Self::Split { .. } => O::Split,
            Self::Rope { .. } => O::Rope,
            Self::Attention { .. } => O::Attention,
            Self::Conv { .. } => O::Convolution,
            Self::ShortConv { .. } => O::ShortConvolution,
            Self::DepthMix { .. } => O::DepthMix,
            Self::HeadClip { .. } => O::HeadClip,
            Self::UnitNorm { .. } => O::UnitNorm,
            Self::Softcap { .. } => O::Softcap,
            Self::SoftcapGlu { .. } => O::SoftcapGlu,
            Self::Concat => O::Concat,
            Self::Subtract => O::Subtract,
            Self::GatedUpdate => O::GatedUpdate,
            Self::Delta { .. } => O::LinearAttention,
            Self::GatedNorm { .. } => O::GatedNorm,
            Self::MoeRoute { .. } => O::MoeRoute,
            Self::ExpertLinear { .. } => O::ExpertMatMul,
            Self::MoeCombine { .. } => O::MoeCombine,
            Self::Silu => O::Silu,
            Self::GeluTanh => O::GeluTanh,
            Self::GeluErf => O::GeluErf,
            Self::LayerNorm { .. } => O::LayerNorm,
            Self::Bias => O::Bias,
            Self::Sigmoid => O::Sigmoid,
            Self::Multiply | Self::Scale | Self::ScaleConst { .. } => O::Multiply,
            Self::Add | Self::MediaFeature { .. } => O::Residual,
            Self::StreamBroadcast { .. } => O::StreamBroadcast,
            Self::GroupedRmsNorm { .. } => O::GroupedRmsNorm,
            Self::StreamGateMean { .. } => O::StreamGateMean,
            Self::StreamScatterAdd { .. } => O::StreamScatterAdd,
            Self::PleEmbed { .. } => O::PleEmbed,
            Self::PleGate { .. } => O::PleGate,
            Self::DilatedConv { .. } => O::DilatedConvolution,
            Self::CausalConv1d { .. } => O::CausalConv1d,
            Self::CausalTransConv1d { .. } => O::CausalTransConv1d,
            Self::SnakeBeta => O::SnakeBeta,
        }
    }
}
/// Hidden-state conditioned relative position bias.
///
/// Each query token supplies `rank` states per head; the bank is `[rank, extent]`, and a key at
/// backward distance `d < extent` adds
/// `sum_r state[head, r] * bank[r, d]` to that head's score. Farther keys get no bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelativeBias {
    pub rank: usize,
    pub extent: usize,
}

/// Block-pooled sparse indexer parameters carried on a [`TensorOp::Attention`] node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SparseAttention {
    /// Number of indexer query heads.
    pub query_heads: usize,
    /// Number of indexer key heads (1).
    pub kv_heads: usize,
    /// Width of each indexer query/key head.
    pub head_dim: usize,
    /// Tokens mean-pooled into one index block.
    pub compress_ratio: usize,
    /// Attended key-token budget before top-block selection engages.
    pub budget: usize,
    /// Rotary prefix dimension applied to pooled indexer keys (matches main attention `n_rot`).
    pub rotary_dim: usize,
    /// Rotary frequency base applied to pooled indexer keys.
    pub rope_theta: f64,
    /// `RMSNorm` epsilon applied to pooled indexer keys before rotation.
    pub norm_epsilon: f32,
    /// Additive `RMSNorm` gamma offset (`1.0` for zero-centered checkpoints, `0.0` when pre-folded).
    pub norm_offset: f32,
}

/// Position-dependent gain `1 + alpha * ln(max((position + 1) / floor, 1))`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogScale {
    pub alpha: f32,
    pub floor: f32,
}

/// How expert routing turns router logits into weights.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum RouteScoring {
    /// Softmax over all experts; the only input is the logits.
    #[default]
    Softmax,
    /// Independent sigmoid scores. Experts are chosen by score plus a correction bias (the second
    /// input), weighted by the uncorrected score, renormalized over the chosen experts when the
    /// route normalizes, then multiplied by `scale`.
    Sigmoid { scale: f32 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorNode {
    pub id: OpId,
    pub layer: Option<usize>,
    pub op: TensorOp,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub states: Vec<TensorId>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferLifetime {
    pub tensor: TensorId,
    pub first_node: usize,
    pub last_node: usize,
    pub slot: usize,
    pub elements: usize,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DataflowGraph {
    pub tensors: Vec<TensorSpec>,
    pub nodes: Vec<TensorNode>,
    pub hidden: Option<TensorId>,
    pub logits: Option<TensorId>,
    /// Per-token features a speculative draft reads from the target, when one is attached.
    #[serde(default)]
    pub features: Option<TensorId>,
    /// Rows the caller supplies in place of a token embedding: the input of an encoder body
    /// whose rows come from a media stem. No node produces it.
    #[serde(default)]
    pub input: Option<TensorId>,
    pub lifetimes: Vec<BufferLifetime>,
    pub scratch_elements: usize,
}
impl DataflowGraph {
    /// # Errors
    /// Returns an invalid-input or invariant error if dimensions, identities, ranges, or ownership are inconsistent.
    pub fn validate(&self) -> Result<()> {
        let mut specs = BTreeMap::new();
        let mut slots = BTreeSet::new();
        for tensor in &self.tensors {
            if tensor.elements()? == 0 || specs.insert(tensor.id, tensor).is_some() {
                return Err(Error::invalid("invalid/duplicate graph tensor"));
            }
            if let TensorStorage::Weight { slot } = &tensor.storage
                && (slot.is_empty() || !slots.insert(slot))
            {
                return Err(Error::invalid("invalid/duplicate graph weight slot"));
            }
        }
        let mut available: BTreeSet<_> = self
            .tensors
            .iter()
            .filter(|s| matches!(s.storage, TensorStorage::Weight { .. }))
            .map(|s| s.id)
            .collect();
        if let Some(input) = self.input {
            if !specs
                .get(&input)
                .is_some_and(|t| t.storage == TensorStorage::Activation)
            {
                return Err(Error::invalid("graph input must be an activation"));
            }
            available.insert(input);
        }
        let mut node_ids = BTreeSet::new();
        for node in &self.nodes {
            if !node_ids.insert(node.id) || node.outputs.is_empty() {
                return Err(Error::invalid("invalid/duplicate graph node"));
            }
            if node.inputs.iter().any(|id| !available.contains(id)) {
                return Err(Error::invalid("graph input used before definition"));
            }
            for id in &node.states {
                if !specs
                    .get(id)
                    .is_some_and(|t| matches!(t.storage, TensorStorage::State { .. }))
                {
                    return Err(Error::invalid("invalid graph state binding"));
                }
            }
            for id in &node.outputs {
                if !specs
                    .get(id)
                    .is_some_and(|t| t.storage == TensorStorage::Activation)
                    || !available.insert(*id)
                {
                    return Err(Error::invalid("graph output has multiple writers"));
                }
            }
        }
        for output in [self.hidden, self.logits, self.features]
            .into_iter()
            .flatten()
        {
            if !available.contains(&output) {
                return Err(Error::invalid("undefined graph result"));
            }
        }
        if self.hidden.is_none() || self.nodes.is_empty() {
            return Err(Error::invalid("graph has no execution result"));
        }
        let mut features = self.nodes.iter().filter_map(|node| match node.op {
            TensorOp::MediaFeature { index } => Some(index),
            _ => None,
        });
        if !features
            .by_ref()
            .enumerate()
            .all(|(order, index)| order == index)
        {
            return Err(Error::invalid(
                "media features must be consumed once, in order",
            ));
        }
        Ok(())
    }

    /// Per-token media feature rows the graph adds after the media embedding itself; a backend
    /// sizes each lane's request-supplied input as `1 + media_features()` hidden rows.
    #[must_use]
    pub fn media_features(&self) -> usize {
        self.nodes
            .iter()
            .filter(|node| matches!(node.op, TensorOp::MediaFeature { .. }))
            .count()
    }
    /// # Errors
    /// Returns an invalid-input error for an invalid graph or overflowing scratch-buffer requirements.
    pub fn plan_lifetimes(&mut self) -> Result<()> {
        self.validate()?;
        let mut bounds = BTreeMap::new();
        if let Some(input) = self.input {
            bounds.insert(input, (0, 0));
        }
        for (index, node) in self.nodes.iter().enumerate() {
            for id in &node.outputs {
                bounds.insert(*id, (index, index));
            }
            for id in &node.inputs {
                if let Some((_, last)) = bounds.get_mut(id) {
                    *last = index;
                }
            }
        }
        for id in [self.hidden, self.logits, self.features]
            .into_iter()
            .flatten()
        {
            bounds
                .get_mut(&id)
                .ok_or_else(|| Error::invariant("validated result"))?
                .1 = self.nodes.len();
        }
        let specs: BTreeMap<_, _> = self.tensors.iter().map(|t| (t.id, t)).collect();
        let mut ordered: Vec<_> = bounds.into_iter().collect();
        ordered.sort_by_key(|(id, (first, _))| (*first, *id));
        let mut buffers = Vec::<(usize, usize)>::new(); // last use, capacity
        self.lifetimes.clear();
        for (id, (first, last)) in ordered {
            let elements = specs[&id].elements()?;
            let reusable_slot = buffers
                .iter()
                .enumerate()
                .filter(|(_, (used, capacity))| *used < first && *capacity >= elements)
                .min_by_key(|(_, (_, capacity))| *capacity)
                .map(|(slot, _)| slot);
            let slot = reusable_slot.unwrap_or_else(|| {
                buffers.push((last, elements));
                buffers.len() - 1
            });
            buffers[slot].0 = last;
            self.lifetimes.push(BufferLifetime {
                tensor: id,
                first_node: first,
                last_node: last,
                slot,
                elements,
            });
        }
        self.scratch_elements = buffers
            .iter()
            .try_fold(0usize, |n, (_, size)| n.checked_add(*size))
            .ok_or_else(|| Error::invalid("scratch overflow"))?;
        Ok(())
    }
}
