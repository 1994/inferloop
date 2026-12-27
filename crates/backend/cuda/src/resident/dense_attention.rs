//! A graph's attention nodes, classified once: quotes, load-time tuning, workspaces, validation,
//! KV policy and verification planning take a node's family and geometry from here instead of
//! matching [`TensorOp::Attention`] ad-hoc.
use crate::AttentionProfile;
use crate::launch::attention_mma::catalog;
use crate::tuning::attention::Shape;
use infer_core::TensorId;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_VERIFY_GROUPED, FLASHINFER_LANE_MULTIPLE, grouped_verify_geometry,
};
use infer_ir::{DataflowGraph, RelativeBias, SparseAttention, TensorNode, TensorOp};

/// Geometry and KV binding of one dense [`TensorOp::Attention`] node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseAttention {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Sliding window in tokens; `None` attends over the whole cache.
    pub window: Option<usize>,
    /// The KV cache; `None` for attention over its own input, as encoders run.
    pub state: Option<TensorId>,
}

/// Geometry, indexer configuration and state bindings of one sparse-indexed
/// [`TensorOp::Attention`] node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseNode {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Sliding window in tokens; `None` attends over the whole cache.
    pub window: Option<usize>,
    /// Block-pooled sparse indexer parameters carried on the IR node.
    pub spec: SparseAttention,
    /// Relative bias on an invalid combined node, preserved so validation rejects it.
    pub bias: Option<RelativeBias>,
    /// Sink flag on an invalid combined node, preserved so validation rejects it.
    pub sinks: bool,
    /// The main KV cache; `None` when classified from a bare operator or without states.
    pub state: Option<TensorId>,
    /// The sparse-index state (`StateKind::SparseIndex`).
    pub index_state: Option<TensorId>,
}

impl SparseNode {
    /// Whether this node also carries a relative bias or sink logits (rejected at validation).
    #[must_use]
    pub const fn has_bias_or_sinks(&self) -> bool {
        self.bias.is_some() || self.sinks
    }
}

/// Geometry and bias/sink configuration of one relative-bias or sink [`TensorOp::Attention`] node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BiasedNode {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Sliding window in tokens; `None` attends over the whole cache.
    pub window: Option<usize>,
    /// Relative position bias parameters; `None` for a sinks-only node (rejected at validation).
    pub bias: Option<RelativeBias>,
    /// Whether each head carries a sink logit.
    pub sinks: bool,
    /// The KV cache; `None` when classified from a bare operator or without states.
    pub state: Option<TensorId>,
}

/// Execution family of one [`TensorOp::Attention`] node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttentionKind {
    /// Dense attention without relative bias, sink logits or a sparse indexer.
    Dense(DenseAttention),
    /// Block-pooled sparse indexed attention.
    Sparse(SparseNode),
    /// Attention with a relative position bias and/or sink logits.
    Biased(BiasedNode),
}

/// One [`TensorOp::Attention`] node classified into its execution family, together with
/// cross-family attributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionNode {
    pub kind: AttentionKind,
    /// Bidirectional encoder attention (no causal mask).
    pub bidirectional: bool,
    /// Explicit score scale; `None` uses `1 / sqrt(head_dim)`.
    pub scale: Option<f32>,
}

impl AttentionNode {
    /// Classify `op` with its bound `states` into an attention view, or `None` for any other
    /// operator. This is the single canonical classifier over [`TensorOp::Attention`].
    #[must_use]
    pub const fn classify(op: &TensorOp, states: &[TensorId]) -> Option<Self> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            bias,
            sinks,
            bidirectional,
            scale,
            sparse,
        } = *op
        else {
            return None;
        };
        let state = match states {
            [first, ..] => Some(*first),
            [] => None,
        };
        let kind = if let Some(spec) = sparse {
            let index_state = match states {
                [_, second, ..] => Some(*second),
                _ => None,
            };
            AttentionKind::Sparse(SparseNode {
                query_heads,
                kv_heads,
                head_dim,
                window,
                spec,
                bias,
                sinks,
                state,
                index_state,
            })
        } else if bias.is_some() || sinks {
            AttentionKind::Biased(BiasedNode {
                query_heads,
                kv_heads,
                head_dim,
                window,
                bias,
                sinks,
                state,
            })
        } else {
            AttentionKind::Dense(DenseAttention {
                query_heads,
                kv_heads,
                head_dim,
                window,
                state,
            })
        };
        Some(Self {
            kind,
            bidirectional,
            scale,
        })
    }

    /// Classify `node`, or `None` for any non-attention operator.
    #[must_use]
    pub fn of(node: &TensorNode) -> Option<Self> {
        Self::classify(&node.op, &node.states)
    }

    /// Classify a bare operator without graph state bindings.
    #[must_use]
    pub const fn from_op(op: &TensorOp) -> Option<Self> {
        Self::classify(op, &[])
    }

    /// Every attention node of `graph`, in node order.
    pub fn all(graph: &DataflowGraph) -> impl Iterator<Item = Self> {
        graph.nodes.iter().filter_map(Self::of)
    }

    /// Whether this attention carries a relative bias or sink logits.
    #[must_use]
    pub const fn has_bias_or_sinks(&self) -> bool {
        self.kind.has_bias_or_sinks()
    }
}

impl AttentionKind {
    /// Classify `node` into its attention family; `None` for any other operator.
    #[must_use]
    pub fn of(node: &TensorNode) -> Option<Self> {
        AttentionNode::of(node).map(|attention| attention.kind)
    }

    /// Classify a bare operator without graph state bindings.
    #[must_use]
    pub const fn from_op(op: &TensorOp) -> Option<Self> {
        match AttentionNode::from_op(op) {
            Some(attention) => Some(attention.kind),
            None => None,
        }
    }

    /// Every attention node of `graph` classified by family, in node order.
    pub fn all(graph: &DataflowGraph) -> impl Iterator<Item = Self> {
        AttentionNode::all(graph).map(|attention| attention.kind)
    }

    /// Query head count.
    #[must_use]
    pub const fn query_heads(&self) -> usize {
        match self {
            Self::Dense(node) => node.query_heads,
            Self::Sparse(node) => node.query_heads,
            Self::Biased(node) => node.query_heads,
        }
    }

    /// Key/value head count.
    #[must_use]
    pub const fn kv_heads(&self) -> usize {
        match self {
            Self::Dense(node) => node.kv_heads,
            Self::Sparse(node) => node.kv_heads,
            Self::Biased(node) => node.kv_heads,
        }
    }

    /// Head dimension.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self {
            Self::Dense(node) => node.head_dim,
            Self::Sparse(node) => node.head_dim,
            Self::Biased(node) => node.head_dim,
        }
    }

    /// Sliding window in tokens; `None` attends over the whole cache.
    #[must_use]
    pub const fn window(&self) -> Option<usize> {
        match self {
            Self::Dense(node) => node.window,
            Self::Sparse(node) => node.window,
            Self::Biased(node) => node.window,
        }
    }

    /// Main KV cache state, if bound.
    #[must_use]
    pub const fn state(&self) -> Option<TensorId> {
        match self {
            Self::Dense(node) => node.state,
            Self::Sparse(node) => node.state,
            Self::Biased(node) => node.state,
        }
    }

    /// Whether this attention carries a relative bias or sink logits.
    #[must_use]
    pub const fn has_bias_or_sinks(&self) -> bool {
        match self {
            Self::Dense(_) => false,
            Self::Sparse(node) => node.has_bias_or_sinks(),
            Self::Biased(_) => true,
        }
    }
}

impl DenseAttention {
    /// `node` as dense attention; `None` for sparse, biased/sink attention and any other operator.
    #[must_use]
    pub fn of(node: &TensorNode) -> Option<Self> {
        match AttentionKind::of(node) {
            Some(AttentionKind::Dense(dense)) => Some(dense),
            _ => None,
        }
    }

    /// Every dense attention node of `graph`, in node order.
    pub fn all(graph: &DataflowGraph) -> impl Iterator<Item = Self> {
        graph.nodes.iter().filter_map(Self::of)
    }

    /// What the kernel searches measure for `lanes` query rows.
    #[must_use]
    pub fn shape(&self, lanes: usize) -> Shape {
        Shape {
            heads: self.query_heads,
            kv_heads: self.kv_heads,
            dim: self.head_dim,
            lanes,
            window: self.window.unwrap_or(0),
        }
    }

    /// Whether the grouped verification kernel accepts these heads.
    #[must_use]
    pub fn verifies_grouped(&self) -> bool {
        ATTENTION_VERIFY_GROUPED
            .geometry()
            .accepts(&grouped_verify_geometry(
                self.query_heads,
                self.kv_heads,
                self.head_dim,
            ))
    }
}

impl AttentionProfile {
    /// Whether every target attention node has an available BF16 prefill implementation.
    /// This is an allocation-free geometry/artifact check; the CLI separately requires a
    /// native FP4 package, declared FP8 KV and a complete supported optional head.
    /// A zero width denotes the loader's automatic, lane-aligned prompt geometry.
    #[must_use]
    pub fn supports_bf16_prefill(architecture: &str, graph: &DataflowGraph, width: usize) -> bool {
        let width = if width == 0 {
            FLASHINFER_LANE_MULTIPLE
        } else {
            width
        };
        let mut found = false;
        for attention in AttentionKind::all(graph) {
            found = true;
            // vLLM's FlashAttention backend gates on head size, dtype and capability
            // only; a node whose KV state is attached elsewhere must not force the
            // canonical fallback.
            if !catalog::supported(
                architecture,
                attention.query_heads(),
                attention.kv_heads(),
                attention.head_dim(),
                width,
                attention.window().unwrap_or(0),
            ) {
                return false;
            }
        }
        found
    }
}
