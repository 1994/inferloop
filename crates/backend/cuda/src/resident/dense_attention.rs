//! A graph's dense attention nodes, read once: quotes, load-time tuning, workspaces and
//! verification planning take a node's geometry from here. Sparse attention runs its own kernels.
use crate::tuning::attention::Shape;
use infer_core::TensorId;
use infer_cuda_kernels::contract::catalog::{ATTENTION_VERIFY_GROUPED, grouped_verify_geometry};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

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

impl DenseAttention {
    /// `node` as dense attention; `None` for sparse attention and any other operator.
    #[must_use]
    pub fn of(node: &TensorNode) -> Option<Self> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            sparse: None,
            ..
        } = node.op
        else {
            return None;
        };
        Some(Self {
            query_heads,
            kv_heads,
            head_dim,
            window,
            state: node.states.first().copied(),
        })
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
