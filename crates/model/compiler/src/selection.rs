//! Bind each compiled operation to the catalog cells it selects among, and prove at compile time
//! that one of them runs on the target in every phase the operation runs in.
use infer_core::{Error, Result};
use infer_ir::kernel_catalog::{
    AttentionConstraints, CellFamily, CellTarget, KernelCatalog, Phase, Phases, SelectionGroup,
};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
use std::num::NonZeroUsize;

/// Phases every decoder operation runs in. Verification runs only with a speculative draft,
/// which is chosen when the model loads.
const DECODER: Phases = Phases::of(&[Phase::Prefill, Phase::Decode]);
/// The one phase of a bidirectional encoder.
const ENCODER: Phases = Phases::of(&[Phase::Encoder]);

/// The catalog and target an operation's selection is proven against.
pub struct Binder<'a> {
    catalog: &'a KernelCatalog,
    target: CellTarget,
    /// Whether the graph is a bidirectional encoder: its attention attends both ways, so its
    /// linear layers run in the encoder phase. A graph is either an encoder or a decoder.
    encoder: bool,
}

impl<'a> Binder<'a> {
    /// A binder for `graph`, or `None` when the backend declares no catalog.
    ///
    /// # Errors
    /// Returns an invariant error when the backend declares a catalog but its device has no cell
    /// target, since its operations could not be proven.
    pub fn new(
        catalog: Option<&'a KernelCatalog>,
        target: Option<CellTarget>,
        graph: &DataflowGraph,
    ) -> Result<Option<Self>> {
        let Some(catalog) = catalog else {
            return Ok(None);
        };
        let target = target.ok_or_else(|| {
            Error::invariant("a backend with a kernel catalog has no cell target for its device")
        })?;
        Ok(Some(Self {
            catalog,
            target,
            encoder: graph.nodes.iter().any(|node| {
                matches!(
                    node.op,
                    TensorOp::Attention {
                        bidirectional: true,
                        ..
                    }
                )
            }),
        }))
    }

    /// The selection group of `node`, proven to have an eligible cell in each of its phases;
    /// `None` when the catalog declares no cell of its family.
    ///
    /// # Errors
    /// Returns an unsupported error naming the node and why every cell of the family is
    /// excluded.
    pub fn bind(&self, node: &TensorNode) -> Result<Option<SelectionGroup>> {
        let Some(group) = group(&node.op, self.encoder) else {
            return Ok(None);
        };
        if !self.catalog.has_family(group.family()) {
            return Ok(None);
        }
        self.catalog
            .prove(&group, &self.target)
            .map_err(|error| error.with_context(format!("binding node {}", node.id.get())))?;
        Ok(Some(group))
    }
}

/// The family and phases an operation selects among, before any catalog is consulted.
fn group(op: &TensorOp, encoder: bool) -> Option<SelectionGroup> {
    match *op {
        TensorOp::Linear if encoder => {
            Some(SelectionGroup::new(CellFamily::ENCODER, ENCODER, None))
        }
        TensorOp::Linear => Some(SelectionGroup::new(CellFamily::PROJECTION, DECODER, None)),
        // Relative-bias and sink attention run their own kernels, which declare no cells yet.
        TensorOp::Attention { bias: Some(_), .. } | TensorOp::Attention { sinks: true, .. } => None,
        TensorOp::Attention {
            sparse: Some(_), ..
        } => Some(SelectionGroup::new(
            CellFamily::SPARSE_ATTENTION,
            DECODER,
            None,
        )),
        TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            bidirectional,
            ..
        } => {
            let constraints = AttentionConstraints {
                query_heads,
                kv_heads,
                head_dim,
                window: window.and_then(NonZeroUsize::new),
            };
            let (family, phases) = if bidirectional {
                (CellFamily::ENCODER_ATTENTION, ENCODER)
            } else {
                (CellFamily::ATTENTION, DECODER)
            };
            Some(SelectionGroup::new(family, phases, Some(constraints)))
        }
        _ => None,
    }
}
