//! A graph's projections with what the loaded weights say about each. Quotes, warmups, searches
//! and plans read this view, so none of them looks a projection's weight, activation format or
//! extents up by its own rule.
use super::format::Format;
use super::{ActivationQuantization, ProgramWeights};
use crate::mlp::ProjectionWeight;
use crate::tuning::projection_budget::ProjectionShape;
use infer_core::{Error, Result, TensorId};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

/// One [`TensorOp::Linear`] node bound to its weight.
#[derive(Clone, Copy)]
pub struct Projection<'a> {
    graph: &'a DataflowGraph,
    pub input: TensorId,
    pub weight_id: TensorId,
    pub output: TensorId,
    /// `None` for a graph planned without its resident weights.
    pub weight: Option<&'a ProjectionWeight>,
    /// Declared weight encoding for host-only tests without device allocations.
    #[cfg(test)]
    test_format: Option<Format>,
    /// The format its activations are quantized to before the product.
    pub activation: Option<ActivationQuantization>,
    /// Whether the input is a learned constant rather than an activation with a row per lane.
    pub constant_input: bool,
}

impl Projection<'_> {
    /// Whether this projection writes the graph's logits.
    pub fn is_head(&self) -> bool {
        self.graph.logits == Some(self.output)
    }

    /// Encoding format of this projection's weight, when resident.
    #[must_use]
    pub fn format(&self) -> Option<Format> {
        let resident = self.weight.map(Format::of);
        #[cfg(test)]
        {
            resident.or(self.test_format)
        }
        #[cfg(not(test))]
        {
            resident
        }
    }

    /// Elements of one input row.
    /// # Errors
    /// Fails when the graph declares no such tensor or its extent overflows.
    pub fn columns(&self) -> Result<usize> {
        self.elements(self.input)
    }

    /// `[rows, outputs, columns]` of the product over `rows` lanes.
    /// # Errors
    /// Fails when the graph declares no such tensor or its extent overflows.
    pub fn shape(&self, rows: usize) -> Result<ProjectionShape> {
        Ok([rows, self.elements(self.output)?, self.columns()?])
    }

    fn elements(&self, id: TensorId) -> Result<usize> {
        self.graph
            .tensors
            .iter()
            .find(|tensor| tensor.id == id)
            .ok_or_else(|| Error::invariant("projection tensor"))?
            .elements()
    }
}

impl ProgramWeights {
    /// `node` as a projection of `graph`; `None` for any other operator.
    #[must_use]
    pub fn projection<'a>(
        &'a self,
        graph: &'a DataflowGraph,
        node: &TensorNode,
    ) -> Option<Projection<'a>> {
        if node.op != TensorOp::Linear || !node.states.is_empty() {
            return None;
        }
        let (&[input, weight_id], &[output]) = (&node.inputs[..], &node.outputs[..]) else {
            return None;
        };
        Some(Projection {
            graph,
            input,
            weight_id,
            output,
            weight: self.projections.get(&weight_id),
            #[cfg(test)]
            test_format: self.test_formats.get(&weight_id).copied(),
            activation: self.activation_quantization(weight_id),
            constant_input: self.constants.contains_key(&input),
        })
    }

    /// Every projection of `graph`, in node order.
    pub fn projections_of<'a>(
        &'a self,
        graph: &'a DataflowGraph,
    ) -> impl Iterator<Item = Projection<'a>> {
        graph
            .nodes
            .iter()
            .filter_map(move |node| self.projection(graph, node))
    }

    /// The projection that writes `graph`'s logits.
    #[must_use]
    pub fn head<'a>(&'a self, graph: &'a DataflowGraph) -> Option<Projection<'a>> {
        self.projections_of(graph).find(Projection::is_head)
    }
}
