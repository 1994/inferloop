//! Where a verification can start before its n-gram embedding rows are known.
//!
//! The rows of a table in host RAM are looked up once the draft tokens are known, but only one
//! layer reads them. The layers before it run on the device during the lookup.
use infer_ir::{DataflowGraph, FusedRun, TensorOp};

/// Nodes at the front of `graph` that do not depend on its n-gram embedding rows, counting the
/// embedding node itself; `None` when the graph has no single node that provides such rows, reads
/// them at once, or fuses across the first reader.
pub(super) fn lead_nodes(graph: &DataflowGraph) -> Option<usize> {
    let mut embeddings = (0..)
        .zip(&graph.nodes)
        .filter(|(_, node)| is_embedding(&node.op));
    let (Some((embed, _)), None) = (embeddings.next(), embeddings.next()) else {
        return None;
    };
    let rows = &graph.nodes[embed].outputs;
    let reader = graph
        .nodes
        .iter()
        .position(|node| node.inputs.iter().any(|input| rows.contains(input)))?;
    let spans = |index: usize| {
        FusedRun::at(graph, index).is_some_and(|run| index.saturating_add(run.nodes()) > reader)
    };
    (reader > embed + 1 && !(0..reader).any(spans)).then_some(reader)
}

/// Share of a graph's nodes the driver launches first: enough work to cover the launch of the rest.
const OPENING_SHARE: usize = 8;
/// Nodes below which a graph launches fast enough to stay whole.
const MIN_SPLIT_NODES: usize = 128;

/// Where the opening of `graph` from node `start` ends: at the first stateful node past the
/// opening's share. The projections around such a node never fuse across it.
pub(super) fn opening_end(graph: &DataflowGraph, start: usize) -> Option<usize> {
    let nodes = graph.nodes.len().checked_sub(start)?;
    if nodes < MIN_SPLIT_NODES {
        return None;
    }
    let from = start + nodes / OPENING_SHARE;
    let end = from
        + graph.nodes[from..].iter().position(|node| {
            matches!(node.op, TensorOp::Attention { .. } | TensorOp::Delta { .. })
        })?;
    let spans = |index: usize| {
        FusedRun::at(graph, index).is_some_and(|run| index.saturating_add(run.nodes()) > end)
    };
    (!(start..end).any(spans)).then_some(end)
}

/// Whether `op` publishes the n-gram embedding rows.
pub(super) const fn is_embedding(op: &TensorOp) -> bool {
    matches!(op, TensorOp::PleEmbed { .. })
}

#[cfg(test)]
mod tests;
