//! Target-side features a speculative draft reads, lowered into the target's own graph.
use infer_core::{Error, OpId, Result, TensorId};
use infer_ir::{
    DType, DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage, tap_projection_slot,
};

/// Append the draft's fused tap feature to a lowered decoder graph.
///
/// `x_L` is the stream layer `L` hands to its successor: its residual sum or, for parallel
/// streams, what the next learned mixer makes of them. `W_i` is the `i`-th `[hidden, hidden]`
/// column block of the draft's fusion projection, bound to [`tap_projection_slot`]. The appended
/// nodes compute `Σ_i W_i · x_{taps[i]}`, which is the draft's `fc(concat(x_taps))` without
/// materializing the concatenation: only one running sum stays alive across the graph instead of
/// every tapped row. Each projection is recorded at the end of the layer that produces its input,
/// so the tapped stream does not outlive that layer.
///
/// # Errors
/// Rejects an empty or unordered tap list, a tap without a layer, a layer whose last node is not
/// a residual of width `hidden`, a graph that already carries features, or overflowing IDs.
pub fn attach_tap_projection(
    graph: &mut DataflowGraph,
    taps: &[usize],
    hidden: usize,
) -> Result<()> {
    if graph.features.is_some() {
        return Err(Error::invalid("graph already carries draft features"));
    }
    if taps.is_empty() || taps.array_windows().any(|[left, right]| left >= right) {
        return Err(Error::invalid(
            "draft taps must be a non-empty ascending list",
        ));
    }
    let largest = graph
        .tensors
        .iter()
        .map(|tensor| tensor.id.get())
        .chain(graph.nodes.iter().map(|node| node.id.get()))
        .max()
        .unwrap_or(0);
    let mut next = largest
        .checked_add(1)
        .ok_or_else(|| Error::invalid("graph identities exhausted"))?;
    let mut allocate = || -> Result<u64> {
        let id = next;
        next = next
            .checked_add(1)
            .ok_or_else(|| Error::invalid("graph identities exhausted"))?;
        Ok(id)
    };
    let mut sum: Option<TensorId> = None;
    // Insert from the deepest tap so earlier insertion points keep their indices; the running sum
    // is threaded front to back afterwards.
    let mut insertions = Vec::with_capacity(taps.len());
    for (index, &layer) in taps.iter().enumerate() {
        let TapInput {
            stream,
            recorded_after,
        } = tap_input(graph, layer, hidden)?;
        let mut nodes = Vec::with_capacity(2);
        let weight = TensorId::new(allocate()?)?;
        graph.tensors.push(TensorSpec {
            id: weight,
            shape: vec![hidden, hidden],
            dtype: DType::F32,
            storage: TensorStorage::Weight {
                slot: tap_projection_slot(index),
            },
        });
        let projected = activation(graph, allocate()?, hidden)?;
        nodes.push(TensorNode {
            id: OpId::new(allocate()?)?,
            layer: Some(layer),
            op: TensorOp::Linear,
            inputs: vec![stream, weight],
            outputs: vec![projected],
            states: vec![],
        });
        sum = Some(match sum {
            None => projected,
            Some(previous) => {
                let total = activation(graph, allocate()?, hidden)?;
                nodes.push(TensorNode {
                    id: OpId::new(allocate()?)?,
                    layer: Some(layer),
                    op: TensorOp::Add,
                    inputs: vec![previous, projected],
                    outputs: vec![total],
                    states: vec![],
                });
                total
            }
        });
        insertions.push((recorded_after + 1, nodes));
    }
    for (position, nodes) in insertions.into_iter().rev() {
        graph.nodes.splice(position..position, nodes);
    }
    graph.features = sum;
    graph.plan_lifetimes()
}

/// Where a tap reads: the `[hidden]` stream, and the node its projection is recorded after.
struct TapInput {
    stream: TensorId,
    recorded_after: usize,
}

/// The stream a draft reads for target `layer`: what the next layer computes on.
///
/// A plain residual layer hands its sum over unchanged, so that is the sum itself. A
/// hyper-connection layer returns several parallel streams, and the next consumer (the following
/// layer's mixer, or the output mixer after the last layer) reads them through its own learned
/// gates. Drafts are trained on that mixed stream, which an average of the streams does not
/// approximate.
fn tap_input(graph: &DataflowGraph, layer: usize, hidden: usize) -> Result<TapInput> {
    let last_of = |layer| {
        graph
            .nodes
            .iter()
            .rposition(|node| node.layer == Some(layer))
    };
    let end = last_of(layer)
        .ok_or_else(|| Error::invalid(format!("draft tap {layer} has no target layer")))?;
    let node = &graph.nodes[end];
    let residual = || Error::invalid(format!("target layer {layer} does not end in a residual"));
    let &[output] = node.outputs.as_slice() else {
        return Err(residual());
    };
    let tap = match node.op {
        TensorOp::Add | TensorOp::MediaFeature { .. } => TapInput {
            stream: output,
            recorded_after: end,
        },
        TensorOp::StreamScatterAdd { streams } => {
            let width = streams
                .checked_mul(hidden)
                .ok_or_else(|| Error::invalid("hyper-connection tap width overflow"))?;
            check_width(graph, output, width, layer)?;
            let mix = graph.nodes[end..]
                .iter()
                .position(|node| matches!(node.op, TensorOp::StreamGateMean { .. }))
                .map(|offset| end + offset)
                .ok_or_else(|| {
                    Error::invalid(format!("nothing mixes the streams of layer {layer}"))
                })?;
            let &[stream] = graph.nodes[mix].outputs.as_slice() else {
                return Err(residual());
            };
            TapInput {
                stream,
                // Recording inside the next layer would split the launches it fuses.
                recorded_after: graph.nodes[mix].layer.and_then(last_of).unwrap_or(mix),
            }
        }
        _ => return Err(residual()),
    };
    check_width(graph, tap.stream, hidden, layer)?;
    Ok(tap)
}

fn check_width(graph: &DataflowGraph, id: TensorId, width: usize, layer: usize) -> Result<()> {
    if graph
        .tensors
        .iter()
        .find(|tensor| tensor.id == id)
        .is_none_or(|tensor| tensor.shape != [width])
    {
        return Err(Error::invalid(format!(
            "target layer {layer} residual is not {width} wide"
        )));
    }
    Ok(())
}

fn activation(graph: &mut DataflowGraph, raw: u64, width: usize) -> Result<TensorId> {
    let id = TensorId::new(raw)?;
    graph.tensors.push(TensorSpec {
        id,
        shape: vec![width],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    });
    Ok(id)
}
