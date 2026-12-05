use super::ProgramWeights;
use super::moe;
use super::recurrent_lowering::Recurrence;
use crate::constants::MAX_HIDDEN_SIZE;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    GATED_UPDATE_OPERANDS, MAX_DEPTH_SOURCES, MAX_EXPERTS, MAX_EXTENT, MAX_HEAD_DIM,
    MAX_PLE_CONV_HISTORY, MAX_UNIT_NORM_SOURCES, SHORT_CONV_TAPS,
};
use infer_ir::{DataflowGraph, RouteScoring, TensorNode, TensorOp, TensorStorage};
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// `GatedNorm` binds activation, gate and norm weight inputs.
const GATED_NORM_INPUTS: usize = 3;
/// Delta-rule mixer binds qkv, beta, alpha, log-decay and bias inputs.
const DELTA_INPUTS: usize = 5;
/// Attention binds query, key and value inputs, before any relative bias or sinks.
const ATTENTION_INPUTS: usize = 3;
/// Biased attention keeps a head in one warp's registers.
const WARP: usize = 32;
/// Experts one block of the sigmoid routing kernel selects at once.
const MAX_SIGMOID_ACTIVE: usize = 256;

/// Refuse at load what the kernels cannot record, so a request never finds it first.
///
/// cuTile partitions tensors into power-of-two tiles, so these geometries need a general cell
/// rather than a different call.
pub fn require_kernel_geometry(graph: &DataflowGraph) -> Result<()> {
    graph
        .nodes
        .iter()
        .try_for_each(|node| check_kernel_geometry(&node.op))
}

fn check_kernel_geometry(op: &TensorOp) -> Result<()> {
    match *op {
        TensorOp::Attention {
            head_dim,
            bias,
            sinks,
            ..
        } if bias.is_some() || sinks => match bias {
            Some(bias)
                if sinks
                    && head_dim.is_multiple_of(WARP)
                    && head_dim <= MAX_HEAD_DIM
                    && bias.extent > 0
                    && bias.extent <= MAX_EXTENT =>
            {
                Ok(())
            }
            _ => Err(Error::unsupported(format!(
                "CUDA biased attention needs both a relative bias and sinks, a head_dim that is a \
                 multiple of {WARP} up to {MAX_HEAD_DIM} and an extent up to {MAX_EXTENT}"
            ))),
        },
        TensorOp::MoeRoute {
            experts,
            active,
            scoring: RouteScoring::Sigmoid { .. },
            ..
        } if experts > MAX_EXPERTS || active > MAX_SIGMOID_ACTIVE => {
            Err(Error::unsupported(format!(
                "CUDA sigmoid routing holds {MAX_EXPERTS} experts and {MAX_SIGMOID_ACTIVE} active"
            )))
        }
        TensorOp::ShortConv { kernel, .. } if kernel != SHORT_CONV_TAPS => Err(Error::unsupported(
            format!("CUDA short convolutions have {SHORT_CONV_TAPS} taps"),
        )),
        TensorOp::Rope {
            head_dim,
            rotary_dim,
            ..
        } if !(rotary_dim / 2).is_power_of_two() || !head_dim.is_multiple_of(rotary_dim / 2) => {
            Err(Error::unsupported(format!(
                "CUDA rotary kernels need a power-of-two half dimension dividing head_dim; \
                 got rotary_dim {rotary_dim}, head_dim {head_dim}"
            )))
        }
        TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            ..
        } if kv_heads == 0
            || !query_heads.is_multiple_of(kv_heads)
            || !head_dim.is_power_of_two() =>
        {
            Err(Error::unsupported(format!(
                "CUDA attention kernels need a power-of-two head_dim and heads divisible by \
                 kv_heads; got head_dim {head_dim}, heads {query_heads}/{kv_heads}"
            )))
        }
        TensorOp::DilatedConv {
            channels,
            kernel,
            dilation,
        } if channels == 0
            || kernel < 2
            || dilation == 0
            || (kernel - 1) * dilation > MAX_PLE_CONV_HISTORY =>
        {
            Err(Error::unsupported(format!(
                "CUDA dilated convolution history must be in 1..={MAX_PLE_CONV_HISTORY}"
            )))
        }
        TensorOp::Conv { .. } | TensorOp::Delta { .. } => {
            Recurrence::of(op).map(drop).map_err(|error| {
                Error::unsupported(format!(
                    "CUDA recurrent kernels need the resident convolution width and square \
                     power-of-two delta heads, whole groups per key head; {}",
                    error.message
                ))
            })
        }
        _ => Ok(()),
    }
}

/// Inputs, outputs and states a resident operation binds.
fn binding_counts(node: &TensorNode) -> Result<(usize, usize, usize)> {
    Ok(match &node.op {
        TensorOp::Embedding
        | TensorOp::Silu
        | TensorOp::GeluTanh
        | TensorOp::Sigmoid
        | TensorOp::ScaleConst { .. }
        | TensorOp::Rope { .. }
        | TensorOp::MediaFeature { .. }
        | TensorOp::StreamBroadcast { .. }
        | TensorOp::Softcap { .. }
        | TensorOp::SoftcapGlu { .. }
        | TensorOp::MoeRoute {
            scoring: RouteScoring::Softmax,
            ..
        } => (1, 1, 0),
        TensorOp::Linear
        | TensorOp::Norm { .. }
        | TensorOp::GroupedRmsNorm { .. }
        | TensorOp::StreamGateMean { .. }
        | TensorOp::Add
        | TensorOp::Multiply
        | TensorOp::Scale
        | TensorOp::Subtract
        | TensorOp::Concat
        | TensorOp::MoeCombine { .. }
        | TensorOp::MoeRoute {
            scoring: RouteScoring::Sigmoid { .. },
            ..
        } => (2, 1, 0),
        TensorOp::ExpertLinear { experts, .. } => (2 + experts, 1, 0),
        TensorOp::Split { widths, .. } => (1, widths.len(), 0),
        TensorOp::GatedNorm { .. }
        | TensorOp::StreamScatterAdd { .. }
        | TensorOp::PleGate { .. } => (GATED_NORM_INPUTS, 1, 0),
        TensorOp::PleEmbed { .. } => (0, 1, 0),
        TensorOp::GatedUpdate => (GATED_UPDATE_OPERANDS, 1, 0),
        // One unit-norm launch concatenates at most that many sources.
        TensorOp::UnitNorm { .. } => {
            if node.inputs.is_empty() || node.inputs.len() > MAX_UNIT_NORM_SOURCES {
                return Err(Error::unsupported(format!(
                    "CUDA unit normalization takes one to {MAX_UNIT_NORM_SOURCES} sources"
                )));
            }
            (node.inputs.len(), 1, 0)
        }
        TensorOp::Conv { .. } | TensorOp::DilatedConv { .. } => (2, 1, 1),
        TensorOp::Delta { .. } => (DELTA_INPUTS, 1, 1),
        TensorOp::Attention { bias, sinks, .. } => (
            ATTENTION_INPUTS + usize::from(bias.is_some()) * 2 + usize::from(*sinks),
            1,
            1,
        ),
        TensorOp::ShortConv { dynamic_heads, .. } => {
            (2 + usize::from(dynamic_heads.is_some()), 1, 1)
        }
        TensorOp::HeadClip { scaled, .. } => (1 + usize::from(*scaled), 1, 0),
        // Queries, then one to eight sources: the kernel takes at most that many.
        TensorOp::DepthMix { queries, .. } => {
            let sources = node.inputs.len().saturating_sub(1);
            if sources == 0 || sources > MAX_DEPTH_SOURCES {
                return Err(Error::unsupported(format!(
                    "CUDA depth mixing takes one to {MAX_DEPTH_SOURCES} sources"
                )));
            }
            (node.inputs.len(), *queries, 0)
        }
    })
}

pub(super) fn validate(graph: &DataflowGraph, weights: &ProgramWeights) -> Result<()> {
    graph.validate()?;
    let specs: BTreeMap<_, _> = graph.tensors.iter().map(|spec| (spec.id, spec)).collect();
    for node in &graph.nodes {
        let (inputs, outputs, states) = binding_counts(node)?;
        if node.inputs.len() != inputs
            || node.outputs.len() != outputs
            || node.states.len() != states
        {
            return Err(Error::invalid("resident operation binding count"));
        }
        let output = specs[&node.outputs[0]].elements()?;
        let input = node
            .inputs
            .first()
            .map(|id| specs[id].elements())
            .transpose()?
            .unwrap_or(0);
        moe::validate_node(node, &specs, weights, input, output)?;
        if node.op == TensorOp::Linear {
            weights
                .projections
                .get(&node.inputs[1])
                .ok_or_else(|| Error::invalid("missing projection"))?
                .validate(output, input)?;
        }
        if let TensorOp::Rope {
            heads,
            head_dim,
            rotary_dim,
            theta,
        } = node.op
            && (heads.checked_mul(head_dim) != Some(output)
                || input != output
                || rotary_dim == 0
                || rotary_dim > head_dim
                || !theta.is_finite()
                || theta <= 0.0)
        {
            return Err(Error::invalid("resident rotary geometry"));
        }
        if let TensorOp::Norm {
            head_dim,
            epsilon,
            offset,
        } = node.op
        {
            validate_norm(head_dim, input, output, epsilon, offset)?;
        }
        if let TensorOp::GatedNorm { head_dim, epsilon } = node.op {
            validate_norm(head_dim, input, output, epsilon, 0.0)?;
        }
        if let TensorOp::Attention {
            kv_heads, head_dim, ..
        } = node.op
        {
            let state = specs[&node.states[0]];
            if state.shape.len() != 2
                || kv_heads.checked_mul(head_dim) != state.shape.get(1).copied()
            {
                return Err(Error::invalid("resident KV geometry"));
            }
        }
    }
    let bank_ids: BTreeSet<_> = graph
        .nodes
        .iter()
        .filter(|node| matches!(node.op, TensorOp::ExpertLinear { .. }))
        .flat_map(|node| node.inputs[2..].iter().copied())
        .collect();
    for spec in &graph.tensors {
        if matches!(spec.storage, TensorStorage::Weight { .. })
            && !bank_ids.contains(&spec.id)
            && !weights.constants.contains_key(&spec.id)
            && !weights.projections.contains_key(&spec.id)
            && !weights.embeddings.contains_key(&spec.id)
        {
            return Err(Error::invalid("missing resident weight binding"));
        }
    }
    Ok(())
}

fn validate_norm(
    dimension: usize,
    input: usize,
    output: usize,
    epsilon: f32,
    offset: f32,
) -> Result<()> {
    if dimension == 0
        || dimension > MAX_HIDDEN_SIZE
        || input != output
        || !input.is_multiple_of(dimension)
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || !offset.is_finite()
    {
        return Err(Error::invalid("resident normalization geometry"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
