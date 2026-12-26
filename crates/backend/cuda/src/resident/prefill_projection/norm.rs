//! A prompt RMS norm (optionally preceded by its residual add) fused into the low-precision
//! quantizer of the projection it feeds.
#[cfg(test)]
use super::super::norm_fp4;
use super::super::norm_lowering::{Consumer, Fusion, Norm, fusion};
#[cfg(test)]
use super::super::norm_maximum;
use super::super::{ActivationArena, ProgramWeights, nvfp4_gemm::Workspace};
use super::MlpPlan;
use crate::buffers::RowMajor;
use crate::device::device_error as error;
use crate::mlp::ProjectionWeight;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::format::Format;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{Buffer, Recording};
use infer_ir::{TensorNode, TensorOp};

/// A norm (and optional preceding residual add) the prompt plan records fused, with its operands.
#[derive(Clone, Copy)]
pub(in crate::resident) struct FusedNorm<'a> {
    fusion: Fusion,
    norm: Norm,
    /// The consuming projection's node index.
    next: usize,
    /// Absorbed `Norm` node index when a preceding `Add` initiated the fusion.
    absorbed: Option<usize>,
    input: Buffer<'a, f32>,
    residual: Option<(Buffer<'a, f32>, Buffer<'a, f32>)>,
    weight: Buffer<'a, f32>,
    output: RowMajor<'a, f32>,
    transposed: bool,
    write_dense: bool,
}

impl FusedNorm<'_> {
    /// Node index absorbed after the initiator when folding `Add -> Norm`.
    pub(in crate::resident) const fn absorbed_node(&self) -> Option<usize> {
        self.absorbed
    }
}

fn match_norm_consumer<'a>(
    nodes: &'a [TensorNode],
    index: usize,
    weights: &ProgramWeights,
) -> Option<(
    usize,
    &'a TensorNode,
    &'a TensorNode,
    Option<&'a TensorNode>,
)> {
    let first = nodes.get(index)?;
    let (norm_idx, norm_node, linear, add_node) = match first.op {
        TensorOp::Norm { .. } => {
            let linear = nodes.get(index + 1)?;
            (index, first, linear, None)
        }
        TensorOp::Add
            if first.inputs.len() == 2
                && first.outputs.len() == 1
                && first.states.is_empty()
                && !weights.constants.contains_key(&first.inputs[0])
                && !weights.constants.contains_key(&first.inputs[1]) =>
        {
            let norm = nodes.get(index + 1)?;
            let linear = nodes.get(index + 2)?;
            (index + 1, norm, linear, Some(first))
        }
        _ => return None,
    };
    let TensorOp::Norm { .. } = norm_node.op else {
        return None;
    };
    if add_node.is_some_and(|add| norm_node.inputs.first().copied() != Some(add.outputs[0])) {
        return None;
    }
    let feeds = norm_node.inputs.len() == 2
        && norm_node.outputs.len() == 1
        && norm_node.states.is_empty()
        && linear.states.is_empty()
        && linear.op == TensorOp::Linear
        && linear.inputs.len() == 2
        && linear.outputs.len() == 1
        && linear.inputs[0] == norm_node.outputs[0];
    feeds.then_some((norm_idx, norm_node, linear, add_node))
}

fn fp8_block_transposed(
    linear: &TensorNode,
    (rows, dimension): (usize, usize),
    arena: &ActivationArena,
    weights: &ProgramWeights,
    workspace: &Workspace,
) -> Result<Option<bool>> {
    let Some(weight) = weights.projections.get(&linear.inputs[1]) else {
        return Ok(None);
    };
    if !matches!(weight, ProjectionWeight::Fp8Block(..))
        || weights.activation_quantization(linear.inputs[1])
            != Some(ActivationQuantization::Fp8Token)
    {
        return Ok(None);
    }
    let output = arena.activation(linear.outputs[0]).map_err(error)?;
    let output = RowMajor::new(output, rows, output.len() / rows)?;
    Ok(Some(
        workspace.uses_vendor_fp8_block(weight, output, dimension),
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Checks consecutive Fp8Block consumers against graph results and remaining readers"
)]
fn should_write_dense(
    results: [Option<TensorId>; 2],
    nodes: &[TensorNode],
    next: usize,
    norm_out_id: TensorId,
    (rows, dimension, transposed): (usize, usize, bool),
    arena: &ActivationArena,
    weights: &ProgramWeights,
    workspace: &Workspace,
) -> Result<bool> {
    if results.contains(&Some(norm_out_id)) {
        return Ok(true);
    }
    let mut run_end = next;
    while let Some(consumer) = nodes.get(run_end) {
        if consumer.op != TensorOp::Linear
            || consumer.inputs.len() != 2
            || consumer.outputs.len() != 1
            || !consumer.states.is_empty()
            || consumer.inputs[0] != norm_out_id
            || fp8_block_transposed(consumer, (rows, dimension), arena, weights, workspace)?
                != Some(transposed)
        {
            break;
        }
        run_end += 1;
    }
    if run_end == next {
        return Ok(true);
    }
    let read_outside = nodes[..next]
        .iter()
        .chain(&nodes[run_end..])
        .any(|node| node.inputs.contains(&norm_out_id));
    Ok(read_outside)
}

fn should_write_dense_fp4(
    results: [Option<TensorId>; 2],
    nodes: &[TensorNode],
    next: usize,
    norm_out_id: TensorId,
    scale: f32,
    weights: &ProgramWeights,
) -> bool {
    if results.contains(&Some(norm_out_id)) {
        return true;
    }
    let scale_bits = scale.to_bits();
    let mut run_end = next;
    while let Some(consumer) = nodes.get(run_end) {
        let same_fp4 = consumer.op == TensorOp::Linear
            && consumer.inputs.len() == 2
            && consumer.outputs.len() == 1
            && consumer.states.is_empty()
            && consumer.inputs[0] == norm_out_id
            && weights
                .projections
                .get(&consumer.inputs[1])
                .is_some_and(ProjectionWeight::is_nvfp4)
            && matches!(
                weights.activation_quantization(consumer.inputs[1]),
                Some(ActivationQuantization::Fp4(other)) if other.to_bits() == scale_bits
            );
        if !same_fp4 {
            break;
        }
        run_end += 1;
    }
    if run_end == next {
        return true;
    }
    nodes[..next]
        .iter()
        .chain(&nodes[run_end..])
        .any(|node| node.inputs.contains(&norm_out_id))
}

fn should_write_dense_fp8_row(
    results: [Option<TensorId>; 2],
    nodes: &[TensorNode],
    next: usize,
    norm_out_id: TensorId,
    norm_out: Buffer<'_, f32>,
    arena: &ActivationArena,
    weights: &ProgramWeights,
) -> Result<bool> {
    if results.contains(&Some(norm_out_id)) {
        return Ok(true);
    }
    let mut run_end = next;
    while let Some(consumer) = nodes.get(run_end) {
        let same_fp8 = consumer.op == TensorOp::Linear
            && consumer.inputs.len() == 2
            && consumer.outputs.len() == 1
            && consumer.states.is_empty()
            && consumer.inputs[0] == norm_out_id
            && consumer.outputs[0] != norm_out_id
            && !results.contains(&Some(consumer.outputs[0]))
            && matches!(
                weights.projections.get(&consumer.inputs[1]),
                Some(ProjectionWeight::Fp8(..))
            )
            && weights.activation_quantization(consumer.inputs[1])
                == Some(ActivationQuantization::Fp8Token)
            && arena
                .activation(consumer.outputs[0])
                .map_err(error)?
                .disjoint(norm_out);
        if !same_fp8 {
            break;
        }
        run_end += 1;
    }
    if run_end == next {
        return Ok(true);
    }
    Ok(nodes[..next]
        .iter()
        .chain(&nodes[run_end..])
        .any(|node| node.inputs.contains(&norm_out_id)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Resolves transposed/write_dense policy for the matched norm fusion kind"
)]
fn resolve_fusion_layout(
    fusion: Fusion,
    results: [Option<TensorId>; 2],
    (nodes, next, norm_out_id, norm_out): (&[TensorNode], usize, TensorId, Buffer<'_, f32>),
    linear: &TensorNode,
    (rows, head_dim): (usize, usize),
    arena: &ActivationArena,
    weights: &ProgramWeights,
    workspace: &Workspace,
) -> Result<Option<(bool, bool)>> {
    match fusion {
        Fusion::Fp8Block => {
            let Some(transposed) =
                fp8_block_transposed(linear, (rows, head_dim), arena, weights, workspace)?
            else {
                return Ok(None);
            };
            let write_dense = should_write_dense(
                results,
                nodes,
                next,
                norm_out_id,
                (rows, head_dim, transposed),
                arena,
                weights,
                workspace,
            )?;
            Ok(Some((transposed, write_dense)))
        }
        Fusion::Fp4(scale) => Ok(Some((
            false,
            should_write_dense_fp4(results, nodes, next, norm_out_id, scale, weights),
        ))),
        Fusion::Maximum => {
            if weights.kernels.norm.supports_fp8_row() {
                Ok(Some((
                    false,
                    should_write_dense_fp8_row(
                        results,
                        nodes,
                        next,
                        norm_out_id,
                        norm_out,
                        arena,
                        weights,
                    )?,
                )))
            } else {
                Ok(Some((false, true)))
            }
        }
    }
}

fn norm_workspace_ready(fusion: Fusion, workspace: &Workspace, rows: usize, dim: usize) -> bool {
    match fusion {
        Fusion::Fp4(_) => workspace.norm_fp4_ready(rows, dim),
        Fusion::Maximum => workspace.norm_maximum_ready(rows, dim),
        Fusion::Fp8Block => workspace.norm_fp8_block_ready(rows, dim),
    }
}

type NormOperands<'a> = (Buffer<'a, f32>, Option<(Buffer<'a, f32>, Buffer<'a, f32>)>);

fn resolve_norm_operands<'a>(
    node: &TensorNode,
    add_node: Option<&TensorNode>,
    arena: &'a ActivationArena,
    output: Buffer<'a, f32>,
    weight: Buffer<'a, f32>,
) -> Result<Option<NormOperands<'a>>> {
    let Some(add) = add_node else {
        let input = arena.activation(node.inputs[0]).map_err(error)?;
        return Ok((input.len() == output.len() && input.disjoint(output)).then_some((input, None)));
    };
    let lhs = arena.activation(add.inputs[0]).map_err(error)?;
    let rhs = arena.activation(add.inputs[1]).map_err(error)?;
    let res_out = arena.activation(add.outputs[0]).map_err(error)?;
    let valid = lhs.len() == output.len()
        && rhs.len() == output.len()
        && res_out.len() == output.len()
        && res_out.disjoint(output)
        && res_out.disjoint(weight);
    Ok(valid.then_some((lhs, Some((rhs, res_out)))))
}

impl MlpPlan {
    /// The fused lowering of node `index` when it is a norm (or a residual add feeding that norm)
    /// whose only consumer is the next projection, its fusion applies, and the pool's operands
    /// and quantizer buffers fit it.
    pub(in crate::resident) fn fused_norm<'a>(
        &self,
        (index, nodes): (usize, &[TensorNode]),
        arena: &'a ActivationArena,
        weights: &'a ProgramWeights,
        workspace: &Workspace,
    ) -> Result<Option<FusedNorm<'a>>> {
        let Some((norm_idx, node, linear, add_node)) = match_norm_consumer(nodes, index, weights)
        else {
            return Ok(None);
        };
        if arena.activation_bf16(node.inputs[0]).is_ok() {
            return Ok(None);
        }
        let TensorOp::Norm {
            head_dim,
            epsilon,
            offset,
        } = node.op
        else {
            return Ok(None);
        };
        let Some(projection) = weights.projections.get(&linear.inputs[1]) else {
            return Ok(None);
        };
        let norm = Norm {
            dimension: head_dim,
            epsilon,
            offset,
        };
        let next = norm_idx + 1;
        let consumer = Consumer {
            fuses: weights.attention_profile.is_bf16() && weights.fusion.is_none(),
            format: Format::of(projection),
            activation: weights.activation_quantization(linear.inputs[1]),
            fp8_input: weights.fp8_inputs.contains(&linear.inputs[1]),
            planned_fp4: self.fused.contains_key(&next)
                || self.multi_linear.contains_key(&next)
                || (matches!(Format::of(projection), Format::Fp4)
                    && matches!(
                        weights.activation_quantization(linear.inputs[1]),
                        Some(ActivationQuantization::Fp4(_))
                    )),
        };
        let Some(fusion) = fusion(norm, consumer) else {
            return Ok(None);
        };
        let allow_add = matches!(fusion, Fusion::Fp8Block | Fusion::Fp4(_))
            || (matches!(fusion, Fusion::Maximum) && weights.kernels.norm.supports_fp8_row());
        if (add_node.is_some() && !allow_add)
            || separate(fusion)
            || weights.constants.contains_key(&node.inputs[0])
        {
            return Ok(None);
        }
        let Some(weight) = weights.constants.get(&node.inputs[1]) else {
            return Ok(None);
        };
        let output = arena.activation(node.outputs[0]).map_err(error)?;
        let rows = arena.lanes();
        if !norm_workspace_ready(fusion, workspace, rows, head_dim)
            || rows == 0
            || Some(output.len()) != rows.checked_mul(head_dim)
            || weight.len() != head_dim
            || !weight.buffer().disjoint(output)
        {
            return Ok(None);
        }
        let Some((input, residual)) =
            resolve_norm_operands(node, add_node, arena, output, weight.buffer())?
        else {
            return Ok(None);
        };
        let Some((transposed, write_dense)) = resolve_fusion_layout(
            fusion,
            self.results,
            (nodes, next, node.outputs[0], output),
            linear,
            (rows, head_dim),
            arena,
            weights,
            workspace,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(FusedNorm {
            fusion,
            norm,
            next,
            absorbed: add_node.map(|_| norm_idx),
            input,
            residual,
            weight: weight.buffer(),
            output: RowMajor::new(output, rows, head_dim)?,
            transposed,
            write_dense,
        }))
    }
}

/// Record `fused`; its quantized output stays valid for the next projection (and siblings via CSE).
/// # Errors
/// A capture failure.
pub(in crate::resident) fn record(
    scope: &Recording<'_>,
    fused: FusedNorm<'_>,
    weights: &ProgramWeights,
    workspace: &mut Workspace,
) -> Result<()> {
    let FusedNorm {
        fusion,
        norm,
        next,
        input,
        residual,
        weight,
        output,
        transposed,
        write_dense,
        ..
    } = fused;
    let kernels = (&*weights.kernels, scope);
    match fusion {
        Fusion::Fp4(scale) => {
            workspace.record_norm_fp4(
                kernels,
                next,
                input,
                residual,
                weight,
                output,
                (norm.epsilon, norm.offset, scale, write_dense),
            )?;
            #[cfg(test)]
            norm_fp4::record_capture();
        }
        Fusion::Maximum => {
            if weights.kernels.norm.supports_fp8_row() {
                workspace.record_norm_fp8_row(
                    kernels,
                    next,
                    input,
                    residual,
                    weight,
                    output,
                    (norm.epsilon, norm.offset, write_dense),
                )?;
            } else {
                workspace.record_norm_maximum(
                    kernels,
                    next,
                    input,
                    weight,
                    output,
                    (norm.epsilon, norm.offset),
                )?;
            }
            #[cfg(test)]
            norm_maximum::record_capture();
        }
        Fusion::Fp8Block => {
            workspace.record_norm_fp8_block(
                kernels,
                next,
                input,
                residual,
                weight,
                output,
                (norm.epsilon, norm.offset, transposed, write_dense),
            )?;
        }
    }
    Ok(())
}

/// Internal tests compare fused prompts against separate normalization.
#[cfg(test)]
fn separate(fusion: Fusion) -> bool {
    match fusion {
        Fusion::Fp4(_) => norm_fp4::separate(),
        Fusion::Maximum | Fusion::Fp8Block => norm_maximum::separate(),
    }
}
#[cfg(not(test))]
const fn separate(_: Fusion) -> bool {
    false
}
