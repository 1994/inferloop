//! A prompt RMS norm (optionally preceded by its residual add) fused into the low-precision
//! quantizer of the projection it feeds.
use super::super::arena::{operand_elements, tensor_elements};
#[cfg(test)]
use super::super::norm_fp4;
use super::super::norm_lowering::{Consumer, Fusion, Norm, fusion};
#[cfg(test)]
use super::super::norm_maximum;
use super::super::{ActivationArena, ActivationDtype, ProgramWeights, nvfp4_gemm::Workspace};
use super::MlpPlan;
use crate::buffers::RowMajor;
use crate::device::device_error as error;
use crate::mlp::ProjectionWeight;
use crate::resident::nvfp4_gemm::mlp_plan::linear_input;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::format::Format;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{Buffer, Recording};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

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
    /// Fusion variant selected for this norm.
    #[cfg(test)]
    pub(in crate::resident) const fn fusion_kind(&self) -> Fusion {
        self.fusion
    }

    /// Node index absorbed after the initiator when folding `Add -> Norm`.
    pub(in crate::resident) const fn absorbed_node(&self) -> Option<usize> {
        self.absorbed
    }

    /// The normalized rows, when the kernel leaves only their codes.
    pub(in crate::resident) fn unwritten(&self, nodes: &[TensorNode]) -> Option<TensorId> {
        let norm = nodes.get(self.next.checked_sub(1)?)?;
        (!self.write_dense).then(|| norm.outputs[0])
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
    let tail = nodes.get(index..)?;
    let first = tail.first()?;
    let (norm_idx, norm_node, linear, add_node) = match first.op {
        TensorOp::Norm { .. } => {
            let [norm, linear] = tail.first_chunk()?;
            (index, norm, linear, None)
        }
        TensorOp::Add
            if first.states.is_empty()
                && let Some(&[lhs, rhs]) = first.inputs.as_array()
                && let Some(&[_]) = first.outputs.as_array()
                && !weights.constants.contains_key(&lhs)
                && !weights.constants.contains_key(&rhs) =>
        {
            let [add, norm, linear] = tail.first_chunk()?;
            (index + 1, norm, linear, Some(add))
        }
        _ => return None,
    };
    let TensorOp::Norm { .. } = norm_node.op else {
        return None;
    };
    let &[norm_in, _] = norm_node.inputs.as_array()?;
    let &[norm_out] = norm_node.outputs.as_array()?;
    if add_node.is_some_and(|add| add.outputs != [norm_in]) {
        return None;
    }
    let &[linear_in, _] = linear.inputs.as_array()?;
    let &[_] = linear.outputs.as_array()?;
    let feeds = norm_node.states.is_empty()
        && linear.states.is_empty()
        && linear.op == TensorOp::Linear
        && linear_in == norm_out;
    feeds.then_some((norm_idx, norm_node, linear, add_node))
}

fn fp8_block_transposed(
    graph: &DataflowGraph,
    linear: &TensorNode,
    (rows, dimension): (usize, usize),
    weights: &ProgramWeights,
    workspace: &Workspace,
) -> Option<bool> {
    let (Some(&[_, weight_id]), Some(&[output_id])) =
        (linear.inputs.as_array(), linear.outputs.as_array())
    else {
        return None;
    };
    let weight = weights.projections.get(&weight_id)?;
    let ProjectionWeight::Fp8Block(_, _, compact) = weight else {
        return None;
    };
    if weights.activation_quantization(weight_id) != Some(ActivationQuantization::Fp8Token) {
        return None;
    }
    let outputs = tensor_elements(&graph.tensors, output_id)?;
    Some(workspace.uses_vendor_fp8_block_shape(compact.is_some(), [rows, outputs, dimension]))
}

/// Whether the norm's F32 output must be written beside the quantized one: unless it is no graph
/// result and only the unbroken run of projections from `next` that `takes` accepts reads it.
fn should_write_dense(
    results: [Option<TensorId>; 2],
    nodes: &[TensorNode],
    (next, norm_out_id): (usize, TensorId),
    mut takes: impl FnMut(&TensorNode) -> Result<bool>,
) -> Result<bool> {
    if results.contains(&Some(norm_out_id)) {
        return Ok(true);
    }
    let mut run_end = next;
    while let Some(consumer) = nodes.get(run_end) {
        if linear_input(consumer) != Some(norm_out_id) || !takes(consumer)? {
            break;
        }
        run_end += 1;
    }
    Ok(run_end == next
        || nodes[..next]
            .iter()
            .chain(&nodes[run_end..])
            .any(|node| node.inputs.contains(&norm_out_id)))
}

/// Whether `linear` quantizes its input to FP4 codes under `scale`.
fn shares_fp4(linear: &TensorNode, scale: f32, weights: &ProgramWeights) -> bool {
    weights
        .projections
        .get(&linear.inputs[1])
        .is_some_and(ProjectionWeight::is_nvfp4)
        && matches!(
            weights.activation_quantization(linear.inputs[1]),
            Some(ActivationQuantization::Fp4(other)) if other.to_bits() == scale.to_bits()
        )
}

/// Whether `linear` reads per-token FP8 rows and writes clear of the norm's output slot.
fn shares_fp8_rows(
    linear: &TensorNode,
    results: [Option<TensorId>; 2],
    norm_out_slot: usize,
    arena: &ActivationArena,
    weights: &ProgramWeights,
) -> Result<bool> {
    let output = linear.outputs[0];
    Ok(!results.contains(&Some(output))
        && matches!(
            weights.projections.get(&linear.inputs[1]),
            Some(ProjectionWeight::Fp8(..))
        )
        && weights.activation_quantization(linear.inputs[1])
            == Some(ActivationQuantization::Fp8Token)
        && arena.tensor_dtype(output) == Some(ActivationDtype::F32)
        && arena.slot(output).map_err(error)? != norm_out_slot)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Resolves transposed/write_dense policy for the matched norm fusion kind"
)]
fn resolve_fusion_layout(
    fusion: Fusion,
    results: [Option<TensorId>; 2],
    (graph, next, norm_out_id, norm_out_slot): (&DataflowGraph, usize, TensorId, usize),
    linear: &TensorNode,
    (rows, head_dim): (usize, usize),
    arena: &ActivationArena,
    weights: &ProgramWeights,
    workspace: &Workspace,
) -> Result<Option<(bool, bool)>> {
    let nodes = &graph.nodes;
    let run = (next, norm_out_id);
    match fusion {
        Fusion::Fp8Block => {
            let Some(transposed) =
                fp8_block_transposed(graph, linear, (rows, head_dim), weights, workspace)
            else {
                return Ok(None);
            };
            let write_dense = should_write_dense(results, nodes, run, |consumer| {
                let layout =
                    fp8_block_transposed(graph, consumer, (rows, head_dim), weights, workspace);
                Ok(layout == Some(transposed))
            })?;
            Ok(Some((transposed, write_dense)))
        }
        Fusion::Fp4(scale) => {
            let write_dense = should_write_dense(results, nodes, run, |consumer| {
                Ok(shares_fp4(consumer, scale, weights))
            })?;
            Ok(Some((false, write_dense)))
        }
        Fusion::Maximum if weights.kernels.norm.supports_fp8_row() => {
            let write_dense = should_write_dense(results, nodes, run, |consumer| {
                shares_fp8_rows(consumer, results, norm_out_slot, arena, weights)
            })?;
            Ok(Some((false, write_dense)))
        }
        Fusion::Maximum => Ok(Some((false, true))),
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
    graph: &DataflowGraph,
    node: &TensorNode,
    add_node: Option<&TensorNode>,
    arena: &'a ActivationArena,
    (expected_len, out_slot): (usize, usize),
) -> Result<Option<NormOperands<'a>>> {
    let rows = arena.lanes();
    let single = arena.single_row();
    let len_eq =
        |id| operand_elements(&graph.tensors, false, single, id, rows) == Some(expected_len);
    let Some(add) = add_node else {
        if !len_eq(node.inputs[0]) || arena.slot(node.inputs[0]).map_err(error)? == out_slot {
            return Ok(None);
        }
        let input = arena.activation(node.inputs[0]).map_err(error)?;
        return Ok(Some((input, None)));
    };
    let valid = len_eq(add.inputs[0])
        && len_eq(add.inputs[1])
        && len_eq(add.outputs[0])
        && arena.slot(add.outputs[0]).map_err(error)? != out_slot;
    if !valid {
        return Ok(None);
    }
    let lhs = arena.activation(add.inputs[0]).map_err(error)?;
    let rhs = arena.activation(add.inputs[1]).map_err(error)?;
    let res_out = arena.activation(add.outputs[0]).map_err(error)?;
    Ok(Some((lhs, Some((rhs, res_out)))))
}

impl MlpPlan {
    fn norm_consumer(
        &self,
        next: usize,
        linear: &TensorNode,
        weights: &ProgramWeights,
    ) -> Option<Consumer> {
        let projection = weights.projections.get(&linear.inputs[1])?;
        let activation = weights.activation_quantization(linear.inputs[1]);
        let format = Format::of(projection);
        Some(Consumer {
            fuses: weights.attention_profile.is_bf16() && weights.fusion.is_none(),
            format,
            activation,
            fp8_input: weights.fp8_inputs.contains(&linear.inputs[1]),
            planned_fp4: self.fused.contains_key(&next)
                || self.multi_linear.contains_key(&next)
                || (matches!(format, Format::Fp4)
                    && matches!(activation, Some(ActivationQuantization::Fp4(_)))),
        })
    }

    /// The fused lowering of node `index` when it is a norm (or a residual add feeding that norm)
    /// whose only consumer is the next projection, its fusion applies, and the pool's operands
    /// and quantizer buffers fit it.
    pub(in crate::resident) fn fused_norm<'a>(
        &self,
        (index, graph): (usize, &DataflowGraph),
        arena: &'a ActivationArena,
        weights: &'a ProgramWeights,
        workspace: &Workspace,
    ) -> Result<Option<FusedNorm<'a>>> {
        let Some((norm_idx, node, linear, add_node)) =
            match_norm_consumer(&graph.nodes, index, weights)
        else {
            return Ok(None);
        };
        if arena.tensor_dtype(node.inputs[0]) == Some(ActivationDtype::Bf16) {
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
        let norm = Norm {
            dimension: head_dim,
            epsilon,
            offset,
        };
        let next = norm_idx + 1;
        let Some(fusion) = self
            .norm_consumer(next, linear, weights)
            .and_then(|consumer| fusion(norm, consumer))
        else {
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
        let rows = arena.lanes();
        let Some(expected_len) = rows.checked_mul(head_dim) else {
            return Ok(None);
        };
        let out_len = operand_elements(
            &graph.tensors,
            false,
            arena.single_row(),
            node.outputs[0],
            rows,
        );
        let weight_len = tensor_elements(&graph.tensors, node.inputs[1]);
        if !norm_workspace_ready(fusion, workspace, rows, head_dim)
            || rows == 0
            || out_len != Some(expected_len)
            || weight_len != Some(head_dim)
        {
            return Ok(None);
        }
        let out_slot = arena.slot(node.outputs[0]).map_err(error)?;
        let Some((input, residual)) =
            resolve_norm_operands(graph, node, add_node, arena, (expected_len, out_slot))?
        else {
            return Ok(None);
        };
        let Some((transposed, write_dense)) = resolve_fusion_layout(
            fusion,
            self.results,
            (graph, next, node.outputs[0], out_slot),
            linear,
            (rows, head_dim),
            arena,
            weights,
            workspace,
        )?
        else {
            return Ok(None);
        };
        let output = arena.activation(node.outputs[0]).map_err(error)?;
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
