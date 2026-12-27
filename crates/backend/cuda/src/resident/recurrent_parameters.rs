//! Rate and bias of every pooled delta node, packed once.
use crate::device::CudaDevice;
use crate::kernel_source::ops::pack_parameters;
use crate::kernel_source::runtime::Allocation;
use crate::resident::recurrent_lowering::Recurrence;
use crate::resident::weights::ProgramWeights;
use infer_core::OpId;
use infer_core::{Error, Result};
use infer_ir::TensorNode;
use infer_ir::TensorOp;
use std::collections::BTreeMap;
pub(super) type RecurrentParameters = BTreeMap<OpId, Allocation<f32>>;

/// Prepack immutable constants without changing their bits or allocating per replay.
pub(super) fn prepare_parameters(
    device: &CudaDevice,
    nodes: &[TensorNode],
    weights: &ProgramWeights,
) -> Result<RecurrentParameters> {
    let mut result = RecurrentParameters::new();
    for node in nodes.iter().filter(|node| covers(node)) {
        let TensorOp::Delta { value_heads, .. } = node.op else {
            continue;
        };
        let (Some(rate), Some(bias)) = (
            weights.constants.get(&node.inputs[3]),
            weights.constants.get(&node.inputs[4]),
        ) else {
            continue;
        };
        if rate.len() != value_heads || bias.len() != value_heads {
            return Err(Error::invalid("pooled delta parameter geometry"));
        }
        let parameters = device.runtime().zeros(2 * value_heads)?;
        pack_parameters(
            &device.runtime(),
            parameters.operand(),
            rate.operand(),
            bias.operand(),
        )?;
        result.insert(node.id, parameters);
    }
    Ok(result)
}

/// Whether `node` is a recurrent state writer the fused verify/commit pair covers.
pub(in crate::resident) fn covers(node: &TensorNode) -> bool {
    node.outputs.as_array::<1>().is_some()
        && node.states.as_array::<1>().is_some()
        && matches!(Recurrence::of(&node.op), Ok(Some(_)))
}
