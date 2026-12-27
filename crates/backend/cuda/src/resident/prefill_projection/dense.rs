//! Identify same-input dense projection siblings from graph geometry.
use crate::constants::PREFILL_GEMM_TILE_N;
use crate::resident::nvfp4_gemm::mlp_plan::linear_input;
use infer_core::TensorId;
use infer_ir::{DataflowGraph, TensorNode, TensorSpec, TensorStorage};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(in crate::resident) struct DensePlan {
    narrow: BTreeSet<usize>,
    pairs: BTreeMap<usize, usize>,
}

impl DensePlan {
    pub(in crate::resident) fn new(graph: &DataflowGraph, single_row: Option<TensorId>) -> Self {
        let specs = graph.tensors.iter().map(|spec| (spec.id, spec)).collect();
        let shapes: Vec<_> = graph
            .nodes
            .iter()
            .map(|node| {
                if node.outputs.iter().any(|id| Some(*id) == single_row) {
                    None
                } else {
                    geometry(node, &specs)
                }
            })
            .collect();
        let narrow = shapes
            .iter()
            .enumerate()
            .filter_map(|(index, shape)| {
                shape
                    .filter(|shape| shape[0] <= PREFILL_GEMM_TILE_N)
                    .map(|_| index)
            })
            .collect();
        let pairs = infer_compiler::sibling_projection_pairs(graph, single_row)
            .into_iter()
            .collect();
        Self { narrow, pairs }
    }
    pub(in crate::resident) fn pair(&self, index: usize) -> Option<usize> {
        self.pairs.get(&index).copied()
    }
    pub(in crate::resident) fn narrow(&self, index: usize) -> bool {
        self.narrow.contains(&index)
    }
}

fn geometry(node: &TensorNode, specs: &BTreeMap<TensorId, &TensorSpec>) -> Option<[usize; 2]> {
    let input_id = linear_input(node)?;
    let &[_, weight_id] = node.inputs.as_array()?;
    let &[output_id] = node.outputs.as_array()?;
    if !node.states.is_empty() {
        return None;
    }
    let input = specs.get(&input_id)?;
    let weight = specs.get(&weight_id)?;
    let output = specs.get(&output_id)?;
    let columns = input.elements().ok()?;
    let rows = output.elements().ok()?;
    if rows == 0
        || columns == 0
        || !matches!(input.storage, TensorStorage::Activation)
        || !matches!(weight.storage, TensorStorage::Weight { .. })
        || weight.shape.as_slice() != [rows, columns]
    {
        return None;
    }
    Some([rows, columns])
}
