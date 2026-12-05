//! Consecutive single-row projections of one input, recorded as one launch.
//!
//! A decode step projects one normalized row by several weights (query, key, value, gates). The
//! tile GEMVs launch each alone, and the small ones run far below bandwidth; the `dense-gemv`
//! kernel reads every BF16 or byte-coded weight of the run in one launch. Models place such
//! projections next to each other in their graphs.
use super::capture::{Capture, CaptureMode, error};
#[cfg(test)]
use super::small_gemm;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{DenseSegment, MAX_DENSE_SEGMENTS, SegmentWeight, WeightRef};
use infer_ir::{TensorNode, TensorOp};
use std::collections::BTreeSet;

impl Capture<'_> {
    /// Record the run of projections of one input that opens `nodes` in one launch, and return
    /// how many nodes it recorded; zero when `nodes` opens no run. A run is two or more BF16 or
    /// byte-coded weights, or one byte-coded weight, which the grouped-int tile GEMV reads at
    /// about half the bandwidth (0.6-0.9 TB/s on RTX 5090 for Inkling 2's `Q8_0` projections).
    ///
    /// A run stops at the first node that is not such a projection, at `logits`, and after
    /// [`MAX_DENSE_SEGMENTS`] nodes. Writing a later node's output before the nodes between is
    /// safe because those nodes read only the shared input; the run is refused when two outputs,
    /// or an output and the input, share an arena slot.
    /// # Errors
    /// Returns a missing activation slot or a rejected launch.
    pub(super) fn record_dense_group(
        &self,
        nodes: &[TensorNode],
        logits: Option<TensorId>,
    ) -> Result<usize> {
        #[cfg(test)]
        if small_gemm::precise_dense_enabled() {
            return Ok(0);
        }
        let Some(first) = nodes.first() else {
            return Ok(0);
        };
        if self.mode != CaptureMode::Flat
            || self.arena.lanes() != 1
            || first.op != TensorOp::Linear
            || self.weights.constants.contains_key(&first.inputs[0])
        {
            return Ok(0);
        }
        let input = first.inputs[0];
        let columns = self.arena.activation(input).map_err(error)?.len();
        let segment = |node: &TensorNode| -> Option<(TensorId, SegmentWeight<'_>)> {
            let projection = node.op == TensorOp::Linear
                && node.inputs[0] == input
                && Some(node.outputs[0]) != logits
                && self
                    .weights
                    .activation_quantization(node.inputs[1])
                    .is_none();
            if !projection {
                return None;
            }
            let outputs = self.arena.activation(node.outputs[0]).ok()?.len();
            let weight = match self
                .weights
                .projections
                .get(&node.inputs[1])?
                .weight_ref()
                .ok()?
            {
                WeightRef::Dense(weight) => SegmentWeight::Bf16(weight),
                WeightRef::GroupedInt(weight)
                    if SegmentWeight::takes(weight.format, outputs, columns) =>
                {
                    SegmentWeight::Coded(weight)
                }
                _ => return None,
            };
            Some((node.outputs[0], weight))
        };
        let members: Vec<_> = nodes
            .iter()
            .take(MAX_DENSE_SEGMENTS)
            .map_while(segment)
            .collect();
        let coded_alone = matches!(members.as_slice(), [(_, SegmentWeight::Coded(_))]);
        if members.len() < 2 && !coded_alone {
            return Ok(0);
        }
        let mut slots = BTreeSet::from([self.arena.slot(input).map_err(error)?]);
        for (output, _) in &members {
            if !slots.insert(self.arena.slot(*output).map_err(error)?) {
                return Ok(0);
            }
        }
        let mut segments = Vec::with_capacity(members.len());
        for (output, weight) in &members {
            segments.push(DenseSegment {
                weight: *weight,
                out: self.arena.activation(*output).map_err(error)?,
            });
        }
        let x = self.arena.activation(input).map_err(error)?;
        let recorded = self
            .weights
            .kernels
            .projection
            .dense_segments(self.scope, x, &segments)
            .map_err(error)?;
        Ok(if recorded { members.len() } else { 0 })
    }
}

#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;
