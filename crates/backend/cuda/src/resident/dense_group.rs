//! Consecutive single-row BF16 projections of one input, recorded as one launch.
//!
//! A decode step projects one normalized row by several weights (query, key, value, gates). The
//! tile GEMV launches each alone, and the small ones run far below bandwidth; the `dense-gemv`
//! kernel reads every weight of the run in one launch. Models place such projections next to
//! each other in their graphs.
use super::buffers::buffer;
use super::capture::{Capture, CaptureMode, error};
#[cfg(test)]
use super::small_gemm;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{DenseSegment, MAX_DENSE_SEGMENTS};
use infer_ir::{TensorNode, TensorOp};
use std::collections::BTreeSet;

impl Capture<'_> {
    /// Record the run of BF16 projections of one input that opens `nodes` in one launch, and
    /// return how many nodes it recorded; zero when `nodes` does not open a run of two or more.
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
        let members: Vec<_> = nodes
            .iter()
            .take(MAX_DENSE_SEGMENTS)
            .map_while(|node| {
                let projection = node.op == TensorOp::Linear
                    && node.inputs[0] == input
                    && Some(node.outputs[0]) != logits
                    && self
                        .weights
                        .activation_quantization(node.inputs[1])
                        .is_none();
                projection
                    .then(|| self.weights.projections.get(&node.inputs[1])?.dense())
                    .flatten()
                    .map(|weight| (node.outputs[0], weight))
            })
            .collect();
        if members.len() < 2 {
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
                weight: buffer(*weight)?,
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
