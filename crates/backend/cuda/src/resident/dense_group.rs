//! Consecutive single-row projections of one input, recorded as one launch.
//!
//! A decode step projects one normalized row by several weights (query, key, value, gates). The
//! tile GEMVs launch each alone, and the small ones run far below bandwidth; the `dense-gemv`
//! kernel reads every BF16 or byte-coded weight of the run in one launch. Models place such
//! projections next to each other in their graphs.
use super::buffers::buffer;
use super::capture::{Capture, CaptureMode, error};
#[cfg(test)]
use super::small_gemm;
use crate::constants::FP8_BLOCK_COLUMNS;
use crate::mlp::ProjectionWeight;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    DenseSegment, GroupedIntWeight, InputNorm, MAX_DENSE_SEGMENT_ROWS, MAX_DENSE_SEGMENTS,
    SegmentInput, SegmentWeight,
};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
use std::collections::BTreeSet;

/// Rows from which a lone BF16 projection takes the shared-input kernel rather than the tile GEMV:
/// on RTX 5090 over 2304 columns, 384 rows took 2.4 us against 3.4 us, 1024 rows 4.0 against 4.8
/// and 2304x3072 9.3 against 10.2, while 24 to 128 rows tied or lost.
const MIN_BF16_ALONE_ROWS: usize = 256;

impl Capture<'_> {
    /// Whether this capture records shared-input single-row runs: one flat row per slot.
    fn single_row_runs_enabled(&self) -> bool {
        #[cfg(test)]
        if small_gemm::precise_dense_enabled() {
            return false;
        }
        self.mode == CaptureMode::Flat && self.arena.lanes() == 1
    }

    /// Whether this capture records shared-input BF16 multi-row runs (`2..=MAX_DENSE_SEGMENT_ROWS`).
    fn multi_row_runs_enabled(&self) -> bool {
        #[cfg(test)]
        if small_gemm::precise_dense_enabled() {
            return false;
        }
        matches!(
            self.mode,
            CaptureMode::Flat | CaptureMode::Pooled | CaptureMode::Verification { .. }
        ) && (2..=MAX_DENSE_SEGMENT_ROWS).contains(&self.arena.lanes())
    }

    /// The projections of `input` that open `nodes`: each output and its weight, stopping at the
    /// first node that is not such a projection, at `logits`, and after [`MAX_DENSE_SEGMENTS`].
    fn run_members(
        &self,
        nodes: &[TensorNode],
        input: TensorId,
        rows: usize,
        columns: usize,
        logits: Option<TensorId>,
    ) -> Vec<(TensorId, SegmentWeight<'_>)> {
        let segment = |node: &TensorNode| -> Option<(TensorId, SegmentWeight<'_>)> {
            let projection = node.op == TensorOp::Linear
                && node.inputs[0] == input
                && Some(node.outputs[0]) != logits;
            if !projection {
                return None;
            }
            let total_outputs = self.arena.activation(node.outputs[0]).ok()?.len();
            if !total_outputs.is_multiple_of(rows) {
                return None;
            }
            let outputs = total_outputs / rows;
            let proj_weight = self.weights.projections.get(&node.inputs[1])?;
            let weight = match proj_weight {
                ProjectionWeight::Dense(weight) => SegmentWeight::Bf16(buffer(weight).ok()?),
                ProjectionWeight::GroupedInt {
                    codes,
                    factors,
                    biases: None,
                    format,
                } if rows == 1 && SegmentWeight::takes(*format, outputs, columns) => {
                    SegmentWeight::Coded(GroupedIntWeight {
                        format: *format,
                        codes: buffer(codes).ok()?,
                        factors: buffer(factors).ok()?,
                        biases: None,
                    })
                }
                ProjectionWeight::Fp8Block(weight, scales, _) if rows == 1 => {
                    SegmentWeight::Fp8Block {
                        weight: buffer(weight).ok()?,
                        scales: buffer(scales).ok()?,
                        block: FP8_BLOCK_COLUMNS,
                    }
                }
                ProjectionWeight::Fp8(weight, scales) if rows == 1 => SegmentWeight::Fp8Channel {
                    weight: buffer(weight).ok()?,
                    scales: buffer(scales).ok()?,
                },
                _ => return None,
            };
            Some((node.outputs[0], weight))
        };
        nodes
            .iter()
            .take(MAX_DENSE_SEGMENTS)
            .map_while(segment)
            .collect()
    }

    /// Record `members` over `x` in one launch; `false` when two outputs, or an output and one of
    /// the `read` slots, share an arena slot, or the kernel refuses the operands. Writing a later
    /// member's output before the nodes between is safe because they read only the input.
    fn record_members(
        &self,
        x: SegmentInput<'_>,
        rows: usize,
        read: &[TensorId],
        members: &[(TensorId, SegmentWeight<'_>)],
    ) -> Result<bool> {
        let mut slots = BTreeSet::new();
        for id in read {
            slots.insert(self.arena.slot(*id).map_err(error)?);
        }
        for (output, _) in members {
            if !slots.insert(self.arena.slot(*output).map_err(error)?) {
                return Ok(false);
            }
        }
        let mut segments = Vec::with_capacity(members.len());
        for (output, weight) in members {
            segments.push(DenseSegment {
                weight: *weight,
                out: self.arena.activation(*output).map_err(error)?,
            });
        }
        if rows == 1 {
            self.weights
                .kernels
                .projection
                .dense_segments(self.scope, x, &segments)
                .map_err(error)
        } else {
            let scratch = self.nvfp4.dense_split_scratch()?;
            self.weights
                .kernels
                .projection
                .dense_segments_rows(self.scope, rows, x.first, &segments, scratch)
                .map_err(error)
        }
    }

    /// Record the run of projections of one input that opens `nodes` in one launch, and return
    /// how many nodes it recorded; zero when `nodes` opens no run.
    ///
    /// For single-row captures (`lanes == 1`), a run is two or more BF16 or byte-coded weights,
    /// one byte-coded weight, or one BF16 weight of at least [`MIN_BF16_ALONE_ROWS`] rows.
    /// For multi-row captures (`2 <= lanes <= MAX_DENSE_SEGMENT_ROWS`), any one or more BF16
    /// weights reading the same `[lanes, columns]` input record through `dense_segments_rows`,
    /// keeping exact per-row F32 arithmetic and split-K saturation across small-`N` shapes.
    /// # Errors
    /// Returns a missing activation slot or a rejected launch.
    pub(super) fn record_dense_group(
        &self,
        nodes: &[TensorNode],
        logits: Option<TensorId>,
    ) -> Result<usize> {
        let Some(first) = nodes.first() else {
            return Ok(0);
        };
        let single = self.single_row_runs_enabled();
        let multi = self.multi_row_runs_enabled();
        if (!single && !multi)
            || first.op != TensorOp::Linear
            || self.weights.constants.contains_key(&first.inputs[0])
        {
            return Ok(0);
        }
        let rows = self.arena.lanes();
        let input = first.inputs[0];
        let x = self.arena.activation(input).map_err(error)?;
        if !x.len().is_multiple_of(rows) {
            return Ok(0);
        }
        let columns = x.len() / rows;
        let members = self.run_members(nodes, input, rows, columns, logits);
        if members.is_empty() {
            return Ok(0);
        }
        if single {
            let alone = match members.as_slice() {
                [
                    (
                        _,
                        SegmentWeight::Coded(_)
                        | SegmentWeight::Fp8Block { .. }
                        | SegmentWeight::Fp8Channel { .. },
                    ),
                ] => true,
                [(output, SegmentWeight::Bf16(_))] => {
                    self.arena.activation(*output).map_err(error)?.len() >= MIN_BF16_ALONE_ROWS
                }
                _ => false,
            };
            if members.len() < 2 && !alone {
                return Ok(0);
            }
        }
        let recorded = self.record_members(SegmentInput::raw(x), rows, &[input], &members)?;
        Ok(if recorded { members.len() } else { 0 })
    }

    /// Record a `Norm` over the whole row and the run of projections after it that are its only
    /// readers as one launch, in which every CTA normalizes the row itself; return how many nodes
    /// it recorded. Unit norms keep their own launch: an Inkling 2 message gate's unit norm and
    /// `down` projection took 5.2 us fused against 3.7 us apart on RTX 5090, every CTA of the
    /// 64-row projection repeating the 4608-value reduction.
    /// # Errors
    /// Returns a missing activation slot or a rejected launch.
    pub(super) fn record_normed_group(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some(norm) = graph.nodes.get(index) else {
            return Ok(0);
        };
        let &[normed] = norm.outputs.as_slice() else {
            return Ok(0);
        };
        let TensorOp::Norm {
            epsilon,
            offset,
            head_dim,
        } = norm.op
        else {
            return Ok(0);
        };
        if !self.single_row_runs_enabled()
            || norm.inputs.len() != 2
            || self.weights.constants.contains_key(&norm.inputs[0])
        {
            return Ok(0);
        }
        let first = self.arena.activation(norm.inputs[0]).map_err(error)?;
        if head_dim != first.len() {
            return Ok(0);
        }
        let input_norm = InputNorm {
            epsilon,
            scale: (self.input_buffer(norm.inputs[1])?, offset),
        };
        let columns = self.arena.activation(normed).map_err(error)?.len();
        let members = self.run_members(&graph.nodes[index + 1..], normed, 1, columns, graph.logits);
        // The normalized row is never stored, so nothing past the run may read it.
        let only_readers = graph.lifetimes.iter().any(|lifetime| {
            lifetime.tensor == normed && lifetime.last_node <= index + members.len()
        });
        if members.is_empty() || !only_readers {
            return Ok(0);
        }
        let x = SegmentInput {
            first,
            norm: Some(input_norm),
        };
        let recorded = self.record_members(x, 1, &norm.inputs[..1], &members)?;
        Ok(if recorded { 1 + members.len() } else { 0 })
    }
}
