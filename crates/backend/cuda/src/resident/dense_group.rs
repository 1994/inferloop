//! Consecutive single-row projections of one input, recorded as one launch.
//!
//! A decode step projects one normalized row by several weights (query, key, value, gates). The
//! tile GEMVs launch each alone, and the small ones run far below bandwidth; the `dense-gemv`
//! kernels read every BF16 or grouped-integer weight of the run in one launch. Models place such
//! projections next to each other in their graphs.
use super::arena::{operand_elements, tensor_elements};
use super::capture::{Capture, CaptureMode};
#[cfg(test)]
use super::small_gemm;
use crate::buffers::buffer;
use crate::constants::FP8_BLOCK_COLUMNS;
use crate::device::device_error as error;
use crate::mlp::ProjectionWeight;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, DenseBf16Out, DenseBf16Segment, DenseSegment, GroupedIntWeight, InputNorm,
    MAX_DENSE_SEGMENT_ROWS, MAX_DENSE_SEGMENTS, ResidualProjectionBuffers, SegmentBf16Input,
    SegmentInput, SegmentWeight,
};
use infer_ir::{DataflowGraph, FusedRun, TensorSpec};
use std::collections::BTreeSet;

/// Rows from which a lone BF16 projection takes the shared-input kernel rather than the tile GEMV:
/// on RTX 5090 over 2304 columns, 384 rows took 2.4 us against 3.4 us, 1024 rows 4.0 against 4.8
/// and 2304x3072 9.3 against 10.2, while 24 to 128 rows tied or lost.
pub(in crate::resident) const MIN_BF16_ALONE_ROWS: usize = 256;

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
    /// Mode eligibility is gated by `capture::FUSED_RUN_ORDER`.
    fn multi_row_runs_enabled(&self) -> bool {
        #[cfg(test)]
        if small_gemm::precise_dense_enabled() {
            return false;
        }
        (2..=MAX_DENSE_SEGMENT_ROWS).contains(&self.arena.lanes())
    }

    /// The weight as a shared-input launch reads it, when one takes its storage.
    fn segment_weight(
        &self,
        weight: TensorId,
        rows: usize,
        (outputs, columns): (usize, usize),
    ) -> Option<SegmentWeight<'_>> {
        Some(match self.weights.projections.get(&weight)? {
            ProjectionWeight::Dense(weight) => SegmentWeight::Bf16(buffer(weight).ok()?),
            ProjectionWeight::GroupedInt {
                codes,
                terms,
                format,
            } if SegmentWeight::takes(*format, outputs, columns) => {
                SegmentWeight::Coded(GroupedIntWeight {
                    format: *format,
                    codes: buffer(codes).ok()?,
                    terms: terms.operand().ok()?,
                })
            }
            ProjectionWeight::Fp8Block(weight, scales, _) if rows == 1 => SegmentWeight::Fp8Block {
                weight: buffer(weight).ok()?,
                scales: buffer(scales).ok()?,
                block: FP8_BLOCK_COLUMNS,
            },
            ProjectionWeight::Fp8(weight, scales) if rows == 1 => SegmentWeight::Fp8Channel {
                weight: buffer(weight).ok()?,
                scales: buffer(scales).ok()?,
            },
            _ => return None,
        })
    }

    /// Record the projection that closes a residual block with the steps around it.
    /// # Errors
    /// Returns a missing activation slot or a rejected launch.
    pub(super) fn record_residual_projection(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<usize> {
        let Some(run) = FusedRun::residual_projection_at(graph, index) else {
            return Ok(0);
        };
        let value = self.input_float(run.value)?;
        let out = self.arena.float(run.updated).map_err(error)?;
        let Some(weight) = self.segment_weight(run.weight, 1, (out.len(), value.len())) else {
            return Ok(0);
        };
        let gate = run.gate.map(|id| self.input_float(id)).transpose()?;
        let shared = run
            .shared
            .map(|(block, scale)| {
                Ok::<_, Error>((self.input_float(block)?, self.input_float(scale)?))
            })
            .transpose()?;
        let recorded = self
            .weights
            .kernels
            .projection
            .residual_projection(
                self.scope,
                &ResidualProjectionBuffers {
                    value,
                    gate,
                    weight,
                    shared,
                    residual: self.input_float(run.residual)?,
                    out,
                },
            )
            .map_err(error)?;
        Ok(if recorded {
            FusedRun::ResidualProjection(run).nodes()
        } else {
            0
        })
    }

    /// Filter the declared dense-group members by their weights and output geometry, stopping
    /// at the first unsupported projection, and for several rows where the weights turn from BF16
    /// to grouped-integer or back.
    fn segment_members(
        &self,
        tensors: &[TensorSpec],
        outputs: &[TensorId],
        weights: &[TensorId],
        rows: usize,
        columns: usize,
    ) -> Vec<(TensorId, SegmentWeight<'_>)> {
        let single = self.arena.single_row();
        let mut coded = None;
        outputs
            .iter()
            .zip(weights)
            .take(MAX_DENSE_SEGMENTS)
            .map_while(|(output, weight_id)| {
                if self.arena.tensor_dtype(*output) != Some(ActivationDtype::F32) {
                    return None;
                }
                let total_outputs = operand_elements(tensors, false, single, *output, rows)?;
                if !total_outputs.is_multiple_of(rows) {
                    return None;
                }
                let outputs = total_outputs / rows;
                let weight = self.segment_weight(*weight_id, rows, (outputs, columns))?;
                let kind = matches!(weight, SegmentWeight::Coded(_));
                (rows == 1 || *coded.get_or_insert(kind) == kind).then_some((*output, weight))
            })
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
    /// For single-row captures (`lanes == 1`), a run is two or more BF16 or grouped-integer weights,
    /// one grouped-integer weight, or one BF16 weight of at least [`MIN_BF16_ALONE_ROWS`] rows.
    /// For multi-row captures (`2 <= lanes <= MAX_DENSE_SEGMENT_ROWS`), any one or more BF16
    /// weights, or any one or more grouped-integer ones, reading the same `[lanes, columns]` input
    /// record through `dense_segments_rows`.
    /// # Errors
    /// Returns a missing activation slot or a rejected launch.
    pub(super) fn record_dense_group(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let run = match FusedRun::at(graph, index) {
            Some(FusedRun::DenseGroup(run)) => run,
            Some(FusedRun::StreamGateProjection(_)) => {
                let Some(run) = FusedRun::dense_group_at(graph, index) else {
                    return Ok(0);
                };
                run
            }
            _ => return Ok(0),
        };
        if self.arena.tensor_dtype(run.input) == Some(ActivationDtype::Bf16) {
            return self.record_dense_group_bf16(
                &graph.tensors,
                run.input,
                &run.outputs,
                &run.weights,
            );
        }
        let single = self.single_row_runs_enabled();
        let multi = self.multi_row_runs_enabled();
        if (!single && !multi) || self.weights.constants.contains_key(&run.input) {
            return Ok(0);
        }
        let rows = self.arena.lanes();
        let Some(input_len) = operand_elements(
            &graph.tensors,
            false,
            self.arena.single_row(),
            run.input,
            rows,
        ) else {
            return Ok(0);
        };
        if !input_len.is_multiple_of(rows) {
            return Ok(0);
        }
        let columns = input_len / rows;
        let members =
            self.segment_members(&graph.tensors, &run.outputs, &run.weights, rows, columns);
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
                [(output, SegmentWeight::Bf16(_))] => tensor_elements(&graph.tensors, *output)
                    .is_some_and(|len| len >= MIN_BF16_ALONE_ROWS),
                _ => false,
            };
            if members.len() < 2 && !alone {
                return Ok(0);
            }
        }
        let x = self.arena.activation(run.input).map_err(error)?;
        let recorded = self.record_members(SegmentInput::raw(x), rows, &[run.input], &members)?;
        Ok(if recorded { members.len() } else { 0 })
    }

    /// Record a `Norm` over the whole row and the run of projections after it that are its only
    /// readers as one launch, in which every CTA normalizes the row itself; return how many nodes
    /// it recorded. Unit norms keep their own launch: a block-residual message gate's unit norm and
    /// `down` projection took 5.2 us fused against 3.7 us apart on RTX 5090, every CTA of the
    /// 64-row projection repeating the 4608-value reduction.
    /// # Errors
    /// Returns a missing activation slot or a rejected launch.
    pub(super) fn record_normed_group(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        let FusedRun::NormGroup(run) = &fused else {
            return Ok(0);
        };
        if !self.single_row_runs_enabled() || self.weights.constants.contains_key(&run.input) {
            return Ok(0);
        }
        let Some(input_len) = tensor_elements(&graph.tensors, run.input) else {
            return Ok(0);
        };
        if run.head_dim != input_len {
            return Ok(0);
        }
        let input_norm = InputNorm {
            epsilon: run.epsilon,
            scale: (self.input_buffer(run.norm_weight)?, run.offset),
        };
        let only_readers = |count: usize| {
            // The normalized row is never stored, so nothing past the run may read it.
            graph.lifetimes.iter().any(|lifetime| {
                lifetime.tensor == run.intermediate && lifetime.last_node <= index + count
            })
        };
        if self.arena.tensor_dtype(run.input) == Some(ActivationDtype::Bf16) {
            let members = self.bf16_segment_members(&graph.tensors, &run.outputs, &run.weights, 1);
            if members.is_empty() || !only_readers(members.len()) {
                return Ok(0);
            }
            let first = self.arena.activation_bf16(run.input).map_err(error)?;
            let x = SegmentBf16Input {
                first,
                norm: Some(input_norm),
            };
            let recorded = self.record_bf16_members(x, 1, &[run.input], &members)?;
            return Ok(if recorded { 1 + members.len() } else { 0 });
        }
        let Some(columns) = tensor_elements(&graph.tensors, run.intermediate) else {
            return Ok(0);
        };
        let members = self.segment_members(&graph.tensors, &run.outputs, &run.weights, 1, columns);
        if members.is_empty() || !only_readers(members.len()) {
            return Ok(0);
        }
        let first = self.arena.activation(run.input).map_err(error)?;
        let x = SegmentInput {
            first,
            norm: Some(input_norm),
        };
        let recorded = self.record_members(x, 1, &[run.input], &members)?;
        Ok(if recorded { 1 + members.len() } else { 0 })
    }

    fn bf16_segment_members(
        &self,
        tensors: &[TensorSpec],
        outputs: &[TensorId],
        weights: &[TensorId],
        rows: usize,
    ) -> Vec<(TensorId, Buffer<'_, Bf16>)> {
        let single = self.arena.single_row();
        outputs
            .iter()
            .zip(weights)
            .take(MAX_DENSE_SEGMENTS)
            .map_while(|(output, weight_id)| {
                let total_outputs = operand_elements(tensors, false, single, *output, rows)?;
                if !total_outputs.is_multiple_of(rows) {
                    return None;
                }
                let dense = self.weights.projections.get(weight_id)?.dense()?;
                Some((*output, buffer(dense).ok()?))
            })
            .collect()
    }

    fn record_bf16_members(
        &self,
        x: SegmentBf16Input<'_>,
        rows: usize,
        read: &[TensorId],
        members: &[(TensorId, Buffer<'_, Bf16>)],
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
            let out = if let Ok(buf) = self.arena.activation_bf16(*output) {
                DenseBf16Out::Bf16(buf)
            } else {
                DenseBf16Out::F32(self.arena.activation(*output).map_err(error)?)
            };
            segments.push(DenseBf16Segment {
                weight: *weight,
                out,
            });
        }
        if rows == 1 {
            self.weights
                .kernels
                .projection
                .dense_segments_bf16(self.scope, x, &segments)
                .map_err(error)
        } else {
            let scratch = self.nvfp4.dense_split_scratch()?;
            self.weights
                .kernels
                .projection
                .dense_segments_rows_bf16(self.scope, rows, x.first, &segments, scratch)
                .map_err(error)
        }
    }

    fn record_dense_group_bf16(
        &self,
        tensors: &[TensorSpec],
        input_id: TensorId,
        outputs: &[TensorId],
        weights: &[TensorId],
    ) -> Result<usize> {
        let single = self.single_row_runs_enabled();
        let multi = self.multi_row_runs_enabled();
        if (!single && !multi) || self.weights.constants.contains_key(&input_id) {
            return Ok(0);
        }
        let rows = self.arena.lanes();
        let Some(input_len) =
            operand_elements(tensors, false, self.arena.single_row(), input_id, rows)
        else {
            return Ok(0);
        };
        if !input_len.is_multiple_of(rows) {
            return Ok(0);
        }
        let members = self.bf16_segment_members(tensors, outputs, weights, rows);
        if members.is_empty() {
            return Ok(0);
        }
        if single
            && members.len() < 2
            && tensor_elements(tensors, members[0].0).is_none_or(|len| len < MIN_BF16_ALONE_ROWS)
        {
            return Ok(0);
        }
        let x = self.arena.activation_bf16(input_id).map_err(error)?;
        let recorded =
            self.record_bf16_members(SegmentBf16Input::raw(x), rows, &[input_id], &members)?;
        Ok(if recorded { members.len() } else { 0 })
    }
}
