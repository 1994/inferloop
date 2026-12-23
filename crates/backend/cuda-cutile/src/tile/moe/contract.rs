//! cuTile implementation of the mixture-of-experts family.
use super::moe;
use super::packed;
use crate::tile::{backend_error, borrowed, capture_scope};
use cuda_core::{DType, f8e4m3fn};
use cutile::half::bf16;
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::{Bf16, Buffer, Fp8};
use infer_cuda_kernels::contract::kernels::{
    ExpertStaging, ExpertSwigluRecorded, ExpertWeight, Moe, RouteCompaction,
};
use infer_cuda_kernels::contract::plan::{ExpertPlan, RoutePlan};
use infer_cuda_kernels::contract::recording::Recording;

/// Elements in one tile of the combine kernel.
const COMBINE_TILE: usize = 256;
/// Output tile of an expert projection.
const PROJECTION_TILE: [usize; 2] = [1, 4];

/// `CHANNEL` generic of the FP8 kernel for per-row scales.
const CHANNEL_SCALES: &str = "1";
/// `CHANNEL` generic of the FP8 kernel for per-block scales.
const BLOCK_SCALES: &str = "0";

/// Mixture-of-experts kernels compiled with cuTile.
pub struct TileMoe {
    ordinal: usize,
}

impl TileMoe {
    /// Build the implementation for one device ordinal.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn flat<T: DType>(
        &self,
        recording: &Recording<'_>,
        buffer: Buffer<'_, T>,
    ) -> Result<Tensor<T>> {
        recording.retain(buffer);
        borrowed(buffer, self.ordinal, &[buffer.len()])
    }
}

/// The same memory, typed for cuTile.
#[expect(
    unsafe_code,
    reason = "Each marker is declared for exactly this element's size and layout"
)]
const fn fp8(weight: Buffer<'_, Fp8>) -> Buffer<'_, f8e4m3fn> {
    // SAFETY: `Fp8` marks `f8e4m3fn` memory.
    unsafe { weight.retyped() }
}

/// The same memory, typed for cuTile.
#[expect(
    unsafe_code,
    reason = "Each marker is declared for exactly this element's size and layout"
)]
const fn dense(weight: Buffer<'_, Bf16>) -> Buffer<'_, bf16> {
    // SAFETY: `Bf16` marks `bf16` memory.
    unsafe { weight.retyped() }
}

impl Moe for TileMoe {
    fn route(
        &self,
        recording: &Recording<'_>,
        plan: &RoutePlan,
        out: Buffer<'_, f32>,
        scores: Buffer<'_, f32>,
    ) -> Result<()> {
        let per_row = plan
            .active
            .checked_mul(2)
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::invalid("route active count"))?;
        // Each rank names a distinct expert, so a token cannot route to more than all of them.
        if plan.active > plan.experts {
            return Err(Error::invalid("route active count exceeds experts"));
        }
        if plan.experts == 0 || !out.len().is_multiple_of(per_row) {
            return Err(Error::invalid("route output shape"));
        }
        let rows = out.len() / per_row;
        let expected_scores = rows
            .checked_mul(plan.experts)
            .ok_or_else(|| Error::invalid("route scores overflow"))?;
        let scores = scores.require("route scores", expected_scores)?;
        if packed::route_topk(self.ordinal, recording, rows, plan, out, scores)? {
            return Ok(());
        }
        let scope = capture_scope(recording)?;
        recording.retain(out);
        recording.retain(scores);
        let mut out = borrowed(out, self.ordinal, &[rows, per_row])?;
        let scores = borrowed(scores, self.ordinal, &[rows, plan.experts])?;
        scope
            .record(
                moe::route((&mut out).partition([1, 1]), &scores, f32::NEG_INFINITY).generics(
                    vec![
                        plan.experts.to_string(),
                        plan.experts.next_power_of_two().to_string(),
                        plan.active.to_string(),
                        i32::from(plan.normalize).to_string(),
                    ],
                ),
            )
            .map_err(backend_error)?;
        Ok(())
    }

    fn route_and_compact(
        &self,
        recording: &Recording<'_>,
        plan: &RoutePlan,
        out: Buffer<'_, f32>,
        scores: Buffer<'_, f32>,
        scratch: Buffer<'_, f32>,
    ) -> Result<bool> {
        let per_row = plan
            .active
            .checked_mul(2)
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::invalid("route active count"))?;
        // Each rank names a distinct expert, so a token cannot route to more than all of them.
        if plan.active > plan.experts {
            return Err(Error::invalid("route active count exceeds experts"));
        }
        if plan.experts == 0 || !out.len().is_multiple_of(per_row) {
            return Err(Error::invalid("route output shape"));
        }
        let rows = out.len() / per_row;
        let expected_scores = rows
            .checked_mul(plan.experts)
            .ok_or_else(|| Error::invalid("route scores overflow"))?;
        let scores = scores.require("route scores", expected_scores)?;
        packed::route_and_compact(self.ordinal, recording, rows, plan, out, scores, scratch)
    }

    fn combine(
        &self,
        recording: &Recording<'_>,
        (active, hidden): (usize, usize),
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        routes: Buffer<'_, f32>,
    ) -> Result<()> {
        if active == 0 || hidden == 0 || !out.len().is_multiple_of(hidden) {
            return Err(Error::invalid("combine output shape"));
        }
        let rows = out.len() / hidden;
        let expected_x = rows
            .checked_mul(active)
            .and_then(|n| n.checked_mul(hidden))
            .ok_or_else(|| Error::invalid("combine input overflow"))?;
        let per_row_routes = active
            .checked_mul(2)
            .ok_or_else(|| Error::invalid("combine routes overflow"))?;
        let expected_routes = rows
            .checked_mul(per_row_routes)
            .ok_or_else(|| Error::invalid("combine routes overflow"))?;
        let scope = capture_scope(recording)?;
        recording.retain(out);
        recording.retain(x);
        recording.retain(routes);
        let mut out = borrowed(out, self.ordinal, &[rows, hidden])?;
        let x = borrowed(
            x.require("combine input", expected_x)?,
            self.ordinal,
            &[rows, active, hidden],
        )?;
        let routes = borrowed(
            routes.require("combine routes", expected_routes)?,
            self.ordinal,
            &[rows, per_row_routes],
        )?;
        scope
            .record(
                moe::combine((&mut out).partition([1, COMBINE_TILE]), &x, &routes)
                    .generics(vec![active.to_string(), hidden.to_string()]),
            )
            .map_err(backend_error)?;
        Ok(())
    }

    fn experts(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        routes: Buffer<'_, f32>,
        weight: ExpertWeight<'_>,
    ) -> Result<()> {
        if matches!(
            weight,
            ExpertWeight::Nvfp4 { .. }
                | ExpertWeight::Mxfp8 { .. }
                | ExpertWeight::Q8_0 { .. }
                | ExpertWeight::GroupedInt { .. }
        ) {
            return packed::experts(self.ordinal, recording, plan, (out, x, routes), weight);
        }
        let scope = capture_scope(recording)?;
        let ExpertPlan {
            experts,
            active,
            rows,
            input,
            routed_input,
        } = *plan;
        recording.retain(out);
        recording.retain(x);
        let mut out = borrowed(
            out.require("expert output", active * rows)?,
            self.ordinal,
            &[active, rows],
        )?;
        let x_rows = if routed_input { active } else { 1 };
        let x = borrowed(
            x.require("expert input", x_rows * input)?,
            self.ordinal,
            &[x_rows, input],
        )?;
        let routes = self.flat(recording, routes)?;
        let bank = [experts, rows, input];
        let mut generics = vec![
            rows.to_string(),
            input.to_string(),
            i32::from(routed_input).to_string(),
        ];
        let tile = (&mut out).partition(PROJECTION_TILE);
        match weight {
            ExpertWeight::Dense(w) => {
                recording.retain(w);
                let w = borrowed(dense(w), self.ordinal, &bank)?;
                scope
                    .record(moe::dense(tile, &x, &routes, &w).generics(generics))
                    .map(drop)
            }
            ExpertWeight::Fp8Channel {
                weight,
                scales,
                quantized_inputs,
            } => {
                recording.retain(weight);
                recording.retain(scales);
                generics.extend([
                    CHANNEL_SCALES.into(),
                    i32::from(quantized_inputs).to_string(),
                    input.next_power_of_two().to_string(),
                ]);
                let w = borrowed(fp8(weight), self.ordinal, &bank)?;
                let s = borrowed(scales, self.ordinal, &[experts, rows, 1])?;
                scope
                    .record(moe::fp8(tile, &x, &routes, &w, &s).generics(generics))
                    .map(drop)
            }
            ExpertWeight::Fp8Block {
                weight,
                scales,
                block_columns,
                quantized_inputs,
            } => {
                recording.retain(weight);
                recording.retain(scales);
                generics.extend([
                    BLOCK_SCALES.into(),
                    i32::from(quantized_inputs).to_string(),
                    input.next_power_of_two().to_string(),
                ]);
                let w = borrowed(fp8(weight), self.ordinal, &bank)?;
                let s = borrowed(
                    scales,
                    self.ordinal,
                    &[experts, rows, input / block_columns],
                )?;
                scope
                    .record(moe::fp8(tile, &x, &routes, &w, &s).generics(generics))
                    .map(drop)
            }
            ExpertWeight::Nvfp4 { .. }
            | ExpertWeight::Mxfp8 { .. }
            | ExpertWeight::Q8_0 { .. }
            | ExpertWeight::GroupedInt { .. } => {
                return Err(Error::invariant("packed expert banks record through PTX"));
            }
        }
        .map_err(backend_error)
    }

    fn experts_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        operands: (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weights: (ExpertWeight<'_>, ExpertWeight<'_>),
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<ExpertSwigluRecorded> {
        packed::experts_swiglu(
            self.ordinal,
            recording,
            plan,
            operands,
            weights,
            scratch,
            RouteCompaction::Compact,
        )
    }

    fn experts_swiglu_compacted(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        operands: (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weights: (ExpertWeight<'_>, ExpertWeight<'_>),
        scratch: Option<Buffer<'_, f32>>,
        compaction: RouteCompaction,
    ) -> Result<ExpertSwigluRecorded> {
        packed::experts_swiglu(
            self.ordinal,
            recording,
            plan,
            operands,
            weights,
            scratch,
            compaction,
        )
    }

    fn experts_down_combine(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        operands: (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weight: ExpertWeight<'_>,
        staging: ExpertStaging<'_>,
        compaction: RouteCompaction,
    ) -> Result<bool> {
        packed::experts_down_combine(
            self.ordinal,
            recording,
            plan,
            operands,
            weight,
            staging.scratch,
            compaction,
        )
    }
}
