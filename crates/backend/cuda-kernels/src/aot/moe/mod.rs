//! Driver-only fatbin implementation of mixture-of-experts kernels (`expert-ops.fatbin` +
//! `core-ops.fatbin` fallbacks for dense BF16, FP8, and combine).
mod packed;

use super::core_module::{CoreEntries, core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::buffer::{Bf16, Buffer, Fp8};
use crate::contract::kernels::{ExpertSwigluRecorded, ExpertWeight, Moe, RouteCompaction};
use crate::contract::plan::{ExpertPlan, RoutePlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

const THREADS: u32 = 256;
const WARP_THREADS: u32 = 32;
const MAX_WARP_ROUTE_EXPERTS: usize = 512;
const VEC_WIDTH: usize = 4;
const WARPS_PER_BLOCK: usize = 8;
const ROUTE_PAIR: usize = 2;

/// Preload `expert-ops` fatbin entries on `ordinal` outside stream capture.
pub(super) fn preload(ordinal: usize) {
    packed::preload(ordinal);
}

/// Mixture-of-experts kernels backed by `expert-ops.fatbin` and `core-ops.fatbin`.
pub struct FatbinMoe {
    ordinal: usize,
}

impl FatbinMoe {
    /// Build the `MoE` launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn record_dense_expert(
        recording: &Recording<'_>,
        entries: &CoreEntries,
        grid: (u32, u32, u32),
        plan: &ExpertPlan,
        tokens: usize,
        (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weights: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let _ = weights.require("expert bf16 weights", plan.experts * plan.rows * plan.input)?;
        recording.retain(weights);
        let function = entries.function("core_moe_expert_dense_bf16")?;
        record_3d(
            recording,
            function,
            grid,
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(routes),
                Argument::buffer(weights),
                Argument::I32(idx(tokens)?),
                Argument::I32(idx(plan.active)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.input)?),
                Argument::I32(i32::from(plan.routed_input)),
            ],
        )
    }

    fn record_unpacked_experts(
        &self,
        recording: &Recording<'_>,
        plan: &ExpertPlan,
        (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        weight: ExpertWeight<'_>,
    ) -> Result<()> {
        let ExpertPlan {
            experts,
            active,
            rows,
            input,
            routed_input,
        } = *plan;
        let per_token = active
            .checked_mul(rows)
            .filter(|&count| count > 0)
            .ok_or_else(|| Error::invalid("expert plan shape invalid"))?;
        if experts == 0 || input == 0 || !out.len().is_multiple_of(per_token) {
            return Err(Error::invalid("expert output shape invalid"));
        }
        let tokens = out.len() / per_token;
        if tokens == 0 {
            return Ok(());
        }
        let x_rows = tokens * if routed_input { active } else { 1 };
        let _ = x.require("expert input", x_rows * input)?;
        let _ = routes.require("expert routes", tokens * active * ROUTE_PAIR)?;
        recording.retain(out);
        recording.retain(x);
        recording.retain(routes);

        let entries = core_entries(self.ordinal)?;
        let row_blocks = u32_of(rows.div_ceil(WARPS_PER_BLOCK))?;
        let act_blocks = u32_of(tokens * active)?;
        let grid = (row_blocks, act_blocks, 1);

        match weight {
            ExpertWeight::Dense(weights) => Self::record_dense_expert(
                recording,
                &entries,
                grid,
                plan,
                tokens,
                (out, x, routes),
                weights,
            ),
            ExpertWeight::Fp8Channel {
                weight: weights,
                scales,
                quantized_inputs,
            } => {
                let _ = weights.require("expert fp8 weights", experts * rows * input)?;
                let _ = scales.require("expert fp8 scales", experts * rows)?;
                Self::record_fp8_expert(
                    recording,
                    &entries,
                    grid,
                    plan,
                    tokens,
                    (out, x, routes),
                    (weights, scales),
                    0,
                    quantized_inputs,
                )
            }
            ExpertWeight::Fp8Block {
                weight: weights,
                scales,
                block_columns,
                quantized_inputs,
            } => {
                if block_columns == 0 || !input.is_multiple_of(block_columns) {
                    return Err(Error::invalid("expert fp8 block columns invalid"));
                }
                let _ = weights.require("expert fp8 weights", experts * rows * input)?;
                let _ = scales.require(
                    "expert fp8 block scales",
                    experts * rows * (input / block_columns),
                )?;
                Self::record_fp8_expert(
                    recording,
                    &entries,
                    grid,
                    plan,
                    tokens,
                    (out, x, routes),
                    (weights, scales),
                    block_columns,
                    quantized_inputs,
                )
            }
            ExpertWeight::Nvfp4 { .. }
            | ExpertWeight::Mxfp8 { .. }
            | ExpertWeight::Q8_0 { .. }
            | ExpertWeight::GroupedInt { .. } => {
                Err(Error::invariant("packed expert weights handled earlier"))
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards validated FP8 channel and block expert kernel parameters"
    )]
    fn record_fp8_expert(
        recording: &Recording<'_>,
        entries: &CoreEntries,
        grid: (u32, u32, u32),
        plan: &ExpertPlan,
        tokens: usize,
        (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
        (weights, scales): (Buffer<'_, Fp8>, Buffer<'_, f32>),
        block_columns: usize,
        quantized_inputs: bool,
    ) -> Result<()> {
        recording.retain(weights);
        recording.retain(scales);
        let function = entries.function("core_moe_expert_fp8")?;
        record_3d(
            recording,
            function,
            grid,
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(routes),
                Argument::buffer(weights),
                Argument::buffer(scales),
                Argument::I32(idx(tokens)?),
                Argument::I32(idx(plan.active)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.input)?),
                Argument::I32(i32::from(plan.routed_input)),
                Argument::I32(idx(block_columns)?),
                Argument::I32(i32::from(quantized_inputs)),
            ],
        )
    }
}

impl Moe for FatbinMoe {
    fn route(
        &self,
        recording: &Recording<'_>,
        plan: &RoutePlan,
        out: Buffer<'_, f32>,
        scores: Buffer<'_, f32>,
    ) -> Result<()> {
        let per_row = plan
            .active
            .checked_mul(ROUTE_PAIR)
            .filter(|&count| count > 0)
            .ok_or_else(|| Error::invalid("route active count"))?;
        if plan.experts == 0 || !out.len().is_multiple_of(per_row) {
            return Err(Error::invalid("route output shape"));
        }
        let rows = out.len() / per_row;
        let expected_scores = rows
            .checked_mul(plan.experts)
            .ok_or_else(|| Error::invalid("route scores overflow"))?;
        let scores = scores.require("route scores", expected_scores)?;
        if rows == 0 {
            return Ok(());
        }
        if packed::route_topk(self.ordinal, recording, rows, plan, out, scores)? {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(scores);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_moe_route")?;
        let threads = if plan.experts <= MAX_WARP_ROUTE_EXPERTS {
            WARP_THREADS
        } else {
            THREADS
        };
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            threads,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(scores),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(plan.experts)?),
                Argument::I32(idx(plan.active)?),
                Argument::I32(i32::from(plan.normalize)),
            ],
        )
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
            .checked_mul(ROUTE_PAIR)
            .filter(|&count| count > 0)
            .ok_or_else(|| Error::invalid("route active count"))?;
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
            .and_then(|count| count.checked_mul(hidden))
            .ok_or_else(|| Error::invalid("combine input overflow"))?;
        let expected_routes = rows
            .checked_mul(active)
            .and_then(|count| count.checked_mul(ROUTE_PAIR))
            .ok_or_else(|| Error::invalid("combine routes overflow"))?;
        let _ = x.require("combine input", expected_x)?;
        let _ = routes.require("combine routes", expected_routes)?;
        if out.is_empty() {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(routes);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_moe_combine")?;
        let blocks_x = u32_of(hidden.div_ceil(THREADS as usize * VEC_WIDTH).max(1))?;
        record_3d(
            recording,
            function,
            (blocks_x, u32_of(rows)?, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(routes),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(active)?),
                Argument::I32(idx(hidden)?),
            ],
        )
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
        self.record_unpacked_experts(recording, plan, (out, x, routes), weight)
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
        scratch: Option<Buffer<'_, f32>>,
        compaction: RouteCompaction,
    ) -> Result<bool> {
        packed::experts_down_combine(
            self.ordinal,
            recording,
            plan,
            operands,
            weight,
            scratch,
            compaction,
        )
    }
}
