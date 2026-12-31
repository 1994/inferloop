//! Driver-only fatbin implementation of mixture-of-experts kernels (`expert-ops.fatbin` for
//! dense BF16, FP8 channel/block, and packed banks, `core-ops.fatbin` for routing and combine).
mod packed;
mod prompt;
mod raw;

use super::core_module::{core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{
    ExpertStaging, ExpertSwigluRecorded, ExpertWeight, Moe, RouteCompaction,
};
use crate::contract::plan::{ExpertPlan, RoutePlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

const THREADS: u32 = 256;
const WARP_THREADS: u32 = 32;
const MAX_WARP_ROUTE_EXPERTS: usize = 512;
const VEC_WIDTH: usize = 4;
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

    fn supports_raw_expert_tiles(&self) -> bool {
        packed::available(self.ordinal)
    }

    fn supports_packed_moe(&self) -> bool {
        packed::available(self.ordinal)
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
        packed::experts(self.ordinal, recording, plan, (out, x, routes), weight)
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
            staging,
            compaction,
        )
    }
}
