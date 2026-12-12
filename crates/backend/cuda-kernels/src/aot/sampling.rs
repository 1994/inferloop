//! Driver-only fatbin implementation of greedy sampling (`core_greedy_partials`, `core_greedy_finish`).
use super::core_module::{core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{GreedyPartials, Sampling};
use crate::contract::plan::GreedyPlan;
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

/// Token ID + validity flag columns per output row.
const TOKEN_COLUMNS: usize = 2;
/// Threads per CTA for greedy partial and final reductions.
const GREEDY_THREADS: u32 = 256;

/// Sampling kernels backed by `core-ops.fatbin`.
pub struct FatbinSampling {
    ordinal: usize,
}

impl FatbinSampling {
    /// Build the sampling launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn validate_partials(
        recording: &Recording<'_>,
        plan: &GreedyPlan,
        partials: GreedyPartials<'_>,
    ) -> Result<()> {
        let elements = plan
            .rows
            .checked_mul(plan.blocks)
            .ok_or_else(|| Error::invalid("greedy partials extent overflow"))?;
        let _ = partials.keys.require("greedy keys", elements)?;
        let _ = partials.indices.require("greedy indices", elements)?;
        let _ = partials.invalid.require("greedy invalid", elements)?;
        recording.retain(partials.keys);
        recording.retain(partials.indices);
        recording.retain(partials.invalid);
        Ok(())
    }
}

impl Sampling for FatbinSampling {
    fn greedy_partials(
        &self,
        recording: &Recording<'_>,
        plan: &GreedyPlan,
        partials: GreedyPartials<'_>,
        logits: Buffer<'_, f32>,
    ) -> Result<()> {
        if plan.rows == 0 || plan.blocks == 0 || plan.tile == 0 || plan.vocabulary == 0 {
            return Err(Error::invalid("greedy plan extents must be positive"));
        }
        Self::validate_partials(recording, plan, partials)?;
        let logits_len = plan
            .rows
            .checked_mul(plan.vocabulary)
            .ok_or_else(|| Error::invalid("greedy logits extent overflow"))?;
        let _ = logits.require("greedy logits", logits_len)?;
        recording.retain(logits);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_greedy_partials")?;
        record_3d(
            recording,
            function,
            (u32_of(plan.rows)?, u32_of(plan.blocks)?, 1),
            GREEDY_THREADS,
            false,
            vec![
                Argument::buffer(partials.keys),
                Argument::buffer(partials.indices),
                Argument::buffer(partials.invalid),
                Argument::buffer(logits),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.vocabulary)?),
                Argument::I32(idx(plan.tile)?),
            ],
        )
    }

    fn greedy_finish(
        &self,
        recording: &Recording<'_>,
        plan: &GreedyPlan,
        offset: usize,
        output: Buffer<'_, i32>,
        partials: GreedyPartials<'_>,
    ) -> Result<()> {
        if plan.rows == 0 || plan.blocks == 0 {
            return Err(Error::invalid("greedy finish extents must be positive"));
        }
        Self::validate_partials(recording, plan, partials)?;
        let needed_rows = offset
            .checked_add(plan.rows)
            .and_then(|rows| rows.checked_mul(TOKEN_COLUMNS))
            .ok_or_else(|| Error::invalid("greedy output offset overflow"))?;
        let _ = output.require("greedy output", needed_rows)?;
        recording.retain(output);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_greedy_finish")?;
        record_3d(
            recording,
            function,
            (u32_of(plan.rows)?, 1, 1),
            GREEDY_THREADS,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(partials.keys),
                Argument::buffer(partials.indices),
                Argument::buffer(partials.invalid),
                Argument::I32(idx(offset)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.blocks)?),
            ],
        )
    }
}
