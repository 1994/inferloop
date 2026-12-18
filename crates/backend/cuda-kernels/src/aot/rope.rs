//! Driver-only fatbin implementation of the rotary family (`core_rope`, `core_rope_warp`,
//! `core_rms_norm_rope`).
use super::core_module::{core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{
    NormRopeBf16Buffers, NormRopeBuffers, Rope, RopeBf16Buffers, RopeBuffers,
};
use crate::contract::plan::{NORM_ROPE_MAX_HEAD_DIM, NormRopePlan, RopeMode, RopePlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

const MODE_SINGLE: i32 = 0;
const MODE_SINGLE_AXES: i32 = 1;
const MODE_PROMPT: i32 = 2;
const MODE_PROMPT_AXES: i32 = 3;
const MODE_POOLED: i32 = 4;
const MIN_ROPE_THREADS: usize = 32;
const MAX_ROPE_THREADS: usize = 256;
const WARP_THREADS: u32 = 32;
const PACKED_WARP_THREADS: u32 = 128;
const WARPS_PER_PACKED_BLOCK: usize = 4;
const PACKED_WARP_MIN_ROWS: usize = 128;
const MAX_WARP_ROPE_DIM: usize = 512;

/// Rotary kernels backed by `core-ops.fatbin`.
pub struct FatbinRope {
    ordinal: usize,
}

impl FatbinRope {
    /// Build the rotary launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }
}

fn require_axes(axes: Option<Buffer<'_, i32>>, half: usize) -> Result<Buffer<'_, i32>> {
    axes.ok_or_else(|| Error::invalid("rotary mode reads per-axis positions"))?
        .require("rotary axes", half)
}

fn resolve_mode(
    recording: &Recording<'_>,
    mode: RopeMode,
    heads: usize,
    half: usize,
    axes: Option<Buffer<'_, i32>>,
) -> Result<(i32, u64, usize)> {
    match mode {
        RopeMode::Single => Ok((MODE_SINGLE, 0u64, 0usize)),
        RopeMode::SingleAxes => {
            let axes = require_axes(axes, half)?;
            recording.retain(axes);
            Ok((MODE_SINGLE_AXES, axes.address(), 0usize))
        }
        RopeMode::Prompt => {
            if heads == 0 {
                return Err(Error::invalid("rotary prompt heads cannot be zero"));
            }
            Ok((MODE_PROMPT, 0u64, 0usize))
        }
        RopeMode::PromptAxes => {
            if heads == 0 {
                return Err(Error::invalid("rotary prompt heads cannot be zero"));
            }
            let axes = require_axes(axes, half)?;
            recording.retain(axes);
            Ok((MODE_PROMPT_AXES, axes.address(), 0usize))
        }
        RopeMode::Pooled { fields } => {
            if heads == 0 || fields == 0 {
                return Err(Error::invalid("rotary pooled heads/fields cannot be zero"));
            }
            Ok((MODE_POOLED, 0u64, fields))
        }
    }
}

fn warp_grid_and_threads(rows: usize) -> Result<(u32, u32)> {
    if rows >= PACKED_WARP_MIN_ROWS {
        Ok((
            u32_of(rows.div_ceil(WARPS_PER_PACKED_BLOCK))?,
            PACKED_WARP_THREADS,
        ))
    } else {
        Ok((u32_of(rows)?, WARP_THREADS))
    }
}

impl Rope for FatbinRope {
    fn rope(
        &self,
        recording: &Recording<'_>,
        plan: &RopePlan,
        buffers: RopeBuffers<'_>,
    ) -> Result<()> {
        let RopePlan {
            mode,
            rows,
            heads,
            head_dim,
            half,
        } = *plan;
        if rows == 0 || head_dim == 0 || half * 2 > head_dim {
            return Err(Error::invalid("rotary plan geometry invalid"));
        }
        let elements = rows * head_dim;
        let _out = buffers.out.require("rotary output", elements)?;
        let _x = buffers.x.require("rotary input", elements)?;
        let _freqs = buffers.frequencies.require("rotary frequencies", half)?;
        if buffers.metadata.is_empty() {
            return Err(Error::invalid("rotary metadata empty"));
        }

        let (mode_code, axes_addr, meta_fields) =
            resolve_mode(recording, mode, heads, half, buffers.axes)?;
        for buffer in [buffers.out, buffers.x, buffers.frequencies] {
            recording.retain(buffer);
        }
        recording.retain(buffers.metadata);

        let entries = core_entries(self.ordinal)?;
        let (kernel_name, grid_x, threads) = if head_dim <= MAX_WARP_ROPE_DIM {
            let (grid_x, threads) = warp_grid_and_threads(rows)?;
            ("core_rope_warp", grid_x, threads)
        } else {
            let work_items = half.max(head_dim.saturating_sub(half * 2));
            let threads = u32_of(
                work_items
                    .next_power_of_two()
                    .clamp(MIN_ROPE_THREADS, MAX_ROPE_THREADS),
            )?;
            ("core_rope", u32_of(rows)?, threads)
        };
        let function = entries.function(kernel_name)?;
        record_3d(
            recording,
            function,
            (grid_x, 1, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.x),
                Argument::buffer(buffers.frequencies),
                Argument::buffer(buffers.metadata),
                Argument::Address(axes_addr),
                Argument::I32(mode_code),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(head_dim)?),
                Argument::I32(idx(half)?),
                Argument::I32(idx(meta_fields)?),
            ],
        )
    }

    fn rope_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &RopePlan,
        buffers: RopeBf16Buffers<'_>,
    ) -> Result<()> {
        let RopePlan {
            mode,
            rows,
            heads,
            head_dim,
            half,
        } = *plan;
        if rows == 0 || head_dim == 0 || half * 2 > head_dim {
            return Err(Error::invalid("rotary plan geometry invalid"));
        }
        let elements = rows * head_dim;
        let _out = buffers.out.require("rotary output", elements)?;
        let _x = buffers.x.require("rotary input", elements)?;
        let _freqs = buffers.frequencies.require("rotary frequencies", half)?;
        if buffers.metadata.is_empty() {
            return Err(Error::invalid("rotary metadata empty"));
        }

        let (mode_code, axes_addr, meta_fields) =
            resolve_mode(recording, mode, heads, half, buffers.axes)?;
        for buffer in [buffers.out, buffers.x] {
            recording.retain(buffer);
        }
        recording.retain(buffers.frequencies);
        recording.retain(buffers.metadata);

        let entries = core_entries(self.ordinal)?;
        let (kernel_name, grid_x, threads) = if head_dim <= MAX_WARP_ROPE_DIM {
            let (grid_x, threads) = warp_grid_and_threads(rows)?;
            ("core_rope_warp_bf16", grid_x, threads)
        } else {
            let work_items = half.max(head_dim.saturating_sub(half * 2));
            let threads = u32_of(
                work_items
                    .next_power_of_two()
                    .clamp(MIN_ROPE_THREADS, MAX_ROPE_THREADS),
            )?;
            ("core_rope_bf16", u32_of(rows)?, threads)
        };
        let function = entries.function(kernel_name)?;
        record_3d(
            recording,
            function,
            (grid_x, 1, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.x),
                Argument::buffer(buffers.frequencies),
                Argument::buffer(buffers.metadata),
                Argument::Address(axes_addr),
                Argument::I32(mode_code),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(head_dim)?),
                Argument::I32(idx(half)?),
                Argument::I32(idx(meta_fields)?),
            ],
        )
    }

    fn norm_rope(
        &self,
        recording: &Recording<'_>,
        plan: &NormRopePlan,
        buffers: NormRopeBuffers<'_>,
    ) -> Result<()> {
        let RopePlan {
            mode,
            rows,
            heads,
            head_dim,
            half,
        } = plan.rope;
        if rows == 0
            || head_dim == 0
            || head_dim > NORM_ROPE_MAX_HEAD_DIM
            || half == 0
            || !half.is_power_of_two()
            || half * 2 > head_dim
        {
            return Err(Error::invalid("fused norm+rotary plan geometry invalid"));
        }
        let elements = rows * head_dim;
        let _out = buffers.out.require("norm+rotary output", elements)?;
        let _x = buffers.x.require("norm+rotary input", elements)?;
        let _weight = buffers.weight.require("norm+rotary weight", head_dim)?;
        let _freqs = buffers
            .frequencies
            .require("norm+rotary frequencies", half)?;
        if buffers.metadata.is_empty() {
            return Err(Error::invalid("norm+rotary metadata empty"));
        }

        let (mode_code, axes_addr, meta_fields) =
            resolve_mode(recording, mode, heads, half, buffers.axes)?;
        for buffer in [buffers.out, buffers.x, buffers.weight, buffers.frequencies] {
            recording.retain(buffer);
        }
        recording.retain(buffers.metadata);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_rms_norm_rope")?;
        let (grid_x, threads) = warp_grid_and_threads(rows)?;
        record_3d(
            recording,
            function,
            (grid_x, 1, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.x),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.frequencies),
                Argument::buffer(buffers.metadata),
                Argument::Address(axes_addr),
                Argument::I32(mode_code),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(head_dim)?),
                Argument::I32(idx(half)?),
                Argument::I32(idx(meta_fields)?),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
            ],
        )
    }

    fn norm_rope_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &NormRopePlan,
        buffers: NormRopeBf16Buffers<'_>,
    ) -> Result<()> {
        let RopePlan {
            mode,
            rows,
            heads,
            head_dim,
            half,
        } = plan.rope;
        if rows == 0
            || head_dim == 0
            || head_dim > NORM_ROPE_MAX_HEAD_DIM
            || half == 0
            || !half.is_power_of_two()
            || half * 2 > head_dim
        {
            return Err(Error::invalid("fused norm+rotary plan geometry invalid"));
        }
        let elements = rows * head_dim;
        let _out = buffers.out.require("norm+rotary output", elements)?;
        let _x = buffers.x.require("norm+rotary input", elements)?;
        let _weight = buffers.weight.require("norm+rotary weight", head_dim)?;
        let _freqs = buffers
            .frequencies
            .require("norm+rotary frequencies", half)?;
        if buffers.metadata.is_empty() {
            return Err(Error::invalid("norm+rotary metadata empty"));
        }

        let (mode_code, axes_addr, meta_fields) =
            resolve_mode(recording, mode, heads, half, buffers.axes)?;
        for buffer in [buffers.out, buffers.x] {
            recording.retain(buffer);
        }
        for buffer in [buffers.weight, buffers.frequencies] {
            recording.retain(buffer);
        }
        recording.retain(buffers.metadata);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_rms_norm_rope_bf16")?;
        let (grid_x, threads) = warp_grid_and_threads(rows)?;
        record_3d(
            recording,
            function,
            (grid_x, 1, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.x),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.frequencies),
                Argument::buffer(buffers.metadata),
                Argument::Address(axes_addr),
                Argument::I32(mode_code),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(head_dim)?),
                Argument::I32(idx(half)?),
                Argument::I32(idx(meta_fields)?),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
            ],
        )
    }
}
