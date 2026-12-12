//! Driver-only fatbin implementation of the rotary family (`core_rope`).
use super::core_module::{core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{Rope, RopeBuffers};
use crate::contract::plan::{RopeMode, RopePlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

const MODE_SINGLE: i32 = 0;
const MODE_SINGLE_AXES: i32 = 1;
const MODE_PROMPT: i32 = 2;
const MODE_PROMPT_AXES: i32 = 3;
const MODE_POOLED: i32 = 4;
const MIN_ROPE_THREADS: usize = 32;
const MAX_ROPE_THREADS: usize = 256;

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

        let (mode_code, axes_addr, meta_fields) = match mode {
            RopeMode::Single => (MODE_SINGLE, 0u64, 0usize),
            RopeMode::SingleAxes => {
                let axes = require_axes(buffers.axes, half)?;
                recording.retain(axes);
                (MODE_SINGLE_AXES, axes.address(), 0usize)
            }
            RopeMode::Prompt => {
                if heads == 0 {
                    return Err(Error::invalid("rotary prompt heads cannot be zero"));
                }
                (MODE_PROMPT, 0u64, 0usize)
            }
            RopeMode::PromptAxes => {
                if heads == 0 {
                    return Err(Error::invalid("rotary prompt heads cannot be zero"));
                }
                let axes = require_axes(buffers.axes, half)?;
                recording.retain(axes);
                (MODE_PROMPT_AXES, axes.address(), 0usize)
            }
            RopeMode::Pooled { fields } => {
                if heads == 0 || fields == 0 {
                    return Err(Error::invalid("rotary pooled heads/fields cannot be zero"));
                }
                (MODE_POOLED, 0u64, fields)
            }
        };

        recording.retain(buffers.out);
        recording.retain(buffers.x);
        recording.retain(buffers.frequencies);
        recording.retain(buffers.metadata);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_rope")?;
        let work_items = half.max(head_dim.saturating_sub(half * 2));
        let threads = u32_of(
            work_items
                .next_power_of_two()
                .clamp(MIN_ROPE_THREADS, MAX_ROPE_THREADS),
        )?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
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
}
