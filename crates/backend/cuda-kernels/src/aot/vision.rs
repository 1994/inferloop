//! Driver-only fatbin implementation of the vision encoder family (`vision-ops.fatbin`).
use super::core_module::{
    CoreEntries, ModuleCache, idx, load_cached, record_3d, record_kernel, u32_of,
};
use super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::recording::Recording;
use crate::contract::vision::{
    Gelu, Pack, PositionTaps, Vision, VisionDense, VisionNorm, VisionRope,
};
use infer_core::{Error, Result};
use std::sync::{Arc, OnceLock};

const VISION_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision-ops.fatbin"));
const THREADS: u32 = 256;
const TILE_DIM: usize = 16;
const TILE_DIM_U32: u32 = 16;
const PACK_COMPACT_WIDTH: usize = 96;
const PACK_WIDE_WIDTH: usize = 128;
const POSITION_TAPS: usize = 4;

const ENTRIES: [&str; 7] = [
    "vision_dense_bias",
    "vision_add",
    "vision_gelu",
    "vision_layernorm",
    "vision_rope",
    "vision_pack",
    "vision_add_positions",
];

fn vision_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static LOADED: ModuleCache = OnceLock::new();
    load_cached(&LOADED, ordinal, "vision-ops", VISION_FATBIN, &ENTRIES)
}

pub(super) fn preload(ordinal: usize) {
    let _ = vision_entries(ordinal);
}

/// Vision encoder kernels backed by `vision-ops.fatbin`.
pub struct FatbinVision {
    ordinal: usize,
}

impl FatbinVision {
    /// Build the vision launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }
}

impl Vision for FatbinVision {
    fn dense_bias(&self, recording: &Recording<'_>, dense: VisionDense<'_>) -> Result<()> {
        let VisionDense {
            out,
            input,
            weight,
            bias,
            columns,
        } = dense;
        if columns == 0 || !input.len().is_multiple_of(columns) || input.is_empty() {
            return Err(Error::invalid("vision dense input shape invalid"));
        }
        let rows = input.len() / columns;
        if !out.len().is_multiple_of(rows) || out.is_empty() {
            return Err(Error::invalid("vision dense output shape invalid"));
        }
        let outputs = out.len() / rows;
        let _ = weight.require("vision dense weight", outputs * columns)?;
        let _ = bias.require("vision dense bias", outputs)?;
        for buf in [out, input] {
            recording.retain(buf);
        }
        recording.retain(weight);
        recording.retain(bias);

        let entries = vision_entries(self.ordinal)?;
        let function = entries.function("vision_dense_bias")?;
        let grid_x = u32_of(outputs.div_ceil(TILE_DIM))?;
        let grid_y = u32_of(rows.div_ceil(TILE_DIM))?;
        record_kernel(
            recording,
            function,
            (grid_x, grid_y, 1),
            (TILE_DIM_U32, TILE_DIM_U32, 1),
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(input),
                Argument::buffer(weight),
                Argument::buffer(bias),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(outputs)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn add(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        out: Buffer<'_, f32>,
        left: Buffer<'_, f32>,
        right: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        if columns == 0 || !len.is_multiple_of(columns) {
            return Err(Error::invalid("vision add shape invalid"));
        }
        let _ = left.require("vision add left", len)?;
        let _ = right.require("vision add right", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(left);
        recording.retain(right);
        let entries = vision_entries(self.ordinal)?;
        let function = entries.function("vision_add")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(left),
                Argument::buffer(right),
                Argument::I32(idx(len)?),
            ],
        )
    }

    fn gelu(
        &self,
        recording: &Recording<'_>,
        form: Gelu,
        columns: usize,
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        if columns == 0 || !len.is_multiple_of(columns) {
            return Err(Error::invalid("vision gelu shape invalid"));
        }
        let _ = input.require("vision gelu input", len)?;
        if len == 0 {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(input);
        let entries = vision_entries(self.ordinal)?;
        let function = entries.function("vision_gelu")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(input),
                Argument::I32(idx(len)?),
                Argument::I32(i32::from(form == Gelu::Erf)),
            ],
        )
    }

    fn layernorm(&self, recording: &Recording<'_>, norm: VisionNorm<'_>) -> Result<()> {
        if norm.dim == 0 || norm.tile < norm.dim || !norm.out.len().is_multiple_of(norm.tile) {
            return Err(Error::invalid("vision layernorm tile/dim invalid"));
        }
        let rows = norm.out.len() / norm.tile;
        if rows == 0 {
            return Err(Error::invalid("vision layernorm rows cannot be zero"));
        }
        let _ = norm
            .input
            .require("vision layernorm input", rows * norm.tile)?;
        let _ = norm.weight.require("vision layernorm weight", norm.tile)?;
        let _ = norm.bias.require("vision layernorm bias", norm.tile)?;
        recording.retain(norm.out);
        recording.retain(norm.input);
        recording.retain(norm.weight);
        recording.retain(norm.bias);

        let entries = vision_entries(self.ordinal)?;
        let function = entries.function("vision_layernorm")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(norm.out),
                Argument::buffer(norm.input),
                Argument::buffer(norm.weight),
                Argument::buffer(norm.bias),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(norm.dim)?),
                Argument::I32(idx(norm.tile)?),
                Argument::F32(norm.epsilon),
            ],
        )
    }

    fn rope(&self, recording: &Recording<'_>, rope: VisionRope<'_>) -> Result<()> {
        if rope.rows == 0 || rope.half == 0 || !rope.out.len().is_multiple_of(rope.rows) {
            return Err(Error::invalid("vision rope geometry invalid"));
        }
        let columns = rope.out.len() / rope.rows;
        if !columns.is_multiple_of(2 * rope.half) {
            return Err(Error::invalid(
                "vision rope columns must be multiple of 2 * half",
            ));
        }
        let _ = rope.input.require("vision rope input", rope.out.len())?;
        if !rope.cosines.len().is_multiple_of(rope.rows) || rope.cosines.is_empty() {
            return Err(Error::invalid("vision rope table rows invalid"));
        }
        let table_cols = rope.cosines.len() / rope.rows;
        let _ = rope
            .sines
            .require("vision rope sines", rope.cosines.len())?;
        if table_cols < rope.half {
            return Err(Error::invalid(
                "vision rope table columns smaller than half",
            ));
        }
        let real_half = rope.real_half.unwrap_or(0);
        if real_half > rope.half {
            return Err(Error::invalid("vision rope real_half exceeds half"));
        }
        recording.retain(rope.out);
        recording.retain(rope.input);
        recording.retain(rope.cosines);
        recording.retain(rope.sines);

        let entries = vision_entries(self.ordinal)?;
        let function = entries.function("vision_rope")?;
        let blocks = u32_of(rope.out.len().div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(rope.out),
                Argument::buffer(rope.input),
                Argument::buffer(rope.cosines),
                Argument::buffer(rope.sines),
                Argument::I32(idx(rope.rows)?),
                Argument::I32(idx(columns)?),
                Argument::I32(idx(table_cols)?),
                Argument::I32(idx(rope.half)?),
                Argument::I32(idx(real_half)?),
            ],
        )
    }

    fn pack(
        &self,
        recording: &Recording<'_>,
        direction: Pack,
        rows: usize,
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        if rows == 0 || !out.len().is_multiple_of(rows) || !input.len().is_multiple_of(rows) {
            return Err(Error::invalid("vision pack row extent invalid"));
        }
        let out_cols = out.len() / rows;
        let in_cols = input.len() / rows;
        let (src_width, dst_width) = match direction {
            Pack::Wide => (PACK_COMPACT_WIDTH, PACK_WIDE_WIDTH),
            Pack::Compact => (PACK_WIDE_WIDTH, PACK_COMPACT_WIDTH),
        };
        let in_heads = in_cols / src_width;
        let out_heads = out_cols / dst_width;
        let valid_in = in_cols.is_multiple_of(src_width);
        let valid_out = out_cols.is_multiple_of(dst_width);
        let valid = valid_in && valid_out && in_heads == out_heads;
        if !valid || out.is_empty() {
            return Err(Error::invalid("vision pack head width mismatch"));
        }
        recording.retain(out);
        recording.retain(input);

        let entries = vision_entries(self.ordinal)?;
        let function = entries.function("vision_pack")?;
        let blocks = u32_of(out.len().div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(input),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(out_cols)?),
                Argument::I32(idx(in_cols)?),
                Argument::I32(i32::from(direction == Pack::Compact)),
            ],
        )
    }

    fn add_positions(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        embedded: Buffer<'_, f32>,
        taps: PositionTaps<'_>,
    ) -> Result<()> {
        let hidden = taps.hidden();
        if hidden == 0 || !out.len().is_multiple_of(hidden) || out.is_empty() {
            return Err(Error::invalid("vision position output shape invalid"));
        }
        let rows = out.len() / hidden;
        let _ = embedded.require("vision position embedded", out.len())?;
        let _ = taps
            .indices()
            .require("vision position indices", POSITION_TAPS * rows)?;
        let _ = taps
            .weights()
            .require("vision position weights", POSITION_TAPS * rows)?;
        if taps.table().is_empty() || !taps.table().len().is_multiple_of(hidden) {
            return Err(Error::invalid("vision position table shape invalid"));
        }
        recording.retain(out);
        recording.retain(embedded);
        recording.retain(taps.table());
        recording.retain(taps.indices());
        recording.retain(taps.weights());

        let entries = vision_entries(self.ordinal)?;
        let function = entries.function("vision_add_positions")?;
        let blocks = u32_of(out.len().div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(embedded),
                Argument::buffer(taps.table()),
                Argument::buffer(taps.indices()),
                Argument::buffer(taps.weights()),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }
}
