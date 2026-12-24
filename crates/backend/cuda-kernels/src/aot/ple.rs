//! Device-bound launcher for standalone PLE kernels (`ple_gate`, `ple_dilated_conv_*`,
//! `ple_gather_*`) backed by the shared `hyper-ops` PTX module.
use super::runtime::Argument;
use super::stream_residual::{THREADS, VEC4, entry, grid, idx, record, row_threads};
use crate::contract::buffer::{Buffer, FloatBuffer};
use crate::contract::ple::{
    DilatedConvPlan, MAX_PLE_CONV_HISTORY, PleGatherFormat, PleGatherPlan, PleOps,
};
use crate::contract::recording::Recording;
use crate::contract::stream_residual::StreamShape;
use infer_core::{Error, Result};

/// GGML block width for `Q8_0` and `IQ4_NL` PLE tables.
const GGML_BLOCK_ELEMS: usize = 32;
/// Bytes per GGML `Q8_0` block (`f16` scale + 32 signed bytes).
const GGML_Q8_0_BLOCK_BYTES: usize = 34;
/// Bytes per GGML `IQ4_NL` block (`f16` scale + 16 packed nibble bytes).
const GGML_IQ4_NL_BLOCK_BYTES: usize = 18;

/// Rows one thread of the prompt convolution covers (`PLE_CONV_ROWS` in `ple.cuh`).
const PLE_CONV_ROWS: usize = 8;
/// Most taps the prompt convolution holds in registers (`MAX_PLE_TAPS` in `ple.cuh`).
const MAX_PLE_TAPS: usize = 8;

/// Metadata fields of a prompt chunk that names a state boundary:
/// `[base, rows, state offset, boundary rows]`.
pub(super) const BOUNDARY_META_LEN: usize = 4;

/// Device-bound launcher for standalone PLE operators.
pub struct FatbinPle {
    ordinal: usize,
}

impl FatbinPle {
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }
}

impl PleOps for FatbinPle {
    fn ple_gate(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        key: FloatBuffer<'_>,
        query: FloatBuffer<'_>,
        value: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        let total = rows * streams * hidden;
        if out.len() != total
            || key.len() != total
            || query.len() != total
            || value.len() != rows * hidden
        {
            return Err(Error::invalid("ple_gate buffer lengths disagree"));
        }
        let entry = entry(["ple_gate", "ple_gate_bf16"], &[out, key, query, value])?;
        recording.retain_float(out);
        recording.retain_float(key);
        recording.retain_float(query);
        recording.retain_float(value);
        let groups =
            u32::try_from(rows * streams).map_err(|_| Error::invalid("ple_gate grid overflow"))?;
        record(
            self.ordinal,
            recording,
            entry,
            groups,
            row_threads(hidden),
            vec![
                Argument::Address(out.address()),
                Argument::Address(key.address()),
                Argument::Address(query.address()),
                Argument::Address(value.address()),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }

    fn ple_dilated_conv_lanes(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        state: Buffer<'_, f32>,
        x: FloatBuffer<'_>,
        weight: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        lanes: usize,
        plan: DilatedConvPlan,
        check_active: bool,
    ) -> Result<()> {
        let DilatedConvPlan {
            channels,
            kernel,
            dilation,
        } = plan;
        let hist = kernel.saturating_sub(1) * dilation;
        if hist == 0
            || hist > MAX_PLE_CONV_HISTORY
            || out.len() != lanes * channels
            || x.len() != lanes * channels
            || weight.len() != channels * kernel
            || state.len() < lanes * channels * hist
        {
            return Err(Error::invalid("ple_dilated_conv_lanes operands disagree"));
        }
        let entry = entry(
            ["ple_dilated_conv_lanes", "ple_dilated_conv_lanes_bf16"],
            &[out, x],
        )?;
        recording.retain_float(out);
        recording.retain(state);
        recording.retain_float(x);
        recording.retain(weight);
        recording.retain(metadata);
        record(
            self.ordinal,
            recording,
            entry,
            grid(lanes * channels, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::buffer(state),
                Argument::Address(x.address()),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(kernel)?),
                Argument::I32(idx(dilation)?),
                Argument::I32(i32::from(check_active)),
            ],
        )
    }

    fn ple_dilated_conv_prefill(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        state: Buffer<'_, f32>,
        x: FloatBuffer<'_>,
        weight: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        plan: DilatedConvPlan,
    ) -> Result<()> {
        let DilatedConvPlan {
            channels,
            kernel,
            dilation,
        } = plan;
        let hist = kernel.saturating_sub(1) * dilation;
        if hist == 0
            || hist > MAX_PLE_CONV_HISTORY
            || kernel > MAX_PLE_TAPS
            || !channels.is_multiple_of(VEC4)
            || out.len() != x.len()
            || out.address() == x.address()
            || !x.len().is_multiple_of(channels)
            || weight.len() != channels * kernel
            || state.len() < channels * hist
        {
            return Err(Error::invalid("ple_dilated_conv_prefill operands disagree"));
        }
        let rows = x.len() / channels;
        let commit = entry(
            ["ple_dilated_conv_commit", "ple_dilated_conv_commit_bf16"],
            &[x],
        )?;
        let entry = entry(
            ["ple_dilated_conv_prefill", "ple_dilated_conv_prefill_bf16"],
            &[out, x],
        )?;
        recording.retain_float(out);
        recording.retain(state);
        recording.retain_float(x);
        recording.retain(weight);
        recording.retain(metadata);
        record(
            self.ordinal,
            recording,
            entry,
            grid(
                rows.div_ceil(PLE_CONV_ROWS) * (channels / VEC4),
                THREADS as usize,
            )?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::buffer(state),
                Argument::Address(x.address()),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(kernel)?),
                Argument::I32(idx(dilation)?),
            ],
        )?;
        record(
            self.ordinal,
            recording,
            commit,
            grid(channels, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(state),
                Argument::Address(x.address()),
                Argument::buffer(metadata),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(hist)?),
            ],
        )
    }

    fn ple_dilated_conv_boundary(
        &self,
        recording: &Recording<'_>,
        [boundary, state]: [Buffer<'_, f32>; 2],
        x: FloatBuffer<'_>,
        metadata: Buffer<'_, i32>,
        plan: DilatedConvPlan,
    ) -> Result<()> {
        let channels = plan.channels;
        let hist = plan.kernel.saturating_sub(1) * plan.dilation;
        if hist == 0
            || hist > MAX_PLE_CONV_HISTORY
            || !x.len().is_multiple_of(channels)
            || state.len() < channels * hist
            || boundary.len() < state.len()
            || metadata.len() < BOUNDARY_META_LEN
        {
            return Err(Error::invalid(
                "ple_dilated_conv_boundary operands disagree",
            ));
        }
        let entry = entry(
            [
                "ple_dilated_conv_boundary",
                "ple_dilated_conv_boundary_bf16",
            ],
            &[x],
        )?;
        recording.retain(boundary);
        recording.retain(state);
        recording.retain_float(x);
        recording.retain(metadata);
        record(
            self.ordinal,
            recording,
            entry,
            grid(channels * hist, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(boundary),
                Argument::buffer(state),
                Argument::Address(x.address()),
                Argument::buffer(metadata),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(hist)?),
            ],
        )
    }

    fn ple_gather(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        indices: Buffer<'_, u32>,
        table: Buffer<'_, u8>,
        plan: PleGatherPlan,
    ) -> Result<()> {
        let PleGatherPlan {
            format,
            max_count,
            head_dim,
            total_rows,
            scale,
        } = plan;
        if max_count == 0 || head_dim == 0 || total_rows == 0 {
            return Err(Error::invalid("ple_gather geometry must be positive"));
        }
        let (entry, row_bytes) = ple_gather_entry(format, head_dim)?;
        let out_needed = max_count
            .checked_mul(head_dim)
            .ok_or_else(|| Error::invalid("ple_gather output extent overflow"))?;
        let table_needed = total_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::invalid("ple_gather table extent overflow"))?;
        let indices_needed = max_count
            .checked_add(1)
            .ok_or_else(|| Error::invalid("ple_gather indices extent overflow"))?;
        if out.len() < out_needed || indices.len() < indices_needed || table.len() < table_needed {
            return Err(Error::invalid("ple_gather buffer lengths disagree"));
        }
        let max_count_u32 =
            u32::try_from(max_count).map_err(|_| Error::invalid("ple_gather count exceeds u32"))?;
        let total_rows_u32 = u32::try_from(total_rows)
            .map_err(|_| Error::invalid("ple_gather total_rows exceeds u32"))?;
        recording.retain(out);
        recording.retain(indices);
        recording.retain(table);
        record(
            self.ordinal,
            recording,
            entry,
            max_count_u32,
            row_threads(head_dim),
            vec![
                Argument::buffer(out),
                Argument::buffer(indices),
                Argument::buffer(table),
                Argument::F32(scale),
                Argument::U32(max_count_u32),
                Argument::I32(idx(head_dim)?),
                Argument::U32(total_rows_u32),
            ],
        )
    }
}

fn ple_gather_entry(format: PleGatherFormat, head_dim: usize) -> Result<(&'static str, usize)> {
    match format {
        PleGatherFormat::F8E4m3 => Ok(("ple_gather_fp8", head_dim)),
        PleGatherFormat::Bf16 => head_dim
            .checked_mul(2)
            .map(|bytes| ("ple_gather_bf16", bytes))
            .ok_or_else(|| Error::invalid("ple_gather row bytes overflow")),
        PleGatherFormat::F16 => head_dim
            .checked_mul(2)
            .map(|bytes| ("ple_gather_f16", bytes))
            .ok_or_else(|| Error::invalid("ple_gather row bytes overflow")),
        PleGatherFormat::F32 => head_dim
            .checked_mul(size_of::<f32>())
            .map(|bytes| ("ple_gather_f32", bytes))
            .ok_or_else(|| Error::invalid("ple_gather row bytes overflow")),
        PleGatherFormat::Q8_0 => {
            if !head_dim.is_multiple_of(GGML_BLOCK_ELEMS) {
                return Err(Error::invalid(
                    "ple_gather Q8_0 requires head_dim divisible by 32",
                ));
            }
            (head_dim / GGML_BLOCK_ELEMS)
                .checked_mul(GGML_Q8_0_BLOCK_BYTES)
                .map(|bytes| ("ple_gather_q8_0", bytes))
                .ok_or_else(|| Error::invalid("ple_gather Q8_0 row bytes overflow"))
        }
        PleGatherFormat::Iq4Nl => {
            if !head_dim.is_multiple_of(GGML_BLOCK_ELEMS) {
                return Err(Error::invalid(
                    "ple_gather IQ4_NL requires head_dim divisible by 32",
                ));
            }
            (head_dim / GGML_BLOCK_ELEMS)
                .checked_mul(GGML_IQ4_NL_BLOCK_BYTES)
                .map(|bytes| ("ple_gather_iq4_nl", bytes))
                .ok_or_else(|| Error::invalid("ple_gather IQ4_NL row bytes overflow"))
        }
    }
}
