//! Kernel contract for hyper-connection and Engram/PLE decoder operators.
use crate::contract::buffer::Buffer;
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

/// Maximum PLE dilated convolution history length supported by the device kernel.
pub const MAX_PLE_CONV_HISTORY: usize = 24;

/// Common `[rows, streams, width]` geometry for hyper-connection and PLE launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    pub rows: usize,
    pub streams: usize,
    pub width: usize,
}

/// Geometry of a dilated depthwise 1-D convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DilatedConvPlan {
    pub channels: usize,
    pub kernel: usize,
    pub dilation: usize,
}

/// Raw storage encoding of a VRAM-resident PLE embedding table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleGatherFormat {
    /// OCP FP8 E4M3FN (`1` byte per element).
    F8E4m3,
    /// IEEE BF16 (`2` bytes per element).
    Bf16,
    /// IEEE F16 (`2` bytes per element).
    F16,
    /// IEEE F32 (`4` bytes per element).
    F32,
    /// GGML `Q8_0` (`34` bytes per 32 elements).
    Q8_0,
    /// GGML `IQ4_NL` (`18` bytes per 32 elements).
    Iq4Nl,
}

/// Geometry and scaling of one device-resident PLE gather launch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PleGatherPlan {
    pub format: PleGatherFormat,
    /// Maximum head-rows this launch can gather (`indices[0]` selects the active prefix at replay).
    pub max_count: usize,
    /// Embedding elements per gathered head-row.
    pub head_dim: usize,
    /// Total rows stored in `table`.
    pub total_rows: usize,
    /// Scalar multiplier applied to every gathered element.
    pub scale: f32,
}

/// Hyper-connection and Engram/PLE operator family.
pub trait HyperConnectionOps: Send + Sync {
    /// Elementwise scalar multiplication `out[i] = x[i] * scale`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn scale_const(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scale: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, scale);
        Err(unsupported("HyperConnectionOps::scale_const"))
    }

    /// Replicate `[rows, width]` across `streams` into `[rows, streams, width]`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_broadcast(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, x, shape);
        Err(unsupported("HyperConnectionOps::stream_broadcast"))
    }

    /// Per-stream `RMSNorm` over `[rows, streams, width]` with `[streams, width]` weight.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn grouped_rms_norm(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, weight, shape, epsilon);
        Err(unsupported("HyperConnectionOps::grouped_rms_norm"))
    }

    /// Collapse `streams` via `(1 / streams) * sum_s xn[s] * sigmoid(gate[s])`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_gate_mean(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        xn: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, xn, gate, shape);
        Err(unsupported("HyperConnectionOps::stream_gate_mean"))
    }

    /// Scatter-add `res[s] + 2 * sigmoid(inject[s]) * block_out` across `streams`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn stream_scatter_add(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        residual: Buffer<'_, f32>,
        block_out: Buffer<'_, f32>,
        inject: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, residual, block_out, inject, shape);
        Err(unsupported("HyperConnectionOps::stream_scatter_add"))
    }

    /// Engram per-stream signed-sqrt sigmoid gate applied to broadcast `value`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn ple_gate(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        key: Buffer<'_, f32>,
        query: Buffer<'_, f32>,
        value: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, key, query, value, shape);
        Err(unsupported("HyperConnectionOps::ple_gate"))
    }

    /// Decode / per-lane causal dilated depthwise conv1d + `SiLU`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Kernel launch binds output, state, input, weight, metadata, lane count and plan"
    )]
    fn ple_dilated_conv_lanes(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        state: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        lanes: usize,
        plan: DilatedConvPlan,
        check_active: bool,
    ) -> Result<()> {
        let _ = (
            recording,
            out,
            state,
            x,
            weight,
            metadata,
            lanes,
            plan,
            check_active,
        );
        Err(unsupported("HyperConnectionOps::ple_dilated_conv_lanes"))
    }

    /// Prefill causal dilated depthwise conv1d + `SiLU` for one contiguous prompt chunk.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Kernel launch binds output, state, input, weight, metadata and plan"
    )]
    fn ple_dilated_conv_prefill(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        state: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        plan: DilatedConvPlan,
    ) -> Result<()> {
        let _ = (recording, out, state, x, weight, metadata, plan);
        Err(unsupported("HyperConnectionOps::ple_dilated_conv_prefill"))
    }

    /// Fused `scale_const` + optional `split` + `silu` on the leading `split_a` columns.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused kernel binds two outputs, input, scalar, and split geometry"
    )]
    fn scale_split_silu(
        &self,
        recording: &Recording<'_>,
        out_a: Buffer<'_, f32>,
        out_b: Option<Buffer<'_, f32>>,
        x: Buffer<'_, f32>,
        scale: f32,
        rows: usize,
        total_width: usize,
        split_a: usize,
    ) -> Result<()> {
        let _ = (
            recording,
            out_a,
            out_b,
            x,
            scale,
            rows,
            total_width,
            split_a,
        );
        Err(unsupported("HyperConnectionOps::scale_split_silu"))
    }

    /// Fused `res + 2 * sigmoid(inject) * (moe_out + sigmoid(shexp_gate) * shexp_out)`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused residual scatter binds output, residual, MoE, shared expert, gates and shape"
    )]
    fn gated_add_scatter(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        residual: Buffer<'_, f32>,
        moe_out: Buffer<'_, f32>,
        shexp_out: Buffer<'_, f32>,
        shexp_gate: Buffer<'_, f32>,
        inject: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (
            recording, out, residual, moe_out, shexp_out, shexp_gate, inject, shape,
        );
        Err(unsupported("HyperConnectionOps::gated_add_scatter"))
    }

    /// Gather and dequantize up to `plan.max_count` rows from a VRAM-resident PLE `table` into
    /// `out`, reading the active count from `indices[0]` and row IDs from `indices[1..]`.
    /// # Errors
    /// Fails when buffer extents or block alignment disagree, or the launch is rejected.
    fn ple_gather(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        indices: Buffer<'_, u32>,
        table: Buffer<'_, u8>,
        plan: PleGatherPlan,
    ) -> Result<()> {
        let _ = (recording, out, indices, table, plan);
        Err(unsupported("HyperConnectionOps::ple_gather"))
    }
}

fn unsupported(method: &str) -> Error {
    Error::unsupported(format!("{method} is not provided by this kernel source"))
}
