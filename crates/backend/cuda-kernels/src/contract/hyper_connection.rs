//! Kernel contract for multi-stream hyper-connection decoder operators.
use crate::contract::buffer::Buffer;
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

/// Common `[rows, streams, width]` geometry for multi-stream residual launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    pub rows: usize,
    pub streams: usize,
    pub width: usize,
}

/// Hyper-connection operator family.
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

    /// Fused `out_a = silu(x_a * scale)` and `out_b = x_b * scale` in one launch.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused kernel binds two outputs, two inputs, scalar and geometry"
    )]
    fn scale_pair_silu(
        &self,
        recording: &Recording<'_>,
        out_a: Buffer<'_, f32>,
        out_b: Buffer<'_, f32>,
        x_a: Buffer<'_, f32>,
        x_b: Buffer<'_, f32>,
        scale: f32,
        rows: usize,
        width_a: usize,
        width_b: usize,
    ) -> Result<()> {
        let _ = (
            recording, out_a, out_b, x_a, x_b, scale, rows, width_a, width_b,
        );
        Err(unsupported("HyperConnectionOps::scale_pair_silu"))
    }

    /// Fused per-head `RMSNorm(x, weight, eps) * sigmoid(z)`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fused gated norm binds output, input, weight, gate, shape and epsilon"
    )]
    fn gated_rms_norm_sigmoid(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (recording, out, x, weight, gate, shape, epsilon);
        Err(unsupported("HyperConnectionOps::gated_rms_norm_sigmoid"))
    }

    /// Fused elementwise `out[i] = x[i] * sigmoid(gate[i])`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn sigmoid_mul(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
    ) -> Result<()> {
        let _ = (recording, out, x, gate);
        Err(unsupported("HyperConnectionOps::sigmoid_mul"))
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
}

fn unsupported(method: &str) -> Error {
    Error::unsupported(format!("{method} is not provided by this kernel source"))
}
