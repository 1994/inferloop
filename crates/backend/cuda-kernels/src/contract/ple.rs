//! Kernel contract for standalone Engram / per-layer n-gram embedding (PLE) operators.
use crate::contract::buffer::{Buffer, FloatBuffer};
use crate::contract::recording::Recording;
use crate::contract::stream_residual::StreamShape;
use infer_core::{Error, Result};

/// Maximum PLE dilated convolution history length supported by the device kernel.
pub const MAX_PLE_CONV_HISTORY: usize = 24;
/// Most taps the prompt convolution holds in registers (`MAX_PLE_TAPS` in `ple.cuh`).
const MAX_PLE_TAPS: usize = 8;
/// Channels one thread of the prompt convolution covers.
pub const PLE_CHANNEL_WORD: usize = 4;
/// Rows one thread of the prompt convolution covers (`PLE_CONV_ROWS` in `ple.cuh`).
pub const PLE_CONV_ROWS: usize = 8;

/// Geometry of a dilated depthwise 1-D convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DilatedConvPlan {
    pub channels: usize,
    pub kernel: usize,
    pub dilation: usize,
}

impl DilatedConvPlan {
    /// Whether the prompt kernels address this geometry: they load channels four at a time,
    /// hold one tap per register and keep a bounded history.
    #[must_use]
    pub const fn fits_prefill(&self) -> bool {
        self.channels > 0
            && self.channels.is_multiple_of(PLE_CHANNEL_WORD)
            && self.kernel >= 2
            && self.kernel <= MAX_PLE_TAPS
            && self.dilation > 0
            && self.dilation <= MAX_PLE_CONV_HISTORY / (self.kernel - 1)
    }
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

/// Standalone Engram / PLE operator family (embedding gather, gating, and dilated convolution).
pub trait PleOps: Send + Sync {
    /// Engram per-stream signed-sqrt sigmoid gate applied to broadcast `value`.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn ple_gate(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        key: FloatBuffer<'_>,
        query: FloatBuffer<'_>,
        value: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let _ = (recording, out, key, query, value, shape);
        Err(unsupported("PleOps::ple_gate"))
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
        out: FloatBuffer<'_>,
        state: Buffer<'_, f32>,
        x: FloatBuffer<'_>,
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
        Err(unsupported("PleOps::ple_dilated_conv_lanes"))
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
        out: FloatBuffer<'_>,
        state: Buffer<'_, f32>,
        x: FloatBuffer<'_>,
        weight: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        plan: DilatedConvPlan,
    ) -> Result<()> {
        let _ = (recording, out, state, x, weight, metadata, plan);
        Err(unsupported("PleOps::ple_dilated_conv_prefill"))
    }

    /// Store the history after the first `metadata[3]` rows of a prompt chunk in `boundary`,
    /// reading the history before the chunk: record it ahead of the prompt convolution.
    /// # Errors
    /// Fails when buffer extents disagree or the launch is rejected.
    fn ple_dilated_conv_boundary(
        &self,
        recording: &Recording<'_>,
        [boundary, state]: [Buffer<'_, f32>; 2],
        x: FloatBuffer<'_>,
        metadata: Buffer<'_, i32>,
        plan: DilatedConvPlan,
    ) -> Result<()> {
        let _ = (recording, boundary, state, x, metadata, plan);
        Err(unsupported("PleOps::ple_dilated_conv_boundary"))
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
        Err(unsupported("PleOps::ple_gather"))
    }
}

fn unsupported(method: &str) -> Error {
    Error::unsupported(format!("{method} is not provided by this kernel source"))
}
