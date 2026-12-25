//! Chunked gated delta rule on tensor cores: the FLA/FlashInfer prompt formulation.
//!
//! Within a 64-token chunk the recurrence `S_t = d_t S_{t-1} + k_t (b_t (v_t - d_t S_{t-1}^T k_t))^T`
//! has the closed form `U = T (b V) - T (b g K) S_0`, `O = (g Q) S_0 + mask(Q K^T G) U` and
//! `S_64 = g_64 S_0 + (g_64 / g) K^T U`, where `g` is the cumulative decay, `G_ij = g_i / g_j` and
//! `T = (I + strict_lower(b_i k_i k_j G_ij))^-1`.
//!
//! [`kernels::chunk_normalize`] writes L2-normalized BF16 queries and keys per key head;
//! [`kernels::chunk_prepare`] evaluates every chunk independently into BF16 factors (BF16
//! products, TF32 for the triangular inverse);
//! [`kernels::chunk_scan`] then carries the F32 state across chunks with four BF16 products per
//! chunk, as the FLA and `FlashInfer` kernels do.
use super::super::buffers::{Leading, buffer};
use super::super::capture::error;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::bf16;
use infer_core::Result;
use infer_cuda_kernels::contract::{
    Bf16, Buffer, ChunkBf16Buffers, ChunkBuffers, FloatBuffer, Recording, Recurrent, RecurrentShape,
};

/// Tokens per chunk.
pub(super) const CHUNK: usize = 64;
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(super) use crate::kernel_source::tile::recurrent::recurrent_chunk as kernels;

/// A recurrent state and where the state at a boundary inside the chunk goes, if anywhere.
pub(super) type BoundaryState<'a> = (FloatBuffer<'a>, Option<FloatBuffer<'a>>);

/// Scratch for one prompt width.
pub(super) struct Scratch {
    u: Leading<bf16>,
    queries: Leading<bf16>,
    keys: Leading<bf16>,
    w: Leading<bf16>,
    p: Leading<bf16>,
    cumulative: Leading<f32>,
}

impl Scratch {
    pub(super) fn new(
        device: &CudaDevice,
        (kh, vh, dim): (usize, usize, usize),
        lanes: usize,
    ) -> Result<Self> {
        let runtime = device.runtime();
        let halves = |elements: usize| runtime.zeros::<bf16>(elements).map(Leading::whole);
        Ok(Self {
            u: halves(vh * lanes * dim)?,
            queries: halves(kh * lanes * dim)?,
            keys: halves(kh * lanes * dim)?,
            w: halves(vh * lanes * dim)?,
            p: halves(vh * lanes * CHUNK)?,
            cumulative: Leading::whole(runtime.zeros::<f32>(vh * lanes)?),
        })
    }

    /// Scratch for `lanes` rows inside this one.
    pub(super) fn narrowed(
        &self,
        (kh, vh, dim): (usize, usize, usize),
        lanes: usize,
    ) -> Result<Self> {
        Ok(Self {
            u: self.u.narrowed(vh * lanes * dim)?,
            queries: self.queries.narrowed(kh * lanes * dim)?,
            keys: self.keys.narrowed(kh * lanes * dim)?,
            w: self.w.narrowed(vh * lanes * dim)?,
            p: self.p.narrowed(vh * lanes * CHUNK)?,
            cumulative: self.cumulative.narrowed(vh * lanes)?,
        })
    }

    /// Device bytes of [`Self::new`].
    pub(super) const fn bytes((kh, vh, dim): (usize, usize, usize), lanes: usize) -> usize {
        (2 * kh * lanes * dim + 2 * vh * lanes * dim + vh * lanes * CHUNK) * size_of::<bf16>()
            + vh * lanes * size_of::<f32>()
    }
}

/// Whether the chunked rule covers this geometry.
pub(super) const fn enabled(dim: usize, lanes: usize) -> bool {
    dim == super::ORDERED_DIM && lanes >= CHUNK && lanes.is_multiple_of(CHUNK)
}

/// F32 operands of [`record`] besides the state.
pub(super) const CHUNK_OPERANDS: usize = 4;
/// F32 operands of [`record_bf16`] besides QKV and state (`betas`, `decays`, `output`).
const CHUNK_F32_OPERANDS: usize = CHUNK_OPERANDS - 1;

/// Record the chunked recurrence over BF16 QKV input; `betas` and `decays` come from the shared
/// gate kernel.
pub(super) fn record_bf16(
    scope: &Recording<'_>,
    recurrent: &dyn Recurrent,
    scratch: &Scratch,
    shape: RecurrentShape,
    qkv: Buffer<'_, Bf16>,
    [betas, decays, output]: [Buffer<'_, f32>; CHUNK_F32_OPERANDS],
    ((state, boundary), metadata): (BoundaryState<'_>, Buffer<'_, i32>),
) -> Result<()> {
    recurrent
        .chunk_bf16(
            scope,
            shape,
            CHUNK,
            ChunkBf16Buffers {
                queries: buffer(&scratch.queries)?,
                keys: buffer(&scratch.keys)?,
                u: buffer(&scratch.u)?,
                w: buffer(&scratch.w)?,
                p: buffer(&scratch.p)?,
                cumulative: buffer(&scratch.cumulative)?,
                qkv,
                betas,
                decays,
                state,
                boundary,
                output,
                metadata,
            },
        )
        .map_err(error)
}

/// Record the chunked recurrence; `betas` and `decays` come from the shared gate kernel.
pub(super) fn record(
    scope: &Recording<'_>,
    recurrent: &dyn Recurrent,
    scratch: &Scratch,
    shape: RecurrentShape,
    [qkv, betas, decays, output]: [Buffer<'_, f32>; CHUNK_OPERANDS],
    (state, boundary): BoundaryState<'_>,
    metadata: Buffer<'_, i32>,
) -> Result<()> {
    recurrent
        .chunk(
            scope,
            shape,
            CHUNK,
            ChunkBuffers {
                queries: buffer(&scratch.queries)?,
                keys: buffer(&scratch.keys)?,
                u: buffer(&scratch.u)?,
                w: buffer(&scratch.w)?,
                p: buffer(&scratch.p)?,
                cumulative: buffer(&scratch.cumulative)?,
                qkv,
                betas,
                decays,
                state,
                boundary,
                output,
                metadata,
            },
        )
        .map_err(error)
}
