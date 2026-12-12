//! cuTile kernels, one directory per operator family.
//!
//! The `aot` source mirrors these family names so an implementation can be compared side by side.
use crate::contract::Kernels;
use crate::contract::buffer::Buffer;
use crate::contract::recording::Recording;
use attention::TileAttention;
use block_residual::TileBlockResidual;
use cuda_core::DType;
pub use cutile::prelude::Scope;
use cutile::prelude::Tensor;
use encoder::TileEncoder;
use hyper_connection::TileHyperConnection;
use infer_core::{Error, ErrorCode, Result};
use mlp::TileMlp;
use moe::TileMoe;
use norm::TileNorm;
use ple::TilePle;
use projection::TileProjection;
use recurrent::{TileRecurrent, TileRecurrentPool};
use rope::TileRope;
use sampling::TileSampling;
use speculation::TileDraft;
use state::TileState;
use std::fmt::Display;
use vision::TileVision;
use vocoder::TileVocoder;

pub mod attention;
mod block_residual;
mod encoder;
mod fatbin;
mod hyper_connection;
mod identities;
pub mod identity;
pub mod jit;
pub mod mlp;
pub mod moe;
pub mod norm;
pub mod ops;
mod ple;
pub mod projection;
pub mod recurrent;
pub mod rope;
pub mod runtime;
pub mod sampling;
pub mod speculation;
pub mod state;
pub mod vision;
mod vocoder;

/// The cuTile kernels of one device.
#[must_use]
pub fn kernels(ordinal: usize) -> Kernels {
    Kernels {
        vision: Box::new(TileVision::new(ordinal)),
        draft: Box::new(TileDraft::new(ordinal)),
        attention: Box::new(TileAttention::new(ordinal)),
        projection: Box::new(TileProjection::new(ordinal)),
        rope: Box::new(TileRope::new(ordinal)),
        norm: Box::new(TileNorm::new(ordinal)),
        mlp: Box::new(TileMlp::new(ordinal)),
        state: Box::new(TileState::new(ordinal)),
        recurrent: Box::new(TileRecurrent::new(ordinal)),
        recurrent_pool: Box::new(TileRecurrentPool::new(ordinal)),
        moe: Box::new(TileMoe::new(ordinal)),
        sampling: Box::new(TileSampling::new(ordinal)),
        block_residual: Box::new(TileBlockResidual::new(ordinal)),
        encoder: Box::new(TileEncoder::new(ordinal)),
        hyper_connection: Box::new(TileHyperConnection::new(ordinal)),
        ple: Box::new(TilePle::new(ordinal)),
        vocoder: Box::new(TileVocoder::new(ordinal)),
    }
}

/// Wrap a host buffer in a borrowed tensor for one recording; the graph keeps only the address.
#[expect(
    unsafe_code,
    reason = "Buffer::new already holds the host to what a borrowed tensor needs"
)]
fn borrowed<T: DType>(buffer: Buffer<'_, T>, ordinal: usize, shape: &[usize]) -> Result<Tensor<T>> {
    let dimension = |value: &usize| {
        i32::try_from(*value).map_err(|_| Error::invalid("kernel operand exceeds i32"))
    };
    let shape: Vec<i32> = shape.iter().map(dimension).collect::<Result<_>>()?;
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    // SAFETY: `Buffer::new` guarantees a contiguous allocation outliving every replay, and the
    // caller checked the plan's shape covers exactly its elements. The tensor frees nothing.
    Ok(unsafe { Tensor::<T>::borrow_raw_parts(buffer.address(), ordinal, shape, strides) })
}

/// The capture scope of a recording, which every cuTile launch needs.
fn capture_scope<'a>(recording: &Recording<'a>) -> Result<&'a Scope> {
    recording
        .cutile_scope()
        .ok_or_else(|| Error::unsupported("cuTile launches record through a scope"))
}

fn backend_error(error: impl Display) -> Error {
    Error::new(ErrorCode::Backend, error.to_string())
}
