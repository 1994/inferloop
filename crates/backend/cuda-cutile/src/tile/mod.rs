//! cuTile kernels, one directory per operator family.
//!
//! The `aot` source mirrors these family names so an implementation can be compared side by side.
use attention::TileAttention;
use block_residual::TileBlockResidual;
use cuda_core::{DType, DriverError, sys};
use cutile::cuda_async::error::DeviceError;
pub use cutile::prelude::Scope;
use cutile::prelude::Tensor;
use encoder::TileEncoder;
use hyper_connection::TileHyperConnection;
use infer_core::{Error, ErrorCode, Fault, Result};
use infer_cuda_kernels::contract::Kernels;
use infer_cuda_kernels::contract::buffer::Buffer;
use infer_cuda_kernels::contract::recording::Recording;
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
use std::any::Any;
use std::fmt::Display;
use vision::TileVision;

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
mod toolchain;
pub mod vision;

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
    runtime::cutile_scope(recording)
        .ok_or_else(|| Error::unsupported("cuTile launches record through a scope"))
}

/// Convert a cuTile or driver failure into the engine error at the one place they cross.
///
/// An engine error passes through unchanged, keeping its fault and steps. A driver
/// out-of-memory result becomes [`Fault::DeviceOutOfMemory`], so callers decide on retries from
/// the fault rather than from driver text; everything else is a backend error.
fn backend_error<E: Display + 'static>(error: E) -> Error {
    let any: &dyn Any = &error;
    if let Some(error) = any.downcast_ref::<Error>() {
        return error.clone();
    }
    let driver = any.downcast_ref::<DriverError>().copied().or_else(|| {
        match any.downcast_ref::<DeviceError>() {
            Some(DeviceError::Driver(driver)) => Some(*driver),
            _ => None,
        }
    });
    if driver.is_some_and(|driver| driver.0 == sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY) {
        return Error::from_fault(Fault::DeviceOutOfMemory {
            requested: None,
            driver: error.to_string(),
        });
    }
    Error::new(ErrorCode::Backend, error.to_string())
}

/// [`backend_error`] for an allocation of `bytes`, naming the size when the device is out of
/// memory.
fn allocation_error<E: Display + 'static>(error: E, bytes: usize) -> Error {
    let error = backend_error(error);
    match error.fault() {
        Some(Fault::DeviceOutOfMemory { driver, .. }) => {
            Error::from_fault(Fault::DeviceOutOfMemory {
                requested: u64::try_from(bytes).ok(),
                driver: driver.clone(),
            })
        }
        _ => error,
    }
}

#[cfg(test)]
mod tests;
