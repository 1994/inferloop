//! Contract buffers over tensors a resident program owns.
use super::arena::SlotMemory;
pub(super) use super::capture::error;
use crate::kernel_source::runtime::DType;
use crate::kernel_source::runtime::{Allocation, Element};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Buffer, KvCache, KvElement};
use std::sync::Arc;

/// Device memory a launch can take as an operand, while the host still holds two kinds of it.
pub trait Operand {
    /// The contract's element type.
    type Marker;

    /// The memory as a contract buffer.
    /// # Errors
    /// Rejects storage a buffer cannot describe.
    fn operand(&self) -> Result<Buffer<'_, Self::Marker>>;
}

impl<T: DType + Element> Operand for Allocation<T> {
    type Marker = T::Marker;

    fn operand(&self) -> Result<Buffer<'_, T::Marker>> {
        Ok(Self::operand(self))
    }
}

/// The first `len` elements of an allocation, which other graphs replayed on the same stream may
/// view at other lengths.
pub(super) struct Leading<T: DType> {
    memory: Allocation<T>,
    len: usize,
}

impl<T: DType + Element> Leading<T> {
    /// All of `memory`.
    pub(super) fn whole(memory: Allocation<T>) -> Self {
        let len = memory.len();
        Self { memory, len }
    }

    /// The first `len` elements of the same memory.
    /// # Errors
    /// Rejects more elements than this view holds.
    pub(super) fn narrowed(&self, len: usize) -> Result<Self> {
        if len > self.len {
            return Err(Error::invalid("view longer than its allocation"));
        }
        Ok(Self {
            memory: self.memory.clone(),
            len,
        })
    }
}

impl<T: DType + Element> Operand for Leading<T> {
    type Marker = T::Marker;

    fn operand(&self) -> Result<Buffer<'_, T::Marker>> {
        Allocation::operand(&self.memory)
            .slice(0..self.len)
            .map_err(error)
    }
}

impl Operand for SlotMemory {
    type Marker = f32;

    fn operand(&self) -> Result<Buffer<'_, f32>> {
        self.buffer().map_err(error)
    }
}

impl<O: Operand> Operand for Arc<O> {
    type Marker = O::Marker;

    fn operand(&self) -> Result<Buffer<'_, O::Marker>> {
        O::operand(self)
    }
}

/// A buffer over `memory`; see [`Operand`] for who keeps it alive.
/// # Errors
/// Rejects storage a buffer cannot describe.
pub fn buffer<O: Operand + ?Sized>(memory: &O) -> Result<Buffer<'_, O::Marker>> {
    memory.operand()
}

/// A row-major `[rows, columns]` operand: a buffer and the matrix shape a launch reads it as.
#[derive(Clone, Copy)]
pub struct RowMajor<'a, T> {
    pub buffer: Buffer<'a, T>,
    pub rows: usize,
    pub columns: usize,
}

impl<'a, T> RowMajor<'a, T> {
    /// `buffer` read as `rows` rows of `columns`.
    /// # Errors
    /// Rejects a shape that does not cover the buffer exactly.
    pub fn new(buffer: Buffer<'a, T>, rows: usize, columns: usize) -> Result<Self> {
        if rows.checked_mul(columns) != Some(buffer.len()) {
            return Err(error("operand rows do not cover the buffer"));
        }
        Ok(Self {
            buffer,
            rows,
            columns,
        })
    }
}

/// A KV pair as a launch addresses it, in `groups` of `[rows, dim]`.
pub fn kv_cache<'a, O: Operand<Marker: KvElement> + ?Sized>(
    (keys, values): (&'a O, &'a O),
    groups: usize,
    dim: usize,
    scales: [f32; 2],
) -> Result<KvCache<'a>> {
    Ok(KvCache {
        buffers: O::Marker::kv(buffer(keys)?, buffer(values)?),
        groups,
        dim,
        scales,
    })
}

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use super::tests::buffers::tensors::{cutile, tensor_rows};
