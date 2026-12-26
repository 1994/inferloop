//! Contract buffers over device memory, below every module that records a launch.
use crate::kernel_source::runtime::DType;
use crate::kernel_source::runtime::{Allocation, Element, Watch};
use infer_core::{Error, ErrorCode, Result};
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
            return Err(Error::new(
                ErrorCode::Backend,
                "operand rows do not cover the buffer",
            ));
        }
        Ok(Self {
            buffer,
            rows,
            columns,
        })
    }
}

/// A row-major `[rows, columns]` matrix in device memory; a graph that records it keeps it alive.
pub struct Matrix<T: DType> {
    memory: Allocation<T>,
    rows: usize,
    columns: usize,
}

impl<T: DType> Clone for Matrix<T> {
    fn clone(&self) -> Self {
        Self {
            memory: self.memory.clone(),
            rows: self.rows,
            columns: self.columns,
        }
    }
}

impl<T: DType> Matrix<T> {
    /// Wrap an already-uploaded row-major `[rows, columns]` device allocation.
    /// # Errors
    /// Rejects a `shape` that is not a matrix covering `memory`.
    pub fn from_allocation(memory: Allocation<T>, shape: &[usize]) -> Result<Self> {
        let &[rows, columns] = shape else {
            return Err(Error::invalid("weight matrix rank"));
        };
        if rows.checked_mul(columns) != Some(memory.len()) {
            return Err(Error::invalid("weight matrix shape"));
        }
        Ok(Self {
            memory,
            rows,
            columns,
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    #[must_use]
    pub const fn shape(&self) -> [usize; 2] {
        [self.rows, self.columns]
    }

    /// Elements, which for packed FP4 count byte pairs of codes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.memory.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.memory.is_empty()
    }

    #[must_use]
    pub const fn allocation(&self) -> &Allocation<T> {
        &self.memory
    }

    /// Identifies the weight's memory while it lives; see [`Allocation::identity`].
    #[must_use]
    pub fn identity(&self) -> usize {
        self.memory.identity()
    }

    /// A handle on the weight's memory that does not keep it alive.
    #[must_use]
    pub fn watch(&self) -> Watch {
        self.memory.watch()
    }
}

impl<T: DType + Element> Operand for Matrix<T> {
    type Marker = T::Marker;

    fn operand(&self) -> Result<Buffer<'_, T::Marker>> {
        Ok(self.memory.operand())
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
mod tests;
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use tests::tensors::{cutile, tensor_rows};
