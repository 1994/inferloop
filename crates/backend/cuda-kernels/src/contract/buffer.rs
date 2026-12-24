//! Device memory as a kernel source sees it.
//!
//! A buffer is an address, an element count and a type, with no handle to any toolkit. Family
//! methods take buffers and a plan, so the host names no cuTile type and no unsafe call. The
//! obligations a captured graph puts on its memory are discharged once, where a buffer is made.
#![expect(
    unsafe_code,
    reason = "The constructor states what every later launch relies on, so launches can be safe"
)]
use infer_core::{Error, Result};
use std::any::Any;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

/// Keeps device memory alive; a graph holds one for each allocation it recorded.
pub type Owner = Arc<dyn Any + Send + Sync>;

/// BF16 element marker, so the contract does not depend on a numeric crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16;

/// FP4 code pair element marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4Pair;

/// FP8 element marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8;

/// One byte of a packed NVFP4 KV row: `dim / 2` E2M1 code pairs, the low nibble first, then
/// `dim / 16` UE4M3 scales, one per sixteen consecutive values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvFp4Kv;

/// IEEE half-precision element marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16;

/// Bytes one element of a buffer occupies, so a buffer can be cut without knowing its toolkit.
pub trait Width {
    /// Bytes of one element.
    const BYTES: usize;
}

impl Width for f32 {
    const BYTES: usize = 4;
}
impl Width for i32 {
    const BYTES: usize = 4;
}
impl Width for u32 {
    const BYTES: usize = 4;
}
impl Width for Bf16 {
    const BYTES: usize = 2;
}
impl Width for Fp8 {
    const BYTES: usize = 1;
}
impl Width for F16 {
    const BYTES: usize = 2;
}
impl Width for u8 {
    const BYTES: usize = 1;
}
impl Width for i8 {
    const BYTES: usize = 1;
}
impl Width for Fp4Pair {
    const BYTES: usize = 1;
}
impl Width for NvFp4Kv {
    const BYTES: usize = 1;
}

/// Contiguous device memory the host owns, holding `len` elements of `T`.
#[derive(Debug)]
pub struct Buffer<'a, T> {
    address: u64,
    len: usize,
    owner: Option<&'a Owner>,
    element: PhantomData<&'a T>,
}

impl<T> Clone for Buffer<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Buffer<'_, T> {}

impl<'a, T> Buffer<'a, T> {
    /// # Safety
    /// `address` must address `len` contiguous elements of `T` on the recording's device, valid
    /// until every replay of any graph recording this buffer, and every transfer enqueued over it,
    /// has finished. A kernel writes through
    /// its output buffers, so those must not alias another buffer of the same launch.
    #[must_use]
    pub const unsafe fn new(address: u64, len: usize) -> Self {
        Self {
            address,
            len,
            owner: None,
            element: PhantomData,
        }
    }

    /// A buffer whose memory a recording keeps alive by retaining `owner`.
    ///
    /// # Safety
    /// As [`Self::new`], except that `owner` must hold the memory, which discharges the lifetime
    /// obligation for any recording that retains it.
    #[must_use]
    pub const unsafe fn owned(address: u64, len: usize, owner: &'a Owner) -> Self {
        Self {
            address,
            len,
            owner: Some(owner),
            element: PhantomData,
        }
    }

    /// The same memory under another element type.
    ///
    /// # Safety
    /// `U` must have the size and layout of `T`.
    #[must_use]
    pub const unsafe fn retyped<U>(self) -> Buffer<'a, U> {
        Buffer {
            address: self.address,
            len: self.len,
            owner: self.owner,
            element: PhantomData,
        }
    }

    /// What keeps this memory alive, when the buffer knows.
    #[must_use]
    pub const fn owner(self) -> Option<&'a Owner> {
        self.owner
    }

    #[must_use]
    pub const fn address(self) -> u64 {
        self.address
    }

    #[must_use]
    pub const fn len(self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Check this buffer against the elements a plan expects of it.
    /// # Errors
    /// Names the operand whose length disagrees with the plan.
    pub fn require(self, name: &str, elements: usize) -> Result<Self> {
        if self.len == elements {
            Ok(self)
        } else {
            Err(Error::invalid(format!(
                "{name}: {} elements, plan needs {elements}",
                self.len
            )))
        }
    }
}

impl<'a> Buffer<'a, u8> {
    /// The same bytes as packed NVFP4 KV rows. Every byte pattern is a valid code pair or scale,
    /// so the view needs no check; a launch validates row geometry against its plan.
    #[must_use]
    pub const fn nvfp4_kv(self) -> Buffer<'a, NvFp4Kv> {
        Buffer {
            address: self.address,
            len: self.len,
            owner: self.owner,
            element: PhantomData,
        }
    }

    /// The same bytes as 32-bit words, so a kernel can load four codes per element.
    /// # Errors
    /// Rejects memory that is not word aligned or not a whole number of words.
    pub fn words(self) -> Result<Buffer<'a, u32>> {
        let width = <u32 as Width>::BYTES;
        let aligned = u64::try_from(width).is_ok_and(|width| self.address.is_multiple_of(width));
        if !aligned || !self.len.is_multiple_of(width) {
            return Err(Error::invalid(format!(
                "{} bytes at {:#x} are not whole aligned words",
                self.len, self.address
            )));
        }
        Ok(Buffer {
            address: self.address,
            len: self.len / width,
            owner: self.owner,
            element: PhantomData,
        })
    }
}

impl<'a, T: Width> Buffer<'a, T> {
    /// Elements `range` of this memory, kept alive by the same owner.
    /// # Errors
    /// Rejects a range that is reversed or runs past the end.
    pub fn slice(self, range: Range<usize>) -> Result<Self> {
        let len = range
            .end
            .checked_sub(range.start)
            .filter(|_| range.end <= self.len)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "slice {range:?} of a buffer of {} elements",
                    self.len
                ))
            })?;
        let offset = range
            .start
            .checked_mul(T::BYTES)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| Error::invalid("slice offset overflows"))?;
        Ok(Self {
            address: self.address + offset,
            len,
            owner: self.owner,
            element: PhantomData,
        })
    }

    /// This memory viewed as raw bytes, kept alive by the same owner.
    /// # Errors
    /// Rejects a byte extent that overflows `usize`.
    pub fn as_bytes(self) -> Result<Buffer<'a, u8>> {
        Ok(Buffer {
            address: self.address,
            len: checked_byte_len(self.len, T::BYTES)?,
            owner: self.owner,
            element: PhantomData,
        })
    }

    /// Whether this memory and `other`'s share no byte; a span that overflows the address space
    /// counts as shared.
    #[must_use]
    pub fn disjoint<U: Width>(self, other: Buffer<'_, U>) -> bool {
        disjoint(
            span(self.address, self.len, T::BYTES),
            span(other.address, other.len, U::BYTES),
        )
    }
}

/// Checked byte length for `len` elements of `width` bytes each.
pub(super) fn checked_byte_len(len: usize, width: usize) -> Result<usize> {
    len.checked_mul(width)
        .ok_or_else(|| Error::invalid("buffer byte extent overflows"))
}

/// The bytes of `len` elements of `width` bytes from `address`, if they fit the address space.
pub(super) fn span(address: u64, len: usize, width: usize) -> Option<Range<u64>> {
    let bytes = u64::try_from(len.checked_mul(width)?).ok()?;
    Some(address..address.checked_add(bytes)?)
}

/// Whether two spans share no byte; a span that could not be formed counts as shared.
pub(super) const fn disjoint(a: Option<Range<u64>>, b: Option<Range<u64>>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if a.end <= b.start || b.end <= a.start)
}

/// Activations or recurrent state in the element type their owner chose. Kernels compute in F32
/// whatever the storage: BF16 widens exactly on load and rounds to nearest even on store.
#[derive(Clone, Copy, Debug)]
pub enum FloatBuffer<'a> {
    F32(Buffer<'a, f32>),
    Bf16(Buffer<'a, Bf16>),
}

impl<'a> FloatBuffer<'a> {
    /// Elements of the buffer.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::F32(buffer) => buffer.len(),
            Self::Bf16(buffer) => buffer.len(),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Device address of the first element.
    #[must_use]
    pub const fn address(&self) -> u64 {
        match self {
            Self::F32(buffer) => buffer.address(),
            Self::Bf16(buffer) => buffer.address(),
        }
    }

    /// The F32 buffer, for a kernel that only implements F32 storage.
    #[must_use]
    pub const fn as_f32(&self) -> Option<Buffer<'a, f32>> {
        match self {
            Self::F32(buffer) => Some(*buffer),
            Self::Bf16(_) => None,
        }
    }

    /// The F32 buffer of an operand whose kernel has no BF16 entry.
    /// # Errors
    /// Reports a BF16 buffer as unsupported.
    pub fn f32(self) -> Result<Buffer<'a, f32>> {
        self.as_f32()
            .ok_or_else(|| Error::unsupported("this kernel takes F32 activations only"))
    }

    /// [`Self::f32`] of every operand of one launch.
    /// # Errors
    /// Reports a BF16 operand as unsupported.
    pub fn all_f32<const N: usize>(operands: [Self; N]) -> Result<[Buffer<'a, f32>; N]> {
        let first = operands
            .first()
            .ok_or_else(|| Error::invalid("a launch without operands"))?;
        let mut views = [first.f32()?; N];
        for (view, operand) in views.iter_mut().zip(operands) {
            *view = operand.f32()?;
        }
        Ok(views)
    }

    /// Whether every operand is BF16.
    /// # Errors
    /// Rejects operands of different element types, which no kernel entry serves.
    pub fn all_bf16(operands: &[Self]) -> Result<bool> {
        let narrow = operands
            .iter()
            .filter(|operand| matches!(operand, Self::Bf16(_)))
            .count();
        if narrow != 0 && narrow != operands.len() {
            return Err(Error::invalid("activation operands mix element types"));
        }
        Ok(narrow != 0)
    }
}

impl<'a> From<Buffer<'a, f32>> for FloatBuffer<'a> {
    fn from(buffer: Buffer<'a, f32>) -> Self {
        Self::F32(buffer)
    }
}

impl<'a> From<Buffer<'a, Bf16>> for FloatBuffer<'a> {
    fn from(buffer: Buffer<'a, Bf16>) -> Self {
        Self::Bf16(buffer)
    }
}
