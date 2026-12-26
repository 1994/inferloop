use crate::constants::KV_CACHE_RANK;
use crate::device::{ColdPath, CudaDevice};
use crate::kernel_source::runtime::DType;
use crate::kernel_source::runtime::{
    Allocation, Element, HeadMajor, Transfers, bf16, f8e4m3fn, f16,
};
use crate::resident::extent::{bytes_of, elements, total};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, F16, Fp8, KvBuffers, KvCache, KvElement, NvFp4Kv, kv_row_len,
};
use infer_ir::{DataflowGraph, KvCacheEncoding, StateKind, TensorOp, TensorStorage};
use std::collections::BTreeMap;

/// Every narrow KV cache of a program or slot, by state.
pub type NarrowCaches = BTreeMap<TensorId, NarrowState>;

/// What every scaled ("narrow") attention state of a program stores. A state is narrow when the
/// program weights hold scales for it; F32 states are plain state tensors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NarrowElement {
    /// E4M3 with the checkpoint's static scales.
    #[default]
    Fp8,
    /// IEEE half precision, written and read through unit scales.
    F16,
    /// Brain floating point, written and read through unit scales.
    Bf16,
    /// Packed NVFP4 rows whose block scales multiply per-tensor global scales.
    NvFp4,
}

impl NarrowElement {
    /// The storage encoding this element holds.
    #[must_use]
    pub const fn encoding(self) -> KvCacheEncoding {
        match self {
            Self::Fp8 => KvCacheEncoding::Fp8E4m3,
            Self::F16 => KvCacheEncoding::F16,
            Self::Bf16 => KvCacheEncoding::Bf16,
            Self::NvFp4 => KvCacheEncoding::NvFp4,
        }
    }
}

/// A device type a narrow cache stores, viewed as the contract element launches name.
pub trait KvStore: DType + Element {
    /// The contract element of this type's buffers.
    type Kv: KvElement;

    /// The storage encoding a cache of this type holds.
    const ENCODING: KvCacheEncoding = <Self::Kv as KvElement>::ENCODING;

    /// This type's buffer as the contract element.
    fn view(buffer: Buffer<'_, Self::Marker>) -> Buffer<'_, Self::Kv>;
}

impl KvStore for f8e4m3fn {
    type Kv = Fp8;

    fn view(buffer: Buffer<'_, Fp8>) -> Buffer<'_, Fp8> {
        buffer
    }
}

impl KvStore for f16 {
    type Kv = F16;

    fn view(buffer: Buffer<'_, F16>) -> Buffer<'_, F16> {
        buffer
    }
}

impl KvStore for bf16 {
    type Kv = Bf16;

    fn view(buffer: Buffer<'_, Bf16>) -> Buffer<'_, Bf16> {
        buffer
    }
}

/// Raw bytes hold packed NVFP4 rows.
impl KvStore for u8 {
    type Kv = NvFp4Kv;

    fn view(buffer: Buffer<'_, Self>) -> Buffer<'_, NvFp4Kv> {
        buffer.nvfp4_kv()
    }
}

/// One narrow attention state: FP8, half-precision or NVFP4 keys and values.
#[derive(Clone)]
pub enum NarrowState {
    Fp8(KvState<f8e4m3fn>),
    F16(KvState<f16>),
    Bf16(KvState<bf16>),
    NvFp4(KvState<u8>),
}

impl NarrowState {
    /// Zeroed caches of `layout` holding `element`.
    /// # Errors
    /// Reports a failed allocation.
    pub fn zeros(device: &CudaDevice, layout: KvLayout, element: NarrowElement) -> Result<Self> {
        Ok(match element {
            NarrowElement::Fp8 => Self::Fp8(KvState::zeros(device, layout)?),
            NarrowElement::F16 => Self::F16(KvState::zeros(device, layout)?),
            NarrowElement::Bf16 => Self::Bf16(KvState::zeros(device, layout)?),
            NarrowElement::NvFp4 => Self::NvFp4(KvState::zeros(device, layout)?),
        })
    }

    /// The FP8 caches, when these hold FP8.
    #[must_use]
    pub const fn as_fp8(&self) -> Option<&KvState<f8e4m3fn>> {
        match self {
            Self::Fp8(state) => Some(state),
            Self::F16(_) | Self::Bf16(_) | Self::NvFp4(_) => None,
        }
    }

    /// The pages as the pooled kernels take them, when these hold FP8 or NVFP4.
    #[must_use]
    pub fn pooled(&self) -> Option<KvBuffers<'_>> {
        match self {
            Self::Fp8(_) | Self::NvFp4(_) => Some(self.cache([1.0, 1.0]).buffers),
            Self::F16(_) | Self::Bf16(_) => None,
        }
    }

    /// The element these caches hold.
    #[must_use]
    pub const fn element(&self) -> NarrowElement {
        match self {
            Self::Fp8(_) => NarrowElement::Fp8,
            Self::F16(_) => NarrowElement::F16,
            Self::Bf16(_) => NarrowElement::Bf16,
            Self::NvFp4(_) => NarrowElement::NvFp4,
        }
    }

    /// The layout launches address these caches in.
    #[must_use]
    pub const fn layout(&self) -> KvLayout {
        match self {
            Self::Fp8(state) => state.layout,
            Self::F16(state) => state.layout,
            Self::Bf16(state) => state.layout,
            Self::NvFp4(state) => state.layout,
        }
    }

    /// The caches as one launch addresses them, read with `scales`.
    #[must_use]
    pub fn cache(&self, scales: [f32; 2]) -> KvCache<'_> {
        match self {
            Self::Fp8(state) => state.cache(scales),
            Self::F16(state) => state.cache(scales),
            Self::Bf16(state) => state.cache(scales),
            Self::NvFp4(state) => state.cache(scales),
        }
    }

    /// Device bytes of the key and the value cache.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        match self {
            Self::Fp8(state) => state.bytes(),
            Self::F16(state) => state.bytes(),
            Self::Bf16(state) => state.bytes(),
            Self::NvFp4(state) => state.bytes(),
        }
    }

    /// Whether `other` addresses the same memory.
    #[must_use]
    pub fn same_memory(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Fp8(a), Self::Fp8(b)) => a.same_memory(b),
            (Self::F16(a), Self::F16(b)) => a.same_memory(b),
            (Self::Bf16(a), Self::Bf16(b)) => a.same_memory(b),
            (Self::NvFp4(a), Self::NvFp4(b)) => a.same_memory(b),
            _ => false,
        }
    }

    /// [`KvState::copy_prefix_from`] between caches of the same element.
    /// # Errors
    /// Rejects caches of different elements, and as [`KvState::copy_prefix_from`].
    pub fn copy_prefix_from(&self, device: &CudaDevice, source: &Self, rows: usize) -> Result<()> {
        device
            .runtime()
            .enqueue(|transfers| self.copy_prefix_in(transfers, source, rows))
    }

    /// [`KvState::copy_prefix_in`] between caches of the same element.
    /// # Errors
    /// Rejects caches of different elements, and as [`KvState::copy_prefix_in`].
    pub fn copy_prefix_in(
        &self,
        transfers: &Transfers<'_>,
        source: &Self,
        rows: usize,
    ) -> Result<()> {
        match (self, source) {
            (Self::Fp8(to), Self::Fp8(from)) => to.copy_prefix_in(transfers, from, rows),
            (Self::F16(to), Self::F16(from)) => to.copy_prefix_in(transfers, from, rows),
            (Self::Bf16(to), Self::Bf16(from)) => to.copy_prefix_in(transfers, from, rows),
            (Self::NvFp4(to), Self::NvFp4(from)) => to.copy_prefix_in(transfers, from, rows),
            _ => Err(Error::invariant("KV prefix copy between cache elements")),
        }
    }
}

/// Head-major layout of one KV cache: `heads` groups of `rows` positions of `dim` values. A
/// paged slot's cache holds the pool's physical rows, not one sequence's capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLayout {
    pub heads: usize,
    pub rows: usize,
    pub dim: usize,
}

impl KvLayout {
    /// The layout as one of the two caches stores it in `encoding`: `[heads, rows, row]`, `row`
    /// counting buffer elements (bytes, for a packed encoding).
    /// # Errors
    /// Rejects a head row that splits a storage unit of `encoding`.
    pub fn stored(&self, encoding: KvCacheEncoding) -> Result<[usize; KV_CACHE_RANK]> {
        let row = kv_row_len(encoding, self.dim)
            .ok_or_else(|| Error::invalid("KV head dimension splits a storage block"))?;
        Ok([self.heads, self.rows, row])
    }

    /// Buffer elements of one of the two caches stored in `encoding`.
    /// # Errors
    /// As [`Self::stored`], and rejects a size that overflows.
    pub fn stored_len(&self, encoding: KvCacheEncoding) -> Result<usize> {
        let [heads, rows, row] = self.stored(encoding)?;
        heads
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(row))
            .ok_or_else(|| Error::invalid("KV cache size overflow"))
    }
}

/// Keys and values of one attention state with the layout launches address them in, fixed
/// when the memory is allocated. A clone shares the memory, so a slot's view of a pool cache is
/// a clone and nothing reshapes a cache to carry its layout.
#[derive(Clone)]
pub struct KvState<T: DType> {
    pub keys: Allocation<T>,
    pub values: Allocation<T>,
    pub layout: KvLayout,
}

impl<T: KvStore> KvState<T> {
    /// Zeroed caches of `layout`.
    /// # Errors
    /// Rejects a head row that splits a storage block and reports a failed allocation.
    pub fn zeros(device: &CudaDevice, layout: KvLayout) -> Result<Self> {
        let runtime = device.runtime();
        let len = layout.stored_len(T::ENCODING)?;
        Ok(Self {
            keys: runtime.zeros(len)?,
            values: runtime.zeros(len)?,
            layout,
        })
    }

    /// [`Self::zeros`] for a copy that comes and goes while requests run: neither making nor
    /// dropping it waits for the device.
    /// # Errors
    /// As [`Self::zeros`].
    pub fn zeros_ordered(device: &CudaDevice, layout: KvLayout) -> Result<Self> {
        let runtime = device.runtime();
        let len = layout.stored_len(T::ENCODING)?;
        Ok(Self {
            keys: runtime.zeros_ordered(len)?,
            values: runtime.zeros_ordered(len)?,
            layout,
        })
    }

    /// `[heads, rows, row]` of each buffer, `row` counting its elements.
    /// # Errors
    /// As [`KvLayout::stored`].
    pub fn dims(&self) -> Result<[usize; KV_CACHE_RANK]> {
        self.layout.stored(T::ENCODING)
    }

    /// Device bytes of the key and the value cache.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        ((self.keys.len() + self.values.len()) * size_of::<T>()) as u64
    }

    /// The caches as one launch addresses them, read with `scales`.
    #[must_use]
    pub fn cache(&self, scales: [f32; 2]) -> KvCache<'_> {
        KvCache {
            buffers: T::Kv::kv(T::view(self.keys.operand()), T::view(self.values.operand())),
            groups: self.layout.heads,
            dim: self.layout.dim,
            scales,
        }
    }

    /// Copy the first `rows` positions of every head of `source` into these caches on the
    /// device stream; the two may hold different row counts. Copying a cache onto itself moves
    /// nothing.
    /// # Errors
    /// Rejects another head count or dimension, a prefix past either cache, and a copy the
    /// driver does not enqueue.
    pub fn copy_prefix_from(&self, device: &CudaDevice, source: &Self, rows: usize) -> Result<()> {
        device
            .runtime()
            .enqueue(|transfers| self.copy_prefix_in(transfers, source, rows))
    }

    /// [`Self::copy_prefix_from`] as part of a larger transfer batch.
    /// # Errors
    /// As [`Self::copy_prefix_from`].
    pub fn copy_prefix_in(
        &self,
        transfers: &Transfers<'_>,
        source: &Self,
        rows: usize,
    ) -> Result<()> {
        let (to, from) = (self.layout, source.layout);
        if (to.heads, to.dim) != (from.heads, from.dim) || rows > to.rows || rows > from.rows {
            return Err(Error::invariant("KV prefix copy layout"));
        }
        if self.same_memory(source) {
            return Ok(());
        }
        let (to, from) = (self.dims()?, source.dims()?);
        for (dst, src) in [(&self.keys, &source.keys), (&self.values, &source.values)] {
            let dst = HeadMajor::new(dst.operand(), to)?;
            let src = HeadMajor::new(src.operand(), from)?;
            transfers.copy_heads(dst, src, rows)?;
        }
        Ok(())
    }

    /// Whether `other` addresses the same memory.
    #[must_use]
    pub fn same_memory(&self, other: &Self) -> bool {
        self.keys.buffer().address() == other.keys.buffer().address()
    }
}

/// Device bytes of every cache.
pub(super) fn bytes(caches: &NarrowCaches) -> u64 {
    caches.values().map(NarrowState::bytes).sum()
}

/// KV heads and head dimension of the attention reading `state`, as its layout's groups.
/// # Errors
/// Rejects a state no attention binds.
pub fn kv_geometry(graph: &DataflowGraph, state: TensorId) -> Result<(usize, usize)> {
    graph
        .nodes
        .iter()
        .find_map(|node| match node.op {
            TensorOp::Attention {
                kv_heads, head_dim, ..
            } if node.states.first() == Some(&state) => Some((kv_heads, head_dim)),
            _ => None,
        })
        .ok_or_else(|| Error::invalid("KV state without attention"))
}

/// Device bytes of `positions` positions of every scaled attention state stored as `element`: the
/// keys and values [`allocate`] requests.
/// # Errors
/// Rejects a state without a width, a size that splits a storage block and overflow.
pub(super) fn required_bytes(
    graph: &DataflowGraph,
    positions: usize,
    (scales, element): (&BTreeMap<TensorId, [f32; 2]>, NarrowElement),
) -> Result<u64> {
    let unit = element.encoding().storage_unit();
    let states = graph
        .tensors
        .iter()
        .filter(|spec| scales.contains_key(&spec.id));
    total(states.map(|spec| {
        let columns = *spec
            .shape
            .get(1)
            .ok_or_else(|| Error::invalid("narrow KV binding/scales"))?;
        let cache = unit
            .bytes_of(elements(&[positions, columns])?)
            .ok_or_else(|| Error::invalid("narrow KV size splits a storage block"))?;
        bytes_of::<u8>([cache, cache])
    }))
}

/// `element` KV caches of `capacity` positions for every scaled attention state.
/// # Errors
/// Rejects invalid bindings or scales, budgets past the device, and failed allocation.
pub(super) fn allocate(
    device: &CudaDevice,
    graph: &DataflowGraph,
    capacity: usize,
    (scales, element): (&BTreeMap<TensorId, [f32; 2]>, NarrowElement),
) -> Result<NarrowCaches> {
    let mut plan = Vec::new();
    let budget = device
        .allocatable_memory_bytes(ColdPath::legacy_step_boundary())?
        .saturating_sub(device.profile()?.device_headroom_bytes());
    if required_bytes(graph, capacity, (scales, element))? > budget {
        return Err(Error::new(
            infer_core::ErrorCode::Capacity,
            "narrow KV exceeds available device memory minus 1 GiB headroom",
        ));
    }
    for spec in &graph.tensors {
        let Some(scale) = scales.get(&spec.id) else {
            continue;
        };
        if !matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            }
        ) || spec.shape.len() != 2
            || scale.iter().any(|s| !s.is_finite() || *s <= 0.0)
        {
            return Err(Error::invalid("narrow KV binding/scales"));
        }
        let (heads, dim) = kv_geometry(graph, spec.id)?;
        if heads.checked_mul(dim) != Some(spec.shape[1]) {
            return Err(Error::invalid("narrow KV width differs from its attention"));
        }
        let layout = KvLayout {
            heads,
            rows: capacity,
            dim,
        };
        plan.push((spec.id, layout));
    }
    if plan.len() != scales.len() {
        return Err(Error::invalid("unknown narrow KV state"));
    }
    plan.into_iter()
        .map(|(id, layout)| Ok((id, NarrowState::zeros(device, layout, element)?)))
        .collect()
}

/// Positions a program over `kv` can reach: its capacity, or fewer when the caches are a paged
/// pool's shared pages, which no sequence outgrows ([`super::slot_batch::SlotPool::admits`]).
/// Staging sized past them would be paid for and never written.
pub(in crate::resident) fn reach(capacity: usize, kv: &NarrowCaches) -> usize {
    kv.values()
        .map(|cache| cache.layout().rows)
        .min()
        .map_or(capacity, |rows| rows.min(capacity))
}
