//! Prefix snapshots preserve head-major KV strides and whole recurrent state.
use super::drafter::{DraftRingSnapshot, HostDraftRingSnapshot};
use crate::constants::KV_CACHE_RANK;
use crate::device::ColdPath;
use crate::device::asynchronous::block_on;
use crate::kernel_source::runtime::{
    Allocation, DType, Device as Runtime, Packer, Parked, bf16, f8e4m3fn, f16,
};
use crate::{
    device::CudaDevice,
    resident::{
        DeviceProgram, attention_states,
        narrow_kv::{KvLayout, KvState, NarrowCaches, NarrowState},
        positional_states,
        shaped::{Shaped, StateTensor},
        slot_batch::{PublishedKv, SlotPool},
        sparse_index_states,
    },
};
use infer_core::{Error, ErrorCode, Result, TensorId};
use infer_ir::{DataflowGraph, KvCacheEncoding};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::mem::forget;

/// The position a snapshot of `covered` rows records: the program's own, or `covered` when that is
/// inside the forwarded history, where the rows before it are its whole state only when every
/// state is positional.
fn snapshot_position(graph: &DataflowGraph, covered: usize, live: usize) -> Result<usize> {
    if covered >= live {
        Ok(live)
    } else if positional_states(graph) {
        Ok(covered)
    } else {
        Err(Error::invariant(
            "prefix inside the forwarded history of non-positional state",
        ))
    }
}

/// Unquantized state by id, as a program holds it.
pub(super) type States = BTreeMap<TensorId, Vec<StateTensor>>;

#[derive(Default)]
pub struct ProgramSnapshot {
    pub(super) states: States,
    pub(super) kv: BTreeSet<TensorId>,
    pub(super) sparse: BTreeMap<TensorId, usize>,
    pub(super) fp8: NarrowCaches,
    /// The paged KV stays in the slot pool's pages, published in its ledger under the
    /// snapshot's tokens; only a slot-resident sequence of that pool can restore it.
    pub(super) pages: bool,
    pub(super) position: usize,
    pub bytes: u64,
}

impl ProgramSnapshot {
    #[cfg(test)]
    pub(super) fn capture(
        device: &CudaDevice,
        program: &DeviceProgram,
        graph: &DataflowGraph,
        covered: usize,
    ) -> Result<Self> {
        block_on(Self::capture_async(device, program, graph, covered))
    }

    #[expect(
        clippy::mem_forget,
        reason = "Unknown prefix-copy completion must retain unpublished destination allocations"
    )]
    pub(super) fn capture_async<'a>(
        device: &'a CudaDevice,
        program: &'a DeviceProgram,
        graph: &'a DataflowGraph,
        covered: usize,
    ) -> impl Future<Output = Result<Self>> + Send + 'a {
        let live_states = program.states();
        let live_fp8 = program.fp8_states();
        let live_position = program.position();
        async move {
            let position = snapshot_position(graph, covered, live_position)?;
            let kv = attention_states(graph);
            let sparse = sparse_index_states(graph);
            let mut states = BTreeMap::new();
            let mut bytes = 0_u64;
            for (id, tensors) in live_states {
                let mut copies = Vec::with_capacity(tensors.len());
                for (index, tensor) in tensors.iter().enumerate() {
                    let shape = snapshot_shape(
                        tensor.dims(),
                        kv.contains(id),
                        (index == 1).then(|| sparse.get(id).copied()).flatten(),
                        covered,
                    )?;
                    let copy = match tensor {
                        StateTensor::F32(_) => Shaped::<f32>::zeros_ordered(device, shape)?.into(),
                        StateTensor::Bf16(_) => {
                            StateTensor::Bf16(Shaped::zeros_ordered(device, shape)?)
                        }
                    };
                    bytes = bytes
                        .checked_add(copy.bytes())
                        .ok_or_else(|| Error::invalid("prefix byte overflow"))?;
                    copies.push(copy);
                }
                states.insert(*id, copies);
            }
            let mut fp8 = BTreeMap::new();
            for (id, source) in live_fp8 {
                if source.layout().rows < covered {
                    return Err(Error::invariant("prefix narrow KV shape"));
                }
                let layout = KvLayout {
                    rows: covered,
                    ..source.layout()
                };
                let state = match source {
                    NarrowState::Fp8(_) => {
                        NarrowState::Fp8(KvState::zeros_ordered(device, layout)?)
                    }
                    NarrowState::F16(_) => {
                        NarrowState::F16(KvState::zeros_ordered(device, layout)?)
                    }
                    NarrowState::Bf16(_) => {
                        NarrowState::Bf16(KvState::zeros_ordered(device, layout)?)
                    }
                    NarrowState::NvFp4(_) => {
                        NarrowState::NvFp4(KvState::zeros_ordered(device, layout)?)
                    }
                };
                bytes = bytes
                    .checked_add(state.bytes())
                    .ok_or_else(|| Error::invalid("prefix byte overflow"))?;
                fp8.insert(*id, state);
            }
            // Allocate and validate every destination before queuing copies. Keep the whole
            // destination set alive through the drain even when a later copy fails.
            let mut copied = Ok(());
            'copies: {
                for (id, copies) in &mut states {
                    let ratio = sparse.get(id).copied();
                    for (index, (dst, src)) in copies.iter().zip(&live_states[id]).enumerate() {
                        let rows = if kv.contains(id) {
                            Some(covered)
                        } else if index == 1 {
                            ratio.map(|r| covered / r)
                        } else {
                            None
                        };
                        if let Err(error) = copy_state(device, dst, src, rows).await {
                            copied = Err(error);
                            break 'copies;
                        }
                    }
                }
                for (id, dst) in &fp8 {
                    if let Err(error) = copy_kv(device, dst, &live_fp8[id], covered).await {
                        copied = Err(error);
                        break 'copies;
                    }
                }
            }
            if let Err(error) = device.fence().await {
                // These temporary destinations have not entered the cache yet. Unknown
                // completion must retain them, just as it retains the source executor.
                forget((states, fp8));
                return Err(error);
            }
            copied?;
            Ok(Self {
                states,
                kv,
                sparse,
                fp8,
                pages: false,
                position,
                bytes,
            })
        }
    }

    /// A snapshot of state already copied out in a private program's layout, such as a slot
    /// export; `graph` names which states are KV.
    pub(super) fn from_parts(
        states: States,
        fp8: NarrowCaches,
        graph: &DataflowGraph,
        position: usize,
    ) -> Result<Self> {
        let kv = attention_states(graph);
        let sparse = sparse_index_states(graph);
        let float = states
            .values()
            .flatten()
            .try_fold(0_u64, |sum, tensor| sum.checked_add(tensor.bytes()));
        let packed = fp8
            .values()
            .try_fold(0_u64, |sum, state| sum.checked_add(state.bytes()));
        let bytes = float
            .zip(packed)
            .and_then(|(float, packed)| float.checked_add(packed))
            .ok_or_else(|| Error::invalid("prefix byte overflow"))?;
        Ok(Self {
            states,
            kv,
            sparse,
            fp8,
            pages: false,
            position,
            bytes,
        })
    }

    /// A snapshot of a slot's unpaged state whose KV stays published in the pool's pages.
    pub(super) fn with_pages(
        states: States,
        graph: &DataflowGraph,
        position: usize,
    ) -> Result<Self> {
        Ok(Self {
            pages: true,
            ..Self::from_parts(states, NarrowCaches::new(), graph, position)?
        })
    }

    /// Whether the KV lives in a slot pool's published pages rather than in the snapshot.
    pub(super) const fn pages(&self) -> bool {
        self.pages
    }

    /// Bind the snapshot into a slot-resident program's slot: the slot maps the published
    /// pages or scatters KV into its blocks, copies recurrent state, and the program resumes
    /// after the prefix.
    pub(super) fn bind_slot(
        &self,
        device: &CudaDevice,
        pool: &mut SlotPool,
        (slot, program): (usize, &mut DeviceProgram),
        (tokens, covered): (&[u32], usize),
    ) -> Result<()> {
        if self.pages {
            if !pool.attach_pages(slot, tokens, device)? {
                return Err(Error::invariant("published prefix pages were reclaimed"));
            }
            pool.bind_attached(slot, &self.states, covered, device)?;
        } else {
            pool.bind(slot, &self.states, &self.fp8, covered, device)?;
        }
        device.drain(ColdPath::legacy_step_boundary())?;
        program.set_position(self.position);
        Ok(())
    }

    pub(super) fn restore(
        &self,
        device: &CudaDevice,
        program: &mut DeviceProgram,
        covered: usize,
    ) -> Result<()> {
        block_on(self.restore_async(device, program, covered))
    }

    pub(super) async fn restore_async(
        &self,
        device: &CudaDevice,
        program: &mut DeviceProgram,
        covered: usize,
    ) -> Result<()> {
        if self.pages {
            return Err(Error::invariant(
                "paged prefix restored into a private program",
            ));
        }
        let live = program.states();
        if live.len() != self.states.len() {
            return Err(Error::invariant("prefix state set mismatch"));
        }
        for (id, cached) in &self.states {
            let tensors = live
                .get(id)
                .ok_or_else(|| Error::invariant("prefix state missing"))?;
            if tensors.len() != cached.len() {
                return Err(Error::invariant("prefix state arity"));
            }
            let ratio = self.sparse.get(id).copied();
            for (index, (dst, src)) in tensors.iter().zip(cached).enumerate() {
                let rows = if self.kv.contains(id) {
                    Some(covered)
                } else if index == 1 {
                    ratio.map(|r| covered / r)
                } else {
                    None
                };
                copy_state(device, dst, src, rows).await?;
            }
        }
        let live = program.fp8_states();
        if live.len() != self.fp8.len() {
            return Err(Error::invariant("prefix FP8 state set mismatch"));
        }
        for (id, cached) in &self.fp8 {
            let dst = live
                .get(id)
                .ok_or_else(|| Error::invariant("prefix FP8 state missing"))?;
            copy_kv(device, dst, cached, covered).await?;
        }
        device.fence().await?;
        program.set_position(self.position);
        Ok(())
    }
}

fn snapshot_shape(
    dims: &[usize],
    is_kv: bool,
    sparse_ratio: Option<usize>,
    covered: usize,
) -> Result<Vec<usize>> {
    let mut shape = dims.to_vec();
    if is_kv {
        if shape.len() != KV_CACHE_RANK || shape[1] < covered {
            return Err(Error::invariant("prefix KV shape"));
        }
        shape[1] = covered;
    } else if let Some(compress_ratio) = sparse_ratio {
        let pooled = covered / compress_ratio;
        if shape.len() != KV_CACHE_RANK || shape[1] < pooled {
            return Err(Error::invariant("prefix sparse-index pool shape"));
        }
        shape[1] = pooled;
    }
    Ok(shape)
}

async fn copy_state(
    device: &CudaDevice,
    dst: &StateTensor,
    src: &StateTensor,
    prefix_rows: Option<usize>,
) -> Result<()> {
    let Some(rows) = prefix_rows else {
        if dst.dims() != src.dims() {
            return Err(Error::invariant("prefix recurrent shape"));
        }
        return dst.copy_from(device, src);
    };
    if dst.dims().len() != KV_CACHE_RANK || src.dims().len() != KV_CACHE_RANK {
        return Err(Error::invariant("prefix KV stride mismatch"));
    }
    let result = match (dst, src) {
        (StateTensor::F32(dst), StateTensor::F32(src)) => dst.copy_head_prefix(device, src, rows),
        (StateTensor::Bf16(dst), StateTensor::Bf16(src)) => dst.copy_head_prefix(device, src, rows),
        _ => Err(Error::invariant("prefix state storage mismatch")),
    };
    if let Err(error) = result {
        device.fence().await?;
        return Err(error);
    }
    Ok(())
}

/// Copy the first `covered` positions of a narrow cache; a failed enqueue fences first, since
/// earlier copies of the batch may still be running.
pub(super) async fn copy_kv(
    device: &CudaDevice,
    dst: &NarrowState,
    src: &NarrowState,
    covered: usize,
) -> Result<()> {
    if let Err(error) = dst.copy_prefix_from(device, src, covered) {
        device.fence().await?;
        return Err(error);
    }
    Ok(())
}

impl ProgramSnapshot {
    /// Copy a device snapshot into host RAM through `sink`. When `self.pages` is set, the caller
    /// supplies the `published_kv` it copied from the owning slot pool; otherwise `Ok(None)` opts
    /// out cleanly.
    ///
    /// # Errors
    /// Propagates host allocation and device-to-host copy failures.
    pub(super) fn to_host(
        &self,
        sink: &mut HostSink<'_>,
        published_kv: Option<HostPublishedKv>,
    ) -> Result<Option<HostProgramSnapshot>> {
        let mut published = match published_kv {
            Some(published) if self.pages => published,
            None if self.pages => return Ok(None),
            _ => {
                let mut own = HostPublishedKv::default();
                for (id, narrow) in &self.fp8 {
                    own.fp8.insert(*id, HostNarrowState::take(sink, narrow)?);
                }
                own
            }
        };
        let mut states = BTreeMap::new();
        for (id, tensors) in &self.states {
            let mut host_tensors = Vec::with_capacity(tensors.len() + 1);
            for tensor in tensors {
                let host = match tensor {
                    StateTensor::F32(shaped) => HostStateTensor::F32 {
                        data: sink.take(shaped.memory())?,
                        dims: shaped.dims().to_vec(),
                    },
                    StateTensor::Bf16(shaped) => HostStateTensor::Bf16 {
                        data: sink.take(shaped.memory())?,
                        dims: shaped.dims().to_vec(),
                    },
                };
                host_tensors.push(host);
            }
            host_tensors.extend(published.sparse.remove(id));
            states.insert(*id, host_tensors);
        }
        Ok(Some(HostProgramSnapshot {
            states,
            kv: self.kv.clone(),
            sparse: self.sparse.clone(),
            fp8: published.fp8,
            position: self.position,
            // `self.bytes` already counts what the snapshot itself owns.
            bytes: self.bytes.saturating_add(published.bytes),
            published: published.bytes,
        }))
    }
}

/// Where a device snapshot's tensors go on the host.
pub(super) enum HostSink<'a> {
    /// Vectors the host can read, for checkpoints. Waits for every copy.
    Readable(&'a Runtime),
    /// Pinned blocks only the device reads back, for the cold prefix tier. Waits for nothing.
    Parked(Packer<'a>),
}

impl HostSink<'_> {
    fn take<T: DType>(&mut self, source: &Allocation<T>) -> Result<HostData<T>> {
        match self {
            Self::Readable(runtime) => runtime.read(source).map(HostData::Readable),
            Self::Parked(packer) => packer.park(source).map(HostData::Parked),
        }
    }

    /// Park a block-draft ring; checkpoints never hold one.
    /// # Errors
    /// Rejects a readable sink and propagates copy failures.
    pub(super) fn park_ring(&mut self, ring: &DraftRingSnapshot) -> Result<HostDraftRingSnapshot> {
        match self {
            Self::Readable(_) => Err(Error::invariant("block-draft ring in a readable sink")),
            Self::Parked(packer) => ring.to_host(packer),
        }
    }
}

/// One tensor's contents on the host; see [`HostSink`].
enum HostData<T> {
    Readable(Vec<T>),
    Parked(Parked<T>),
}

impl<T: DType> HostData<T> {
    fn to_device(&self, runtime: &Runtime) -> Result<Allocation<T>> {
        match self {
            Self::Readable(values) => runtime.upload(values.clone()),
            Self::Parked(parked) => parked.restore(runtime),
        }
    }

    fn readable(&self) -> Result<&[T]> {
        match self {
            Self::Readable(values) => Ok(values),
            Self::Parked(_) => Err(Error::invariant("host read of a parked snapshot")),
        }
    }
}

impl<T> From<Vec<T>> for HostData<T> {
    fn from(values: Vec<T>) -> Self {
        Self::Readable(values)
    }
}

enum HostStateTensor {
    F32 {
        data: HostData<f32>,
        dims: Vec<usize>,
    },
    Bf16 {
        data: HostData<bf16>,
        dims: Vec<usize>,
    },
}

enum HostNarrowState {
    Fp8 {
        keys: HostData<f8e4m3fn>,
        values: HostData<f8e4m3fn>,
        layout: KvLayout,
    },
    F16 {
        keys: HostData<f16>,
        values: HostData<f16>,
        layout: KvLayout,
    },
    Bf16 {
        keys: HostData<bf16>,
        values: HostData<bf16>,
        layout: KvLayout,
    },
    NvFp4 {
        keys: HostData<u8>,
        values: HostData<u8>,
        layout: KvLayout,
    },
}

impl HostStateTensor {
    fn to_device(&self, runtime: &Runtime) -> Result<StateTensor> {
        Ok(match self {
            Self::F32 { data, dims } => Shaped::new(data.to_device(runtime)?, dims.clone())?.into(),
            Self::Bf16 { data, dims } => {
                StateTensor::Bf16(Shaped::new(data.to_device(runtime)?, dims.clone())?)
            }
        })
    }
}

impl HostNarrowState {
    fn to_device(&self, runtime: &Runtime) -> Result<NarrowState> {
        Ok(match self {
            Self::Fp8 {
                keys,
                values,
                layout,
            } => NarrowState::Fp8(KvState {
                keys: keys.to_device(runtime)?,
                values: values.to_device(runtime)?,
                layout: *layout,
            }),
            Self::F16 {
                keys,
                values,
                layout,
            } => NarrowState::F16(KvState {
                keys: keys.to_device(runtime)?,
                values: values.to_device(runtime)?,
                layout: *layout,
            }),
            Self::Bf16 {
                keys,
                values,
                layout,
            } => NarrowState::Bf16(KvState {
                keys: keys.to_device(runtime)?,
                values: values.to_device(runtime)?,
                layout: *layout,
            }),
            Self::NvFp4 {
                keys,
                values,
                layout,
            } => NarrowState::NvFp4(KvState {
                keys: keys.to_device(runtime)?,
                values: values.to_device(runtime)?,
                layout: *layout,
            }),
        })
    }

    fn take(sink: &mut HostSink<'_>, narrow: &NarrowState) -> Result<Self> {
        Ok(match narrow {
            NarrowState::Fp8(kv) => Self::Fp8 {
                keys: sink.take(&kv.keys)?,
                values: sink.take(&kv.values)?,
                layout: kv.layout,
            },
            NarrowState::F16(kv) => Self::F16 {
                keys: sink.take(&kv.keys)?,
                values: sink.take(&kv.values)?,
                layout: kv.layout,
            },
            NarrowState::Bf16(kv) => Self::Bf16 {
                keys: sink.take(&kv.keys)?,
                values: sink.take(&kv.values)?,
                layout: kv.layout,
            },
            NarrowState::NvFp4(kv) => Self::NvFp4 {
                keys: sink.take(&kv.keys)?,
                values: sink.take(&kv.values)?,
                layout: kv.layout,
            },
        })
    }
}

/// The KV a page-backed snapshot refers to, on the host.
#[derive(Default)]
pub(super) struct HostPublishedKv {
    fp8: BTreeMap<TensorId, HostNarrowState>,
    sparse: BTreeMap<TensorId, HostStateTensor>,
    /// Bytes copied from the slot pool; zero for KV the snapshot owns.
    bytes: u64,
}

impl HostPublishedKv {
    /// Copy one gathered cache out and return its bytes, which the device frees behind the copy.
    /// # Errors
    /// Propagates copy failures.
    pub(super) fn take(
        &mut self,
        sink: &mut HostSink<'_>,
        id: TensorId,
        cache: &PublishedKv,
    ) -> Result<u64> {
        let bytes = match cache {
            PublishedKv::Narrow(narrow) => {
                self.fp8.insert(id, HostNarrowState::take(sink, narrow)?);
                narrow.bytes()
            }
            PublishedKv::Sparse(pool) => {
                let shaped = pool.bf16()?;
                let host = HostStateTensor::Bf16 {
                    data: sink.take(shaped.memory())?,
                    dims: shaped.dims().to_vec(),
                };
                self.sparse.insert(id, host);
                pool.bytes()
            }
        };
        self.bytes = self.bytes.saturating_add(bytes);
        Ok(bytes)
    }
}

/// Host-resident mirror of a self-contained [`ProgramSnapshot`] for tiered cold prefix storage.
pub struct HostProgramSnapshot {
    states: BTreeMap<TensorId, Vec<HostStateTensor>>,
    kv: BTreeSet<TensorId>,
    sparse: BTreeMap<TensorId, usize>,
    fp8: BTreeMap<TensorId, HostNarrowState>,
    position: usize,
    pub bytes: u64,
    /// How many of `bytes` were copied from a slot pool's pages.
    published: u64,
}

/// One cache's KV on its way from the host into a slot's pages.
pub(super) struct PageFill<'a> {
    pub device: &'a CudaDevice,
    pub pool: &'a SlotPool,
    pub slot: usize,
    pub rows: usize,
    /// Device bytes the uploads in flight may take.
    pub room: u64,
}

impl HostProgramSnapshot {
    /// Bytes of paged KV, which can return into a slot's pages cache by cache.
    pub(super) const fn published_bytes(&self) -> u64 {
        self.published
    }

    /// Upload the paged KV into the pages `fill.slot` owns, one cache at a time. Uploads beyond
    /// `fill.room` reuse the memory of earlier ones once those have been copied into place, which
    /// the device waits for and the host does not.
    /// # Errors
    /// Propagates upload and copy failures; the slot's pages then hold no usable prefix.
    pub(super) fn fill_pages(&self, fill: &PageFill<'_>) -> Result<()> {
        let PageFill {
            device,
            pool,
            slot,
            rows,
            room,
        } = *fill;
        let runtime = device.runtime();
        let (_, largest) = pool.gathered_bytes(rows);
        let mut in_flight = 0_u64;
        let mut place = |id: TensorId, cache: PublishedKv| -> Result<()> {
            pool.fill_pages(slot, (id, &cache), rows, device)?;
            in_flight = in_flight.saturating_add(cache.bytes());
            drop(cache);
            if in_flight.saturating_add(largest) > room {
                device.tile().reuse_dropped()?;
                in_flight = 0;
            }
            Ok(())
        };
        for (id, narrow) in &self.fp8 {
            place(*id, PublishedKv::Narrow(narrow.to_device(&runtime)?))?;
        }
        for id in self.sparse.keys() {
            let pooled = self.states.get(id).and_then(|tensors| tensors.get(1));
            let pooled = pooled.ok_or_else(|| Error::invariant("host sparse pool"))?;
            place(*id, PublishedKv::Sparse(pooled.to_device(&runtime)?))?;
        }
        Ok(())
    }

    /// Promote only what the snapshot owned itself, for KV already back in published pages.
    /// # Errors
    /// Propagates device allocation or host-to-device upload failures.
    pub(super) fn to_device_paged(&self, device: &CudaDevice) -> Result<ProgramSnapshot> {
        let runtime = device.runtime();
        let mut states = BTreeMap::new();
        for (id, tensors) in &self.states {
            let owned = if self.sparse.contains_key(id) {
                tensors.get(..1).unwrap_or(tensors)
            } else {
                tensors
            };
            let uploaded = owned.iter().map(|tensor| tensor.to_device(&runtime));
            states.insert(*id, uploaded.collect::<Result<_>>()?);
        }
        Ok(ProgramSnapshot {
            states,
            kv: self.kv.clone(),
            sparse: self.sparse.clone(),
            fp8: NarrowCaches::new(),
            pages: true,
            position: self.position,
            bytes: self.bytes.saturating_sub(self.published),
        })
    }

    /// Promote this host-resident snapshot back into device memory.
    ///
    /// # Errors
    /// Propagates device allocation or host-to-device upload failures.
    pub(super) fn to_device(&self, device: &CudaDevice) -> Result<ProgramSnapshot> {
        let runtime = device.runtime();
        let mut states = BTreeMap::new();
        for (id, tensors) in &self.states {
            let uploaded = tensors.iter().map(|tensor| tensor.to_device(&runtime));
            states.insert(*id, uploaded.collect::<Result<_>>()?);
        }
        let mut fp8 = BTreeMap::new();
        for (id, narrow) in &self.fp8 {
            fp8.insert(*id, narrow.to_device(&runtime)?);
        }
        Ok(ProgramSnapshot {
            states,
            kv: self.kv.clone(),
            sparse: self.sparse.clone(),
            fp8,
            pages: false,
            position: self.position,
            bytes: self.bytes,
        })
    }
}

pub struct DraftSnapshot {
    pub program: ProgramSnapshot,
    pub hidden: Vec<f32>,
}

impl DraftSnapshot {
    pub(super) fn to_host(&self, sink: &mut HostSink<'_>) -> Result<Option<HostDraftSnapshot>> {
        let Some(program) = self.program.to_host(sink, None)? else {
            return Ok(None);
        };
        Ok(Some(HostDraftSnapshot {
            program,
            hidden: self.hidden.clone(),
        }))
    }
}

/// Host-resident mirror of [`DraftSnapshot`].
pub struct HostDraftSnapshot {
    pub program: HostProgramSnapshot,
    pub hidden: Vec<f32>,
}

impl HostDraftSnapshot {
    pub(super) fn to_device(&self, device: &CudaDevice) -> Result<DraftSnapshot> {
        Ok(DraftSnapshot {
            program: self.program.to_device(device)?,
            hidden: self.hidden.clone(),
        })
    }
}

/// Bit-exact serialized representation of a [`HostStateTensor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum SerializedStateTensor {
    F32 { bits: Vec<u32>, dims: Vec<usize> },
    Bf16 { bits: Vec<u16>, dims: Vec<usize> },
}

/// Serialized layout metadata for one narrow KV cache tensor pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedKvLayout {
    pub heads: usize,
    pub rows: usize,
    pub dim: usize,
}

impl SerializedKvLayout {
    const fn from_layout(layout: KvLayout) -> Self {
        Self {
            heads: layout.heads,
            rows: layout.rows,
            dim: layout.dim,
        }
    }

    fn validate(self, encoding: KvCacheEncoding) -> Result<(KvLayout, usize)> {
        let layout = KvLayout {
            heads: self.heads,
            rows: self.rows,
            dim: self.dim,
        };
        let [heads, rows, row] = layout.stored(encoding)?;
        let len = heads
            .checked_mul(rows)
            .and_then(|total| total.checked_mul(row))
            .ok_or_else(|| Error::invalid("checkpoint narrow KV length overflow"))?;
        Ok((layout, len))
    }
}

/// Bit-exact serialized representation of one narrow KV cache tensor pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum SerializedNarrowState {
    Fp8 {
        keys: Vec<u8>,
        values: Vec<u8>,
        layout: SerializedKvLayout,
    },
    F16 {
        keys: Vec<u16>,
        values: Vec<u16>,
        layout: SerializedKvLayout,
    },
    Bf16 {
        keys: Vec<u16>,
        values: Vec<u16>,
        layout: SerializedKvLayout,
    },
    NvFp4 {
        keys: Vec<u8>,
        values: Vec<u8>,
        layout: SerializedKvLayout,
    },
}

/// Bit-exact serialized representation of a [`HostProgramSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedProgramSnapshot {
    pub states: BTreeMap<TensorId, Vec<SerializedStateTensor>>,
    pub kv: BTreeSet<TensorId>,
    pub sparse: BTreeMap<TensorId, usize>,
    pub fp8: BTreeMap<TensorId, SerializedNarrowState>,
    pub position: usize,
}

fn validate_dims(dims: &[usize], actual_len: usize) -> Result<()> {
    if dims.is_empty() {
        return Err(Error::invalid("checkpoint state tensor has empty dims"));
    }
    let expected = dims
        .iter()
        .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::invalid("checkpoint state tensor dims overflow"))?;
    if expected != actual_len {
        return Err(Error::invalid(
            "checkpoint state tensor length does not match dims",
        ));
    }
    Ok(())
}

fn validate_f32_finite(values: &[f32], code: ErrorCode, message: &'static str) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(code, message));
    }
    Ok(())
}

fn validate_narrow_len(keys_len: usize, values_len: usize, expected: usize) -> Result<()> {
    if keys_len != expected || values_len != expected {
        return Err(Error::invalid(
            "checkpoint narrow KV payload length mismatch",
        ));
    }
    Ok(())
}

impl HostProgramSnapshot {
    /// Convert this host snapshot into a bit-exact, finite-checked serializable form.
    /// # Errors
    /// Rejects non-finite F32 state values or inconsistent tensor shapes.
    pub(super) fn to_serialized(&self) -> Result<SerializedProgramSnapshot> {
        let mut states = BTreeMap::new();
        for (id, tensors) in &self.states {
            let mut out = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                let encoded = match tensor {
                    HostStateTensor::F32 { data, dims } => {
                        let data = data.readable()?;
                        validate_f32_finite(
                            data,
                            ErrorCode::Backend,
                            "non-finite F32 state in CUDA checkpoint",
                        )?;
                        validate_dims(dims, data.len())?;
                        SerializedStateTensor::F32 {
                            bits: data.iter().copied().map(f32::to_bits).collect(),
                            dims: dims.clone(),
                        }
                    }
                    HostStateTensor::Bf16 { data, dims } => {
                        let data = data.readable()?;
                        validate_dims(dims, data.len())?;
                        SerializedStateTensor::Bf16 {
                            bits: data.iter().copied().map(bf16::to_bits).collect(),
                            dims: dims.clone(),
                        }
                    }
                };
                out.push(encoded);
            }
            states.insert(*id, out);
        }
        let mut fp8 = BTreeMap::new();
        for (id, narrow) in &self.fp8 {
            let encoded = match narrow {
                HostNarrowState::Fp8 {
                    keys,
                    values,
                    layout,
                } => SerializedNarrowState::Fp8 {
                    keys: keys.readable()?.iter().map(|v| v.0).collect(),
                    values: values.readable()?.iter().map(|v| v.0).collect(),
                    layout: SerializedKvLayout::from_layout(*layout),
                },
                HostNarrowState::F16 {
                    keys,
                    values,
                    layout,
                } => SerializedNarrowState::F16 {
                    keys: keys.readable()?.iter().copied().map(f16::to_bits).collect(),
                    values: values
                        .readable()?
                        .iter()
                        .copied()
                        .map(f16::to_bits)
                        .collect(),
                    layout: SerializedKvLayout::from_layout(*layout),
                },
                HostNarrowState::Bf16 {
                    keys,
                    values,
                    layout,
                } => SerializedNarrowState::Bf16 {
                    keys: keys
                        .readable()?
                        .iter()
                        .copied()
                        .map(bf16::to_bits)
                        .collect(),
                    values: values
                        .readable()?
                        .iter()
                        .copied()
                        .map(bf16::to_bits)
                        .collect(),
                    layout: SerializedKvLayout::from_layout(*layout),
                },
                HostNarrowState::NvFp4 {
                    keys,
                    values,
                    layout,
                } => SerializedNarrowState::NvFp4 {
                    keys: keys.readable()?.to_vec(),
                    values: values.readable()?.to_vec(),
                    layout: SerializedKvLayout::from_layout(*layout),
                },
            };
            fp8.insert(*id, encoded);
        }
        Ok(SerializedProgramSnapshot {
            states,
            kv: self.kv.clone(),
            sparse: self.sparse.clone(),
            fp8,
            position: self.position,
        })
    }

    /// Validate and reconstruct a host snapshot from its serialized form.
    /// # Errors
    /// Rejects non-finite F32 values, invalid layouts, overflow, or mismatched lengths.
    pub(super) fn from_serialized(serialized: &SerializedProgramSnapshot) -> Result<Self> {
        let mut states = BTreeMap::new();
        let mut bytes = 0_u64;
        for (id, tensors) in &serialized.states {
            let mut decoded = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                let (host, len_bytes) = match tensor {
                    SerializedStateTensor::F32 { bits, dims } => {
                        validate_dims(dims, bits.len())?;
                        let data: Vec<f32> = bits.iter().copied().map(f32::from_bits).collect();
                        validate_f32_finite(
                            &data,
                            ErrorCode::InvalidInput,
                            "non-finite F32 state in CUDA checkpoint",
                        )?;
                        let len_bytes = (data.len() as u64)
                            .checked_mul(size_of::<f32>() as u64)
                            .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
                        (
                            HostStateTensor::F32 {
                                data: data.into(),
                                dims: dims.clone(),
                            },
                            len_bytes,
                        )
                    }
                    SerializedStateTensor::Bf16 { bits, dims } => {
                        validate_dims(dims, bits.len())?;
                        let data: Vec<bf16> = bits.iter().copied().map(bf16::from_bits).collect();
                        let len_bytes = (data.len() as u64)
                            .checked_mul(size_of::<u16>() as u64)
                            .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
                        (
                            HostStateTensor::Bf16 {
                                data: data.into(),
                                dims: dims.clone(),
                            },
                            len_bytes,
                        )
                    }
                };
                bytes = bytes
                    .checked_add(len_bytes)
                    .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
                decoded.push(host);
            }
            states.insert(*id, decoded);
        }
        let mut fp8 = BTreeMap::new();
        for (id, narrow) in &serialized.fp8 {
            let (host, pair_bytes) = decode_narrow(narrow)?;
            bytes = bytes
                .checked_add(pair_bytes)
                .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
            fp8.insert(*id, host);
        }
        Ok(Self {
            states,
            kv: serialized.kv.clone(),
            sparse: serialized.sparse.clone(),
            published: 0,
            fp8,
            position: serialized.position,
            bytes,
        })
    }
}

fn decode_bits<B: Copy, T>(bits: &[B], decode: fn(B) -> T) -> HostData<T> {
    HostData::Readable(bits.iter().copied().map(decode).collect())
}

fn decode_narrow(narrow: &SerializedNarrowState) -> Result<(HostNarrowState, u64)> {
    match narrow {
        SerializedNarrowState::Fp8 {
            keys,
            values,
            layout,
        } => {
            let (layout, expected) = layout.validate(KvCacheEncoding::Fp8E4m3)?;
            validate_narrow_len(keys.len(), values.len(), expected)?;
            let pair_bytes = (expected as u64)
                .checked_mul(2)
                .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
            Ok((
                HostNarrowState::Fp8 {
                    keys: decode_bits(keys, f8e4m3fn),
                    values: decode_bits(values, f8e4m3fn),
                    layout,
                },
                pair_bytes,
            ))
        }
        SerializedNarrowState::F16 {
            keys,
            values,
            layout,
        } => {
            let (layout, expected) = layout.validate(KvCacheEncoding::F16)?;
            validate_narrow_len(keys.len(), values.len(), expected)?;
            let pair_bytes = (expected as u64)
                .checked_mul(2 * size_of::<u16>() as u64)
                .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
            Ok((
                HostNarrowState::F16 {
                    keys: decode_bits(keys, f16::from_bits),
                    values: decode_bits(values, f16::from_bits),
                    layout,
                },
                pair_bytes,
            ))
        }
        SerializedNarrowState::Bf16 {
            keys,
            values,
            layout,
        } => {
            let (layout, expected) = layout.validate(KvCacheEncoding::Bf16)?;
            validate_narrow_len(keys.len(), values.len(), expected)?;
            let pair_bytes = (expected as u64)
                .checked_mul(2 * size_of::<u16>() as u64)
                .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
            Ok((
                HostNarrowState::Bf16 {
                    keys: decode_bits(keys, bf16::from_bits),
                    values: decode_bits(values, bf16::from_bits),
                    layout,
                },
                pair_bytes,
            ))
        }
        SerializedNarrowState::NvFp4 {
            keys,
            values,
            layout,
        } => {
            let (layout, expected) = layout.validate(KvCacheEncoding::NvFp4)?;
            validate_narrow_len(keys.len(), values.len(), expected)?;
            let pair_bytes = (expected as u64)
                .checked_mul(2)
                .ok_or_else(|| Error::invalid("checkpoint byte count overflow"))?;
            Ok((
                HostNarrowState::NvFp4 {
                    keys: keys.clone().into(),
                    values: values.clone().into(),
                    layout,
                },
                pair_bytes,
            ))
        }
    }
}

#[cfg(test)]
impl HostProgramSnapshot {
    pub(super) fn synthetic_for_test() -> Self {
        Self {
            states: BTreeMap::from([(
                TensorId::ONE,
                vec![
                    HostStateTensor::F32 {
                        data: vec![1.0, -2.5, 0.0, 3.25].into(),
                        dims: vec![2, 2],
                    },
                    HostStateTensor::Bf16 {
                        data: vec![bf16::from_f32(1.0), bf16::from_f32(-0.5)].into(),
                        dims: vec![2],
                    },
                ],
            )]),
            kv: BTreeSet::new(),
            sparse: BTreeMap::new(),
            fp8: BTreeMap::from([
                (
                    TensorId::new(2).unwrap_or(TensorId::ONE),
                    HostNarrowState::Fp8 {
                        keys: vec![f8e4m3fn(0x38), f8e4m3fn(0xc0)].into(),
                        values: vec![f8e4m3fn(0x40), f8e4m3fn(0x28)].into(),
                        layout: KvLayout {
                            heads: 1,
                            rows: 1,
                            dim: 2,
                        },
                    },
                ),
                (
                    TensorId::new(3).unwrap_or(TensorId::ONE),
                    HostNarrowState::F16 {
                        keys: vec![f16::from_f32(0.5), f16::from_f32(-1.0)].into(),
                        values: vec![f16::from_f32(2.0), f16::from_f32(0.25)].into(),
                        layout: KvLayout {
                            heads: 1,
                            rows: 1,
                            dim: 2,
                        },
                    },
                ),
                (
                    TensorId::new(4).unwrap_or(TensorId::ONE),
                    HostNarrowState::Bf16 {
                        keys: vec![bf16::from_f32(0.5), bf16::from_f32(-1.5)].into(),
                        values: vec![bf16::from_f32(3.0), bf16::from_f32(0.125)].into(),
                        layout: KvLayout {
                            heads: 1,
                            rows: 1,
                            dim: 2,
                        },
                    },
                ),
                (
                    TensorId::new(5).unwrap_or(TensorId::ONE),
                    HostNarrowState::NvFp4 {
                        keys: vec![0_u8; 18].into(),
                        values: vec![1_u8; 18].into(),
                        layout: KvLayout {
                            heads: 1,
                            rows: 1,
                            dim: 32,
                        },
                    },
                ),
            ]),
            position: 4,
            published: 0,
            bytes: 0,
        }
    }
}
