//! Prefix snapshots preserve head-major KV strides and whole recurrent state.
use crate::constants::KV_CACHE_RANK;
use crate::device::asynchronous::block_on;
use crate::kernel_source::runtime::{bf16, f8e4m3fn, f16};
use crate::{
    device::CudaDevice,
    resident::{
        DeviceProgram, SharedPagedKv, attention_states,
        narrow_kv::{KvLayout, KvState, KvStore, NarrowCaches, NarrowState},
        positional_states,
        shaped::{Shaped, StateTensor},
        slot_batch::SlotPool,
        sparse_index_states,
    },
};
use infer_core::{Error, Result, TensorId};
use infer_ir::DataflowGraph;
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
                    let len = shape.iter().product::<usize>();
                    let copy = match tensor {
                        StateTensor::F32(_) => {
                            Shaped::new(device.tile().zeroed::<f32>(len).await?, shape)?.into()
                        }
                        StateTensor::Bf16(_) => StateTensor::Bf16(Shaped::new(
                            device.tile().zeroed::<bf16>(len).await?,
                            shape,
                        )?),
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
                    NarrowState::Fp8(_) => NarrowState::Fp8(zeroed(device, layout).await?),
                    NarrowState::F16(_) => NarrowState::F16(zeroed(device, layout).await?),
                    NarrowState::Bf16(_) => NarrowState::Bf16(zeroed(device, layout).await?),
                    NarrowState::NvFp4(_) => NarrowState::NvFp4(zeroed(device, layout).await?),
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
        device.drain()?;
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

/// Zeroed caches of `layout`, allocated on the device stream.
async fn zeroed<T: KvStore>(device: &CudaDevice, layout: KvLayout) -> Result<KvState<T>> {
    let len = layout.stored_len(T::ENCODING)?;
    let allocate = async || device.tile().zeroed::<T>(len).await;
    Ok(KvState {
        keys: allocate().await?,
        values: allocate().await?,
        layout,
    })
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
    /// Demote a device snapshot into host RAM. When `self.pages` is set, the caller supplies the
    /// gathered `published_kv` from the owning slot pool; otherwise `Ok(None)` opts out cleanly.
    ///
    /// # Errors
    /// Propagates device-to-host readback failures.
    pub(super) fn to_host(
        &self,
        device: &CudaDevice,
        published_kv: Option<&SharedPagedKv>,
    ) -> Result<Option<HostProgramSnapshot>> {
        let (narrow_source, published_sparse) = if self.pages {
            let Some((kv, sparse)) = published_kv else {
                return Ok(None);
            };
            (kv, Some(sparse))
        } else {
            (&self.fp8, None)
        };
        let runtime = device.runtime();
        let mut states = BTreeMap::new();
        let mut extra_sparse_bytes = 0_u64;
        for (id, tensors) in &self.states {
            let mut host_tensors = Vec::with_capacity(tensors.len() + 1);
            for tensor in tensors {
                let host = match tensor {
                    StateTensor::F32(shaped) => HostStateTensor::F32 {
                        data: runtime.read(shaped.memory())?,
                        dims: shaped.dims().to_vec(),
                    },
                    StateTensor::Bf16(shaped) => HostStateTensor::Bf16 {
                        data: runtime.read(shaped.memory())?,
                        dims: shaped.dims().to_vec(),
                    },
                };
                host_tensors.push(host);
            }
            if let Some(pool) = published_sparse.and_then(|map| map.get(id)) {
                extra_sparse_bytes = extra_sparse_bytes.saturating_add(pool.bytes());
                let shaped = pool.bf16()?;
                host_tensors.push(HostStateTensor::Bf16 {
                    data: runtime.read(shaped.memory())?,
                    dims: shaped.dims().to_vec(),
                });
            }
            states.insert(*id, host_tensors);
        }
        let mut fp8 = BTreeMap::new();
        let mut narrow_bytes = 0_u64;
        for (id, narrow) in narrow_source {
            narrow_bytes = narrow_bytes.saturating_add(narrow.bytes());
            let host = match narrow {
                NarrowState::Fp8(kv) => HostNarrowState::Fp8 {
                    keys: runtime.read(&kv.keys)?,
                    values: runtime.read(&kv.values)?,
                    layout: kv.layout,
                },
                NarrowState::F16(kv) => HostNarrowState::F16 {
                    keys: runtime.read(&kv.keys)?,
                    values: runtime.read(&kv.values)?,
                    layout: kv.layout,
                },
                NarrowState::Bf16(kv) => HostNarrowState::Bf16 {
                    keys: runtime.read(&kv.keys)?,
                    values: runtime.read(&kv.values)?,
                    layout: kv.layout,
                },
                NarrowState::NvFp4(kv) => HostNarrowState::NvFp4 {
                    keys: runtime.read(&kv.keys)?,
                    values: runtime.read(&kv.values)?,
                    layout: kv.layout,
                },
            };
            fp8.insert(*id, host);
        }
        let bytes = if self.pages {
            self.bytes
                .saturating_add(narrow_bytes)
                .saturating_add(extra_sparse_bytes)
        } else {
            self.bytes
        };
        Ok(Some(HostProgramSnapshot {
            states,
            kv: self.kv.clone(),
            sparse: self.sparse.clone(),
            fp8,
            position: self.position,
            bytes,
        }))
    }
}

enum HostStateTensor {
    F32 { data: Vec<f32>, dims: Vec<usize> },
    Bf16 { data: Vec<bf16>, dims: Vec<usize> },
}

enum HostNarrowState {
    Fp8 {
        keys: Vec<f8e4m3fn>,
        values: Vec<f8e4m3fn>,
        layout: KvLayout,
    },
    F16 {
        keys: Vec<f16>,
        values: Vec<f16>,
        layout: KvLayout,
    },
    Bf16 {
        keys: Vec<bf16>,
        values: Vec<bf16>,
        layout: KvLayout,
    },
    NvFp4 {
        keys: Vec<u8>,
        values: Vec<u8>,
        layout: KvLayout,
    },
}

/// Host-resident mirror of a self-contained [`ProgramSnapshot`] for tiered cold prefix storage.
pub struct HostProgramSnapshot {
    states: BTreeMap<TensorId, Vec<HostStateTensor>>,
    kv: BTreeSet<TensorId>,
    sparse: BTreeMap<TensorId, usize>,
    fp8: BTreeMap<TensorId, HostNarrowState>,
    position: usize,
    pub bytes: u64,
}

impl HostProgramSnapshot {
    /// Promote this host-resident snapshot back into device memory.
    ///
    /// # Errors
    /// Propagates device allocation or host-to-device upload failures.
    pub(super) fn to_device(&self, device: &CudaDevice) -> Result<ProgramSnapshot> {
        let runtime = device.runtime();
        let mut states = BTreeMap::new();
        for (id, tensors) in &self.states {
            let mut dev_tensors = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                let dev = match tensor {
                    HostStateTensor::F32 { data, dims } => {
                        Shaped::new(runtime.upload(data.clone())?, dims.clone())?.into()
                    }
                    HostStateTensor::Bf16 { data, dims } => {
                        StateTensor::Bf16(Shaped::new(runtime.upload(data.clone())?, dims.clone())?)
                    }
                };
                dev_tensors.push(dev);
            }
            states.insert(*id, dev_tensors);
        }
        let mut fp8 = BTreeMap::new();
        for (id, narrow) in &self.fp8 {
            let dev = match narrow {
                HostNarrowState::Fp8 {
                    keys,
                    values,
                    layout,
                } => NarrowState::Fp8(KvState {
                    keys: runtime.upload(keys.clone())?,
                    values: runtime.upload(values.clone())?,
                    layout: *layout,
                }),
                HostNarrowState::F16 {
                    keys,
                    values,
                    layout,
                } => NarrowState::F16(KvState {
                    keys: runtime.upload(keys.clone())?,
                    values: runtime.upload(values.clone())?,
                    layout: *layout,
                }),
                HostNarrowState::Bf16 {
                    keys,
                    values,
                    layout,
                } => NarrowState::Bf16(KvState {
                    keys: runtime.upload(keys.clone())?,
                    values: runtime.upload(values.clone())?,
                    layout: *layout,
                }),
                HostNarrowState::NvFp4 {
                    keys,
                    values,
                    layout,
                } => NarrowState::NvFp4(KvState {
                    keys: runtime.upload(keys.clone())?,
                    values: runtime.upload(values.clone())?,
                    layout: *layout,
                }),
            };
            fp8.insert(*id, dev);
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
    pub(super) fn to_host(&self, device: &CudaDevice) -> Result<Option<HostDraftSnapshot>> {
        let Some(program) = self.program.to_host(device, None)? else {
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
