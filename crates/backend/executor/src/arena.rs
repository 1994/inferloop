//! Physical per-sequence state and the shared KV page/prefix ledger owned by an executor.
use super::io::IdleBufferIo;
use super::sequence::{CachedPrefix, PendingPrefix, SequenceState};
use infer_core::{Error, ErrorCode, Result, SessionId, StateId, TensorId};
use infer_gpu_api::{BufferCopy, CopyRun, Device, DeviceBuffer, FenceStatus};
use infer_ir::{
    DataflowGraph, ExecutionTask, KvCacheInspection, ModelOutput, OutputReadout, PageGrowth,
    StateKind, StateMemory, StateRecipe, StateRegionKind, TensorSpec, TensorStorage,
};
use infer_state::blocks::BlockLease;
use infer_state::cache::EvictionPolicy;
use infer_state::kv::{KvCacheConfig, KvPages};
use std::collections::BTreeMap;
use std::iter::once;
use std::mem::take;

/// Default cap on an automatically sized KV pool.
const MAX_AUTO_KV_BLOCKS: u64 = 1024;
/// Stored bytes per F32 element.
const F32_BYTES: usize = size_of::<f32>();

/// Device and model facts the arena needs for allocation and quoted state sizes.
#[derive(Clone)]
pub struct StateArenaConfig {
    pub block_size: usize,
    pub memory_bytes: u64,
    pub prefix_cache_bytes: u64,
    pub probe_bytes: u64,
    pub max_prefixes: usize,
    pub namespace: Vec<u8>,
    pub embedding_width: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub has_lm_head: bool,
    pub mixer_count: usize,
    pub kv_element_bytes: usize,
    pub kv_cache_blocks: Option<usize>,
}

/// The physical KV buffers and block geometry allocated for a pool.
pub struct KvAllocation<B: DeviceBuffer> {
    pub blocks: usize,
    pub buffers: BTreeMap<TensorId, B>,
    pub widths: BTreeMap<TensorId, usize>,
    pub block_bytes: u64,
}

/// Allocate the KV pool described by `config`, reserving `private_reserve` for private state
/// when choosing an automatic block count.
/// # Errors
/// Rejects invalid graph shapes, an over-budget pool or device allocation failure.
pub fn allocate_kv<D: Device>(
    device: &D,
    graph: &DataflowGraph,
    config: &StateArenaConfig,
    fixed: u64,
    private_reserve: u64,
) -> Result<KvAllocation<D::Buffer>> {
    let element_bytes =
        u64::try_from(config.kv_element_bytes).map_err(|_| Error::invalid("KV element width"))?;
    let block = u64::try_from(config.block_size).map_err(|_| Error::invalid("KV block size"))?;
    let mut block_bytes = 0_u64;
    let mut widths = BTreeMap::new();
    for spec in &graph.tensors {
        if !matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            }
        ) {
            continue;
        }
        let width = *spec
            .shape
            .get(1)
            .ok_or_else(|| Error::invalid("KV shape"))?;
        widths.insert(spec.id, width);
        let width = u64::try_from(width).map_err(|_| Error::invalid("KV shape"))?;
        let bytes = block
            .checked_mul(width)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_mul(element_bytes))
            .ok_or_else(|| Error::invalid("KV block shape overflow"))?;
        block_bytes = block_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("KV block bytes overflow"))?;
    }
    if block_bytes == 0 {
        return Ok(KvAllocation {
            blocks: 0,
            buffers: BTreeMap::new(),
            widths,
            block_bytes: 0,
        });
    }
    let remaining = config
        .memory_bytes
        .saturating_sub(fixed)
        .saturating_sub(config.probe_bytes);
    let max_blocks = remaining.checked_div(block_bytes).unwrap_or(0);
    let automatic = remaining
        .saturating_sub(private_reserve)
        .checked_div(block_bytes)
        .unwrap_or(0);
    let blocks = config
        .kv_cache_blocks
        .unwrap_or_else(|| automatic.min(MAX_AUTO_KV_BLOCKS) as usize);
    if blocks as u64 > max_blocks || blocks >= u32::MAX as usize {
        return Err(Error::new(
            ErrorCode::Capacity,
            "KV pool exceeds device budget",
        ));
    }
    let mut buffers = BTreeMap::new();
    for spec in &graph.tensors {
        if !matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            }
        ) {
            continue;
        }
        let width = *spec
            .shape
            .get(1)
            .ok_or_else(|| Error::invalid("KV shape"))?;
        let elements = blocks
            .checked_mul(config.block_size)
            .and_then(|n| n.checked_mul(width))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::invalid("KV pool shape overflow"))?;
        u32::try_from(elements).map_err(|_| Error::unsupported("device shape exceeds u32 ABI"))?;
        if blocks > 0 {
            let bytes = elements
                .checked_mul(config.kv_element_bytes)
                .ok_or_else(|| Error::invalid("KV pool size overflow"))?;
            buffers.insert(
                spec.id,
                device.allocate(
                    u64::try_from(bytes.max(F32_BYTES))
                        .map_err(|_| Error::invalid("KV pool size overflow"))?,
                )?,
            );
        }
    }
    Ok(KvAllocation {
        blocks,
        buffers,
        widths,
        block_bytes,
    })
}

/// Exact byte accounting and ownership for the KV pages and per-sequence state.
pub struct StateArena<D: Device> {
    sequences: BTreeMap<StateId, SequenceState<D::Buffer>>,
    kv: KvPages<CachedPrefix<D::Buffer>>,
    kv_buffers: BTreeMap<TensorId, D::Buffer>,
    kv_widths: BTreeMap<TensorId, usize>,
    kv_block_bytes: u64,
    config: StateArenaConfig,
    recipe: StateRecipe,
    inflight_pins: Vec<BlockLease>,
    prefix_hits: u64,
    transfers: Vec<D::Fence>,
}

/// A list of source/destination buffer pairs with the byte range copied between them.
type CopyPlan<'a, B> = Vec<(&'a B, &'a B, CopyRun)>;

/// A rollback record for an encoding batch whose page table may have grown.
pub struct EncodingUndo {
    pages: Vec<(StateId, Vec<BlockLease>)>,
    pinned_tails: Vec<BlockLease>,
}

impl<D: Device> StateArena<D> {
    /// Build an arena from an already allocated KV pool.
    /// # Errors
    /// Rejects a page-size or metadata mismatch.
    pub fn new(
        recipe: StateRecipe,
        config: StateArenaConfig,
        allocation: KvAllocation<D::Buffer>,
    ) -> Result<Self> {
        if recipe.block_size != config.block_size {
            return Err(Error::invalid("state recipe block size mismatch"));
        }
        let kv = KvPages::new(KvCacheConfig {
            namespace: config.namespace.clone(),
            block_size: config.block_size,
            blocks: allocation.blocks,
            bytes_per_block: allocation.block_bytes,
            prefix_bytes: config.prefix_cache_bytes,
            max_prefixes: config.max_prefixes,
        })?
        .with_eviction_policy(EvictionPolicy::ReuseAware);
        Ok(Self {
            sequences: BTreeMap::new(),
            kv,
            kv_buffers: allocation.buffers,
            kv_widths: allocation.widths,
            kv_block_bytes: allocation.block_bytes,
            config,
            recipe,
            inflight_pins: Vec::new(),
            prefix_hits: 0,
            transfers: Vec::new(),
        })
    }

    #[must_use]
    pub const fn config(&self) -> &StateArenaConfig {
        &self.config
    }

    #[must_use]
    pub const fn state_recipe(&self) -> &StateRecipe {
        &self.recipe
    }

    #[must_use]
    pub const fn kv_block_bytes(&self) -> u64 {
        self.kv_block_bytes
    }

    #[must_use]
    pub const fn kv_element_bytes(&self) -> usize {
        self.config.kv_element_bytes
    }

    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.config.block_size
    }

    #[must_use]
    pub const fn prefix_cache_bytes(&self) -> u64 {
        self.config.prefix_cache_bytes
    }

    #[must_use]
    pub const fn sequences(&self) -> &BTreeMap<StateId, SequenceState<D::Buffer>> {
        &self.sequences
    }

    #[must_use]
    pub fn sequence(&self, id: StateId) -> Option<&SequenceState<D::Buffer>> {
        self.sequences.get(&id)
    }

    #[must_use]
    pub fn sequence_mut(&mut self, id: StateId) -> Option<&mut SequenceState<D::Buffer>> {
        self.sequences.get_mut(&id)
    }

    /// Install a newly allocated sequence under an unused state identity.
    /// # Errors
    /// Rejects a duplicate state identity.
    pub fn insert_sequence(
        &mut self,
        id: StateId,
        sequence: SequenceState<D::Buffer>,
    ) -> Result<()> {
        if self.sequences.contains_key(&id) {
            return Err(Error::new(
                ErrorCode::Conflict,
                "state identity already exists",
            ));
        }
        self.sequences.insert(id, sequence);
        Ok(())
    }

    /// Remove a sequence and release every KV page lease it owns.
    /// # Errors
    /// Returns a lease error if the page table was inconsistent.
    pub fn release_sequence(&mut self, id: StateId) -> Result<()> {
        let sequence = self
            .sequences
            .remove(&id)
            .ok_or_else(|| Error::invalid("unknown state"))?;
        self.kv.release(&sequence.blocks)?;
        Ok(())
    }

    #[must_use]
    pub fn inflight_pins(&self) -> &[BlockLease] {
        &self.inflight_pins
    }

    #[must_use]
    pub const fn prefix_hits(&self) -> u64 {
        self.prefix_hits
    }

    pub const fn set_prefix_hits(&mut self, hits: u64) {
        self.prefix_hits = hits;
    }

    pub const fn set_probe_bytes(&mut self, bytes: u64) {
        self.config.probe_bytes = bytes;
    }

    #[must_use]
    pub fn has_kv(&self) -> bool {
        !self.kv_buffers.is_empty()
    }

    #[must_use]
    pub const fn kv_capacity(&self) -> usize {
        self.kv.capacity()
    }

    #[must_use]
    pub fn kv_free_blocks(&self) -> usize {
        self.kv.free_blocks()
    }

    #[must_use]
    pub fn kv_buffer(&self, id: TensorId) -> Option<&D::Buffer> {
        self.kv_buffers.get(&id)
    }

    #[must_use]
    pub fn kv_prefix_count(&self) -> usize {
        self.kv.prefix_count()
    }

    #[must_use]
    pub const fn kv_prefix_bytes(&self) -> u64 {
        self.kv.prefix_bytes()
    }

    pub fn push_transfer(&mut self, fence: D::Fence) {
        self.transfers.push(fence);
    }

    pub fn clear_transfers(&mut self) {
        self.transfers.clear();
    }

    #[must_use]
    pub const fn has_transfers(&self) -> bool {
        !self.transfers.is_empty()
    }

    /// Whether any standalone transfer is still pending, advancing each fence once.
    /// # Errors
    /// Propagates a failed transfer.
    pub fn transfers_pending(&self, device: &D) -> Result<bool> {
        let mut pending = false;
        for fence in &self.transfers {
            if device.poll(fence)? == FenceStatus::Pending {
                pending = true;
            }
        }
        Ok(pending)
    }

    /// Allocate page leases for a checkpoint restore.
    /// # Errors
    /// Rejects an exhausted pool or lease overflow.
    pub fn allocate_kv_blocks(&mut self, count: usize) -> Result<Vec<BlockLease>> {
        self.kv.allocate(count)
    }

    /// Retain a page lease already present in a restored snapshot.
    /// # Errors
    /// Returns a lease error for a stale or foreign page.
    pub fn retain_kv_blocks(&mut self, leases: &[BlockLease]) -> Result<()> {
        self.kv.retain(leases)
    }

    /// Return the active reference count for one page lease.
    /// # Errors
    /// Returns a lease error for a stale or foreign page.
    pub fn kv_references(&self, lease: BlockLease) -> Result<usize> {
        self.kv.references(lease)
    }

    /// Release page leases during prefix supersession.
    /// # Errors
    /// Returns a lease error for a stale or duplicate page.
    pub fn release_kv_blocks(&mut self, leases: &[BlockLease]) -> Result<()> {
        self.kv.release(leases)
    }

    /// Verify every active or pinned table belongs to this pool.
    /// # Errors
    /// Returns a lease error for a duplicate, stale or foreign page.
    pub fn check_kv_owners(&self) -> Result<()> {
        self.kv.check_owners(
            self.sequences
                .values()
                .map(|s| s.blocks.as_slice())
                .chain(once(self.inflight_pins.as_slice())),
        )
    }

    #[must_use]
    pub fn kv_inspection(&self) -> KvCacheInspection {
        self.kv.inspect_with_pins(
            self.sequences.values().map(|s| s.blocks.as_slice()),
            &self.inflight_pins,
        )
    }

    /// Reclaim at most `count` unpinned prefix pages before a batch grows.
    /// # Errors
    /// Propagates eviction failures.
    pub fn reclaim(&mut self, count: usize) -> Result<()> {
        if self.kv_buffers.is_empty() {
            return Ok(());
        }
        self.kv.reclaim(count)
    }

    /// The page growth this sequence needs for its next batch.
    /// # Errors
    /// Rejects a missing sequence or an invalid page table.
    pub fn page_growth(&self, state: StateId) -> Result<PageGrowth> {
        let sequence = self
            .sequence(state)
            .ok_or_else(|| Error::invalid("unknown KV sequence"))?;
        self.kv.page_growth(&sequence.blocks, sequence.tokens.len())
    }

    /// # Errors
    /// Rejects an invalid state shape or arithmetic overflow.
    pub fn state_elements(spec: &TensorSpec, capacity: usize) -> Result<usize> {
        let elements = match &spec.storage {
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            } => capacity
                .checked_mul(spec.shape[1])
                .and_then(|n| n.checked_mul(2)),
            TensorStorage::State {
                kind: StateKind::Conv,
                ..
            } => spec.shape[0].checked_mul(spec.shape[1] - 1),
            TensorStorage::State {
                kind: StateKind::LinearAttention,
                ..
            } => Some(spec.elements()?),
            TensorStorage::State {
                kind: StateKind::SparseIndex,
                ..
            } => Some(1),
            _ => return Err(Error::unsupported("state provider required")),
        };
        elements.ok_or_else(|| Error::invalid("state shape overflow"))
    }

    /// Hidden-row elements retained for `tokens` under `readout`.
    /// # Errors
    /// Rejects an overflow of the hidden shape.
    pub fn hidden_elements(&self, tokens: usize, readout: OutputReadout) -> Result<usize> {
        tokens
            .min(if readout == OutputReadout::Full {
                tokens
            } else {
                1
            })
            .checked_mul(self.config.embedding_width)
            .ok_or_else(|| Error::invalid("hidden shape overflow"))
    }

    /// # Errors
    /// Rejects capacities outside the compiled state recipe.
    pub fn state_bytes(&self, capacity: usize, readout: OutputReadout) -> Result<u64> {
        Ok(self.recipe.layout(capacity, readout)?.private_bytes)
    }
}

impl<D: IdleBufferIo> StateArena<D> {
    fn zero_f32(device: &D, elements: usize) -> Result<D::Buffer> {
        let bytes = elements
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("state buffer shape overflow"))?;
        device.allocate(
            u64::try_from(bytes.max(F32_BYTES))
                .map_err(|_| Error::invalid("state buffer size overflow"))?,
        )
    }

    /// Allocate one sequence's private state from the compiled recipe.
    /// # Errors
    /// Rejects an invalid capacity/readout layout or a device allocation failure.
    pub fn empty(
        &self,
        device: &D,
        capacity: usize,
        readout: OutputReadout,
    ) -> Result<SequenceState<D::Buffer>> {
        let mut tensors = BTreeMap::new();
        let layout = self.recipe.layout(capacity, readout)?;
        self.recipe.visit(capacity, readout, |region| {
            if region.region.memory == StateMemory::DevicePrivate
                && let StateRegionKind::Tensor { tensor, .. } = region.region.kind
            {
                tensors.insert(tensor, device.allocate(region.bytes)?);
            }
            Ok(())
        })?;
        let table_mirror = vec![u32::MAX; layout.max_pages];
        let logits_width = if self.config.has_lm_head {
            self.config.vocab_size
        } else {
            0
        };
        let rows = match readout {
            OutputReadout::Full => capacity,
            OutputReadout::Pooled(_) => 1,
            OutputReadout::Logits | OutputReadout::None => 0,
        };
        let page_table = Self::zero_f32(device, layout.max_pages)?;
        device.write_u32_idle(&page_table, 0, &table_mirror)?;
        Ok(SequenceState {
            readback: Some(ModelOutput {
                next_token: None,
                logits: Vec::with_capacity(logits_width),
                hidden: (0..rows)
                    .map(|_| vec![0.0; self.config.embedding_width])
                    .collect(),
                tokens: Vec::new(),
                audio_pcm24k: Vec::new(),
            }),
            hidden_spares: Vec::with_capacity(rows),
            readout,
            session: None,
            capacity,
            reserved_bytes: layout.private_bytes,
            tokens: Vec::with_capacity(capacity),
            tensors,
            hidden: Self::zero_f32(device, self.hidden_elements(capacity, readout)?)?,
            logits: Self::zero_f32(device, logits_width)?,
            probes: if self.config.probe_bytes > 0 {
                Some(Self::zero_f32(
                    device,
                    capacity
                        .checked_mul(self.config.hidden_size)
                        .and_then(|n| n.checked_mul(self.config.mixer_count))
                        .ok_or_else(|| Error::invalid("probe state shape overflow"))?,
                )?)
            } else {
                None
            },
            blocks: Vec::with_capacity(capacity.div_ceil(self.config.block_size)),
            page_table,
            token_buffer: Self::zero_f32(device, capacity)?,
            table_mirror,
            pending_prefix: None,
            speculation: None,
        })
    }

    /// Rewrite one sequence's page table from its committed leases.
    /// # Errors
    /// Rejects a missing sequence or an idle write failure.
    pub fn update_table(&mut self, device: &D, id: StateId) -> Result<()> {
        let sequence = self
            .sequence_mut(id)
            .ok_or_else(|| Error::invalid("unknown page table"))?;
        Self::write_table(device, sequence)
    }

    fn write_table(device: &D, sequence: &mut SequenceState<D::Buffer>) -> Result<()> {
        sequence.table_mirror.fill(u32::MAX);
        for (at, lease) in sequence.blocks.iter().enumerate() {
            sequence.table_mirror[at] = lease.index;
        }
        device.write_u32_idle(&sequence.page_table, 0, &sequence.table_mirror)
    }

    /// Extend a sequence's paged KV table and emit copy-on-write blits on `emit`.
    /// # Errors
    /// Rejects a missing sequence, lease errors, overflow or an emit failure.
    pub fn grow_pages<F>(&mut self, device: &D, id: StateId, end: usize, mut emit: F) -> Result<()>
    where
        F: FnMut(&D::Buffer, &D::Buffer, CopyRun) -> Result<()>,
    {
        if self.kv_buffers.is_empty() {
            return Ok(());
        }
        let (copy, capacity) = {
            let sequence = self
                .sequences
                .get_mut(&id)
                .ok_or_else(|| Error::invariant("sequence disappeared"))?;
            let copy = self
                .kv
                .prepare_append(&mut sequence.blocks, sequence.tokens.len(), end)?;
            (copy, self.kv.capacity())
        };
        if let Some(copy) = copy {
            for (tensor, buffer) in &self.kv_buffers {
                let width = *self
                    .kv_widths
                    .get(tensor)
                    .ok_or_else(|| Error::invariant("KV pool width missing"))?;
                let n = self.config.block_size * width;
                let bytes = n
                    .checked_mul(self.config.kv_element_bytes)
                    .ok_or_else(|| Error::invalid("KV page copy overflow"))?;
                let run = |source: usize, destination: usize| {
                    let source = source
                        .checked_mul(self.config.kv_element_bytes)
                        .ok_or_else(|| Error::invalid("KV page copy overflow"));
                    let destination = destination
                        .checked_mul(self.config.kv_element_bytes)
                        .ok_or_else(|| Error::invalid("KV page copy overflow"));
                    Ok(CopyRun {
                        source_offset: u64::try_from(source?)
                            .map_err(|_| Error::invalid("KV page copy overflow"))?,
                        destination_offset: u64::try_from(destination?)
                            .map_err(|_| Error::invalid("KV page copy overflow"))?,
                        bytes: u64::try_from(bytes)
                            .map_err(|_| Error::invalid("KV page copy overflow"))?,
                    })
                };
                for base in [0, capacity * n] {
                    let run = run(
                        base + copy.source.index as usize * n,
                        base + copy.destination.index as usize * n,
                    )?;
                    emit(buffer, buffer, run)?;
                }
            }
        }
        self.update_table(device, id)
    }

    /// Fork a completed sequence; full pages stay shared and private buffers are copied.
    /// # Errors
    /// Rejects a missing source, an occupied target, a shorter capacity, a copy failure or a
    /// lease error.
    pub fn fork_sequence(
        &mut self,
        device: &D,
        source: StateId,
        target: StateId,
        capacity: usize,
    ) -> Result<()> {
        if self.sequences.contains_key(&target) {
            return Err(Error::new(
                ErrorCode::Conflict,
                "fork requires completed source and unused target",
            ));
        }
        let (readout, source_tokens, source_blocks) = {
            let original = self
                .sequence(source)
                .ok_or_else(|| Error::invalid("fork source missing"))?;
            if original.tokens.len() > capacity {
                return Err(Error::invalid("fork capacity shorter than source"));
            }
            (
                original.readout,
                original.tokens.clone(),
                original.blocks.clone(),
            )
        };
        let mut child = self.empty(device, capacity, readout)?;
        child.tokens.clone_from(&source_tokens);
        child.blocks = self.kv.fork_pages(&source_blocks)?;
        if let Err(error) = Self::write_table(device, &mut child) {
            let _ = self.kv.release(&child.blocks);
            return Err(error);
        }
        let result = (|| -> Result<()> {
            let copies = {
                let original = self
                    .sequence(source)
                    .ok_or_else(|| Error::invalid("fork source missing"))?;
                self.fork_copies(original, &child)?
            };
            if !copies.is_empty() {
                let runs: Vec<[CopyRun; 1]> = copies.iter().map(|(_, _, run)| [*run]).collect();
                let batch: Vec<BufferCopy<'_, D::Buffer>> = copies
                    .iter()
                    .zip(&runs)
                    .map(|((source, destination, _), runs)| BufferCopy {
                        source: *source,
                        destination: *destination,
                        runs,
                    })
                    .collect();
                let fence = device.copy(&batch, None)?;
                self.transfers.push(fence);
            }
            Ok(())
        })();
        if let Err(error) = result {
            let _ = self.kv.release(&child.blocks);
            return Err(error);
        }
        self.sequences.insert(target, child);
        Ok(())
    }

    fn fork_copies<'a>(
        &self,
        original: &'a SequenceState<D::Buffer>,
        child: &'a SequenceState<D::Buffer>,
    ) -> Result<CopyPlan<'a, D::Buffer>> {
        let mut copies = Vec::new();
        let tensors = original
            .pending_prefix
            .as_ref()
            .map_or(&original.tensors, |cache| &cache.tensors);
        for (id, buffer) in tensors {
            let destination = child
                .tensors
                .get(id)
                .ok_or_else(|| Error::invalid("fork tensor binding missing"))?;
            copies.push((
                buffer,
                destination,
                CopyRun {
                    source_offset: 0,
                    destination_offset: 0,
                    bytes: buffer.byte_len(),
                },
            ));
        }
        let hidden = original
            .pending_prefix
            .as_ref()
            .map_or(&original.hidden, |cache| &cache.hidden);
        let logits = original
            .pending_prefix
            .as_ref()
            .map_or(&original.logits, |cache| &cache.logits);
        let source_readout = original
            .pending_prefix
            .as_ref()
            .map_or(original.readout, |cache| cache.readout);
        let hidden_offset =
            if source_readout == OutputReadout::Full && child.readout != OutputReadout::Full {
                original
                    .tokens
                    .len()
                    .saturating_sub(1)
                    .checked_mul(self.config.embedding_width)
                    .ok_or_else(|| Error::invalid("fork hidden offset overflow"))?
            } else {
                0
            };
        let hidden_count = self.hidden_elements(original.tokens.len(), child.readout)?;
        if hidden_count > 0 {
            copies.push((
                hidden,
                &child.hidden,
                CopyRun {
                    source_offset: u64::try_from(hidden_offset)
                        .ok()
                        .and_then(|n| n.checked_mul(F32_BYTES as u64))
                        .ok_or_else(|| Error::invalid("fork hidden offset overflow"))?,
                    destination_offset: 0,
                    bytes: u64::try_from(hidden_count)
                        .ok()
                        .and_then(|n| n.checked_mul(F32_BYTES as u64))
                        .ok_or_else(|| Error::invalid("fork hidden size overflow"))?,
                },
            ));
        }
        if !original.tokens.is_empty() && self.config.has_lm_head {
            copies.push((
                logits,
                &child.logits,
                CopyRun {
                    source_offset: 0,
                    destination_offset: 0,
                    bytes: u64::try_from(
                        self.config
                            .vocab_size
                            .checked_mul(F32_BYTES)
                            .ok_or_else(|| Error::invalid("fork logits size overflow"))?,
                    )
                    .map_err(|_| Error::invalid("fork logits size overflow"))?,
                },
            ));
        }
        Ok(copies)
    }

    /// Reset a sequence's state in place, keeping its allocations.
    /// # Errors
    /// Rejects a missing sequence, lease error or idle clear failure.
    pub fn reset(&mut self, device: &D, id: StateId) -> Result<()> {
        let sequence = self
            .sequences
            .get_mut(&id)
            .ok_or_else(|| Error::invalid("unknown state"))?;
        self.kv.release(&sequence.blocks)?;
        sequence.blocks.clear();
        sequence.tokens.clear();
        sequence.pending_prefix = None;
        if let Some(spec) = sequence.speculation.as_mut() {
            spec.reset();
        }
        sequence.table_mirror.fill(u32::MAX);
        device.write_u32_idle(&sequence.page_table, 0, &sequence.table_mirror)?;
        for buffer in sequence
            .tensors
            .values()
            .chain([&sequence.hidden, &sequence.logits, &sequence.token_buffer])
            .chain(sequence.probes.iter())
        {
            device.clear_idle(buffer)?;
        }
        Ok(())
    }

    /// Truncate a sequence's committed token history and release any KV pages past `committed_len`.
    ///
    /// # Errors
    /// Rejects a missing sequence, lease error, or page-table update failure.
    pub fn truncate_sequence_kv(
        &mut self,
        device: &D,
        id: StateId,
        committed_len: usize,
    ) -> Result<()> {
        let block_size = self.config.block_size;
        let needed_blocks = committed_len.div_ceil(block_size);
        let excess = {
            let sequence = self
                .sequences
                .get_mut(&id)
                .ok_or_else(|| Error::invalid("unknown state"))?;
            sequence.tokens.truncate(committed_len);
            if sequence.blocks.len() > needed_blocks {
                sequence.blocks.drain(needed_blocks..).collect()
            } else {
                Vec::new()
            }
        };
        if !excess.is_empty() {
            self.kv.release(&excess)?;
            self.update_table(device, id)?;
        }
        Ok(())
    }

    /// Attach the longest compatible cached prefix to a sequence.
    /// # Errors
    /// Rejects a missing sequence, prefix error, lease error or table update failure.
    pub fn reuse_prefix(
        &mut self,
        device: &D,
        id: StateId,
        tokens: &[u32],
        maximum: usize,
    ) -> Result<usize> {
        let Some(sequence) = self.sequence(id) else {
            return Ok(0);
        };
        let current_len = sequence.tokens.len();
        if current_len > 0 && sequence.pending_prefix.is_none() {
            return Ok(0);
        }
        let readout = sequence.readout;
        let Some(cached) = self.kv.attach_prefix_where(tokens, maximum, |cache| {
            cache.tokens.len() > current_len
                && (readout != OutputReadout::Full || cache.readout == OutputReadout::Full)
        })?
        else {
            return Ok(0);
        };
        let old_blocks = self
            .sequence_mut(id)
            .map(|s| take(&mut s.blocks))
            .unwrap_or_default();
        if !old_blocks.is_empty() {
            self.kv.release(&old_blocks)?;
        }
        let sequence = self
            .sequence_mut(id)
            .ok_or_else(|| Error::invariant("sequence disappeared"))?;
        sequence.tokens.clone_from(&cached.tokens);
        sequence.blocks.clone_from(&cached.blocks);
        sequence.pending_prefix = Some(cached);
        if let Some(spec) = sequence.speculation.as_mut() {
            spec.reset();
        }
        self.update_table(device, id)?;
        self.prefix_hits = self.prefix_hits.saturating_add(1);
        Ok(self.sequence(id).map_or(0, |s| s.tokens.len()))
    }

    /// Emit the same-command-buffer copies that materialize a pending prefix into the sequence.
    /// # Errors
    /// Rejects missing snapshot buffers or an emit failure.
    pub fn encode_pending_prefix<F>(
        &self,
        sequence: &SequenceState<D::Buffer>,
        mut emit: F,
    ) -> Result<()>
    where
        F: FnMut(&D::Buffer, &D::Buffer, CopyRun) -> Result<()>,
    {
        if let Some(cache) = &sequence.pending_prefix {
            for (id, source) in &cache.tensors {
                let destination = sequence
                    .tensors
                    .get(id)
                    .ok_or_else(|| Error::invariant("prefix tensor binding missing"))?;
                emit(
                    source,
                    destination,
                    CopyRun {
                        source_offset: 0,
                        destination_offset: 0,
                        bytes: source.byte_len(),
                    },
                )?;
            }
            let count = self.hidden_elements(cache.tokens.len(), sequence.readout)?;
            let offset = if sequence.readout != OutputReadout::Full
                && cache.readout == OutputReadout::Full
            {
                cache
                    .tokens
                    .len()
                    .saturating_sub(1)
                    .checked_mul(self.config.hidden_size)
                    .ok_or_else(|| Error::invalid("prefix hidden offset overflow"))?
            } else {
                0
            };
            if count > 0 {
                emit(
                    &cache.hidden,
                    &sequence.hidden,
                    CopyRun {
                        source_offset: u64::try_from(offset)
                            .ok()
                            .and_then(|n| n.checked_mul(F32_BYTES as u64))
                            .ok_or_else(|| Error::invalid("prefix hidden offset overflow"))?,
                        destination_offset: 0,
                        bytes: u64::try_from(count)
                            .ok()
                            .and_then(|n| n.checked_mul(F32_BYTES as u64))
                            .ok_or_else(|| Error::invalid("prefix hidden size overflow"))?,
                    },
                )?;
            }
            if self.config.has_lm_head && self.config.vocab_size > 0 {
                emit(
                    &cache.logits,
                    &sequence.logits,
                    CopyRun {
                        source_offset: 0,
                        destination_offset: 0,
                        bytes: u64::try_from(
                            self.config
                                .vocab_size
                                .checked_mul(F32_BYTES)
                                .ok_or_else(|| Error::invalid("prefix logits overflow"))?,
                        )
                        .map_err(|_| Error::invalid("prefix logits overflow"))?,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Snapshot a block-aligned prefix into new buffers and emit its copy.
    /// # Errors
    /// Rejects an invalid configuration, allocation failure, overflow or emit failure.
    pub fn cache_boundary<F>(
        &self,
        device: &D,
        sequence: &SequenceState<D::Buffer>,
        tokens: &[u32],
        remaining_bytes: u64,
        mut emit: F,
    ) -> Result<Option<CachedPrefix<D::Buffer>>>
    where
        F: FnMut(&D::Buffer, &D::Buffer, CopyRun) -> Result<()>,
    {
        if self.config.prefix_cache_bytes == 0
            || !tokens.len().is_multiple_of(self.config.block_size)
            || self.kv.contains_prefix_where(tokens, |cache| {
                sequence.readout != OutputReadout::Full || cache.readout == OutputReadout::Full
            })
        {
            return Ok(None);
        }
        let hidden_elements = self.hidden_elements(tokens.len(), sequence.readout)?;
        let logits_elements = if self.config.has_lm_head {
            self.config.vocab_size
        } else {
            0
        };
        let mut size = hidden_elements
            .checked_add(logits_elements)
            .and_then(|n| n.checked_mul(F32_BYTES))
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| Error::invalid("prefix snapshot overflow"))?;
        for buffer in sequence.tensors.values() {
            size = size
                .checked_add(buffer.byte_len())
                .ok_or_else(|| Error::invalid("prefix snapshot overflow"))?;
        }
        size = size
            .checked_add(self.kv_block_bytes * (tokens.len() / self.config.block_size) as u64)
            .ok_or_else(|| Error::invalid("prefix snapshot overflow"))?;
        if size > remaining_bytes {
            return Ok(None);
        }
        let tensors = sequence
            .tensors
            .iter()
            .map(|(id, source)| {
                let bytes = source.byte_len().max(F32_BYTES as u64);
                let snapshot = device.allocate(bytes)?;
                emit(
                    source,
                    &snapshot,
                    CopyRun {
                        source_offset: 0,
                        destination_offset: 0,
                        bytes: source.byte_len(),
                    },
                )?;
                Ok((*id, snapshot))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let hidden = Self::zero_f32(device, hidden_elements)?;
        let logits = Self::zero_f32(device, logits_elements)?;
        if hidden_elements > 0 {
            emit(
                &sequence.hidden,
                &hidden,
                CopyRun {
                    source_offset: 0,
                    destination_offset: 0,
                    bytes: u64::try_from(hidden_elements)
                        .ok()
                        .and_then(|n| n.checked_mul(F32_BYTES as u64))
                        .ok_or_else(|| Error::invalid("prefix hidden size overflow"))?,
                },
            )?;
        }
        if self.config.has_lm_head && self.config.vocab_size > 0 {
            emit(
                &sequence.logits,
                &logits,
                CopyRun {
                    source_offset: 0,
                    destination_offset: 0,
                    bytes: u64::try_from(
                        self.config
                            .vocab_size
                            .checked_mul(F32_BYTES)
                            .ok_or_else(|| Error::invalid("prefix logits overflow"))?,
                    )
                    .map_err(|_| Error::invalid("prefix logits overflow"))?,
                },
            )?;
        }
        Ok(Some(CachedPrefix {
            readout: sequence.readout,
            tokens: tokens.to_vec(),
            blocks: sequence.blocks[..tokens.len() / self.config.block_size].to_vec(),
            tensors,
            hidden,
            logits,
            bytes: size,
        }))
    }

    /// Publish queued prefix snapshots after the compute fence completed.
    /// # Errors
    /// Returns a cache publication error.
    pub fn publish_pending_prefixes(
        &mut self,
        pending: &mut Vec<PendingPrefix<D::Buffer>>,
    ) -> Result<()> {
        for entry in pending.drain(..) {
            if entry.coalesce_pin {
                self.kv
                    .publish_pinned_prefix_for_session(entry.cached, entry.session)?;
            } else {
                self.kv
                    .publish_prefix_for_session(entry.cached, entry.session)?;
            }
        }
        Ok(())
    }

    /// Pin shared tails before encoding and snapshot each sequence's page table for rollback.
    /// # Errors
    /// Rejects a missing sequence or a lease error.
    pub fn begin_encoding(&mut self, tasks: &[ExecutionTask]) -> Result<EncodingUndo> {
        let mut pages = Vec::with_capacity(tasks.len());
        for task in tasks {
            let sequence = self
                .sequences
                .get(&task.state)
                .ok_or_else(|| Error::invalid("unknown encoding sequence"))?;
            pages.push((task.state, sequence.blocks.clone()));
        }
        let pinned_tails = self.kv.pin_shared_tails(pages.iter().map(|(id, blocks)| {
            let sequence = &self.sequences[id];
            (blocks.as_slice(), sequence.tokens.len())
        }))?;
        Ok(EncodingUndo {
            pages,
            pinned_tails,
        })
    }

    /// Roll back pages grown by a failed encoding batch and restore page tables.
    /// # Errors
    /// Rejects a missing sequence, lease error or table update failure.
    pub fn rollback_encoding(&mut self, device: &D, undo: EncodingUndo) -> Result<()> {
        for (id, old) in undo.pages {
            let sequence = self
                .sequences
                .get_mut(&id)
                .ok_or_else(|| Error::invariant("encoding rollback sequence missing"))?;
            self.kv.rollback_append(&mut sequence.blocks, old)?;
            self.update_table(device, id)?;
        }
        self.kv.release(&undo.pinned_tails)
    }

    /// Retain the shared-tail pins until the submitted command completes.
    /// # Errors
    /// Rejects a second in-flight encoding batch before the first one has completed.
    pub fn finish_encoding(&mut self, undo: EncodingUndo) -> Result<()> {
        if !self.inflight_pins.is_empty() {
            return Err(Error::invariant("encoding pins already held"));
        }
        self.inflight_pins = undo.pinned_tails;
        Ok(())
    }

    /// Release the pins held for the command that just completed.
    /// # Errors
    /// Returns a lease error if the pinned page set was stale.
    pub fn release_encoding_pins(&mut self) -> Result<()> {
        self.kv.release(&self.inflight_pins)?;
        self.inflight_pins.clear();
        Ok(())
    }

    /// Match the longest cached prefix for this sequence, respecting its readout.
    #[must_use]
    pub fn reusable_prefix_for(&self, state: StateId, tokens: &[u32], maximum: usize) -> usize {
        if self.kv_buffers.is_empty() {
            return 0;
        }
        let Some(sequence) = self.sequence(state) else {
            return 0;
        };
        self.kv.matched_tokens_where(tokens, maximum, |cache| {
            sequence.readout != OutputReadout::Full || cache.readout == OutputReadout::Full
        })
    }

    /// Match the longest cached prefix without a sequence-specific readout.
    #[must_use]
    pub fn reusable_prefix(&self, tokens: &[u32], maximum: usize) -> usize {
        if self.kv_buffers.is_empty() {
            return 0;
        }
        self.kv.matched_tokens(tokens, maximum)
    }

    /// Sum the recurrent bytes of all sequences for inspection.
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self.sequences.values().map(|s| s.reserved_bytes).sum()
    }

    /// The sequence's active tokens as a session anchor.
    pub fn set_session(&mut self, id: StateId, session: Option<SessionId>) {
        if let Some(sequence) = self.sequence_mut(id) {
            sequence.session = session;
        }
    }
}
