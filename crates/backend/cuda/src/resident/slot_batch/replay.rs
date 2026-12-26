//! `ReplaySSM` record rings for pooled gated-delta verification.
//!
//! The snapshot-free verification reads each slot's state once and leaves it untouched; the
//! commit then had to replay the accepted prefix and rewrite the whole state. With a ring, the
//! verify kernel also logs every lane's corrected write `u`, normalized key and decay, so a commit
//! only advances a host cursor. The next verification rebuilds the live state from the checkpoint
//! and the committed records in registers, and folds them back into the checkpoint once the ring
//! would no longer hold another round. See `docs/architecture/speculation.md`.
use super::recurrent::ValueDevice;
use super::recurrent::fused_block;
use super::recurrent::value_split;
use crate::buffers::buffer;
use crate::constants::{MAX_VERIFICATION_WIDTH, METADATA_FIELDS};
use crate::device::{CudaDevice, PinnedUpload, device_error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::recurrent_parameters::covers;
use crate::resident::states::States;

use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, Kernels, PoolDeltaBf16Buffers, PoolDeltaBuffers, PoolDeltaPlan,
    REPLAY_CURSOR_FIELDS, Recording, ReplayBuffers,
};
use infer_ir::{TensorNode, TensorOp};
use std::collections::BTreeMap;

/// Verification rounds a slot keeps as committed records before folding them into its
/// checkpoint. Each round reads the checkpoint once; folding writes it back. With rounds of
/// `w` lanes and `c` accepted tokens, a window of `R * w` records folds about every
/// `(R - 1) * w / c + 1` rounds while rebuilding at most `R * w` records, each about
/// `1 / (2 * dim)` of the state. Two rounds already fold less often than every other round
/// at typical acceptance, while the rebuild stays a few percent of the state read.
const COMMITTED_ROUNDS: usize = 2;

/// Per-slot ring geometry: `committed` record positions plus one uncommitted round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::resident) struct ReplayWindow {
    committed: usize,
    capacity: usize,
}

impl ReplayWindow {
    /// The window for verification rounds of `verify` lanes.
    /// # Errors
    /// Rejects an empty round and overflowing geometry.
    pub(in crate::resident) fn for_verify(verify: usize) -> Result<Self> {
        if verify == 0 {
            return Err(Error::invalid("replay window without lanes"));
        }
        let committed = verify
            .checked_mul(COMMITTED_ROUNDS)
            .ok_or_else(|| Error::invalid("replay window overflow"))?;
        let capacity = committed
            .checked_add(verify)
            .ok_or_else(|| Error::invalid("replay window overflow"))?;
        Ok(Self {
            committed,
            capacity,
        })
    }

    /// Record positions each slot's ring holds.
    pub(in crate::resident) const fn capacity(self) -> usize {
        self.capacity
    }
}

/// One slot's committed records: they start at ring position `start` and number `held`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::resident) struct ReplayCursor {
    start: usize,
    held: usize,
}

/// Host timeline of every slot's ring; the device reads it only through uploaded cursors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::resident) struct ReplayCursors {
    window: ReplayWindow,
    slots: Vec<ReplayCursor>,
}

impl ReplayCursors {
    pub(in crate::resident) fn new(window: ReplayWindow, slots: usize) -> Self {
        Self {
            window,
            slots: vec![ReplayCursor::default(); slots],
        }
    }

    /// Records `slot` holds beyond its checkpoint.
    pub(in crate::resident) fn held(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |cursor| cursor.held)
    }

    /// Plan a verification round of `lanes` lanes: fill `upload` with every slot's
    /// `(start, held, flush)` and fold the flagged slots' records on the host timeline. A slot
    /// folds when its committed records and the new round would overflow the window.
    /// # Errors
    /// Rejects a round wider than the ring's uncommitted part.
    pub(in crate::resident) fn begin_round(
        &mut self,
        lanes: usize,
        upload: &mut Vec<i32>,
    ) -> Result<()> {
        if lanes > self.window.capacity - self.window.committed {
            return Err(Error::invalid("replay round wider than its ring"));
        }
        let committed = self.window.committed;
        self.plan(upload, |cursor| cursor.held + lanes > committed)
    }

    /// Plan folding every record `slot` holds (all slots with `None`).
    /// # Errors
    /// Rejects a slot past the pool.
    pub(in crate::resident) fn begin_settle(
        &mut self,
        slot: Option<usize>,
        upload: &mut Vec<i32>,
    ) -> Result<()> {
        if slot.is_some_and(|slot| slot >= self.slots.len()) {
            return Err(Error::invalid("replay settle slot"));
        }
        let mut index = 0;
        self.plan(upload, |cursor| {
            let selected = slot.is_none_or(|slot| slot == index);
            index += 1;
            selected && cursor.held > 0
        })
    }

    fn plan(
        &mut self,
        upload: &mut Vec<i32>,
        mut flush: impl FnMut(&ReplayCursor) -> bool,
    ) -> Result<()> {
        upload.clear();
        let capacity = self.window.capacity;
        for cursor in &mut self.slots {
            let folds = flush(cursor);
            upload.extend_from_slice(&[
                i32::try_from(cursor.start).map_err(device_error)?,
                i32::try_from(cursor.held).map_err(device_error)?,
                i32::from(folds),
            ]);
            if folds {
                cursor.start = (cursor.start + cursor.held) % capacity;
                cursor.held = 0;
            }
        }
        Ok(())
    }

    /// Commit `count` lanes of `slot`'s last round as records after its committed ones.
    /// # Errors
    /// Rejects an unknown slot and a commit past the window.
    pub(in crate::resident) fn commit(&mut self, slot: usize, count: usize) -> Result<()> {
        let committed = self.window.committed;
        let cursor = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| Error::invalid("replay commit slot"))?;
        let held = cursor
            .held
            .checked_add(count)
            .filter(|&held| held <= committed)
            .ok_or_else(|| Error::invariant("replay commit beyond its window"))?;
        cursor.held = held;
        Ok(())
    }

    /// Forget `slot`'s records once its checkpoint was overwritten.
    pub(in crate::resident) fn reset(&mut self, slot: usize) {
        if let Some(cursor) = self.slots.get_mut(slot) {
            *cursor = ReplayCursor::default();
        }
    }

    /// Adopt `source`'s cursors for the slots both cover.
    pub(in crate::resident) fn sync_from(&mut self, source: &Self) {
        let slots = self.slots.len().min(source.slots.len());
        self.slots[..slots].copy_from_slice(&source.slots[..slots]);
    }
}

/// Device ring of one delta node.
#[derive(Clone)]
struct Ring {
    u: Allocation<f32>,
    k: Allocation<f32>,
    g: Allocation<f32>,
}

/// Device rings and cursors of one graph: a narrower graph views the low slots of the pool's.
pub(in crate::resident) struct ReplayRings {
    rings: BTreeMap<usize, Ring>,
    cursors: Allocation<i32>,
    window: ReplayWindow,
    slots: usize,
}

/// Ring element counts of one delta node per slot.
#[derive(Clone, Copy)]
struct RingElements {
    u: usize,
    k: usize,
    g: usize,
}

impl RingElements {
    const fn total(self) -> usize {
        self.u + self.k + self.g
    }
}

const fn ring_elements(op: &TensorOp, window: ReplayWindow) -> Option<RingElements> {
    let TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        ..
    } = *op
    else {
        return None;
    };
    let records = window.capacity;
    Some(RingElements {
        u: records * value_heads * value_dim,
        k: records * key_heads * key_dim,
        g: records * value_heads,
    })
}

/// Ring bytes of every covered delta node for `slots` slots of `verify` lanes.
/// # Errors
/// Rejects overflowing geometry.
pub(in crate::resident) fn ring_bytes(
    nodes: &[TensorNode],
    slots: usize,
    verify: usize,
) -> Result<u64> {
    let window = ReplayWindow::for_verify(verify)?;
    nodes
        .iter()
        .filter(|node| covers(node))
        .filter_map(|node| ring_elements(&node.op, window))
        .try_fold(0_u64, |sum, elements| {
            elements
                .total()
                .checked_mul(slots)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .and_then(|n| u64::try_from(n).ok())
                .and_then(|n| sum.checked_add(n))
                .ok_or_else(|| Error::invalid("replay ring byte overflow"))
        })
}

impl ReplayRings {
    /// Allocate rings for every covered delta node, or view the low slots of `shared`.
    /// # Errors
    /// Rejects a narrower `shared` pool and failed device allocation.
    pub(in crate::resident) fn allocate(
        device: &CudaDevice,
        nodes: &[TensorNode],
        (slots, verify): (usize, usize),
        shared: Option<&Self>,
    ) -> Result<Self> {
        let window = ReplayWindow::for_verify(verify)?;
        if let Some(full) = shared {
            if full.window != window || full.slots < slots {
                return Err(Error::invariant("shared replay rings"));
            }
            let view =
                |memory: &Allocation<f32>| memory.slice(0..memory.len() / full.slots * slots);
            let rings = full
                .rings
                .iter()
                .map(|(&index, ring)| {
                    Ok((
                        index,
                        Ring {
                            u: view(&ring.u)?,
                            k: view(&ring.k)?,
                            g: view(&ring.g)?,
                        },
                    ))
                })
                .collect::<Result<_>>()?;
            return Ok(Self {
                rings,
                cursors: full.cursors.slice(0..slots * REPLAY_CURSOR_FIELDS)?,
                window,
                slots,
            });
        }
        let mut rings = BTreeMap::new();
        for (index, node) in nodes.iter().enumerate().filter(|(_, node)| covers(node)) {
            let Some(RingElements { u, k, g }) = ring_elements(&node.op, window) else {
                continue;
            };
            let zeros = |per_slot: usize| {
                per_slot
                    .checked_mul(slots)
                    .ok_or_else(|| Error::invalid("replay ring overflow"))
                    .and_then(|len| device.runtime().zeros(len))
            };
            rings.insert(
                index,
                Ring {
                    u: zeros(u)?,
                    k: zeros(k)?,
                    g: zeros(g)?,
                },
            );
        }
        Ok(Self {
            rings,
            cursors: device.runtime().zeros(slots * REPLAY_CURSOR_FIELDS)?,
            window,
            slots,
        })
    }

    pub(in crate::resident) const fn window(&self) -> ReplayWindow {
        self.window
    }

    fn buffers(&self, index: usize) -> Result<ReplayBuffers<'_>> {
        let ring = self
            .rings
            .get(&index)
            .ok_or_else(|| Error::invariant("replay ring of a delta node"))?;
        Ok(ReplayBuffers {
            u: buffer(&ring.u).map_err(device_error)?,
            k: buffer(&ring.k).map_err(device_error)?,
            g: buffer(&ring.g).map_err(device_error)?,
            cursors: buffer(&self.cursors).map_err(device_error)?,
            capacity: self.window.capacity(),
        })
    }
}

/// The pooled delta plan of a covered node.
fn delta_plan(
    node: &TensorNode,
    (slots, lanes): (usize, usize),
    hardware: ValueDevice,
) -> Result<Option<PoolDeltaPlan>> {
    let TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        value_order,
    } = node.op
    else {
        return Ok(None);
    };
    let split = value_split(hardware, value_heads, value_dim, slots)?;
    Ok(Some(PoolDeltaPlan {
        key_heads,
        value_heads,
        key_run: value_order.key_run(key_heads, value_heads),
        dim: key_dim,
        block: fused_block(value_dim, split),
        slots,
        lanes,
        fields: METADATA_FIELDS,
        fused: false,
    }))
}

/// Head dimension of the hand-written replay kernels.
const REPLAY_DIM: usize = 128;

/// Whether a pooled verification of `verify` lanes keeps its covered delta states as replay
/// rings: any snapshot-free width with every delta node in the replay kernels' geometry.
pub(in crate::resident) fn replays(nodes: &[TensorNode], verify: usize) -> bool {
    let mut deltas = nodes
        .iter()
        .filter(|node| covers(node))
        .filter_map(|node| match node.op {
            TensorOp::Delta {
                key_dim, value_dim, ..
            } => Some((key_dim, value_dim)),
            _ => None,
        })
        .peekable();
    (2..=MAX_VERIFICATION_WIDTH).contains(&verify)
        && deltas.peek().is_some()
        && deltas.all(|dims| dims == (REPLAY_DIM, REPLAY_DIM))
}

/// Record replay verification of one covered delta node over BF16 activations.
/// # Errors
/// Rejects a node without a ring, kernels without replay support and rejected launches.
pub(in crate::resident) fn record_verify_bf16(
    scope: &Recording<'_>,
    index: usize,
    (rings, kernels): (&ReplayRings, &Kernels),
    plan: &PoolDeltaPlan,
    (output, buffers): (Buffer<'_, Bf16>, PoolDeltaBf16Buffers<'_>),
) -> Result<()> {
    if kernels.recurrent_pool.delta_verify_pool_replay_bf16(
        scope,
        plan,
        output,
        buffers,
        rings.buffers(index)?,
    )? {
        Ok(())
    } else {
        Err(Error::unsupported("BF16 replay verification kernel"))
    }
}

/// Record replay verification of one covered delta node.
/// # Errors
/// Rejects a node without a ring, kernels without replay support and rejected launches.
pub(in crate::resident) fn record_verify(
    scope: &Recording<'_>,
    index: usize,
    (rings, kernels): (&ReplayRings, &Kernels),
    plan: &PoolDeltaPlan,
    (output, buffers): (Buffer<'_, f32>, PoolDeltaBuffers<'_>),
) -> Result<()> {
    if kernels.recurrent_pool.delta_verify_pool_replay(
        scope,
        plan,
        output,
        buffers,
        rings.buffers(index)?,
    )? {
        Ok(())
    } else {
        Err(Error::unsupported("replay verification kernel"))
    }
}

/// Capture the graph folding flagged slots' records into every covered delta checkpoint.
/// # Errors
/// Rejects kernels without replay support and capture failures.
pub(in crate::resident) fn capture_settle(
    device: &CudaDevice,
    kernels: &Kernels,
    nodes: &[TensorNode],
    roots: &States,
    rings: &ReplayRings,
) -> Result<Graph> {
    let hardware = ValueDevice::new(device)?;
    let lanes = rings.window.capacity - rings.window.committed;
    device.tile().capture(|scope| {
        for (index, node) in nodes.iter().enumerate().filter(|(_, node)| covers(node)) {
            let Some(plan) =
                delta_plan(node, (rings.slots, lanes), hardware).map_err(device_error)?
            else {
                continue;
            };
            let state = roots
                .get(&node.states[0])
                .and_then(|tensors| tensors.first())
                .ok_or_else(|| device_error("replay settle state"))?;
            let replay = rings.buffers(index).map_err(device_error)?;
            if !kernels
                .recurrent_pool
                .delta_replay_flush(scope, &plan, state.buffer(), replay)
                .map_err(device_error)?
            {
                return Err(device_error("replay settle kernel unsupported"));
            }
        }
        Ok(())
    })
}

/// Host side of one graph's rings: its cursor timeline and the staged cursor upload.
pub(in crate::resident) struct ReplayLog {
    pub(in crate::resident) cursors: ReplayCursors,
    upload: Vec<i32>,
    staging: PinnedUpload<i32>,
    settle: Option<Graph>,
    pub(in crate::resident) rings: ReplayRings,
}

impl ReplayLog {
    pub(in crate::resident) fn new(
        device: &CudaDevice,
        rings: ReplayRings,
        settle: Option<Graph>,
    ) -> Result<Self> {
        let slots = rings.slots;
        Ok(Self {
            cursors: ReplayCursors::new(rings.window(), slots),
            upload: Vec::with_capacity(slots * REPLAY_CURSOR_FIELDS),
            staging: PinnedUpload::single(device, slots * REPLAY_CURSOR_FIELDS)?,
            settle,
            rings,
        })
    }

    /// Upload the cursors of a verification round of `lanes` lanes ahead of its replay.
    /// # Errors
    /// Rejects an oversized round and a failed upload.
    pub(in crate::resident) fn begin_round(
        &mut self,
        device: &CudaDevice,
        lanes: usize,
    ) -> Result<()> {
        self.cursors.begin_round(lanes, &mut self.upload)?;
        self.staging.copy(device, &self.rings.cursors, &self.upload)
    }

    /// Fold `slot`'s records (every slot's with `None`) into the checkpoints on `device`'s
    /// stream, so state readers outside verification see the committed state.
    /// # Errors
    /// Rejects a graph without a settle graph while records are held, and launch failures.
    pub(in crate::resident) fn settle(
        &mut self,
        device: &CudaDevice,
        slot: Option<usize>,
    ) -> Result<()> {
        let held = match slot {
            Some(slot) => self.cursors.held(slot),
            None => (0..self.rings.slots)
                .map(|slot| self.cursors.held(slot))
                .sum(),
        };
        if held == 0 {
            return Ok(());
        }
        let graph = self
            .settle
            .as_ref()
            .ok_or_else(|| Error::invariant("replay records without a settle graph"))?;
        self.cursors.begin_settle(slot, &mut self.upload)?;
        self.staging
            .copy(device, &self.rings.cursors, &self.upload)?;
        device.tile().submit(graph)
    }
}
