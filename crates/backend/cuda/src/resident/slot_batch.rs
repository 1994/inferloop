//! Continuous-batching slot pool: `width` pre-allocated state sets and one shared
//! decode graph whose lane `i` is baked onto slot `i`. A sequence binds a slot by
//! device-copying its covered state rows in, then every leased sequence advances
//! through a single graph replay per step.
mod budget;
mod commit;
pub(in crate::resident) mod convolution;
mod external;
mod lead;
pub(in crate::resident) mod recurrent;
pub(in crate::resident) mod replay;
pub(in crate::resident) mod states;
pub(in crate::resident) mod verify;
mod verify_attention;

use super::attention_decode;
use super::attention_lanes;
use super::batch;
use super::batch::{LaneReadout, SlotDecodeGraph, SlotLane};
use super::batch_projection;
use super::extent::total;
use super::lane_inputs;
use super::metadata;
use super::narrow_kv::{
    self, KvLayout, KvState, KvStore, NarrowCaches, NarrowElement, NarrowState,
};
use super::nvfp4_gemm;
use super::planning::capacity;
use super::ragged_program::RaggedStateBinding;
#[cfg(test)]
use super::readout::activations::BatchOutput;
use super::self_draft::{
    SelfDraftGraph, SelfDraftPoolRefs, SelfDraftSlotInput, SelfDraftStepOutput, SelfDraftWeights,
};
use super::shaped::{Shaped, StateTensor};
use crate::buffers::{Operand, RowMajor, buffer};
use crate::constants::F32_BYTES;
use crate::constants::KV_BLOCK_TOKENS;
use crate::constants::MAX_POOL_SLOTS;
use crate::device::PinnedUpload;
#[cfg(test)]
use crate::device::asynchronous::block_on;
use crate::device::copy_runs;
use crate::device::cublaslt::Support;
use crate::device::{ColdPath, CudaDevice, DeviceProfile, device_error};
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::Transfers;
use crate::kernel_source::runtime::bf16;
use crate::resident::capture::FusionWorkspace;
use crate::resident::planning::state_recipe::kv_block_bytes;
use crate::resident::pool_vendor::pool_vendor_bytes;
use crate::resident::recurrent_parameters::covers;
use crate::resident::states::SharedPagedKv;
use crate::resident::states::States;
use crate::resident::states::allocate_sparse_pools;
use crate::resident::states::spec_state_bytes;
use crate::resident::weights::ProgramWeights;
pub use budget::PoolStorage;
use external::ExternalRows;
use infer_core::{Error, ErrorCode, Result, TensorId};
use infer_cuda_kernels::contract::{Owner, VERIFY_LANES, Width};
use infer_ir::KvCacheInspection;
use infer_ir::{DataflowGraph, StateKind, TensorStorage};
use infer_state::blocks::BlockLease;
use infer_state::cache::EvictionPolicy;
use infer_state::kv::{KvCacheConfig, KvPages, KvPrefix};
use states::SlotStates;
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;
use std::iter::successors;
use std::sync::Arc;
use verify::{SlotVerifyGraph, SlotVerifyLane};

/// Widest plain-decode rung that records one recurrent launch per lane; wider rungs batch the
/// lanes' states, as the full-width graph does.
const MAX_LANE_STATE_SLOTS: usize = 4;

/// Slot counts of the narrow graphs a pool of `width` slots captures: powers of two below
/// the width. A graph computes every lane it has, busy or not, so its rungs keep a step from
/// paying for more than twice the live sequences. A verify pool needs fused recurrent state
/// before narrower verification is valid.
pub fn narrow_widths(graph: &DataflowGraph, width: usize, verify: usize) -> Vec<usize> {
    if verify >= 2 && !verify::fused_recurrent(graph, verify) {
        return Vec::new();
    }
    successors(Some(1usize), |slots| slots.checked_mul(2))
        .take_while(|&slots| slots < width)
        .collect()
}

/// One slot is a pool too: it shares paged prefixes and the pooled kernels with every other width.
const fn valid_pool_geometry(
    width: usize,
    capacity: usize,
    hidden: usize,
    vocabulary: usize,
) -> bool {
    width >= 1 && width <= MAX_POOL_SLOTS && capacity > 0 && hidden > 0 && vocabulary > 0
}

/// One narrower graph of a pool: its first `slots` slots, each `lanes` rows wide.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Rung {
    pub slots: usize,
    /// Rows per slot, or the pool's own `verify` below two for a pool without verification.
    pub lanes: usize,
}

impl Rung {
    /// Rows the graph runs.
    pub const fn rows(self) -> usize {
        self.slots * if self.lanes == 0 { 1 } else { self.lanes }
    }
}

/// The narrower graphs a pool of `width` slots captures, the cheapest that covers a step first.
///
/// A graph computes every lane it has, so a verify pool whose draft proposes token by token also
/// captures each shorter round, down to the submitted token alone: a round then costs what it
/// proposes. The shorter rounds share the pool's replay rings and commit in one batch. A block
/// draft proposes its whole block in one pass, and its context graphs follow one round width.
pub fn pool_rungs(graph: &DataflowGraph, width: usize, verify: usize) -> Vec<Rung> {
    let slots = narrow_widths(graph, width, verify);
    let shorter = verify >= 2
        && graph.features.is_none()
        && verify::fused_recurrent(graph, verify)
        && (replay::replays(&graph.nodes, verify) || !graph.nodes.iter().any(covers));
    let shortest = if shorter { 1 } else { verify };
    let mut rungs: Vec<_> = slots
        .into_iter()
        .chain([width])
        .flat_map(|slots| (shortest..=verify).map(move |lanes| Rung { slots, lanes }))
        .collect();
    // The pool's own graph is the widest.
    rungs.pop();
    rungs
}

/// NVFP4 workspace for every lane count the pool's graphs replay (including optional self-draft).
fn pool_workspace(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (lanes, verify): (usize, usize),
    narrow: &[Rung],
    self_draft: Option<(usize, usize)>,
) -> Result<nvfp4_gemm::Workspace> {
    let widths = pool_widths(lanes, narrow, self_draft);
    let mut workspace = nvfp4_gemm::Workspace::pool(device, graph, weights, &widths, lanes)?;
    let priced = verify >= 2 && graph.features.is_some();
    for &rows in &widths[1..] {
        workspace.prepare_pool_rows(device, graph, weights, rows, (priced, true))?;
    }
    Ok(workspace)
}

/// Rows of every graph a pool captures, ascending from the one a lone request replays.
pub fn pool_widths(
    lanes: usize,
    narrow: &[Rung],
    self_draft: Option<(usize, usize)>,
) -> Vec<usize> {
    let mut widths = vec![1, lanes];
    widths.extend(narrow.iter().map(|rung| rung.rows()));
    if let Some((pool_slots, budget)) = self_draft {
        widths.extend(
            successors(Some(1_usize), |s| s.checked_mul(2))
                .take_while(|&s| s < pool_slots)
                .map(|s| s * budget),
        );
        widths.push(pool_slots * budget);
    }
    widths.sort_unstable();
    widths.dedup();
    widths
}

/// State roots of each decode rung in `rungs`: the first lanes of the pool's roots where the rung
/// batches its states, none where it launches them lane by lane.
fn narrow_decode_roots(states: &SlotStates, rungs: &[Rung]) -> Result<Vec<States>> {
    rungs
        .iter()
        .map(|&Rung { slots, .. }| {
            if slots > MAX_LANE_STATE_SLOTS {
                states.prefix(slots)
            } else {
                Ok(States::new())
            }
        })
        .collect()
}

/// Decode graphs over the pool's first 1, 2, ... slots, narrowest first, each with its `roots`.
fn build_narrow_decode<'a>(
    builder: &mut batch::BatchBuilder<'a>,
    states: &mut SlotStates,
    fp8: &mut [NarrowCaches],
    (rungs, roots): (&[Rung], &'a mut [States]),
) -> Result<Vec<SlotDecodeGraph>> {
    let mut graphs = Vec::with_capacity(rungs.len());
    for (&Rung { slots, .. }, roots) in rungs.iter().zip(roots) {
        builder.states = roots;
        graphs.push(builder.build_slots(&mut states[..slots], &mut fp8[..slots])?);
    }
    Ok(graphs)
}

fn reject_fused_verification(weights: &ProgramWeights, verify: usize) -> Result<()> {
    if weights.fusion.is_some() && verify >= 2 {
        return Err(Error::unsupported(
            "pooled verification requires unfused target weights",
        ));
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Keeps per-lane attention and rotary launches, to compare a pool against them.
    pub static LANES_DISABLED: Cell<bool> = const { Cell::new(false) };
}

/// Lanes of the pool's lane-batched attention: every slot of a decode pool, or every candidate
/// lane of a verification width, unless the `grouped` scalar kernel covers that width.
pub(super) const fn batched_lanes(width: usize, verify: usize, grouped: bool) -> Option<usize> {
    match verify {
        0 | 1 => Some(width),
        VERIFY_LANES if grouped => None,
        _ => width.checked_mul(verify),
    }
}

/// Rows of the pool's widest sparse attention launch: every candidate lane of every slot.
fn sparse_rows(slots: usize, verify: usize) -> Result<usize> {
    slots
        .checked_mul(verify.max(1))
        .ok_or_else(|| Error::invalid("pool sparse attention rows overflow"))
}

/// Whether three-lane verification runs only on the grouped kernel, which attends in F32: paged
/// KV under a profile whose queries the stacked tensor-core kernel must not round.
const fn verifies_grouped(weights: &ProgramWeights) -> bool {
    !weights.attention_profile.is_bf16()
        && matches!(
            weights.kv_element,
            NarrowElement::Fp8 | NarrowElement::NvFp4
        )
        && !weights.kv_scales.is_empty()
}

/// Lane-batched attention scratch for [`batched_lanes`].
fn lanes_workspace(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    width: usize,
    verify: usize,
) -> Result<attention_lanes::Workspace> {
    batched_lanes(width, verify, verifies_grouped(weights)).map_or_else(
        || Ok(attention_lanes::Workspace::default()),
        |lanes| {
            attention_lanes::Workspace::new(device, graph, (lanes / verify.max(1), verify.max(1)))
        },
    )
}

/// The full-width decode graph and its narrower rungs.
fn build_pool_decode<'a>(
    builder: &mut batch::BatchBuilder<'a>,
    states: &'a mut SlotStates,
    fp8: &mut [NarrowCaches],
    narrow: (&[Rung], &'a mut [States]),
    table_root: RowMajor<'a, i32>,
) -> Result<(SlotDecodeGraph, Vec<SlotDecodeGraph>)> {
    // Paged KV is addressed through the same table rows at every width.
    builder.table_root = lanes_enabled().then_some(table_root);
    let decode_narrow = build_narrow_decode(builder, states, fp8, narrow)?;
    // The full-width graph records one batched state kernel per node instead of one per lane;
    // its builder therefore holds the pooled state roots, not a lane.
    let (lane_states, roots) = states.parts();
    builder.states = roots;
    let decode = builder.build_slots(lane_states, fp8)?;
    Ok((decode, decode_narrow))
}

/// Whether pools record lane-batched attention; tests compare a pool against per-lane launches.
#[cfg(test)]
fn lanes_enabled() -> bool {
    !LANES_DISABLED.get()
}
#[cfg(not(test))]
const fn lanes_enabled() -> bool {
    true
}

/// The pool-wide verify graph and one graph per `narrow` rung, with the root
/// views each narrow graph reads. `lanes` lets every verify graph batch attention lanes.
fn build_verify_graphs<'a>(
    builder: &mut batch::BatchBuilder<'a>,
    (states, fp8): (&mut SlotStates, &mut [NarrowCaches]),
    (verify, narrow): (usize, &[Rung]),
    lanes: Option<(&'a mut attention_lanes::Workspace, RowMajor<'a, i32>)>,
) -> Result<(SlotVerifyGraph, Vec<SlotVerifyGraph>, Vec<States>)> {
    if let Some((workspace, table_root)) = lanes {
        builder.lanes_attention = Some(workspace);
        builder.table_root = Some(table_root);
    }
    // Narrower graphs batch attention lanes too: paged KV is addressed through the same table
    // rows, and the lane-batched kernels decline unpaged caches whose roots they would offset.
    let full = builder.build_slot_verify(states, fp8, verify)?;
    let mut graphs = Vec::with_capacity(narrow.len());
    let mut roots = Vec::with_capacity(narrow.len());
    for &Rung { slots, lanes } in narrow {
        let mut prefix = states.prefix(slots)?;
        graphs.push(builder.build_slot_verify_parts(
            (&mut states.parts().0[..slots], &mut prefix),
            &mut fp8[..slots],
            lanes,
            Some(&full),
        )?);
        roots.push(prefix);
    }
    Ok((full, graphs, roots))
}

/// One pool's per-slot recurrent states, KV caches and KV position tables.
/// The pool's external row, lane rows, pinned staging and fusion workspaces.
type LaneInputs = (Allocation<f32>, ExternalRows, Vec<Option<FusionWorkspace>>);
type SlotStorage = (SlotStates, Fp8Slots, Tables);
type PoolGraphs = (
    Option<SlotDecodeGraph>,
    Option<SlotVerifyGraph>,
    Vec<SlotDecodeGraph>,
    Vec<SlotVerifyGraph>,
    Vec<States>,
);
type SelfDraftGraphs = (Option<SelfDraftGraph>, Vec<SelfDraftGraph>, Vec<States>);

/// Each slot's FP8 KV caches and the allocations they view.
type Fp8Slots = Vec<NarrowCaches>;
/// Each slot's block table row and the allocation they share, the whole `[slots, blocks]` table.
struct Tables {
    rows: Vec<Allocation<i32>>,
    memory: Allocation<i32>,
}

impl Tables {
    /// The whole table as `[slots, blocks]`, as lane-batched attention addresses it.
    fn root(&self) -> Result<RowMajor<'_, i32>> {
        let slots = self.rows.len();
        RowMajor::new(
            self.memory.buffer(),
            slots,
            self.memory.len() / slots.max(1),
        )
        .map_err(device_error)
    }

    /// The first `slots` rows of the table as `[slots, blocks]`.
    fn prefix(&self, slots: usize) -> Result<RowMajor<'_, i32>> {
        let cols = self.memory.len() / self.rows.len().max(1);
        let len = slots
            .checked_mul(cols)
            .ok_or_else(|| Error::invalid("table prefix length overflow"))?;
        let slice = self.memory.buffer().slice(0..len).map_err(device_error)?;
        RowMajor::new(slice, slots, cols).map_err(device_error)
    }
}

/// How one state family moves into a slot at bind time: a token-row prefix of a
/// capacity-sized KV cache (f32 or narrow), or the whole tensor (conv/delta state).
/// KV layout is discovered from the captured tensors at bind time, never assumed.
#[derive(Clone, Copy)]
enum SlotCopy {
    Kv,
    KvNarrow,
    SparseIndex { compress_ratio: usize },
    Whole,
}

/// Dimensions of the captured head-major KV state layout `[kv_heads, capacity, head_dim]`.
const KV_STATE_DIMS: usize = 3;

/// Copy plan over the dataflow graph's state tensors, in declaration order.
fn copy_plan(graph: &DataflowGraph, weights: &ProgramWeights) -> Result<Vec<(TensorId, SlotCopy)>> {
    let mut plan = Vec::new();
    for spec in &graph.tensors {
        let TensorStorage::State { kind, .. } = &spec.storage else {
            continue;
        };
        let narrow = weights.kv_scales.contains_key(&spec.id);
        let copy = match (kind, narrow) {
            (StateKind::AttentionKv, false) if spec.shape.len() == 2 => SlotCopy::Kv,
            (StateKind::AttentionKv, true) if spec.shape.len() == 2 => SlotCopy::KvNarrow,
            (StateKind::SparseIndex, false)
                if spec.shape.len() == 2
                    && spec.shape[0] > 0
                    && KV_BLOCK_TOKENS.is_multiple_of(spec.shape[0]) =>
            {
                SlotCopy::SparseIndex {
                    compress_ratio: spec.shape[0],
                }
            }
            (StateKind::Conv | StateKind::LinearAttention, false) => SlotCopy::Whole,
            _ => return Err(Error::unsupported("slot pool state recipe")),
        };
        plan.push((spec.id, copy));
    }
    Ok(plan)
}

/// Gather the first `pooled_blocks` entries of a `[1, physical_blocks, idx_dim]` BF16 sparse-index
/// key pool into a contiguous `[1, pooled_blocks, idx_dim]` tensor, paging through `blocks` (each
/// KV page holds `KV_BLOCK_TOKENS / compress_ratio` contiguous pooled blocks) when paged.
fn gather_sparse_pool(
    src: &Shaped<bf16>,
    pooled_blocks: usize,
    compress_ratio: usize,
    blocks: Option<&[i32]>,
    device: &CudaDevice,
) -> Result<Shaped<bf16>> {
    let &[1, physical, dim] = src.dims() else {
        return Err(Error::invariant("slot export sparse-index pool layout"));
    };
    let dst = Shaped::zeros_ordered(device, vec![1, pooled_blocks, dim])?;
    if pooled_blocks == 0 {
        return Ok(dst);
    }
    let blocks_per_page = KV_BLOCK_TOKENS / compress_ratio;
    if blocks.is_none() && physical < pooled_blocks
        || blocks.is_some_and(|b| pooled_blocks.div_ceil(blocks_per_page) > b.len())
    {
        return Err(Error::invariant("slot export beyond sparse-index pool"));
    }
    let mut runs = Vec::new();
    match blocks {
        None => runs.push((0, 0, pooled_blocks * dim)),
        Some(blocks) => {
            for (index, &page) in blocks
                .iter()
                .enumerate()
                .take(pooled_blocks.div_ceil(blocks_per_page))
            {
                let start = index * blocks_per_page;
                let count = blocks_per_page.min(pooled_blocks - start);
                let page = usize::try_from(page).map_err(device_error)?;
                runs.push((start * dim, page * blocks_per_page * dim, count * dim));
            }
        }
    }
    device.copy_d2d_runs(&dst, src, runs)?;
    Ok(dst)
}

/// Gather the first `rows` positions of a head-major `[kv_heads, rows, head_dim]` KV state into
/// a new contiguous tensor: block by block through `blocks` when the state is paged, otherwise
/// one run per head.
fn gather_kv(
    src: &Shaped<f32>,
    rows: usize,
    blocks: Option<&[i32]>,
    device: &CudaDevice,
) -> Result<Shaped<f32>> {
    let &[heads, physical, dim] = src.dims() else {
        return Err(Error::invariant("slot export KV layout"));
    };
    let dst = Shaped::zeros_ordered(device, vec![heads, rows, dim])?;
    gather_kv_into(&dst, src, [heads, physical, dim], (rows, blocks), device)?;
    Ok(dst)
}

/// One cache of a published prefix, gathered from its pages into contiguous device memory.
pub enum PublishedKv {
    Narrow(NarrowState),
    Sparse(StateTensor),
}

impl PublishedKv {
    pub(crate) fn bytes(&self) -> u64 {
        match self {
            Self::Narrow(cache) => cache.bytes(),
            Self::Sparse(pool) => pool.bytes(),
        }
    }

    /// An empty cache of this element and layout for `rows` positions; `ratio` is how many of
    /// them one pooled key of a sparse index stands for.
    /// # Errors
    /// Rejects a sparse pool without a ratio and propagates allocation failures.
    pub(crate) fn empty(
        &self,
        rows: usize,
        ratio: Option<usize>,
        device: &CudaDevice,
    ) -> Result<Self> {
        let wide = |layout: KvLayout| KvLayout { rows, ..layout };
        Ok(match self {
            Self::Narrow(cache) => Self::Narrow(match cache {
                NarrowState::Fp8(kv) => {
                    NarrowState::Fp8(KvState::zeros_ordered(device, wide(kv.layout))?)
                }
                NarrowState::F16(kv) => {
                    NarrowState::F16(KvState::zeros_ordered(device, wide(kv.layout))?)
                }
                NarrowState::Bf16(kv) => {
                    NarrowState::Bf16(KvState::zeros_ordered(device, wide(kv.layout))?)
                }
                NarrowState::NvFp4(kv) => {
                    NarrowState::NvFp4(KvState::zeros_ordered(device, wide(kv.layout))?)
                }
            }),
            Self::Sparse(pool) => {
                let (&[one, _, dim], Some(ratio)) = (pool.dims(), ratio) else {
                    return Err(Error::invariant("sparse pool layout of a page run"));
                };
                let shape = vec![one, rows / ratio, dim];
                Self::Sparse(StateTensor::Bf16(Shaped::zeros_ordered(device, shape)?))
            }
        })
    }

    /// Copy `run`, the `rows` positions after the first `start`, into this contiguous cache.
    /// # Errors
    /// Rejects caches of different layouts and propagates copy failures.
    pub(crate) fn place(
        &self,
        run: &Self,
        ratio: Option<usize>,
        (start, rows): (usize, usize),
        device: &CudaDevice,
    ) -> Result<()> {
        // In a contiguous cache page `i` is where it would be mapped to page `i`.
        let pages = start / KV_BLOCK_TOKENS..(start + rows).div_ceil(KV_BLOCK_TOKENS);
        let pages: Vec<i32> = pages
            .map(|page| i32::try_from(page).map_err(device_error))
            .collect::<Result<_>>()?;
        device.enqueue(|transfers| match (self, run, ratio) {
            (Self::Narrow(to), Self::Narrow(from), _) => {
                SlotPool::scatter_narrow(to, from, (rows, &pages), transfers)
            }
            (Self::Sparse(to), Self::Sparse(from), Some(ratio)) => {
                SlotPool::copy_sparse_pool(to, from, (rows, ratio), Some(&pages), transfers)
            }
            _ => Err(Error::invariant("page run of another cache kind")),
        })
    }
}

/// [`gather_kv`] into a new narrow cache of `rows` positions and the same element.
fn gather_narrow(
    src: &NarrowState,
    rows: usize,
    blocks: Option<&[i32]>,
    device: &CudaDevice,
) -> Result<NarrowState> {
    Ok(match src {
        NarrowState::Fp8(src) => NarrowState::Fp8(gather_typed(src, rows, blocks, device)?),
        NarrowState::F16(src) => NarrowState::F16(gather_typed(src, rows, blocks, device)?),
        NarrowState::Bf16(src) => NarrowState::Bf16(gather_typed(src, rows, blocks, device)?),
        NarrowState::NvFp4(src) => NarrowState::NvFp4(gather_typed(src, rows, blocks, device)?),
    })
}

/// [`gather_narrow`] for one element type.
fn gather_typed<T: KvStore>(
    src: &KvState<T>,
    rows: usize,
    blocks: Option<&[i32]>,
    device: &CudaDevice,
) -> Result<KvState<T>>
where
    T::Marker: Width,
{
    let dst = KvState::zeros_ordered(device, KvLayout { rows, ..src.layout })?;
    let dims = src.dims()?;
    for (to, from) in [(&dst.keys, &src.keys), (&dst.values, &src.values)] {
        gather_kv_into(to, from, dims, (rows, blocks), device)?;
    }
    Ok(dst)
}

/// Copy the first `rows` positions of `src`, laid out `[heads, physical, dim]`, into `dst`,
/// laid out `[heads, rows, dim]`.
fn gather_kv_into<M: Width, D: Operand<Marker = M> + ?Sized, S: Operand<Marker = M> + ?Sized>(
    dst: &D,
    src: &S,
    [heads, physical, dim]: [usize; KV_STATE_DIMS],
    (rows, blocks): (usize, Option<&[i32]>),
    device: &CudaDevice,
) -> Result<()> {
    if blocks.is_none() && physical < rows
        || blocks.is_some_and(|blocks| rows.div_ceil(KV_BLOCK_TOKENS) > blocks.len())
    {
        return Err(Error::invariant("slot export beyond the slot's KV"));
    }
    let mut runs = Vec::new();
    for head in 0..heads {
        match blocks {
            None => runs.push((head * rows * dim, head * physical * dim, rows * dim)),
            Some(blocks) => {
                for (index, &block) in blocks
                    .iter()
                    .enumerate()
                    .take(rows.div_ceil(KV_BLOCK_TOKENS))
                {
                    let start = index * KV_BLOCK_TOKENS;
                    let count = KV_BLOCK_TOKENS.min(rows - start);
                    let block = usize::try_from(block).map_err(device_error)?;
                    runs.push((
                        (head * rows + start) * dim,
                        (head * physical + block * KV_BLOCK_TOKENS) * dim,
                        count * dim,
                    ));
                }
            }
        }
    }
    device.copy_d2d_runs(dst, src, runs)
}

/// Device bytes one slot's state tensors occupy: unquantized states at their storage plus fp8
/// KV caches.
fn state_bytes(states: &States, fp8: &NarrowCaches) -> u64 {
    let unquantized: u64 = states.values().flatten().map(StateTensor::bytes).sum();
    unquantized + narrow_kv::bytes(fp8)
}

/// Free-slot stack and the pool's lifetime lease counters.
struct SlotLedger {
    free: Vec<usize>,
    allocations: u64,
    releases: u64,
}
impl SlotLedger {
    fn new(width: usize) -> Self {
        Self {
            free: (0..width).rev().collect(),
            allocations: 0,
            releases: 0,
        }
    }
    /// Take a free slot, if any remain.
    fn take(&mut self) -> Option<usize> {
        // The lowest free slot keeps busy slots inside the narrowest verify graph.
        let index = self
            .free
            .iter()
            .enumerate()
            .min_by_key(|&(_, &slot)| slot)
            .map(|(index, _)| index)?;
        let slot = self.free.swap_remove(index);
        self.allocations = self.allocations.saturating_add(1);
        Some(slot)
    }
    /// Return a slot to the free set; the next bind overwrites its state prefix.
    /// Returns false when the slot was already free.
    fn release(&mut self, slot: usize) -> bool {
        if self.free.contains(&slot) {
            return false;
        }
        self.free.push(slot);
        self.releases = self.releases.saturating_add(1);
        true
    }
}

/// One FP8 KV cache per attention layer shared by every slot, addressed through each slot's
/// block table: a slot holds blocks for the tokens its sequence can reach, not the pool's
/// whole per-slot capacity.
struct Paging {
    /// Allocations of the shared caches; each slot's entry in `SlotPool::fp8` views them.
    shared: NarrowCaches,
    /// Shared paged sparse-index key pools; each slot's sparse state `[1]` views them.
    shared_sparse: BTreeMap<TensorId, StateTensor>,
    /// The engine's page ledger; this pool only maps its leases to device rows.
    pages: KvPages<PagePrefix>,
    /// Bytes one page occupies, the unit cached prefixes are charged in.
    page_bytes: u64,
    leases: Vec<Vec<BlockLease>>,
    /// Each slot's leased pages as device table entries.
    owned: Vec<Vec<i32>>,
}

/// A prompt prefix whose KV stays in the pool's pages: the ledger keeps them referenced under
/// the prompt tokens, and a sequence that restores the prefix maps the same pages instead of
/// copying rows. Recurrent state is not paged; the executor's snapshot carries it.
#[derive(Clone, Debug)]
struct PagePrefix {
    tokens: Vec<u32>,
    blocks: Vec<BlockLease>,
    bytes: u64,
}

impl KvPrefix for PagePrefix {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn blocks(&self) -> &[BlockLease] {
        &self.blocks
    }
    fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// The ledger's namespace for this pool's page-backed prefixes.
const LEDGER_NAMESPACE: &[u8] = b"cuda-slot-pool";

impl Paging {
    /// Return a slot's pages to the ledger.
    fn release(&mut self, slot: usize) -> Result<()> {
        let leases = self
            .leases
            .get_mut(slot)
            .ok_or_else(|| Error::invalid("slot assignment index"))?;
        self.pages.release(leases)?;
        leases.clear();
        self.owned[slot].clear();
        Ok(())
    }

    /// Lease `blocks` pages for a slot. False when the ledger lacks them; the slot then owns none.
    fn assign(&mut self, slot: usize, blocks: usize) -> Result<bool> {
        self.release(slot)?;
        self.extend(slot, blocks)
    }

    /// Lease pages until a slot owns `blocks`, keeping the ones it has. False when the ledger
    /// lacks them; the slot then keeps what it owned.
    fn extend(&mut self, slot: usize, blocks: usize) -> Result<bool> {
        let owned = self
            .owned
            .get(slot)
            .ok_or_else(|| Error::invalid("slot assignment index"))?
            .len();
        let more = blocks.saturating_sub(owned);
        if more == 0 {
            return Ok(true);
        }
        // Allocation first reclaims pages only cached prefixes hold.
        let leases = match self.pages.allocate(more) {
            Ok(leases) => leases,
            Err(error) if error.code == ErrorCode::Capacity => return Ok(false),
            Err(error) => return Err(error),
        };
        for lease in &leases {
            self.owned[slot].push(i32::try_from(lease.index).map_err(device_error)?);
        }
        self.leases[slot].extend(leases);
        Ok(true)
    }
}

pub struct SlotPool {
    _weights: Vec<Owner>,
    // Exactly one of the two graphs exists: plain decode without a draft, pooled
    // speculation with one. Declared first so the graphs drop before the state sets and
    // arena buffers their kernels reference.
    decode: Option<SlotDecodeGraph>,
    verify: Option<SlotVerifyGraph>,
    /// Decode graphs over the pool's first 2, 4, ... slots, narrowest first: a step whose busy
    /// slots are all low replays only their lanes. `decode` stays the timeline of record.
    narrow_decode: Vec<SlotDecodeGraph>,
    /// Verify graphs over the pool's first 1, 2, 4, ... slots ([`pool_rungs`]): a step whose
    /// busy slots are all low replays only their lanes. `verify` stays the timeline of record.
    narrow: Vec<SlotVerifyGraph>,
    /// The narrow decode graph the last decode step replayed, `None` for the full graph.
    active_decode: Option<usize>,
    /// The narrow graph the last verification replayed, `None` for the full graph.
    active_verify: Option<usize>,
    /// Root-family views the narrow graphs read; they alias `states` and drop before it.
    _narrow_roots: Vec<States>,
    /// Two-pass self-drafting graphs over all `slots` sequences (plus power-of-two narrow rungs).
    self_draft: Option<SelfDraftGraph>,
    narrow_self_draft: Vec<SelfDraftGraph>,
    active_self_draft: Option<usize>,
    _narrow_self_draft_roots: Vec<States>,
    self_draft_blocks: u64,
    self_draft_tokens: u64,
    states: SlotStates,
    fp8: Vec<NarrowCaches>,
    _lanes_attention: attention_lanes::Workspace,
    /// Per-slot identity block tables; declared with the states so they outlive the captures.
    tables: Vec<Allocation<i32>>,
    /// The allocation the tables view.
    table_memory: Allocation<i32>,
    table_staging: PinnedUpload<i32>,
    plan: Vec<(TensorId, SlotCopy)>,
    /// Shared physical KV blocks behind every slot's table, when the pool pages its KV.
    paging: Option<Paging>,
    leases: SlotLedger,
    slots: usize,
    capacity: usize,
    vocabulary: usize,
    // The captured graph bakes these buffers' device pointers; declared last so the
    // graph drops before anything it references.
    _external: Allocation<f32>,
    _nvfp4: nvfp4_gemm::Workspace,
    _attention: attention_decode::Workspace,
    external_rows: ExternalRows,
    _lane_fusion: Vec<Option<FusionWorkspace>>,
}

impl SlotPool {
    pub(crate) fn parameter_bytes(graph: &DataflowGraph, verify: usize) -> Result<u64> {
        if verify::fused_recurrent(graph, verify) {
            states::parameter_bytes(&graph.nodes)
        } else {
            Ok(0)
        }
    }

    pub(crate) fn attention_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        geometry: (usize, usize, usize),
        profile: &DeviceProfile,
    ) -> Result<u64> {
        let (slots, verify, _) = geometry;
        let lanes = batched_lanes(slots, verify, verifies_grouped(weights))
            .map(|lanes| {
                attention_lanes::required_bytes(
                    graph,
                    (lanes / verify.max(1), verify.max(1)),
                    profile,
                )
            })
            .transpose()?
            .unwrap_or(0);
        let lanes = lanes
            .checked_add(attention_decode::sparse_scratch_bytes(
                graph,
                sparse_rows(slots, verify)?,
                profile,
            )? as u64)
            .ok_or_else(|| Error::invalid("pool attention bytes overflow"))?;
        if verify < 2 {
            return Ok(lanes);
        }
        let pooled = attention_decode::Workspace::pooled_bytes(graph, weights, geometry, profile)?;
        pooled
            .checked_add(lanes)
            .ok_or_else(|| Error::invalid("pool attention bytes overflow"))
    }

    /// Rollback storage a narrower verify graph adds to the pool: shared staging is free when
    /// commits are fused, while any uncovered checkpoints still belong to the narrower graph.
    /// # Errors
    /// As [`Self::rollback_bytes`].
    pub(crate) fn narrow_rollback_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        rung: Rung,
        verify: usize,
    ) -> Result<u64> {
        let fused = verify::fused_recurrent(graph, verify);
        if fused {
            Self::checkpoint_rollback_bytes(graph, weights, rung.slots, rung.lanes, true)
        } else {
            Self::rollback_bytes(graph, weights, rung.slots, rung.lanes)
        }
    }

    fn checkpoint_rollback_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        width: usize,
        verify: usize,
        fused: bool,
    ) -> Result<u64> {
        let ids = verify::checkpoint_state_ids(graph, fused);
        if ids.is_empty() {
            return Ok(0);
        }
        let bytes = graph
            .tensors
            .iter()
            .filter(|spec| ids.contains(&spec.id))
            .try_fold(0_u64, |sum, spec| {
                sum.checked_add(spec_state_bytes(spec, weights)?)
                    .ok_or_else(|| Error::invalid("pooled snapshot overflow"))
            })?;
        bytes
            .checked_mul(verify.saturating_sub(1) as u64)
            .and_then(|n| n.checked_mul(width as u64))
            .ok_or_else(|| Error::invalid("pooled rollback overflow"))
    }

    /// Device bytes the vendor GEMMs of a `slots`-slot pooled graph retain or briefly need.
    pub(crate) fn vendor_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        slots: usize,
        verify: usize,
    ) -> u64 {
        let lanes = slots.saturating_mul(verify.max(1));
        let warmup = batch_projection::fp8_warmup_bytes(graph, weights, slots)
            .max(batch_projection::fp8_warmup_bytes(graph, weights, lanes));
        pool_vendor_bytes(graph, weights, lanes).saturating_add(warmup)
    }

    /// Device staging or rollback storage used by the same recurrent policy as capture.
    pub(crate) fn rollback_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        width: usize,
        verify: usize,
    ) -> Result<u64> {
        // Staging holds F32 activation rows; snapshots copy each state at its storage.
        let fused = verify::fused_recurrent(graph, verify);
        let snapshots = Self::checkpoint_rollback_bytes(graph, weights, width, verify, fused)?;
        if !fused {
            return Ok(snapshots);
        }
        let replay = replay::replays(&graph.nodes, verify);
        let rings = if replay {
            replay::ring_bytes(&graph.nodes, width, verify)?
        } else {
            0
        };
        let mut elements = 0_u64;
        for node in graph
            .nodes
            .iter()
            .filter(|node| recurrent::stages(node, replay))
        {
            for id in recurrent::commit_inputs(node) {
                let spec = graph
                    .tensors
                    .iter()
                    .find(|spec| spec.id == *id)
                    .ok_or_else(|| Error::invariant("pooled staging tensor"))?;
                elements = elements
                    .checked_add(spec.elements()? as u64)
                    .ok_or_else(|| Error::invalid("pooled staging overflow"))?;
            }
        }
        elements
            .checked_mul(verify as u64)
            .and_then(|n| n.checked_mul(F32_BYTES as u64))
            .and_then(|n| n.checked_mul(width as u64))
            .and_then(|n| n.checked_add(snapshots))
            .and_then(|n| n.checked_add(rings))
            .ok_or_else(|| Error::invalid("pooled rollback overflow"))
    }

    /// Allocate `width` slots of `capacity` tokens each and capture the shared graph.
    /// `verify` ≥ 2 captures the pooled speculation graph with `verify` candidate lanes
    /// per slot; `verify` < 2 captures the plain decode graph.
    /// # Errors
    /// Rejects invalid geometry, fused verification graphs, an exceeded device budget
    /// or CUDA capture failures; the caller disables batching on any error.
    #[expect(
        clippy::too_many_arguments,
        reason = "Pool construction binds model, geometry, readout and KV paging explicitly"
    )]
    pub fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        width: usize,
        capacity: usize,
        hidden: usize,
        output: (usize, usize),
        kv_tokens: Option<usize>,
    ) -> Result<Self> {
        Self::new_with_block_bytes(
            device, graph, weights, width, capacity, hidden, output, kv_tokens, None,
        )
    }

    /// Construct from the loaded model's compiled recipe so the page ledger reads its block
    /// price rather than re-deriving it from the graph.
    /// # Errors
    /// As [`Self::new`].
    #[expect(
        clippy::too_many_arguments,
        reason = "Pool construction binds model, geometry, readout, paging and the recipe block price explicitly"
    )]
    pub(crate) fn new_with_block_bytes(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        width: usize,
        capacity: usize,
        hidden: usize,
        output: (usize, usize),
        kv_tokens: Option<usize>,
        block_bytes: Option<u64>,
    ) -> Result<Self> {
        Self::new_with_self_draft(
            device,
            graph,
            weights,
            width,
            capacity,
            hidden,
            output,
            kv_tokens,
            block_bytes,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Builds full and narrow self-draft graphs over borrowed pool storage"
    )]
    fn build_self_draft_graphs(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        self_draft_weights: Option<&Arc<SelfDraftWeights>>,
        states: &mut SlotStates,
        fp8: &mut [NarrowCaches],
        tables: &Tables,
        external: &Allocation<f32>,
        lane_external: &[Allocation<f32>],
        lane_fusion: &mut [Option<FusionWorkspace>],
        (nvfp4, attention, vendor): (
            &mut nvfp4_gemm::Workspace,
            &mut attention_decode::Workspace,
            &mut Support,
        ),
        (width, capacity, vocabulary): (usize, usize, usize),
    ) -> Result<SelfDraftGraphs> {
        let Some(sd_w) = self_draft_weights else {
            return Ok((None, Vec::new(), Vec::new()));
        };
        let mut narrow_graphs = Vec::new();
        let mut sd_roots = Vec::new();
        let narrow_sd_slots: Vec<usize> = successors(Some(1_usize), |s| s.checked_mul(2))
            .take_while(|&s| s < width)
            .collect();
        for s in narrow_sd_slots {
            let mut root = states.prefix(s)?;
            let (lane_states, _) = states.parts();
            let table_root = tables.prefix(s)?;
            let mut refs = SelfDraftPoolRefs {
                graph,
                weights,
                draft: sd_w,
                lane_states: &mut lane_states[..s],
                roots: &mut root,
                lane_fp8: &mut fp8[..s],
                table_root,
                tables: &tables.rows[..s],
                external,
                lane_external,
                lane_fusion,
                nvfp4,
                attention,
                vendor,
                capacity,
                vocab: vocabulary,
            };
            narrow_graphs.push(SelfDraftGraph::build(device, &mut refs, s)?);
            sd_roots.push(root);
        }
        let (lane_states, full_roots) = states.parts();
        let mut refs = SelfDraftPoolRefs {
            graph,
            weights,
            draft: sd_w,
            lane_states,
            roots: full_roots,
            lane_fp8: fp8,
            table_root: tables.root()?,
            tables: &tables.rows,
            external,
            lane_external,
            lane_fusion,
            nvfp4,
            attention,
            vendor,
            capacity,
            vocab: vocabulary,
        };
        let full_sd = SelfDraftGraph::build(device, &mut refs, width)?;
        Ok((Some(full_sd), narrow_graphs, sd_roots))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Captures base pool graphs and optional two-pass self-draft graphs in one pass using BatchBuilder fields"
    )]
    fn build_all_graphs(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (width, capacity, vocabulary, verify): (usize, usize, usize, usize),
        (states, fp8, tables): (&mut SlotStates, &mut [NarrowCaches], &Tables),
        (external, external_rows, lane_fusion): (
            &Allocation<f32>,
            &mut ExternalRows,
            &mut Vec<Option<FusionWorkspace>>,
        ),
        (nvfp4, attention, lanes_attention, vendor): (
            &mut nvfp4_gemm::Workspace,
            &mut attention_decode::Workspace,
            &mut attention_lanes::Workspace,
            &mut Support,
        ),
        narrow_rungs: &[Rung],
        self_draft_weights: Option<&Arc<SelfDraftWeights>>,
    ) -> Result<(PoolGraphs, SelfDraftGraphs)> {
        let (mut placeholder_states, mut placeholder_fp8) = (States::new(), NarrowCaches::new());
        let mut decode_roots = if verify >= 2 {
            Vec::new()
        } else {
            narrow_decode_roots(states, narrow_rungs)?
        };
        let mut base = {
            let mut builder = batch::BatchBuilder {
                device,
                graph,
                weights,
                scratch: None,
                nvfp4,
                delegated: None,
                attention,
                states: &mut placeholder_states,
                fp8_states: &mut placeholder_fp8,
                external,
                lane_external: &mut external_rows.lanes,
                lane_external_owner: Some(&external_rows.memory),
                media_features: None,
                lane_fusion,
                tables: &tables.rows,
                capacity,
                width,
                table_root: None,
                lanes_attention: None,
                pool_vendor: Some(vendor),
            };
            Self::build_pool_graphs(
                &mut builder,
                (states, fp8, lanes_attention),
                (verify, narrow_rungs, tables.root()?),
                &mut decode_roots,
            )?
        };
        // The captured rungs read these views for as long as the pool replays them.
        base.4.append(&mut decode_roots);
        let self_draft = Self::build_self_draft_graphs(
            device,
            graph,
            weights,
            self_draft_weights,
            states,
            fp8,
            tables,
            external,
            &external_rows.lanes,
            lane_fusion,
            (nvfp4, attention, vendor),
            (width, capacity, vocabulary),
        )?;
        Ok((base, self_draft))
    }

    /// Construct a slot pool optionally carrying captured two-pass self-drafting graphs alongside
    /// its ordinary decode graph (for non-greedy and near-capacity fallbacks).
    #[expect(
        clippy::too_many_arguments,
        reason = "Pool construction binds model, geometry, readout, paging, block price, and optional self-draft weights"
    )]
    pub(crate) fn new_with_self_draft(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        width: usize,
        capacity: usize,
        hidden: usize,
        (vocabulary, verify): (usize, usize),
        kv_tokens: Option<usize>,
        block_bytes: Option<u64>,
        self_draft_weights: Option<&Arc<SelfDraftWeights>>,
    ) -> Result<Self> {
        let capacity = capacity::padded(capacity)?;
        if !valid_pool_geometry(width, capacity, hidden, vocabulary) {
            return Err(Error::invalid("slot pool width, capacity or geometry"));
        }
        reject_fused_verification(weights, verify)?;
        let plan = copy_plan(graph, weights)?;
        let budget = device
            .allocatable_memory_bytes(ColdPath::legacy_step_boundary())?
            .saturating_sub(device.profile()?.device_headroom_bytes());
        let paging = Self::paging(device, graph, weights, width, kv_tokens, block_bytes)?;
        let (mut states, mut fp8, tables) = Self::allocate_slots(
            device,
            graph,
            weights,
            (width, capacity),
            paging.as_ref(),
            budget,
        )?;
        let base_lanes = if verify >= 2 { width * verify } else { width };
        let sd_geom = self_draft_weights.map(|w| (width, w.tree_budget));
        let lanes = sd_geom.map_or(base_lanes, |(s, b)| base_lanes.max(s * b));
        let (external, mut external_rows, mut lane_fusion) =
            Self::lane_inputs(device, weights.fusion.is_some(), lanes, hidden)?;
        let mut attention = Self::pool_attention(
            device,
            graph,
            weights,
            (width, verify, capacity),
            paging.is_some(),
        )?;
        let narrow_rungs = pool_rungs(graph, width, verify);
        let mut nvfp4 = pool_workspace(
            device,
            graph,
            weights,
            (base_lanes, verify),
            &narrow_rungs,
            sd_geom,
        )?;
        let mut lanes_attention = lanes_workspace(device, graph, weights, width, verify)?;
        // The library's algorithm handles last only as long as the process, so the serving process
        // times them itself instead of reading a choice the preparation run stored.
        let mut vendor = Support::new(device).measuring();
        let (
            (decode, verify_graph, decode_narrow, narrow, narrow_roots),
            (self_draft, narrow_self_draft, narrow_sd_roots),
        ) = Self::build_all_graphs(
            device,
            graph,
            weights,
            (width, capacity, vocabulary, verify),
            (&mut states, &mut fp8, &tables),
            (&external, &mut external_rows, &mut lane_fusion),
            (
                &mut nvfp4,
                &mut attention,
                &mut lanes_attention,
                &mut vendor,
            ),
            &narrow_rungs,
            self_draft_weights,
        )?;
        Ok(Self {
            _weights: weights.owners(),
            decode,
            verify: verify_graph,
            narrow_decode: decode_narrow,
            narrow,
            active_decode: None,
            active_verify: None,
            _narrow_roots: narrow_roots,
            self_draft,
            narrow_self_draft,
            active_self_draft: None,
            _narrow_self_draft_roots: narrow_sd_roots,
            self_draft_blocks: 0,
            self_draft_tokens: 0,
            states,
            fp8,
            tables: tables.rows,
            table_memory: tables.memory,
            table_staging: PinnedUpload::slots(device, capacity.div_ceil(KV_BLOCK_TOKENS), width)?,
            plan,
            paging,
            leases: SlotLedger::new(width),
            slots: width,
            capacity,
            vocabulary,
            _external: external,
            _nvfp4: nvfp4,
            _attention: attention,
            _lanes_attention: lanes_attention,
            external_rows,
            _lane_fusion: lane_fusion,
        })
    }

    fn build_pool_graphs<'a>(
        builder: &mut batch::BatchBuilder<'a>,
        (states, fp8, lanes_attention): (
            &'a mut SlotStates,
            &mut [NarrowCaches],
            &'a mut attention_lanes::Workspace,
        ),
        (verify, narrow_rungs, table_root): (usize, &[Rung], RowMajor<'a, i32>),
        narrow_roots: &'a mut [States],
    ) -> Result<PoolGraphs> {
        if verify >= 2 {
            let lanes = lanes_enabled().then_some((lanes_attention, table_root));
            let (full, graphs, roots) =
                build_verify_graphs(builder, (states, fp8), (verify, narrow_rungs), lanes)?;
            Ok((None, Some(full), Vec::new(), graphs, roots))
        } else {
            builder.lanes_attention = Some(lanes_attention);
            let (decode, decode_narrow) = build_pool_decode(
                builder,
                states,
                fp8,
                (narrow_rungs, narrow_roots),
                table_root,
            )?;
            Ok((Some(decode), None, decode_narrow, Vec::new(), Vec::new()))
        }
    }

    fn pool_attention(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        geometry: (usize, usize, usize),
        paged: bool,
    ) -> Result<attention_decode::Workspace> {
        let (slots, verify, capacity) = geometry;
        let mut attention = attention_decode::Workspace::new(device, graph, capacity)?;
        attention.prepare_sparse(device, graph, sparse_rows(slots, verify)?)?;
        attention.prepare_pooled(device, graph, weights, geometry, paged)?;
        Ok(attention)
    }

    /// Device bytes of [`Self::lane_inputs`].
    /// # Errors
    /// Rejects a size past the byte range.
    pub(crate) fn lane_input_bytes(
        weights: &ProgramWeights,
        hidden: usize,
        lanes: usize,
    ) -> Result<u64> {
        let fused = weights.fusion.is_some();
        total([
            lane_inputs::row_bytes(hidden, 1, if fused { lanes } else { 0 }),
            ExternalRows::required_bytes(fused, lanes, hidden),
        ])
    }

    /// The shared external row, each lane's own row and each lane's fusion workspace.
    fn lane_inputs(
        device: &CudaDevice,
        fused: bool,
        lanes: usize,
        hidden: usize,
    ) -> Result<LaneInputs> {
        let external = device.runtime().zeros(hidden)?;
        let external_rows = ExternalRows::allocate(device, fused, lanes, hidden)?;
        let lane_fusion = (0..lanes)
            .map(|_| FusionWorkspace::allocate(device, hidden, fused))
            .collect::<Result<_>>()?;
        Ok((external, external_rows, lane_fusion))
    }

    /// Allocate each slot's recurrent states and KV cache, checking the running total against
    /// the device budget before the pool captures any graph.
    fn allocate_slots(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (width, capacity): (usize, usize),
        paging: Option<&Paging>,
        budget: u64,
    ) -> Result<SlotStorage> {
        let shared_sparse_bytes = paging.map_or(0, |paging| {
            paging
                .shared_sparse
                .values()
                .map(StateTensor::bytes)
                .sum::<u64>()
        });
        let paging_bytes = paging
            .map_or(0, |paging| narrow_kv::bytes(&paging.shared))
            .saturating_add(shared_sparse_bytes);
        let states = SlotStates::allocate(
            device,
            graph,
            weights,
            (width, capacity),
            paging.map(|p| &p.shared_sparse),
            budget.saturating_sub(paging_bytes),
        )?;
        let mut fp8 = Vec::with_capacity(width);
        let mut tables = Vec::with_capacity(width);
        let mut bytes = paging_bytes;
        for slot_states in states.iter() {
            // A paged slot views the shared caches; its table selects its blocks.
            let slot_fp8 = match paging {
                Some(paging) => paging.shared.clone(),
                None => narrow_kv::allocate(
                    device,
                    graph,
                    capacity,
                    (&weights.kv_scales, weights.kv_element),
                )?,
            };
            let slot_bytes = paging.map_or_else(
                || state_bytes(slot_states, &slot_fp8),
                |_| {
                    state_bytes(slot_states, &NarrowCaches::new())
                        .saturating_sub(shared_sparse_bytes)
                },
            );
            bytes = bytes
                .checked_add(slot_bytes)
                .ok_or_else(|| Error::invalid("slot pool budget overflow"))?;
            if bytes > budget {
                return Err(Error::new(
                    ErrorCode::Capacity,
                    "slot decode pool exceeds available device memory minus headroom",
                ));
            }
            fp8.push(slot_fp8);
        }
        // Each slot starts as an identity mapping over its own cache; a paged pool fills the
        // table from its shared blocks when the slot is assigned.
        let memory = metadata::identity_tables(device, capacity, width)?;
        tables.extend(memory.rows(width)?);
        Ok((
            states,
            fp8,
            Tables {
                rows: tables,
                memory,
            },
        ))
    }

    /// Order `device`'s stream after any pending auxiliary recurrent commit across every verify
    /// rung without stalling the host.
    fn wait_pending_commits(&self, device: &CudaDevice) -> Result<()> {
        if let Some(graph) = &self.verify {
            graph.wait_commit(device)?;
        }
        for graph in &self.narrow {
            graph.wait_commit(device)?;
        }
        Ok(())
    }

    /// Synchronize any auxiliary recurrent commit streams with the host.
    fn drain_pending_commits(&self) -> Result<()> {
        if let Some(graph) = &self.verify {
            graph.drain_commit()?;
        }
        for graph in &self.narrow {
            graph.drain_commit()?;
        }
        Ok(())
    }

    /// Drain in-flight detached work before the pool's buffers free.
    fn barrier(&self) -> Result<()> {
        self.drain_pending_commits()?;
        if let Some(sd) = &self.self_draft {
            sd.barrier()?;
        }
        for rung in &self.narrow_self_draft {
            rung.barrier()?;
        }
        match (&self.decode, &self.verify) {
            (Some(graph), _) => graph.barrier(),
            (None, Some(graph)) => graph.barrier(),
            (None, None) => Ok(()),
        }
    }

    #[cfg(test)]
    #[expect(
        clippy::used_underscore_binding,
        reason = "This workspace is retained for capture lifetime in production and inspected only by the graph test"
    )]
    pub(crate) const fn quant_reuse_stats(&self) -> (usize, usize) {
        self._nvfp4.quant_reuse_totals()
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn test_batched_commit(&self) -> bool {
        self.verify
            .as_ref()
            .is_some_and(SlotVerifyGraph::has_batched_commit)
    }

    #[cfg(test)]
    pub(crate) fn test_states(&self, slot: usize) -> (&States, &NarrowCaches) {
        if self
            .verify
            .as_ref()
            .is_some_and(|graph| graph.replay_held(slot) > 0)
        {
            tracing::error!(target: "infer::cuda", slot, "test_states before test_settle");
        }
        if let Err(error) = self.drain_pending_commits() {
            tracing::error!(target: "infer::cuda", %error, "test_states commit drain failed");
        }
        (&self.states[slot], &self.fp8[slot])
    }

    /// Fold every slot's replay records so [`Self::test_states`] reads committed state.
    #[cfg(test)]
    pub(crate) fn test_settle(&mut self, device: &CudaDevice) -> Result<()> {
        if let Some(graph) = self.verify.as_mut() {
            graph.settle(device, None)?;
        }
        device.drain(ColdPath::for_test())
    }

    #[cfg(test)]
    pub(crate) fn test_hidden(
        &self,
        device: &CudaDevice,
        slot: usize,
        busy: usize,
    ) -> Result<Vec<f32>> {
        // The rung that replayed: the narrowest covering the highest of `busy` low slots.
        self.narrow_decode
            .iter()
            .find(|graph| graph.width >= busy)
            .or(self.decode.as_ref())
            .ok_or_else(|| Error::invalid("test hidden needs decode pool"))?
            .test_hidden(device, slot)
    }

    /// Slots (state sets) in the pool.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.slots
    }

    /// Candidate lanes per slot when the pool speculates (`None` on a plain decode pool).
    #[must_use]
    pub fn verify(&self) -> Option<usize> {
        self.verify.as_ref().map(|graph| graph.verify)
    }

    /// Device draft features of every verify graph, narrowest first, with its slot count;
    /// see [`SlotVerifyGraph::features`].
    pub(crate) fn verify_features(&self) -> Option<Vec<(usize, Allocation<f32>)>> {
        self.narrow
            .iter()
            .chain(self.verify.as_ref())
            .map(|graph| graph.features().map(|features| (graph.slots, features)))
            .collect()
    }

    /// Device hidden buffer and per-lane row width of the verify graph the last verification
    /// replayed (or the full verify graph before any replay).
    pub(crate) fn verify_hidden(&self) -> Option<(&Allocation<f32>, usize)> {
        self.active_verify
            .and_then(|index| self.narrow.get(index))
            .or(self.verify.as_ref())
            .map(SlotVerifyGraph::hidden_allocation)
    }

    /// Slots of the verify graph the last verification replayed.
    pub(crate) fn verified_slots(&self) -> usize {
        self.active_verify
            .and_then(|index| self.narrow.get(index))
            .or(self.verify.as_ref())
            .map_or(0, |graph| graph.slots)
    }

    /// Whether decode replays can sample on the device instead of reading every lane's logits.
    pub(crate) fn decode_samples_on_device(&self) -> bool {
        self.decode
            .as_ref()
            .is_some_and(SlotDecodeGraph::samples_on_device)
    }

    /// Whether verification can sample on the device instead of reading every lane's logits.
    pub(crate) fn samples_on_device(&self) -> bool {
        self.verify
            .as_ref()
            .is_some_and(SlotVerifyGraph::samples_on_device)
    }

    /// Slots no sequence currently leases.
    #[must_use]
    pub(crate) const fn free_slots(&self) -> usize {
        self.leases.free.len()
    }

    /// Physical KV pages and pages not reserved by any request, including resident homes.
    pub(crate) fn kv_pages(&self) -> (usize, usize) {
        self.paging.as_ref().map_or_else(
            || {
                let per_slot = self.capacity.div_ceil(KV_BLOCK_TOKENS);
                (self.width() * per_slot, self.free_slots() * per_slot)
            },
            |paging| (paging.pages.capacity(), paging.pages.free_blocks()),
        )
    }

    /// The page ledger's view of the shared KV pool, with every slot's leases active; `None`
    /// when each slot owns its whole-capacity cache.
    pub(crate) fn kv_ledger(&self) -> Option<KvCacheInspection> {
        self.paging.as_ref().map(|paging| {
            paging
                .pages
                .inspect(paging.leases.iter().map(Vec::as_slice))
        })
    }

    /// Lifetime slot leases granted and returned, in slots.
    #[must_use]
    pub(crate) const fn lease_counters(&self) -> (u64, u64) {
        (self.leases.allocations, self.leases.releases)
    }

    /// Whether a sequence of `tokens` positions can run in this pool: within the slot capacity,
    /// and, when the pool pages, within its pages, so that once the others release theirs it
    /// can finish alone. A longer one keeps its private program.
    #[must_use]
    pub fn admits(&self, tokens: usize) -> bool {
        tokens <= self.capacity
            && self
                .paging
                .as_ref()
                .is_none_or(|paging| tokens.div_ceil(KV_BLOCK_TOKENS) <= paging.pages.capacity())
    }

    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Host-side state cursors of every slot.
    #[must_use]
    pub fn cursors(&self) -> &[usize] {
        match (&self.decode, &self.verify) {
            (Some(graph), _) => graph.cursors(),
            (None, Some(graph)) => graph.cursors(),
            (None, None) => &[],
        }
    }

    /// Borrow shared paged KV, recurrent roots, and the `[slots, blocks]` page table for
    /// capturing a [`super::ragged_program::RaggedProgram`]; returns `Ok(None)` when unpaged.
    ///
    /// # Errors
    /// Returns an error if the page table view cannot be constructed.
    pub(crate) fn ragged_binding(&self) -> Result<Option<RaggedStateBinding<'_>>> {
        let Some(paging) = self.paging.as_ref() else {
            return Ok(None);
        };
        let table_root = RowMajor::new(
            self.table_memory.buffer(),
            self.slots,
            self.table_memory.len() / self.slots.max(1),
        )
        .map_err(device_error)?;
        Ok(Some(RaggedStateBinding {
            slots: self.slots,
            capacity: self.capacity,
            table_root,
            kv_caches: &paging.shared,
            recurrent_roots: &self.states.roots,
        }))
    }

    /// Rejects a paged slot that leased no pages: its table still names page zero, so its rows
    /// would land in another slot's KV.
    fn require_leased_pages(&self, mut slots: impl Iterator<Item = usize>) -> Result<()> {
        if slots.any(|slot| self.slot_owned_pages(slot).is_some_and(<[i32]>::is_empty)) {
            return Err(Error::invariant("slot replay without leased KV pages"));
        }
        Ok(())
    }

    /// Physical page IDs currently owned by `slot`, or `None` when unpaged or out of range.
    #[must_use]
    pub(crate) fn slot_owned_pages(&self, slot: usize) -> Option<&[i32]> {
        self.paging
            .as_ref()
            .and_then(|paging| paging.owned.get(slot).map(Vec::as_slice))
    }

    /// Advance every graph cursor covering `slot` to `rows` after an external ragged replay.
    ///
    /// # Errors
    /// Rejects unknown slots or out-of-range cursors.
    pub(crate) fn advance_slot_cursor(&mut self, slot: usize, rows: usize) -> Result<()> {
        self.set_slot_cursors(slot, rows)
    }

    /// Take a free slot, if any remain.
    pub fn take_free(&mut self) -> Option<usize> {
        self.leases.take()
    }

    /// Lease one specific free slot; false when it is already leased.
    pub(crate) fn take_slot(&mut self, slot: usize) -> bool {
        let Some(index) = self.leases.free.iter().position(|&free| free == slot) else {
            return false;
        };
        self.leases.free.remove(index);
        self.leases.allocations = self.leases.allocations.saturating_add(1);
        true
    }

    /// Views of one slot's recurrent states and KV caches, for a program that prefills
    /// straight into the slot ([`super::program::DeviceProgram::new_on_slot`]).
    /// Every view holds an `Arc`-backed share of the memory it addresses, and replays serialize on
    /// the device stream.
    /// # Errors
    /// Rejects an unknown slot.
    pub(crate) fn slot_views(
        &self,
        slot: usize,
    ) -> Result<(States, NarrowCaches, Allocation<i32>)> {
        self.drain_pending_commits()?;
        let fp8 = self
            .fp8
            .get(slot)
            .cloned()
            .ok_or_else(|| Error::invalid("slot view index"))?;
        let state_views = self.states.lane(slot)?;
        let blocks = self.table_memory.len() / self.width();
        let table = self
            .table_memory
            .slice(slot * blocks..(slot + 1) * blocks)?;
        Ok((state_views, fp8, table))
    }

    /// Return a slot to the free set; the next bind overwrites its state prefix.
    pub fn release(&mut self, slot: usize) {
        if slot < self.width() && self.leases.release(slot) {
            self.external_rows.clear_device_hidden(slot);
            if let Some(graph) = self.verify.as_mut() {
                graph.discard(slot);
            }
            for rung in &mut self.narrow {
                if slot < rung.slots {
                    rung.discard(slot);
                }
            }
            if let Some(sd) = self.self_draft.as_mut() {
                sd.discard(slot);
            }
            for rung in &mut self.narrow_self_draft {
                if slot < rung.slots {
                    rung.discard(slot);
                }
            }
            if let Some(paging) = self.paging.as_mut()
                && let Err(error) = paging.release(slot)
            {
                tracing::error!(target: "infer::executor", %error, slot, "slot pages not released");
            }
        }
    }

    /// Whether `slot` currently holds no lease.
    #[must_use]
    pub(crate) fn slot_is_free(&self, slot: usize) -> bool {
        self.leases.free.contains(&slot)
    }

    /// Leased slots, lowest first.
    #[must_use]
    pub(crate) fn leased_slots(&self) -> Vec<usize> {
        (0..self.width())
            .filter(|slot| !self.leases.free.contains(slot))
            .collect()
    }

    /// The narrowest rung that covers `live` sequences, when a narrower graph exists.
    ///
    /// `None` means the full-width graph is already the narrowest graph that can cover that
    /// many sequences, so moving slots cannot select a narrower graph.
    #[must_use]
    pub(crate) fn narrow_rung(&self, live: usize) -> Option<usize> {
        if live == 0 {
            return None;
        }
        if self.self_draft.is_some() {
            return self
                .narrow_self_draft
                .iter()
                .map(|graph| graph.slots)
                .find(|&slots| slots >= live);
        }
        if self.verify.is_some() {
            self.narrow
                .iter()
                .map(|graph| graph.slots)
                .find(|&slots| slots >= live && slots < self.slots)
        } else {
            self.narrow_decode
                .iter()
                .map(|graph| graph.width)
                .find(|&slots| slots >= live)
        }
    }

    /// Move one slot's state, KV page ownership, cursors and external hidden rows to another
    /// slot of the same pool. The lease ledger is unchanged; a caller moving a leased slot
    /// also calls [`Self::transfer_lease`].
    ///
    /// # Errors
    /// Rejects out-of-range or identical slots, a prefix beyond capacity, uncommitted
    /// verification, a destination that still owns pages, and device failures.
    pub(crate) fn relocate_slot(
        &mut self,
        from: usize,
        to: usize,
        rows: usize,
        device: &CudaDevice,
    ) -> Result<()> {
        self.check_relocation(from, to, rows)?;
        self.settle_slot(from, device)?;
        let source = self.states.lane(from)?;
        if self.paging.is_some() {
            let has_pages = self
                .paging
                .as_ref()
                .is_some_and(|paging| !paging.owned[from].is_empty());
            if has_pages {
                self.move_pages(from, to)?;
                self.upload_table(to, device)?;
            }
            self.bind_attached(to, &source, rows, device)?;
        } else {
            let fp8 = self
                .fp8
                .get(from)
                .cloned()
                .ok_or_else(|| Error::invariant("slot relocation caches"))?;
            self.bind(to, &source, &fp8, rows, device)?;
        }
        let stride = self.external_rows.lanes.len() / self.width();
        self.external_rows.relocate(device, (from, to, stride))?;
        self.set_slot_cursors(from, 0)?;
        self.set_slot_cursors(to, rows)?;
        Ok(())
    }

    /// Move a leased slot to a free slot, transferring both its state and its lease.
    ///
    /// # Errors
    /// Rejects a source that is not leased, a destination that is leased, and any error of
    /// [`Self::relocate_slot`].
    pub(crate) fn move_leased_slot(
        &mut self,
        from: usize,
        to: usize,
        rows: usize,
        device: &CudaDevice,
    ) -> Result<()> {
        if from >= self.width()
            || to >= self.width()
            || from == to
            || self.leases.free.contains(&from)
            || !self.leases.free.contains(&to)
        {
            return Err(Error::invalid("slot lease move arguments"));
        }
        self.relocate_slot(from, to, rows, device)?;
        self.transfer_lease(from, to)
    }

    /// Transfer the lease of `from` to the free slot `to` without changing lease counters.
    ///
    /// # Errors
    /// Rejects a source that is not leased, a destination that is leased, and invalid indices.
    pub(crate) fn transfer_lease(&mut self, from: usize, to: usize) -> Result<()> {
        if from >= self.width()
            || to >= self.width()
            || from == to
            || self.leases.free.contains(&from)
            || !self.leases.free.contains(&to)
        {
            return Err(Error::invalid("slot lease transfer arguments"));
        }
        self.leases.free.retain(|&slot| slot != to);
        self.leases.free.push(from);
        Ok(())
    }

    /// Validate a relocation without moving anything; callers moving both a target and a
    /// draft pool run it for both before either move.
    ///
    /// # Errors
    /// Rejects the same preconditions as [`Self::relocate_slot`].
    pub(crate) fn check_relocation(&self, from: usize, to: usize, rows: usize) -> Result<()> {
        if from >= self.width() || to >= self.width() || from == to || rows > self.capacity {
            return Err(Error::invalid("slot relocation arguments"));
        }
        if self.slot_pending(from) || self.slot_pending(to) {
            return Err(Error::invalid(
                "slot relocation with uncommitted verification",
            ));
        }
        let Some(paging) = self.paging.as_ref() else {
            return Ok(());
        };
        if !paging.owned[to].is_empty() || !paging.leases[to].is_empty() {
            return Err(Error::invariant("slot relocation destination owns pages"));
        }
        if rows > 0 && paging.owned[from].is_empty() {
            return Err(Error::invariant("slot relocation source owns no pages"));
        }
        if paging.owned[from].len() < rows.div_ceil(KV_BLOCK_TOKENS) {
            return Err(Error::invariant("slot relocation beyond owned pages"));
        }
        Ok(())
    }

    fn slot_pending(&self, slot: usize) -> bool {
        self.verify
            .as_ref()
            .is_some_and(|graph| graph.pending(slot) != 0)
            || self.narrow.iter().any(|graph| graph.pending(slot) != 0)
    }

    /// Fold the source slot's `ReplaySSM` records into its checkpoints before copying it.
    fn settle_slot(&mut self, slot: usize, device: &CudaDevice) -> Result<()> {
        self.wait_pending_commits(device)?;
        self.verify
            .as_mut()
            .map_or(Ok(()), |graph| graph.settle(device, Some(slot)))
    }

    fn move_pages(&mut self, from: usize, to: usize) -> Result<()> {
        let paging = self
            .paging
            .as_mut()
            .ok_or_else(|| Error::invariant("slot relocation paging"))?;
        paging.owned.swap(from, to);
        paging.leases.swap(from, to);
        Ok(())
    }

    /// Give a leased slot the KV blocks for `tokens` positions and point its table at them.
    /// Unpaged pools pre-own their whole capacity. False when the shared pool lacks blocks; the
    /// caller releases the slot and the request waits.
    /// # Errors
    /// Rejects a request beyond the slot capacity and table upload failures.
    pub(crate) fn assign(
        &mut self,
        slot: usize,
        tokens: usize,
        device: &CudaDevice,
    ) -> Result<bool> {
        if tokens > self.capacity {
            return Err(Error::invalid("slot assignment beyond capacity"));
        }
        let Some(paging) = self.paging.as_mut() else {
            return Ok(true);
        };
        if !paging.assign(slot, tokens.div_ceil(KV_BLOCK_TOKENS).max(1))? {
            return Ok(false);
        }
        self.upload_table(slot, device)
    }

    /// Grow a leased slot's pages to cover `tokens` positions, keeping those it owns: a
    /// sequence leases pages as it reaches them instead of for its whole capacity. False when
    /// the shared pool lacks pages; the slot keeps what it had.
    /// # Errors
    /// Rejects growth beyond the slot capacity and table upload failures.
    pub(crate) fn grow(&mut self, slot: usize, tokens: usize, device: &CudaDevice) -> Result<bool> {
        if tokens > self.capacity {
            return Err(Error::invalid("slot growth beyond capacity"));
        }
        let Some(paging) = self.paging.as_mut() else {
            return Ok(true);
        };
        let before = paging.owned.get(slot).map_or(0, Vec::len);
        if !paging.extend(slot, tokens.div_ceil(KV_BLOCK_TOKENS).max(1))? {
            return Ok(false);
        }
        if paging.owned[slot].len() == before {
            return Ok(true);
        }
        self.upload_table(slot, device)
    }

    /// Pages a slot owns, or `None` when each slot owns its whole-capacity cache.
    pub(crate) fn slot_pages(&self, slot: usize) -> Option<usize> {
        self.paging
            .as_ref()
            .map(|paging| paging.owned.get(slot).map_or(0, Vec::len))
    }

    /// Return a slot's pages to the ledger while its lease stays held: a slot-resident
    /// sequence that resets keeps its slot but nothing it wrote.
    pub(crate) fn shed_pages(&mut self, slot: usize) -> Result<()> {
        self.external_rows.clear_device_hidden(slot);
        self.paging
            .as_mut()
            .map_or(Ok(()), |paging| paging.release(slot))
    }

    /// Keep a slot's first `tokens.len()` positions as a page-backed prefix: the ledger
    /// references the slot's whole pages under those tokens until a later allocation reclaims
    /// them. False when the pool is unpaged or the prefix is not on whole pages it owns.
    /// # Errors
    /// Propagates ledger ownership errors.
    pub(crate) fn publish_pages(&mut self, slot: usize, tokens: &[u32]) -> Result<bool> {
        let Some(paging) = self.paging.as_mut() else {
            return Ok(false);
        };
        let blocks = tokens.len() / KV_BLOCK_TOKENS;
        let Some(owned) = paging
            .leases
            .get(slot)
            .and_then(|leases| leases.get(..blocks))
        else {
            return Ok(false);
        };
        if blocks == 0 || !tokens.len().is_multiple_of(KV_BLOCK_TOKENS) {
            return Ok(false);
        }
        let bytes = paging.page_bytes.saturating_mul(blocks as u64);
        paging.pages.publish_prefix(PagePrefix {
            tokens: tokens.to_vec(),
            blocks: owned.to_vec(),
            bytes,
        })
    }

    /// Pages `slot`, or a slot that owns none yet, still needs to cover `rows` positions.
    pub(crate) fn pages_missing(&self, slot: Option<usize>, rows: usize) -> usize {
        self.paging.as_ref().map_or(0, |paging| {
            let owned = slot
                .and_then(|slot| paging.owned.get(slot))
                .map_or(0, Vec::len);
            rows.div_ceil(KV_BLOCK_TOKENS).max(1).saturating_sub(owned)
        })
    }

    /// Whether leasing `pages` more takes pages that only cached prefixes hold.
    pub(crate) fn lease_reclaims(&self, pages: usize) -> bool {
        self.paging.as_ref().is_some_and(|paging| {
            pages > paging.pages.free_blocks() && paging.pages.prefix_count() > 0
        })
    }

    /// Return the pages only the published prefix of exactly `tokens` holds.
    /// # Errors
    /// Propagates ledger ownership errors.
    pub(crate) fn drop_prefix_pages(&mut self, tokens: &[u32]) -> Result<()> {
        self.paging
            .as_mut()
            .map_or(Ok(()), |paging| paging.pages.drop_prefix(tokens))
    }

    /// Return the pages of every published prefix `keep` refuses.
    /// # Errors
    /// Propagates ledger ownership errors.
    pub(crate) fn retain_prefix_pages(&mut self, keep: impl Fn(&[u32]) -> bool) -> Result<()> {
        self.paging
            .as_mut()
            .map_or(Ok(()), |paging| paging.pages.retain_prefixes(keep))
    }

    /// Whether the ledger still holds exactly this prefix's pages.
    pub(crate) fn holds_pages(&self, tokens: &[u32]) -> bool {
        self.paging.as_ref().is_some_and(|paging| {
            paging
                .pages
                .contains_prefix_where(tokens, |prefix| prefix.tokens.len() == tokens.len())
        })
    }

    /// Map a published prefix's pages as a slot's first pages, replacing what it owned, and
    /// point its table at them. False when the ledger has reclaimed them.
    /// # Errors
    /// Propagates ledger and table upload failures.
    pub(crate) fn attach_pages(
        &mut self,
        slot: usize,
        tokens: &[u32],
        device: &CudaDevice,
    ) -> Result<bool> {
        let Some(paging) = self.paging.as_mut() else {
            return Ok(false);
        };
        let Some(prefix) = paging
            .pages
            .attach_prefix_where(tokens, tokens.len(), |prefix| {
                prefix.tokens.len() == tokens.len()
            })?
        else {
            return Ok(false);
        };
        paging.release(slot)?;
        paging.owned[slot] = prefix
            .blocks
            .iter()
            .map(|lease| i32::try_from(lease.index).map_err(device_error))
            .collect::<Result<_>>()?;
        paging.leases[slot] = prefix.blocks;
        self.upload_table(slot, device)
    }

    /// Bytes [`Self::export_published_kv`] gathers for `tokens` positions: all of them, and the
    /// most one cache takes.
    pub(crate) fn gathered_bytes(&self, tokens: usize) -> (u64, u64) {
        let (Some(caches), Some(paging)) = (self.fp8.first(), self.paging.as_ref()) else {
            return (0, 0);
        };
        let rows = caches
            .values()
            .next()
            .map_or(1, |cache| cache.layout().rows);
        let narrow = caches.values().map(NarrowState::bytes);
        let sparse = paging.shared_sparse.values().map(StateTensor::bytes);
        narrow
            .chain(sparse)
            .map(|whole| (whole / rows.max(1) as u64).saturating_mul(tokens as u64))
            .fold((0, 0), |(total, largest), bytes| {
                (total.saturating_add(bytes), largest.max(bytes))
            })
    }

    /// Gather the published narrow KV pages of `tokens` after the first `skip` tokens, a multiple
    /// of the page, into contiguous device buffers so a page-backed prefix snapshot can be demoted
    /// to host RAM before its pool evicts or retires.
    /// Each cache is handed to `each` before the next one is gathered, so only what `each` keeps
    /// takes device memory. `false` when the pool is unpaged or the ledger has already reclaimed
    /// those pages.
    /// # Errors
    /// Propagates ledger, gather-copy, or drain failures and those of `each`.
    pub(crate) fn export_published_kv(
        &mut self,
        (tokens, skip): (&[u32], usize),
        device: &CudaDevice,
        mut each: impl FnMut(TensorId, PublishedKv) -> Result<()>,
    ) -> Result<bool> {
        self.wait_pending_commits(device)?;
        let Some(paging) = self.paging.as_mut() else {
            return Ok(false);
        };
        let Some(prefix) = paging
            .pages
            .attach_prefix_where(tokens, tokens.len(), |prefix| {
                prefix.tokens.len() == tokens.len()
            })?
        else {
            return Ok(false);
        };
        let blocks: Vec<i32> = prefix
            .blocks
            .iter()
            .skip(skip / KV_BLOCK_TOKENS)
            .map(|lease| i32::try_from(lease.index).map_err(device_error))
            .collect::<Result<_>>()?;
        let rows = tokens.len().saturating_sub(skip);
        let caches = self
            .fp8
            .first()
            .ok_or_else(|| Error::invariant("slot pool has no slot caches"))?;
        let gathered = (|| -> Result<()> {
            for (id, copy) in &self.plan {
                match *copy {
                    SlotCopy::KvNarrow => {
                        let cache = caches
                            .get(id)
                            .ok_or_else(|| Error::invariant("slot export fp8 cache"))?;
                        let gathered = gather_narrow(cache, rows, Some(&blocks), device)?;
                        each(*id, PublishedKv::Narrow(gathered))?;
                    }
                    SlotCopy::SparseIndex { compress_ratio } => {
                        let pool = paging
                            .shared_sparse
                            .get(id)
                            .ok_or_else(|| Error::invariant("slot export sparse pool"))?;
                        let gathered_pool = gather_sparse_pool(
                            pool.bf16()?,
                            rows / compress_ratio,
                            compress_ratio,
                            Some(&blocks),
                            device,
                        )?;
                        each(*id, PublishedKv::Sparse(StateTensor::Bf16(gathered_pool)))?;
                    }
                    SlotCopy::Kv | SlotCopy::Whole => {}
                }
            }
            Ok(())
        })();
        // The pages may be leased again at once: whatever writes them is queued on this stream
        // after the gathers.
        paging.pages.release(&prefix.blocks)?;
        gathered?;
        Ok(true)
    }

    /// Copy one gathered cache, the `rows` positions after the first `start`, into the pages
    /// `slot` owns: the inverse of [`Self::export_published_kv`].
    /// # Errors
    /// Rejects unpaged pools, unknown caches and rows beyond the slot's pages, and propagates
    /// copy failures.
    pub(crate) fn fill_pages(
        &self,
        slot: usize,
        (id, cache): (TensorId, &PublishedKv),
        (start, rows): (usize, usize),
        device: &CudaDevice,
    ) -> Result<()> {
        self.wait_pending_commits(device)?;
        let blocks = self
            .paging
            .as_ref()
            .and_then(|paging| paging.owned.get(slot)?.get(start / KV_BLOCK_TOKENS..))
            .ok_or_else(|| Error::invariant("page fill of an unpaged slot"))?;
        device.enqueue(|transfers| match cache {
            PublishedKv::Narrow(from) => {
                let to = self
                    .fp8
                    .get(slot)
                    .and_then(|caches| caches.get(&id))
                    .ok_or_else(|| Error::invariant("page fill target cache"))?;
                Self::scatter_narrow(to, from, (rows, blocks), transfers)
            }
            PublishedKv::Sparse(from) => {
                let ratio = self.plan.iter().find_map(|(planned, copy)| match *copy {
                    SlotCopy::SparseIndex { compress_ratio } if *planned == id => {
                        Some(compress_ratio)
                    }
                    _ => None,
                });
                let to = self
                    .states
                    .get(slot)
                    .and_then(|states| states.get(&id)?.get(1));
                let (Some(ratio), Some(to)) = (ratio, to) else {
                    return Err(Error::invariant("page fill target sparse pool"));
                };
                Self::copy_sparse_pool(to, from, (rows, ratio), Some(blocks), transfers)
            }
        })
    }

    /// Point a slot's table at the pages it owns.
    fn upload_table(&mut self, slot: usize, device: &CudaDevice) -> Result<bool> {
        let Some(paging) = self.paging.as_ref() else {
            return Ok(true);
        };
        let owned = &paging.owned[slot];
        let first = *owned
            .first()
            .ok_or_else(|| Error::invariant("slot owns no pages"))?;
        let table = self
            .tables
            .get_mut(slot)
            .ok_or_else(|| Error::invariant("slot block table"))?;
        // Positions past the request's reach never resolve; point them at its first block.
        let mut entries = owned.clone();
        entries.resize(table.len(), first);
        self.table_staging.copy(device, table, &entries)?;
        Ok(true)
    }

    /// Views of the shared paged KV caches and sparse-index key pools, for the prompt worker;
    /// `None` when unpaged. The views hold the memory, so they stay valid on their own.
    /// # Errors
    /// Propagates view failures.
    pub(crate) fn kv_views(&self) -> Result<Option<SharedPagedKv>> {
        self.paging
            .as_ref()
            .map(|paging| Ok((paging.shared.clone(), paging.shared_sparse.clone())))
            .transpose()
    }

    /// The physical KV pool for a pool of `width` slots: `kv_tokens` shared positions, or
    /// `None` to give each slot its own whole-capacity cache.
    fn paging(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        width: usize,
        kv_tokens: Option<usize>,
        block_bytes: Option<u64>,
    ) -> Result<Option<Paging>> {
        let Some(tokens) = kv_tokens.filter(|_| !weights.kv_scales.is_empty()) else {
            return Ok(None);
        };
        let block = KV_BLOCK_TOKENS;
        // One page per slot keeps every slot's table addressable; nothing funds a whole context.
        let blocks = tokens.div_ceil(block).max(width);
        let shared = narrow_kv::allocate(
            device,
            graph,
            blocks * block,
            (&weights.kv_scales, weights.kv_element),
        )?;
        let shared_sparse = allocate_sparse_pools(device, graph, blocks)?;
        let bytes_per_block = match block_bytes {
            Some(bytes) => bytes,
            None => kv_block_bytes(graph, weights)?,
        };
        // The ledger prices pages in the unit the pool quote uses.
        let pages = KvPages::new(KvCacheConfig {
            namespace: LEDGER_NAMESPACE.to_vec(),
            block_size: block,
            blocks,
            bytes_per_block,
            // Every page may hold a cached prefix; allocation reclaims them before refusing. The
            // pages themselves are the bound: a limit on the entries' summed bytes would count
            // the pages a conversation's snapshots share once per snapshot and evict early.
            prefix_bytes: u64::MAX,
            max_prefixes: blocks,
        })?
        .with_eviction_policy(EvictionPolicy::ReuseAware);
        Ok(Some(Paging {
            shared,
            shared_sparse,
            pages,
            page_bytes: bytes_per_block,
            leases: vec![Vec::new(); width],
            owned: vec![Vec::new(); width],
        }))
    }

    /// Forget a slot's pending verification without freeing its lease: a slot-resident
    /// sequence that resets keeps its slot.
    pub(crate) fn discard(&mut self, slot: usize) {
        if let Some(graph) = self.verify.as_mut() {
            graph.discard(slot);
        }
        for rung in &mut self.narrow {
            if slot < rung.slots {
                rung.discard(slot);
            }
        }
        if let Some(sd) = self.self_draft.as_mut() {
            sd.discard(slot);
        }
        for rung in &mut self.narrow_self_draft {
            if slot < rung.slots {
                rung.discard(slot);
            }
        }
    }

    /// Copy a sequence's covered state into `slot`: KV token rows up to `rows` (both sides
    /// are `[kv_heads, capacity, head_dim]` with their own capacity, so each head block
    /// copies separately), conv/delta and fp8 tensors whole. The slot cursor is seeded to
    /// `rows` for the next replay.
    /// # Errors
    /// Rejects unknown slots, prefixes beyond the slot capacity, layout mismatches
    /// between source and slot tensors, or driver copy failures.
    pub fn bind(
        &mut self,
        slot: usize,
        source: &States,
        source_fp8: &NarrowCaches,
        rows: usize,
        device: &CudaDevice,
    ) -> Result<()> {
        self.bind_with(slot, source, Some(source_fp8), rows, device)
    }

    /// [`Self::bind`] for a slot whose paged KV already holds the prefix through
    /// [`Self::attach_pages`]: only unpaged state is copied.
    /// # Errors
    /// As [`Self::bind`].
    pub(crate) fn bind_attached(
        &mut self,
        slot: usize,
        source: &States,
        rows: usize,
        device: &CudaDevice,
    ) -> Result<()> {
        if self.paging.is_none() {
            return Err(Error::invariant("attached bind on an unpaged pool"));
        }
        self.bind_with(slot, source, None, rows, device)
    }

    /// `source_fp8` is `None` when the slot's pages already hold the paged KV.
    fn bind_with(
        &mut self,
        slot: usize,
        source: &States,
        source_fp8: Option<&NarrowCaches>,
        rows: usize,
        device: &CudaDevice,
    ) -> Result<()> {
        if slot >= self.width() || rows > self.capacity {
            return Err(Error::invalid("slot bind index or prefix length"));
        }
        self.wait_pending_commits(device)?;
        // The kernels resolve KV positions through this table, so it must cover the slot's
        // whole capacity.
        let blocks = i32::try_from(self.capacity.div_ceil(KV_BLOCK_TOKENS))
            .map_err(|_| Error::invalid("slot block count"))?;
        if self
            .tables
            .get(slot)
            .is_none_or(|table| i32::try_from(table.len()).ok() != Some(blocks))
        {
            return Err(Error::invariant("slot block table shape"));
        }
        // One transfer batch: the copies retain their owners together behind one event, however
        // many blocks and state tensors the slot holds.
        device.runtime().enqueue(|transfers| {
            for (id, copy) in &self.plan {
                match *copy {
                    SlotCopy::Kv => Self::copy_kv_states(
                        self.states
                            .get_mut(slot)
                            .ok_or_else(|| Error::invariant("slot states"))?,
                        source,
                        *id,
                        rows,
                        self.capacity,
                        transfers,
                    )?,
                    SlotCopy::KvNarrow => {
                        let dst = self
                            .fp8
                            .get_mut(slot)
                            .ok_or_else(|| Error::invariant("slot fp8 caches"))?;
                        match (self.paging.as_ref(), source_fp8) {
                            (Some(_), None) => {}
                            (Some(paging), Some(source_fp8)) => Self::scatter_kv_narrow(
                                dst,
                                source_fp8,
                                *id,
                                (rows, &paging.owned[slot]),
                                transfers,
                            )?,
                            (None, None) => {
                                return Err(Error::invariant("unpaged bind without KV rows"));
                            }
                            (None, Some(source_fp8)) => {
                                Self::copy_kv_narrow(
                                    dst,
                                    source_fp8,
                                    *id,
                                    rows,
                                    self.capacity,
                                    transfers,
                                )?;
                            }
                        }
                    }
                    SlotCopy::SparseIndex { compress_ratio } => {
                        let dst = self
                            .states
                            .get_mut(slot)
                            .ok_or_else(|| Error::invariant("slot states"))?;
                        let blocks = self
                            .paging
                            .as_ref()
                            .map(|paging| paging.owned[slot].as_slice());
                        Self::copy_sparse_states(
                            dst,
                            source,
                            *id,
                            (rows, compress_ratio, source_fp8.is_some()),
                            blocks,
                            transfers,
                        )?;
                    }
                    SlotCopy::Whole => Self::copy_whole(
                        self.states
                            .get_mut(slot)
                            .ok_or_else(|| Error::invariant("slot states"))?,
                        source,
                        *id,
                        transfers,
                    )?,
                }
            }
            Ok(())
        })?;
        self.set_slot_cursors(slot, rows)
    }

    /// Set every graph that covers `slot` to `rows`, clearing pending verification and
    /// replay records for the slot.
    fn set_slot_cursors(&mut self, slot: usize, rows: usize) -> Result<()> {
        match (&mut self.decode, &mut self.verify) {
            (Some(graph), _) => graph.set_cursor(slot, rows)?,
            (None, Some(graph)) => graph.set_cursor(slot, rows)?,
            (None, None) => return Err(Error::invariant("slot pool graph")),
        }
        for rung in &mut self.narrow_decode {
            if slot < rung.width {
                rung.set_cursor(slot, rows)?;
            }
        }
        for rung in &mut self.narrow {
            if slot < rung.slots {
                rung.set_cursor(slot, rows)?;
            }
        }
        if let Some(sd) = self.self_draft.as_mut() {
            sd.set_cursor(slot, rows)?;
        }
        for rung in &mut self.narrow_self_draft {
            if slot < rung.slots {
                rung.set_cursor(slot, rows)?;
            }
        }
        Ok(())
    }

    /// Whether this pool holds captured two-pass self-drafting graphs.
    #[must_use]
    pub const fn has_self_draft(&self) -> bool {
        self.self_draft.is_some()
    }

    /// Verification tree node budget when two-pass self-drafting is attached.
    #[must_use]
    pub fn self_draft_budget(&self) -> Option<usize> {
        self.self_draft.as_ref().map(|sd| sd.budget)
    }

    /// Run one back-to-back Pass-1 + tree-scorer + Pass-2 step on the narrowest rung covering
    /// every active slot in `inputs`.
    pub(crate) async fn run_self_draft_step_async(
        &mut self,
        device: &CudaDevice,
        inputs: &[SelfDraftSlotInput],
    ) -> Result<SelfDraftStepOutput> {
        let max_slot = inputs.iter().map(|i| i.slot).max().unwrap_or(0);
        let chosen = self
            .narrow_self_draft
            .iter()
            .position(|rung| rung.slots > max_slot);
        self.active_self_draft = chosen;
        let graph = match chosen {
            Some(idx) => &mut self.narrow_self_draft[idx],
            None => self
                .self_draft
                .as_mut()
                .ok_or_else(|| Error::invariant("self-draft graph missing"))?,
        };
        graph.run_step_async(device, inputs).await
    }

    /// Commit accepted tree branches on the active self-draft rung and sync every pool cursor.
    pub(crate) fn commit_self_draft_many(
        &mut self,
        device: &CudaDevice,
        commits: &[(usize, &[usize])],
    ) -> Result<()> {
        let chosen = self.active_self_draft.take();
        let graph = match chosen {
            Some(idx) => &mut self.narrow_self_draft[idx],
            None => self
                .self_draft
                .as_mut()
                .ok_or_else(|| Error::invariant("self-draft graph missing"))?,
        };
        graph.commit_many(device, commits)?;
        let step_blocks = commits.len() as u64;
        let step_tokens: u64 = commits.iter().map(|(_, p)| p.len() as u64).sum();
        self.self_draft_blocks = self.self_draft_blocks.saturating_add(step_blocks);
        self.self_draft_tokens = self.self_draft_tokens.saturating_add(step_tokens);
        #[expect(
            clippy::cast_precision_loss,
            reason = "acceptance ratio is diagnostic telemetry only"
        )]
        let mean_acceptance_length = if self.self_draft_blocks > 0 {
            self.self_draft_tokens as f64 / self.self_draft_blocks as f64
        } else {
            0.0
        };
        tracing::debug!(
            target: "infer::self_draft",
            blocks = self.self_draft_blocks,
            tokens = self.self_draft_tokens,
            mean_acceptance_length,
            "self-draft tree step committed"
        );
        for &(slot, path) in commits {
            let new_pos = self.cursors()[slot].saturating_add(path.len());
            self.set_slot_cursors(slot, new_pos)?;
        }
        Ok(())
    }

    /// Copy one slot's first `rows` positions out in a private program's layout: KV as
    /// `[kv_heads, rows, head_dim]` gathered through the slot's blocks, conv/delta whole.
    ///
    /// The inverse of [`Self::bind`], so a slot-resident sequence's prompt prefix can be kept
    /// as a snapshot and later bound into any slot or restored into a private program. The slot
    /// may already be past `rows`: `recurrent` then holds its recurrent state as it was there,
    /// and positional state keeps those rows.
    /// # Errors
    /// Rejects unknown slots, prefixes beyond the slot's blocks, layout mismatches and driver
    /// allocation or copy failures.
    pub fn export(
        &self,
        slot: usize,
        rows: usize,
        recurrent: Option<&States>,
        device: &CudaDevice,
    ) -> Result<(States, NarrowCaches)> {
        self.export_with((slot, rows), true, recurrent, device)
    }

    /// [`Self::export`] without the paged KV, for a prefix whose pages stay published in the
    /// ledger ([`Self::publish_pages`]).
    /// # Errors
    /// As [`Self::export`].
    pub(crate) fn export_unpaged(
        &self,
        slot: usize,
        rows: usize,
        recurrent: Option<&States>,
        device: &CudaDevice,
    ) -> Result<States> {
        if self.paging.is_none() {
            return Err(Error::invariant("unpaged export of an unpaged pool"));
        }
        self.export_with((slot, rows), false, recurrent, device)
            .map(|(states, _)| states)
    }

    /// Fold `slot`'s `ReplaySSM` records into its recurrent checkpoints, so [`Self::export`]
    /// and other readers outside verification see the committed state.
    /// # Errors
    /// Returns the driver error when the settle launch is rejected.
    /// Fold every slot's replay records into its state after pending commits finish, so
    /// exports read whole states.
    /// # Errors
    /// Rejects failed commit waits and settle launches.
    pub(crate) fn settle_all(&mut self, device: &CudaDevice) -> Result<()> {
        self.wait_pending_commits(device)?;
        self.verify
            .as_mut()
            .map_or(Ok(()), |graph| graph.settle(device, None))
    }

    pub(crate) fn settle(&mut self, slot: usize, device: &CudaDevice) -> Result<()> {
        self.verify
            .as_mut()
            .map_or(Ok(()), |graph| graph.settle(device, Some(slot)))
    }

    fn export_with(
        &self,
        (slot, rows): (usize, usize),
        with_kv: bool,
        recurrent: Option<&States>,
        device: &CudaDevice,
    ) -> Result<(States, NarrowCaches)> {
        if self
            .verify
            .as_ref()
            .is_some_and(|graph| graph.replay_held(slot) > 0)
        {
            return Err(Error::invariant(
                "export of a slot with unsettled replay records",
            ));
        }
        self.wait_pending_commits(device)?;
        let exported = self.export_queued((slot, rows), with_kv, recurrent, device);
        // A partial export has queued copies into tensors it is about to drop; settle them first.
        if exported.is_err() {
            device.drain(ColdPath::legacy_step_boundary())?;
        }
        exported
    }

    fn export_queued(
        &self,
        (slot, rows): (usize, usize),
        with_kv: bool,
        recurrent: Option<&States>,
        device: &CudaDevice,
    ) -> Result<(States, NarrowCaches)> {
        if slot >= self.width() || rows == 0 || rows > self.capacity {
            return Err(Error::invalid("slot export index or prefix length"));
        }
        let states = self
            .states
            .get(slot)
            .ok_or_else(|| Error::invariant("slot states"))?;
        let caches = self
            .fp8
            .get(slot)
            .ok_or_else(|| Error::invariant("slot fp8 caches"))?;
        let blocks = match &self.paging {
            Some(paging) => Some(
                paging
                    .owned
                    .get(slot)
                    .ok_or_else(|| Error::invariant("slot blocks"))?
                    .as_slice(),
            ),
            None => None,
        };
        let mut out = States::new();
        let mut out_fp8 = NarrowCaches::new();
        for (id, copy) in &self.plan {
            match *copy {
                SlotCopy::Kv => {
                    let tensors = states
                        .get(id)
                        .ok_or_else(|| Error::invariant("slot export state"))?;
                    let copies = tensors
                        .iter()
                        .map(|tensor| gather_kv(tensor.f32()?, rows, None, device).map(Into::into))
                        .collect::<Result<_>>()?;
                    out.insert(*id, copies);
                }
                SlotCopy::KvNarrow if !with_kv => {}
                SlotCopy::KvNarrow => {
                    let cache = caches
                        .get(id)
                        .ok_or_else(|| Error::invariant("slot export fp8 cache"))?;
                    out_fp8.insert(*id, gather_narrow(cache, rows, blocks, device)?);
                }
                SlotCopy::SparseIndex { compress_ratio } => {
                    let tensors = states
                        .get(id)
                        .ok_or_else(|| Error::invariant("slot export state"))?;
                    let [ring, pool] = tensors.as_slice() else {
                        return Err(Error::invariant("slot export sparse-index layout"));
                    };
                    let mut copies = vec![ring.duplicate(device)?];
                    if with_kv {
                        let gathered = gather_sparse_pool(
                            pool.bf16()?,
                            rows / compress_ratio,
                            compress_ratio,
                            blocks,
                            device,
                        )?;
                        copies.push(StateTensor::Bf16(gathered));
                    }
                    out.insert(*id, copies);
                }
                SlotCopy::Whole => {
                    let tensors = recurrent
                        .unwrap_or(states)
                        .get(id)
                        .ok_or_else(|| Error::invariant("slot export state"))?;
                    let copies = tensors
                        .iter()
                        .map(|tensor| tensor.duplicate(device))
                        .collect::<Result<_>>()?;
                    out.insert(*id, copies);
                }
            }
        }
        Ok((out, out_fp8))
    }

    /// Replay one decode step for the active lanes; see [`SlotDecodeGraph::run_lanes`].
    /// # Errors
    /// Rejects invalid lanes or positions, a speculation pool and CUDA replay failures.
    #[cfg(test)]
    pub fn run_lanes(&mut self, device: &CudaDevice, lanes: &[SlotLane]) -> Result<BatchOutput> {
        Ok(self
            .run_lanes_readout(device, lanes, LaneReadout::Host)?
            .rows)
    }

    #[cfg(test)]
    pub(crate) fn run_lanes_readout(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        readout: LaneReadout<'_>,
    ) -> Result<batch::BatchReadout> {
        block_on(self.run_lanes_readout_async(device, lanes, readout, batch::HiddenReadout::Host))
    }

    pub(crate) async fn run_lanes_readout_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        readout: LaneReadout<'_>,
        hidden_readout: batch::HiddenReadout,
    ) -> Result<batch::BatchReadout> {
        self.wait_pending_commits(device)?;
        if self
            .decode
            .as_ref()
            .is_some_and(|graph| graph.external_hidden)
            && lanes
                .iter()
                .any(|&(slot, ..)| !self.external_rows.supplied(slot))
        {
            return Err(Error::invalid("draft lane has no external hidden input"));
        }
        // Lanes only occupy low slots while few sequences are live, so the narrowest rung that
        // covers the highest busy slot replays the step without charging for every lane the
        // configured concurrency allows.
        let required = lanes
            .iter()
            .map(|&(slot, ..)| slot.saturating_add(1))
            .max()
            .unwrap_or(0);
        let selected = self
            .narrow_decode
            .iter()
            .position(|graph| graph.width >= required);
        self.active_decode = selected;
        let graph = match selected {
            Some(index) => &mut self.narrow_decode[index],
            None => self
                .decode
                .as_mut()
                .ok_or_else(|| Error::invalid("slot pool has no decode graph"))?,
        };
        // A sequence can move between the full graph and a narrow rung when concurrency
        // changes; the lane's staged position is authoritative, so restore the rung's cursor
        // before it validates the step.
        for &(slot, _, _, state_pos) in lanes {
            graph.set_cursor(slot, state_pos)?;
        }
        let hidden_readout = if graph.external_hidden {
            hidden_readout
        } else {
            batch::HiddenReadout::None
        };
        let readout = graph
            .run_lanes_readout_async(
                device,
                lanes,
                (self.capacity, self.vocabulary),
                true,
                readout,
                hidden_readout,
            )
            .await?;
        // Advance every rung to the position the step ended at, so a later step can use any
        // rung without failing its cursor check.
        let advanced: Vec<(usize, usize)> = lanes
            .iter()
            .map(|&(slot, ..)| (slot, graph.cursors()[slot]))
            .collect();
        for (slot, position) in advanced {
            if let Some(full) = self.decode.as_mut()
                && slot < full.width
            {
                full.set_cursor(slot, position)?;
            }
            for rung in &mut self.narrow_decode {
                if slot < rung.width {
                    rung.set_cursor(slot, position)?;
                }
            }
        }
        Ok(readout)
    }

    /// Replay one pooled speculation step; see [`SlotVerifyGraph::run_verify_readout`].
    /// # Errors
    /// Rejects invalid lanes or positions, a decode-only pool and CUDA replay failures.
    #[cfg(test)]
    pub fn run_verify(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
    ) -> Result<BatchOutput> {
        block_on(self.run_verify_async(device, lanes))
    }

    #[cfg(test)]
    pub(crate) async fn run_verify_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
    ) -> Result<BatchOutput> {
        Ok(self
            .run_verify_readout_async(device, lanes, LaneReadout::Host, batch::HiddenReadout::Host)
            .await?
            .rows)
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn run_verify_readout(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
        readout: LaneReadout<'_>,
    ) -> Result<batch::BatchReadout> {
        block_on(self.run_verify_readout_async(device, lanes, readout, batch::HiddenReadout::Host))
    }

    /// Start verifying `lanes` before their n-gram embedding rows are uploaded; running the same
    /// lanes finishes the round.
    /// # Errors
    /// Fails as [`SlotVerifyGraph::begin`] does, or without a verify graph.
    pub(crate) fn begin_verify(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
    ) -> Result<()> {
        let has_lead = self.verify.as_ref().is_some_and(SlotVerifyGraph::has_lead)
            || self.narrow.iter().any(SlotVerifyGraph::has_lead);
        if !has_lead {
            return Ok(());
        }
        self.wait_pending_commits(device)?;
        let limits = (self.capacity, self.vocabulary);
        self.on_verify_graph(lanes, |graph| graph.begin(device, lanes, limits))
    }

    /// Finish a round [`Self::begin_verify`] started whose embedding rows never arrived. Folding
    /// the recurrent records spans every layer, so the slots outside the round need the rest of
    /// the layers to run; the round's own sequences are lost.
    /// # Errors
    /// Fails as launches do.
    pub(crate) fn abandon_verify(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
    ) -> Result<()> {
        self.on_verify_graph(lanes, |graph| graph.abandon(device))
    }

    /// The narrow graph a round of `lanes` replays, `None` for the full graph: the first that
    /// covers its highest slot and its longest chain.
    fn verify_rung(&self, lanes: &[SlotVerifyLane]) -> Option<usize> {
        let busy = busy_slots(lanes);
        let chain = lanes.iter().map(|&(_, offset, ..)| offset + 1).max();
        self.covering_rung(busy, chain.unwrap_or(1))
    }

    fn covering_rung(&self, busy: usize, chain: usize) -> Option<usize> {
        self.narrow
            .iter()
            .position(|graph| graph.slots >= busy && graph.verify >= chain)
    }

    /// Slots and lanes per slot of the graph a round over `slots` replays when its longest chain
    /// has `chain` tokens. The round's rows are `slot * lanes + offset`.
    pub(crate) fn round_shape(&self, slots: impl Iterator<Item = usize>, chain: usize) -> Rung {
        let busy = slots.map(|slot| slot + 1).max().unwrap_or(0);
        self.covering_rung(busy, chain)
            .and_then(|index| self.narrow.get(index))
            .or(self.verify.as_ref())
            .map_or(
                Rung {
                    slots: self.slots,
                    lanes: 1,
                },
                |graph| Rung {
                    slots: graph.slots,
                    lanes: graph.verify,
                },
            )
    }

    /// Run `step` on the graph a round of `lanes` replays, keeping the full graph's cursors the
    /// timeline of record.
    fn on_verify_graph(
        &mut self,
        lanes: &[SlotVerifyLane],
        step: impl FnOnce(&mut SlotVerifyGraph) -> Result<()>,
    ) -> Result<()> {
        let rung = self.verify_rung(lanes);
        let full = self
            .verify
            .as_mut()
            .ok_or_else(|| Error::invalid("slot pool has no verify graph"))?;
        let Some(graph) = rung.and_then(|index| self.narrow.get_mut(index)) else {
            return step(full);
        };
        graph.sync_from(full);
        let result = step(graph);
        full.sync_from(graph);
        result
    }

    pub(crate) async fn run_verify_readout_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
        readout: LaneReadout<'_>,
        hidden_readout: batch::HiddenReadout,
    ) -> Result<batch::BatchReadout> {
        self.require_leased_pages(lanes.iter().map(|&(slot, ..)| slot))?;
        self.wait_pending_commits(device)?;
        self.active_verify = self.verify_rung(lanes);
        let full = self
            .verify
            .as_mut()
            .ok_or_else(|| Error::invalid("slot pool has no verify graph"))?;
        let Some(graph) = self.active_verify.map(|index| &mut self.narrow[index]) else {
            return full
                .run_verify_readout_async(
                    device,
                    lanes,
                    (self.capacity, self.vocabulary),
                    readout,
                    hidden_readout,
                )
                .await;
        };
        graph.sync_from(full);
        let readout = graph
            .run_verify_readout_async(
                device,
                lanes,
                (self.capacity, self.vocabulary),
                readout,
                hidden_readout,
            )
            .await;
        full.sync_from(graph);
        readout
    }

    /// Run `commit` on the graph the last verification replayed, keeping the full graph's
    /// cursors the timeline of record.
    fn commit_active(
        &mut self,
        commit: impl FnOnce(&mut SlotVerifyGraph) -> Result<()>,
    ) -> Result<()> {
        let full = self
            .verify
            .as_mut()
            .ok_or_else(|| Error::invalid("slot pool has no verify graph"))?;
        let Some(graph) = self
            .active_verify
            .and_then(|index| self.narrow.get_mut(index))
        else {
            return commit(full);
        };
        graph.sync_from(full);
        let result = commit(graph);
        full.sync_from(graph);
        result
    }

    /// Commit one slot's accepted candidates; see [`SlotVerifyGraph::commit`].
    /// # Errors
    /// Rejects unknown slots, out-of-range counts and CUDA restore failures.
    pub fn commit_verify(
        &mut self,
        device: &CudaDevice,
        slot: usize,
        accepted: usize,
    ) -> Result<()> {
        self.wait_pending_commits(device)?;
        self.commit_active(|graph| graph.commit(device, slot, accepted))
    }

    /// Commit independent accepted prefixes in one pooled update.
    /// # Errors
    /// Rejects unknown or duplicate slots, invalid counts and CUDA restore failures.
    pub(crate) fn commit_verify_many(
        &mut self,
        device: &CudaDevice,
        commits: &[(usize, usize)],
    ) -> Result<()> {
        if let [(slot, accepted)] = commits {
            return self.commit_verify(device, *slot, *accepted);
        }
        self.wait_pending_commits(device)?;
        self.commit_active(|graph| graph.commit_many(device, commits))
    }

    /// Copy the covered token-row prefix of one KV state family into the slot.
    fn copy_kv_states(
        dst: &mut States,
        src: &States,
        id: TensorId,
        rows: usize,
        slot_capacity: usize,
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        let src_tensors = src
            .get(&id)
            .ok_or_else(|| Error::invariant("slot bind source state"))?;
        let dst_tensors = dst
            .get_mut(&id)
            .ok_or_else(|| Error::invariant("slot bind target state"))?;
        if src_tensors.len() != dst_tensors.len() {
            return Err(Error::invariant("slot bind state tensors"));
        }
        for (dst, src) in dst_tensors.iter().zip(src_tensors) {
            Self::copy_kv_tensor(dst.f32()?, src.f32()?, rows, slot_capacity, transfers)?;
        }
        Ok(())
    }

    /// Copy a contiguous `[kv_heads, capacity, head_dim]` narrow cache's first `rows` positions
    /// into a paged slot's blocks, block by block. A slot-resident program's views are the
    /// slot's own blocks and move nothing.
    fn scatter_kv_narrow(
        dst: &NarrowCaches,
        src: &NarrowCaches,
        id: TensorId,
        (rows, blocks): (usize, &[i32]),
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        let from = src
            .get(&id)
            .ok_or_else(|| Error::invariant("slot bind source narrow cache"))?;
        let to = dst
            .get(&id)
            .ok_or_else(|| Error::invariant("slot bind target narrow cache"))?;
        Self::scatter_narrow(to, from, (rows, blocks), transfers)
    }

    /// [`Self::scatter_kv_narrow`] for one cache.
    fn scatter_narrow(
        to: &NarrowState,
        from: &NarrowState,
        (rows, blocks): (usize, &[i32]),
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        match (to, from) {
            (NarrowState::Fp8(to), NarrowState::Fp8(from)) => {
                Self::scatter_typed(to, from, (rows, blocks), transfers)
            }
            (NarrowState::F16(to), NarrowState::F16(from)) => {
                Self::scatter_typed(to, from, (rows, blocks), transfers)
            }
            (NarrowState::Bf16(to), NarrowState::Bf16(from)) => {
                Self::scatter_typed(to, from, (rows, blocks), transfers)
            }
            (NarrowState::NvFp4(to), NarrowState::NvFp4(from)) => {
                Self::scatter_typed(to, from, (rows, blocks), transfers)
            }
            _ => Err(Error::invariant("slot bind between KV cache elements")),
        }
    }

    /// [`Self::scatter_narrow`] for one element type.
    fn scatter_typed<T: KvStore>(
        to: &KvState<T>,
        from: &KvState<T>,
        (rows, blocks): (usize, &[i32]),
        transfers: &Transfers<'_>,
    ) -> Result<()>
    where
        T::Marker: Width,
    {
        let block = KV_BLOCK_TOKENS;
        if rows.div_ceil(block) > blocks.len() {
            return Err(Error::invariant("slot bind beyond assigned blocks"));
        }
        if to.same_memory(from) {
            return Ok(());
        }
        let (target, source) = (to.layout, from.layout);
        if (target.heads, target.dim) != (source.heads, source.dim) || source.rows < rows {
            return Err(Error::invariant("slot bind paged KV layout"));
        }
        // Runs count buffer elements, so a packed row moves as its bytes.
        let [_, _, dim] = to.dims()?;
        let mut runs = Vec::new();
        for head in 0..target.heads {
            for (index, &physical) in blocks.iter().enumerate().take(rows.div_ceil(block)) {
                let count = block.min(rows - index * block);
                let physical = usize::try_from(physical).map_err(device_error)?;
                runs.push((
                    (head * target.rows + physical * block) * dim,
                    (head * source.rows + index * block) * dim,
                    count * dim,
                ));
            }
        }
        let operand = |memory| buffer(memory).map_err(device_error);
        copy_runs(
            transfers,
            operand(&to.keys)?,
            operand(&from.keys)?,
            runs.iter().copied(),
        )?;
        copy_runs(
            transfers,
            operand(&to.values)?,
            operand(&from.values)?,
            runs,
        )
    }

    /// Narrow-cache twin of [`Self::copy_kv_states`].
    fn copy_kv_narrow(
        dst: &NarrowCaches,
        src: &NarrowCaches,
        id: TensorId,
        rows: usize,
        slot_capacity: usize,
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        let from = src
            .get(&id)
            .ok_or_else(|| Error::invariant("slot bind source fp8 cache"))?;
        let to = dst
            .get(&id)
            .ok_or_else(|| Error::invariant("slot bind target fp8 cache"))?;
        // A slot-resident program's views are the slot's own storage: nothing to move.
        if to.same_memory(from) {
            return Ok(());
        }
        if to.layout().rows != slot_capacity {
            return Err(Error::invariant("slot bind KV layout"));
        }
        to.copy_prefix_in(transfers, from, rows)
    }

    /// One KV tensor's covered rows. Captured KV state is head-major
    /// `[kv_heads, capacity, head_dim]` and the two sides differ in capacity, so the
    /// token prefix moves per head block with each side's own stride. Anything but that
    /// exact layout is an invariant violation, never a silent partial copy.
    fn copy_kv_tensor(
        dst: &Shaped<f32>,
        src: &Shaped<f32>,
        rows: usize,
        slot_capacity: usize,
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        // A slot-resident program's views are the slot's own storage: nothing to move.
        if dst.same_memory(src) {
            return Ok(());
        }
        // Pool caches are stored flat, so the head axis comes from the program side of the copy.
        let shaped = if dst.dims().len() == KV_STATE_DIMS {
            dst.dims()
        } else {
            src.dims()
        };
        if shaped.len() != KV_STATE_DIMS {
            return Err(Error::invariant("slot bind KV layout"));
        }
        let (heads, head_dim) = (shaped[0], shaped[2]);
        let row_elements = heads * head_dim;
        if row_elements == 0
            || dst.len() != row_elements * slot_capacity
            || src.len() < row_elements * rows
            || !src.len().is_multiple_of(row_elements)
        {
            return Err(Error::invariant("slot bind KV layout"));
        }
        let dst_stride = slot_capacity
            .checked_mul(head_dim)
            .ok_or_else(|| Error::invalid("slot bind copy overflow"))?;
        let src_stride = src.len() / heads;
        let elements = rows
            .checked_mul(head_dim)
            .ok_or_else(|| Error::invalid("slot bind copy overflow"))?;
        let runs = (0..heads)
            .map(|head| {
                let overflow = || Error::invalid("slot bind copy overflow");
                Ok((
                    head.checked_mul(dst_stride).ok_or_else(overflow)?,
                    head.checked_mul(src_stride).ok_or_else(overflow)?,
                    elements,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        copy_runs(
            transfers,
            buffer(dst).map_err(device_error)?,
            buffer(src).map_err(device_error)?,
            runs,
        )
    }

    /// Copy one sparse-index state family: always copy `k_raw_ring`, and copy/scatter `k_pool`
    /// unless `with_pool` is false (pages already attached in the shared pool).
    fn copy_sparse_states(
        dst: &mut States,
        src: &States,
        id: TensorId,
        (rows, compress_ratio, with_pool): (usize, usize, bool),
        blocks: Option<&[i32]>,
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        let src_tensors = src
            .get(&id)
            .ok_or_else(|| Error::invariant("slot bind source sparse state"))?;
        let dst_tensors = dst
            .get_mut(&id)
            .ok_or_else(|| Error::invariant("slot bind target sparse state"))?;
        let [dst_ring, dst_pool] = dst_tensors.as_slice() else {
            return Err(Error::invariant("slot bind target sparse layout"));
        };
        let src_ring = src_tensors
            .first()
            .ok_or_else(|| Error::invariant("slot bind source sparse ring"))?;
        if src_ring.len() != dst_ring.len() {
            return Err(Error::invariant("slot bind sparse ring size"));
        }
        if !dst_ring.same_memory(src_ring) {
            dst_ring.copy_in(transfers, src_ring)?;
        }
        if !with_pool {
            return Ok(());
        }
        let src_pool = src_tensors
            .get(1)
            .ok_or_else(|| Error::invariant("slot bind source sparse pool"))?;
        Self::copy_sparse_pool(
            dst_pool,
            src_pool,
            (rows, compress_ratio),
            blocks,
            transfers,
        )
    }

    /// Copy the pooled keys of the first `rows` positions, into `blocks` when paged.
    fn copy_sparse_pool(
        dst_pool: &StateTensor,
        src_pool: &StateTensor,
        (rows, compress_ratio): (usize, usize),
        blocks: Option<&[i32]>,
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        if dst_pool.same_memory(src_pool) {
            return Ok(());
        }
        let pooled_blocks = rows / compress_ratio;
        if pooled_blocks == 0 {
            return Ok(());
        }
        let (to, from) = (dst_pool.bf16()?, src_pool.bf16()?);
        let (&[1, dst_blocks, dim], &[1, src_blocks, src_dim]) = (to.dims(), from.dims()) else {
            return Err(Error::invariant("slot bind sparse pool layout"));
        };
        if dim != src_dim || src_blocks < pooled_blocks {
            return Err(Error::invariant("slot bind sparse pool dimensions"));
        }
        let blocks_per_page = KV_BLOCK_TOKENS / compress_ratio;
        let mut runs = Vec::new();
        match blocks {
            None => {
                if dst_blocks < pooled_blocks {
                    return Err(Error::invariant("slot bind unpaged sparse pool capacity"));
                }
                runs.push((0, 0, pooled_blocks * dim));
            }
            Some(pages) => {
                if pooled_blocks.div_ceil(blocks_per_page) > pages.len() {
                    return Err(Error::invariant("slot bind sparse pool beyond pages"));
                }
                for (index, &page) in pages
                    .iter()
                    .enumerate()
                    .take(pooled_blocks.div_ceil(blocks_per_page))
                {
                    let start = index * blocks_per_page;
                    let count = blocks_per_page.min(pooled_blocks - start);
                    let page = usize::try_from(page).map_err(device_error)?;
                    runs.push((page * blocks_per_page * dim, start * dim, count * dim));
                }
            }
        }
        copy_runs(
            transfers,
            buffer(to).map_err(device_error)?,
            buffer(from).map_err(device_error)?,
            runs,
        )
    }

    /// Copy one conv/delta state family whole; both sides share one capacity-free layout.
    fn copy_whole(
        dst: &mut States,
        src: &States,
        id: TensorId,
        transfers: &Transfers<'_>,
    ) -> Result<()> {
        let src_tensors = src
            .get(&id)
            .ok_or_else(|| Error::invariant("slot bind source state"))?;
        let dst_tensors = dst
            .get_mut(&id)
            .ok_or_else(|| Error::invariant("slot bind target state"))?;
        if src_tensors.len() != dst_tensors.len() {
            return Err(Error::invariant("slot bind state tensors"));
        }
        for (dst, src) in dst_tensors.iter().zip(src_tensors) {
            if src.len() != dst.len() {
                return Err(Error::invariant("slot bind tensor size"));
            }
            if !dst.same_memory(src) {
                dst.copy_in(transfers, src)?;
            }
        }
        Ok(())
    }
}

/// Slots a verify graph must cover to run `lanes`.
fn busy_slots(lanes: &[SlotVerifyLane]) -> usize {
    lanes.iter().map(|&(slot, ..)| slot + 1).max().unwrap_or(0)
}

impl Drop for SlotPool {
    fn drop(&mut self) {
        // Detached draft catch-up replays and verify restores may still be in flight on
        // the graph stream; the pool's states and arenas must not free beneath them.
        if let Err(error) = self.barrier() {
            tracing::error!(target: "infer::cuda", %error, "CUDA slot pool drop barrier failed");
        }
    }
}

mod draft;

#[cfg(test)]
mod tests;
