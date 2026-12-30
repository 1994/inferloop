//! `block-draft` block drafting beside the target's pooled verification.
//!
//! The draft reads the target through one fused feature per committed token (the target graph's
//! `features` result). Every feature is turned into draft K/V once, in [`Engine::ingest_prompt_slice`] or
//! [`Engine::ingest_verified`], and lands in its sequence's sliding-window ring; a proposal then
//! runs the five draft layers over one block `[anchor, mask * (block - 1)]` per pooled slot, picks
//! the top candidates of every masked row from the target's head and walks the selector lattice.
//! Rings belong to sequences, not pool slots, because a prompt is ingested before its sequence
//! is bound to a slot.
mod budget;
mod head;
mod spine;
mod weights;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::{Allocation, Graph, Packer, Parked};
use infer_cuda_kernels::contract::{
    Buffer, DRAFT_KEY_TILE as KEY_TILE, DRAFT_ROW_TILE as ROW_TILE, DenseSegment, Draft,
    DraftAddNorm, DraftAttention, DraftContextSplit, DraftConv, DraftNorm, DraftProjection,
    DraftRingStore, DraftRope, DraftSplit, DraftTop, DraftWalk, Kernels, LMHEAD_MAX_BATCH_ROWS,
    LMHEAD_MAX_TOPK, LMHEAD_TOP_BLOCKS, LmHeadTopKBuffers, MAX_DENSE_SEGMENT_ROWS,
    Partials as AttentionPartials, Projection, Recording, RowsKernel, RowsPlan, SegmentWeight,
    draft::{DraftDraws, DraftPrepareRead},
    stacked_mma_serves,
};
pub use weights::DraftWeights;

use super::projection_lowering::Lowering;
use super::projection_lowering::Mode;
use super::projection_lowering::lower;
use crate::buffers::buffer;
use crate::device::cublaslt::Support;
use crate::device::{ColdPath, CudaDevice, PinnedUpload, Readbacks, device_error as error};
use crate::kernel_source::runtime::DType;
use crate::kernel_source::runtime::bf16;
use crate::mlp::{Matrix, ProjectionWeight};
use crate::resident::weights::format::Format;
use crate::tuning::attention::decode::grouped_parts_for;
#[cfg(test)]
pub use budget::GeometryQuote;
use head::LibraryHead;
use infer_core::{Error, Result};
use infer_ir::KvCacheEncoding;
use infer_sampling::DraftTable;
use infer_speculation::draft_uniform;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use weights::DraftSelector;
#[cfg(test)]
pub use weights::Geometry;
#[cfg(not(test))]
use weights::Geometry;
#[cfg(test)]
use weights::SpineGeometry;

/// Channels one embedding or convolution block handles.
const CHANNEL_TILE: usize = 512;
/// Vocabulary entries one top-k block reduces.
const TOP_BLOCK: usize = 2048;
/// Vocabulary tile width of one fused INT8 top-k block (`m16n8k16`).
const EXACT_TOPK_ROW_TILE: usize = 16;

/// Partial candidate ID buffer length for fused INT8 `lm_head` top-k, when applicable.
pub(super) fn exact_topk_id_elements(
    rows: usize,
    vocabulary: usize,
    top_k: usize,
) -> Option<usize> {
    if !(1..=LMHEAD_MAX_BATCH_ROWS).contains(&rows) || !(1..=LMHEAD_MAX_TOPK).contains(&top_k) {
        return None;
    }
    let blocks = LMHEAD_TOP_BLOCKS.min(vocabulary.div_ceil(EXACT_TOPK_ROW_TILE));
    let partials = rows.checked_mul(blocks)?.checked_mul(top_k)?;
    let stats = rows.checked_mul(2)?;
    if rows.checked_mul(vocabulary)? < stats.checked_add(partials)? {
        return None;
    }
    Some(partials)
}
/// Prompt features one ingestion replay consumes.
const PROMPT_ROWS: usize = 256;
/// Output width ceiling for deterministic BF16 MMA Split-K scratch in draft graphs (`8 * rows * 4096`).
const DRAFT_MMA_SPLIT_SCRATCH_WIDTH: usize = 8 * 4096;
/// Extra pinned metadata upload slots reserved for an internal prefix boundary split.
const PROMPT_BOUNDARY_UPLOAD_SLACK: usize = 2;

/// Pinned metadata upload slots a prompt ingestion queues before the step fence: the active
/// `prefill_width` split into [`PROMPT_ROWS`] replays, plus slack for an internal prefix
/// boundary split.
#[must_use]
pub const fn prompt_uploads(prefill_width: usize) -> usize {
    let replays = prefill_width.div_ceil(PROMPT_ROWS);
    let base = if replays == 0 { 1 } else { replays };
    base + PROMPT_BOUNDARY_UPLOAD_SLACK
}

/// Per-row and per-slot fields of the proposal metadata, in upload order.
#[derive(Clone, Copy)]
enum Field {
    Tokens,
    Positions,
    RowRings,
    /// F32 bits each row draws its token with.
    Uniforms,
    Bases,
    Anchors,
    SlotRings,
    /// F32 bits of each slot's sampling temperature; zero takes the best candidate.
    Temperatures,
    /// F32 bits of each slot's nucleus mass.
    TopPs,
}

/// Row fields precede the slot fields in the proposal metadata.
const ROW_FIELDS: usize = 4;
/// Slot fields follow the row fields in the proposal metadata.
const SLOT_FIELDS: usize = 5;

/// Elements of the proposal metadata for `rows` rows over `slots` slots.
const fn meta_len(rows: usize, slots: usize) -> usize {
    ROW_FIELDS * rows + SLOT_FIELDS * slots
}

/// Element range of one metadata field.
const fn meta_range(field: Field, rows: usize, slots: usize) -> Range<usize> {
    let index = field as usize;
    let (offset, len) = if index < ROW_FIELDS {
        (index * rows, rows)
    } else {
        (ROW_FIELDS * rows + (index - ROW_FIELDS) * slots, slots)
    };
    offset..offset + len
}

/// Elements of what one pass over `rows` rows hands the host.
const fn drawn_len(rows: usize, top_k: usize) -> usize {
    rows + 2 * rows * top_k
}

/// Split-K partials keyed by `(N, K)`: the buffer, its split count and K tiles per split.
type Partials = BTreeMap<(usize, usize), (Allocation<f32>, usize, usize)>;

/// One sequence's place in the rings and how much of its timeline the draft has seen.
#[derive(Debug)]
pub struct Cursor {
    pub ring: usize,
    /// Positions `0..context` have draft K/V in the ring.
    pub context: usize,
}

/// Device-resident snapshot of one sequence's `block-draft` context ring for prefix caching.
pub struct RingSnapshot {
    keys: Vec<Allocation<bf16>>,
    values: Vec<Allocation<bf16>>,
    rows: usize,
    context: usize,
    kv_heads: usize,
    head_dim: usize,
    ring_stride: usize,
    /// Total device bytes held by this snapshot.
    pub bytes: u64,
}

impl RingSnapshot {
    /// Logical target context length covered by this ring snapshot.
    #[must_use]
    pub const fn context(&self) -> usize {
        self.context
    }

    /// Number of trailing context rows stored in this ring snapshot.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Park this device-resident ring snapshot in host memory so VRAM can be reclaimed without
    /// discarding the draft context. Queues the copies without waiting for them.
    ///
    /// # Errors
    /// Propagates host allocation failures and copies the driver does not enqueue.
    pub fn to_host(&self, packer: &mut Packer<'_>) -> Result<HostRingSnapshot> {
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut values = Vec::with_capacity(self.values.len());
        for (layer_k, layer_v) in self.keys.iter().zip(&self.values) {
            keys.push(packer.park(layer_k)?);
            values.push(packer.park(layer_v)?);
        }
        Ok(HostRingSnapshot {
            keys,
            values,
            rows: self.rows,
            context: self.context,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            ring_stride: self.ring_stride,
            bytes: self.bytes,
        })
    }
}

/// Host-resident snapshot of one sequence's `block-draft` context ring for tiered prefix offload.
pub struct HostRingSnapshot {
    keys: Vec<Parked<bf16>>,
    values: Vec<Parked<bf16>>,
    rows: usize,
    context: usize,
    kv_heads: usize,
    head_dim: usize,
    ring_stride: usize,
    /// Total host bytes held by this snapshot.
    pub bytes: u64,
}

impl HostRingSnapshot {
    /// Logical target context length covered by this host ring snapshot.
    #[must_use]
    pub const fn context(&self) -> usize {
        self.context
    }

    /// Promote this host-resident ring snapshot back into device memory.
    ///
    /// # Errors
    /// Propagates device allocation or host-to-device transfer failures.
    pub fn to_device(&self, device: &CudaDevice) -> Result<RingSnapshot> {
        let runtime = device.runtime();
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut values = Vec::with_capacity(self.values.len());
        for (layer_k, layer_v) in self.keys.iter().zip(&self.values) {
            keys.push(layer_k.restore(&runtime)?);
            values.push(layer_v.restore(&runtime)?);
        }
        Ok(RingSnapshot {
            keys,
            values,
            rows: self.rows,
            context: self.context,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            ring_stride: self.ring_stride,
            bytes: self.bytes,
        })
    }
}

/// Per-layer K/V rings, `[kv_heads, rings * ring, head_dim]` each.
struct Rings {
    keys: Vec<Allocation<bf16>>,
    values: Vec<Allocation<bf16>>,
    /// Rows of one ring: the window plus one block, in whole key tiles.
    ring: usize,
    count: usize,
    free: Vec<usize>,
}

/// K/V projection of target features for `rows` rows.
struct Ingest {
    rows: usize,
    /// `[rows]` ring ids then `[rows]` positions; a negative position skips the row.
    meta: Allocation<i32>,
    normed: Allocation<f32>,
    k: Allocation<f32>,
    v: Allocation<f32>,
    k_normed: Allocation<f32>,
    k_rotated: Allocation<f32>,
    /// Deterministic Split-K partials for narrow BF16 MMA `K+V` ingest when `rows <= 16`.
    mma_scratch: Option<Allocation<f32>>,
}

/// Prompt ingestion owns its feature rows; the target's prompt graph writes elsewhere.
struct PromptIngest {
    features: Allocation<f32>,
    work: Ingest,
    graph: Graph,
    uploads: PinnedUpload<i32>,
}

/// Verified-row ingestion reads the pooled verify graph's feature rows in place.
struct VerifiedIngest {
    graph: Graph,
    work: Ingest,
    uploads: PinnedUpload<i32>,
    _features: Allocation<f32>,
}

struct BlockDraftProposeBuffers {
    coefficients: Allocation<f32>,
    conv: Allocation<f32>,
    selector: Allocation<f32>,
}

/// Activations of one block proposal for `slots` slots.
struct ProposeBuffers {
    slots: usize,
    rows: usize,
    /// `[rows]` tokens, `[rows]` positions, `[rows]` ring ids, `[slots]` block bases,
    /// `[slots]` anchors, `[slots]` ring ids.
    meta: Allocation<i32>,
    stream: [Allocation<f32>; 2],
    normed: Allocation<f32>,
    block_draft: Option<BlockDraftProposeBuffers>,
    spine: Option<spine::SpineProposeBuffers>,
    q: Allocation<f32>,
    k: Allocation<f32>,
    v: Allocation<f32>,
    q_normed: Allocation<f32>,
    k_normed: Allocation<f32>,
    q_rotated: Allocation<f32>,
    k_rotated: Allocation<f32>,
    attention: Allocation<f32>,
    projected: Allocation<f32>,
    gate: Allocation<f32>,
    up: Allocation<f32>,
    activated: Allocation<f32>,
    logits: Allocation<f32>,
    partial_values: Allocation<f32>,
    partial_ids: Allocation<i32>,
    unary: Allocation<f32>,
    candidates: Allocation<i32>,
    /// What one pass hands the host: a token per row, then the distributions they were drawn from
    /// (`[rows, 2, top_k]`: candidate ids and the bits of their F32 probabilities).
    drawn: Allocation<i32>,
    /// Split-K partials keyed by `(N, K)` of the narrow FP8 projections: buffer, splits and
    /// K tiles per split.
    partials: Partials,
    /// Deterministic Split-K partials for narrow BF16 MMA projections when `rows <= 16`.
    mma_scratch: Option<Allocation<f32>>,
    /// Partial candidate IDs for fused INT8 `lm_head` top-k when `rows <= 8` and `top_k <= 16`.
    exact_topk_ids: Option<Allocation<i32>>,
    /// Split-KV partials of the stacked block attention, when the geometry has one.
    context: Option<ContextSplit>,
}

/// F32 partials that split each slot's draft context across CTAs; see [`context_parts`].
struct ContextSplit {
    numerator: Allocation<f32>,
    maxima: Allocation<f32>,
    sums: Allocation<f32>,
    parts: usize,
}

/// Parts each slot's draft context splits into for `slots` slots, when a stacked tensor-core
/// kernel serves the block's rows times the query group: about one and a half waves of
/// `(KV head, slot)` CTAs, as the target's grouped decode.
pub(super) fn context_parts(g: &Geometry, slots: usize, multiprocessors: usize) -> Option<usize> {
    let group = g.heads.checked_div(g.kv_heads)?;
    stacked_mma_serves(
        g.block.checked_mul(group)?,
        g.head_dim,
        KvCacheEncoding::Bf16,
    )
    .then(|| grouped_parts_for(g.heads, g.kv_heads, multiprocessors, slots))
    .flatten()
}

/// Partial rows of [`ContextSplit`]: one per query row, head and part.
pub(super) fn context_rows(g: &Geometry, slots: usize, parts: usize) -> Option<usize> {
    slots
        .checked_mul(g.block)?
        .checked_mul(g.heads)?
        .checked_mul(parts)
}

struct Propose {
    graph: Graph,
    buffers: ProposeBuffers,
    /// Serves the graph's vocabulary head, when it is FP8.
    _head: Option<LibraryHead>,
    uploads: PinnedUpload<i32>,
    readbacks: Readbacks<i32>,
    upload: Vec<i32>,
}

/// How a block draws its tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub request: u64,
}

/// One slot's block request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockRequest {
    pub slot: usize,
    /// The sequence's ring.
    pub ring: usize,
    /// The token the block follows, and its position.
    pub anchor: u32,
    pub position: usize,
    /// Absent, the block holds the best candidate of each position.
    pub sampling: Option<BlockSampling>,
}

/// The blocks one pass proposes.
#[derive(Debug, Default)]
pub struct Blocks {
    /// The proposed tokens of each request, in request order.
    pub tokens: Vec<Vec<u32>>,
    /// The distributions they were drawn from, by pooled verify lane.
    pub drafts: DraftTable,
}

/// One verified run of feature rows to ingest: first lane in the verify graph, ring, first
/// position and row count.
pub type VerifiedRows = (usize, usize, usize, usize);

/// The pooled graphs captured against one verify graph of `slots` slots.
struct Pooled {
    slots: usize,
    propose: Propose,
    verified: VerifiedIngest,
}

/// Requests per one a pass did not foresee, below which drafting them all anew pays. A pass costs
/// about a tenth of a step, and a sequence left without a draft loses most of its step.
const FORESEEN_REQUESTS: usize = 6;

/// A drafting pass submitted before its step was scheduled.
struct Ahead {
    /// Slots of the graph that runs it.
    slots: usize,
    requests: Vec<BlockRequest>,
}

impl Ahead {
    fn drafted(&self, request: &BlockRequest) -> bool {
        self.requests.contains(request)
    }

    /// Drop the request drafted from `ring`: its rows no longer hold the sequence the pass read.
    fn forget(&mut self, ring: usize) {
        self.requests.retain(|request| request.ring != ring);
    }

    /// Whether so few of `requests` were not foreseen that they go without a draft for one step.
    fn serves(&self, requests: &[BlockRequest]) -> bool {
        let missed = requests
            .iter()
            .filter(|request| !self.drafted(request))
            .count();
        missed * FORESEEN_REQUESTS < requests.len()
    }
}

/// Draft state shared by every sequence of one executor.
pub struct Engine {
    /// Verified blocks and the tokens they committed, for the acceptance-length report.
    verified_blocks: u64,
    committed_tokens: u64,
    // Graphs drop before the buffers and rings their kernels reference.
    /// One proposal and ingestion pair per pooled verify graph, narrowest first.
    pooled: Vec<Pooled>,
    /// The pass drafting for a step not scheduled yet.
    ahead: Option<Ahead>,
    prompt: PromptIngest,
    rings: Rings,
    weights: Arc<DraftWeights>,
    kernels: Kernels,
    /// The vendor GEMM for wide dense projections; its narrowing scratch outlives the graphs.
    vendor: RefCell<Support>,
}

impl Engine {
    /// Allocate `rings` sequence rings and capture prompt ingestion sized for `prefill_width`.
    /// # Errors
    /// Rejects an empty ring count and reports CUDA allocation or capture failures.
    pub fn new(
        device: &CudaDevice,
        weights: Arc<DraftWeights>,
        rings: usize,
        prefill_width: usize,
    ) -> Result<Self> {
        if rings == 0 {
            return Err(Error::invalid("block-draft needs at least one ring"));
        }
        let geometry = weights.geometry;
        let ring = (geometry.window + geometry.block).div_ceil(KEY_TILE) * KEY_TILE;
        let shape = [geometry.kv_heads, rings * ring, geometry.head_dim];
        let layers = weights.layers.len();
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        for _ in 0..layers {
            keys.push(zeros::<bf16>(device, &shape)?);
            values.push(zeros::<bf16>(device, &shape)?);
        }
        let rings = Rings {
            keys,
            values,
            ring,
            count: rings,
            free: (0..rings).rev().collect(),
        };
        let features = zeros::<f32>(device, &[PROMPT_ROWS, geometry.hidden])?;
        let work = Ingest::new(device, &geometry, PROMPT_ROWS)?;
        let kernels = tile_kernels(device.ordinal());
        let vendor = RefCell::new(Support::new(device));
        let graph = capture_delegated(device, (&kernels, &vendor, &weights.head), |recorder| {
            record_ingest(recorder, &weights, &rings, &work, features.operand())
        })?;
        let prompt = PromptIngest {
            features,
            work,
            graph,
            uploads: PinnedUpload::slots(device, 2 * PROMPT_ROWS, prompt_uploads(prefill_width))?,
        };
        Ok(Self {
            verified_blocks: 0,
            committed_tokens: 0,
            pooled: Vec::new(),
            ahead: None,
            prompt,
            rings,
            weights,
            kernels,
            vendor,
        })
    }

    /// Lease a ring to a new sequence, if one is free.
    pub fn acquire(&mut self) -> Option<Cursor> {
        let ring = self.rings.free.pop()?;
        self.forget_ahead(ring);
        Some(Cursor { ring, context: 0 })
    }

    /// Drop what a pass drafted ahead from `ring`, whose rows are about to change.
    fn forget_ahead(&mut self, ring: usize) {
        if let Some(ahead) = &mut self.ahead {
            ahead.forget(ring);
        }
    }

    /// Return a sequence's ring.
    pub fn release(&mut self, cursor: &Cursor) {
        if cursor.ring < self.rings.count && !self.rings.free.contains(&cursor.ring) {
            self.rings.free.push(cursor.ring);
        }
    }

    /// Snapshot the active context rows of `cursor`'s ring on the device stream so a subsequent
    /// turn or coalesced peer request can restore the draft context without re-prefilling.
    ///
    /// Callers must drain `device` before exposing or dropping the source ring.
    /// # Errors
    /// Rejects an out-of-range ring index or a device allocation/copy failure.
    pub fn export_ring(&self, device: &CudaDevice, cursor: &Cursor) -> Result<RingSnapshot> {
        if cursor.ring >= self.rings.count {
            return Err(Error::invariant("block-draft ring index out of bounds"));
        }
        let geometry = self.weights.geometry;
        let rows = cursor.context.min(self.rings.ring);
        let layers = self.rings.keys.len();
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        let mut bytes = 0_u64;
        if rows > 0 {
            let total_rows = self.rings.count * self.rings.ring;
            let row_elems = rows * geometry.head_dim;
            let runs: Vec<(usize, usize, usize)> = Vec::from_fn(geometry.kv_heads, |head| {
                let dst_off = head * rows * geometry.head_dim;
                let src_off =
                    (head * total_rows + cursor.ring * self.rings.ring) * geometry.head_dim;
                (dst_off, src_off, row_elems)
            });
            let elements = geometry
                .kv_heads
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(geometry.head_dim))
                .ok_or_else(|| Error::invalid("block-draft ring snapshot byte overflow"))?;
            let layer_bytes = u64::try_from(
                elements
                    .checked_mul(size_of::<bf16>())
                    .ok_or_else(|| Error::invalid("block-draft ring snapshot byte overflow"))?,
            )
            .map_err(|_| Error::invalid("block-draft ring snapshot byte overflow"))?;
            for (src_k, src_v) in self.rings.keys.iter().zip(&self.rings.values) {
                let dst_k = device.runtime().zeros_ordered::<bf16>(elements)?;
                let dst_v = device.runtime().zeros_ordered::<bf16>(elements)?;
                device.copy_d2d_runs(&dst_k, src_k, runs.iter().copied())?;
                device.copy_d2d_runs(&dst_v, src_v, runs.iter().copied())?;
                bytes = bytes
                    .checked_add(layer_bytes.saturating_mul(2))
                    .ok_or_else(|| Error::invalid("block-draft ring snapshot byte overflow"))?;
                keys.push(dst_k);
                values.push(dst_v);
            }
        }
        Ok(RingSnapshot {
            keys,
            values,
            rows,
            context: cursor.context,
            kv_heads: geometry.kv_heads,
            head_dim: geometry.head_dim,
            ring_stride: self.rings.ring,
            bytes,
        })
    }

    /// Restore a previously exported [`RingSnapshot`] into `cursor`'s leased ring and synchronize
    /// the device stream so the snapshot remains safe to evict afterwards.
    /// # Errors
    /// Rejects incompatible ring geometry or a device copy failure.
    pub fn restore_ring(
        &mut self,
        device: &CudaDevice,
        cursor: &mut Cursor,
        snapshot: &RingSnapshot,
    ) -> Result<()> {
        let geometry = self.weights.geometry;
        if cursor.ring >= self.rings.count
            || snapshot.kv_heads != geometry.kv_heads
            || snapshot.head_dim != geometry.head_dim
            || snapshot.ring_stride != self.rings.ring
            || snapshot.rows > self.rings.ring
        {
            return Err(Error::invariant(
                "block-draft ring snapshot geometry mismatch",
            ));
        }
        self.forget_ahead(cursor.ring);
        if snapshot.rows > 0 {
            if snapshot.keys.len() != self.rings.keys.len()
                || snapshot.values.len() != self.rings.values.len()
            {
                return Err(Error::invariant("block-draft ring snapshot layer mismatch"));
            }
            let total_rows = self.rings.count * self.rings.ring;
            let row_elems = snapshot.rows * geometry.head_dim;
            let runs: Vec<(usize, usize, usize)> = Vec::from_fn(geometry.kv_heads, |head| {
                let dst_off =
                    (head * total_rows + cursor.ring * self.rings.ring) * geometry.head_dim;
                let src_off = head * snapshot.rows * geometry.head_dim;
                (dst_off, src_off, row_elems)
            });
            for ((dst_k, dst_v), (src_k, src_v)) in self
                .rings
                .keys
                .iter()
                .zip(&self.rings.values)
                .zip(snapshot.keys.iter().zip(&snapshot.values))
            {
                device.copy_d2d_runs(dst_k, src_k, runs.iter().copied())?;
                device.copy_d2d_runs(dst_v, src_v, runs.iter().copied())?;
            }
            device.drain(ColdPath::legacy_step_boundary())?;
        }
        cursor.context = snapshot.context;
        Ok(())
    }

    /// Capture one pooled proposal per verify graph of the pool and bind verified-row
    /// ingestion to that graph's feature rows. `graphs` lists each graph's slot count and
    /// feature tensor.
    /// # Errors
    /// Rejects a feature tensor that is not `slots * block` rows wide and reports CUDA failures.
    pub fn attach_pool(
        &mut self,
        device: &CudaDevice,
        graphs: &[(usize, Allocation<f32>)],
    ) -> Result<()> {
        self.detach_pool();
        let mut pooled = Vec::with_capacity(graphs.len());
        for (slots, features) in graphs {
            pooled.push(self.capture_pooled(device, *slots, features.clone())?);
        }
        pooled.sort_by_key(|graphs| graphs.slots);
        self.pooled = pooled;
        Ok(())
    }

    fn capture_pooled(
        &self,
        device: &CudaDevice,
        slots: usize,
        features: Allocation<f32>,
    ) -> Result<Pooled> {
        let geometry = self.weights.geometry;
        let rows = slots * geometry.block;
        if features.len() != rows * geometry.hidden {
            return Err(Error::invalid("verify features do not match the pool"));
        }
        let work = Ingest::new(device, &geometry, rows)?;
        let weights = &self.weights;
        let rings = &self.rings;
        let delegation = (&self.kernels, &self.vendor, &weights.head);
        let graph = capture_delegated(device, delegation, |recorder| {
            record_ingest(recorder, weights, rings, &work, buffer(&features)?)
        })
        .map_err(|cause| error(format!("{slots}-slot verified ingestion: {cause}")))?;
        let verified = VerifiedIngest {
            graph,
            work,
            uploads: PinnedUpload::single(device, 2 * rows)?,
            _features: features,
        };
        let buffers = ProposeBuffers::new(device, &geometry, slots)?;
        let head = LibraryHead::new(
            device,
            &weights.head,
            &buffers.logits,
            (rows, geometry.hidden),
        )?;
        let graph = capture_delegated(device, delegation, |recorder| {
            record_propose(recorder, weights, rings, (&buffers, head.as_ref()))
        })
        .map_err(|cause| error(format!("{slots}-slot proposal: {cause}")))?;
        let meta = buffers.meta.len();
        let propose = Propose {
            graph,
            buffers,
            _head: head,
            uploads: PinnedUpload::single(device, meta)?,
            readbacks: Readbacks::allocated(device, drawn_len(rows, geometry.top_k))?,
            upload: Vec::with_capacity(meta),
        };
        Ok(Pooled {
            slots,
            propose,
            verified,
        })
    }

    /// Drop the pooled graphs and the vendor scratch only they read; the pool is going away.
    pub fn detach_pool(&mut self) {
        self.ahead = None;
        self.pooled.clear();
        // The prompt graph keeps its own scratch alive; the next pool warms its widths afresh.
        let _released = self.vendor.get_mut().release_scratch();
    }

    pub const fn attached(&self) -> bool {
        !self.pooled.is_empty()
    }

    /// Context capacity retained in each sequence's sliding-window K/V ring.
    #[must_use]
    pub const fn ring_capacity(&self) -> usize {
        self.rings.ring
    }

    /// Ingest `[skip..rows)` of a prompt chunk starting at `position + skip` while advancing
    /// `cursor.context` across any leading tokens already outside the ring's sliding window.
    /// # Errors
    /// Rejects an invalid slice range, short feature tensor or out-of-range ring, and reports
    /// CUDA failures.
    pub fn ingest_prompt_slice(
        &mut self,
        device: &CudaDevice,
        features: &Allocation<f32>,
        (skip, rows): (usize, usize),
        cursor: &mut Cursor,
        position: usize,
    ) -> Result<()> {
        let hidden = self.weights.geometry.hidden;
        if skip > rows || features.len() < rows * hidden || cursor.ring >= self.rings.count {
            return Err(Error::invalid("block-draft prompt ingestion rows"));
        }
        self.forget_ahead(cursor.ring);
        if skip == rows {
            cursor.context = cursor.context.max(position + rows);
            return Ok(());
        }
        let mut upload = vec![0i32; 2 * PROMPT_ROWS];
        let mut start = skip;
        while start < rows {
            let count = (rows - start).min(PROMPT_ROWS);
            let source = buffer(features)
                .map_err(error)?
                .slice(start * hidden..(start + count) * hidden)?;
            let target = self.prompt.features.operand().slice(0..count * hidden)?;
            device.enqueue(|transfers| transfers.copy(target, source))?;
            for row in 0..PROMPT_ROWS {
                upload[row] = i32::try_from(cursor.ring).map_err(error)?;
                upload[PROMPT_ROWS + row] = if row < count {
                    i32::try_from(position + start + row).map_err(error)?
                } else {
                    -1
                };
            }
            self.prompt
                .uploads
                .copy(device, &self.prompt.work.meta, &upload)?;
            device.tile().submit(&self.prompt.graph)?;
            start += count;
        }
        // Staging::upload tracks a per-slot event and waits before refilling any in-flight slot;
        // Submission fences the stream at step end.
        cursor.context = cursor.context.max(position + rows);
        Ok(())
    }

    /// Ingest verified rows from the pooled verify graph's feature lanes.
    /// # Errors
    /// Rejects an unattached pool or out-of-range rows and reports CUDA failures.
    pub fn ingest_verified(
        &mut self,
        device: &CudaDevice,
        runs: &[VerifiedRows],
        slots: usize,
    ) -> Result<()> {
        let verified = &mut self
            .pooled
            .iter_mut()
            .find(|graphs| graphs.slots == slots)
            .ok_or_else(|| Error::invalid("block-draft pool is not attached at this width"))?
            .verified;
        let rows = verified.work.rows;
        let mut upload = vec![-1i32; 2 * rows];
        upload[..rows].fill(0);
        for &(lane, ring, position, count) in runs {
            if lane + count > rows || ring >= self.rings.count {
                return Err(Error::invalid("block-draft verified rows"));
            }
            for offset in 0..count {
                upload[lane + offset] = i32::try_from(ring).map_err(error)?;
                upload[rows + lane + offset] = i32::try_from(position + offset).map_err(error)?;
            }
        }
        verified
            .uploads
            .copy(device, &verified.work.meta, &upload)?;
        device.tile().submit(&verified.graph)?;
        self.record_acceptance(runs);
        Ok(())
    }

    /// Count committed tokens per verified block and report the running mean periodically.
    fn record_acceptance(&mut self, runs: &[VerifiedRows]) {
        /// Verified blocks between two acceptance reports.
        const REPORT_BLOCKS: u64 = 1024;
        for &(.., count) in runs {
            self.verified_blocks += 1;
            self.committed_tokens += count as u64;
            if self.verified_blocks.is_multiple_of(REPORT_BLOCKS) {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "a diagnostic mean of bounded token counts"
                )]
                let mean = self.committed_tokens as f64 / self.verified_blocks as f64;
                tracing::debug!(target: "infer::block_draft", blocks = self.verified_blocks,
                    tokens = self.committed_tokens, mean_acceptance_length = mean,
                    "block-draft acceptance");
            }
        }
    }

    /// Propose one block per request; returns the `block - 1` proposed tokens of each and
    /// the distributions sampled ones were drawn from. A request that a pass started by [`Self::propose_ahead`] did not foresee
    /// may get no tokens.
    /// # Errors
    /// Rejects an unattached pool, duplicate or out-of-range slots and reports CUDA failures.
    pub async fn propose(
        &mut self,
        device: &CudaDevice,
        requests: &[BlockRequest],
    ) -> Result<Blocks> {
        let ahead = self.ahead.take().filter(|ahead| ahead.serves(requests));
        let slots = match &ahead {
            Some(ahead) => ahead.slots,
            None => self.submit_blocks(device, requests)?,
        };
        let propose = &mut self
            .pooled
            .iter_mut()
            .find(|graphs| graphs.slots == slots)
            .ok_or_else(|| Error::invariant("block-draft graph of a submitted block"))?
            .propose;
        let drawn = device
            .read_allocation(&propose.buffers.drawn, &mut propose.readbacks)
            .await?;
        let geometry = self.weights.geometry;
        let (tokens, support) = drawn.split_at(slots * geometry.block);
        let served =
            |request: &BlockRequest| ahead.as_ref().is_none_or(|ahead| ahead.drafted(request));
        let drafts = drawn_from(
            &geometry,
            support,
            slots,
            requests.iter().filter(|r| served(r)),
        )?;
        let Geometry {
            block, vocabulary, ..
        } = geometry;
        let tokens = requests
            .iter()
            .map(|request| {
                if !served(request) {
                    return Ok(Vec::new());
                }
                let slot = request.slot;
                tokens[slot * block + 1..(slot + 1) * block]
                    .iter()
                    .map(|&token| {
                        u32::try_from(token)
                            .ok()
                            .filter(|&token| (token as usize) < vocabulary)
                            .ok_or_else(|| Error::invariant("block-draft proposed token"))
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        Ok(Blocks { tokens, drafts })
    }

    /// Start drafting the blocks the next step is expected to ask for, so the device works
    /// through the host's scheduling between two steps. [`Self::propose`] takes the result when
    /// it fits the requests that do arrive and drafts anew otherwise.
    /// # Errors
    /// As [`Self::propose`].
    pub fn propose_ahead(
        &mut self,
        device: &CudaDevice,
        requests: Vec<BlockRequest>,
    ) -> Result<()> {
        if requests.is_empty() {
            return Ok(());
        }
        self.ahead = None;
        let slots = self.submit_blocks(device, &requests)?;
        self.ahead = Some(Ahead { slots, requests });
        Ok(())
    }

    /// Submit one drafting pass; returns the slot count of the graph that runs it.
    fn submit_blocks(&mut self, device: &CudaDevice, requests: &[BlockRequest]) -> Result<usize> {
        let geometry = self.weights.geometry;
        let busy = requests
            .iter()
            .map(|request| request.slot + 1)
            .max()
            .unwrap_or(0);
        let propose = &mut self
            .pooled
            .iter_mut()
            .find(|graphs| graphs.slots >= busy)
            .ok_or_else(|| Error::invalid("block-draft pool is not attached"))?
            .propose;
        let ProposeBuffers { slots, rows, .. } = propose.buffers;
        let block = geometry.block;
        let mask = i32::try_from(geometry.mask_token).map_err(error)?;
        let upload = &mut propose.upload;
        upload.clear();
        upload.resize(meta_len(rows, slots), 0);
        for row in 0..rows {
            upload[row] = mask;
            upload[rows + row] = -1;
        }
        for slot in 0..slots {
            upload[meta_range(Field::Bases, rows, slots).start + slot] = -1;
        }
        let mut seen = vec![false; slots];
        for &BlockRequest {
            slot,
            ring,
            anchor,
            position,
            sampling,
        } in requests
        {
            if slot >= slots || seen[slot] || ring >= self.rings.count {
                return Err(Error::invalid("block-draft block request"));
            }
            seen[slot] = true;
            let ring = i32::try_from(ring).map_err(error)?;
            let base = i32::try_from(position).map_err(error)?;
            let anchor = i32::try_from(anchor).map_err(error)?;
            for offset in 0..block {
                let row = slot * block + offset;
                if offset == 0 {
                    upload[row] = anchor;
                }
                upload[rows + row] = base + i32::try_from(offset).map_err(error)?;
                upload[meta_range(Field::RowRings, rows, slots).start + row] = ring;
            }
            upload[meta_range(Field::Bases, rows, slots).start + slot] = base;
            upload[meta_range(Field::Anchors, rows, slots).start + slot] = anchor;
            upload[meta_range(Field::SlotRings, rows, slots).start + slot] = ring;
            if let Some(sampling) = sampling {
                upload[meta_range(Field::Temperatures, rows, slots).start + slot] =
                    float_word(sampling.temperature);
                upload[meta_range(Field::TopPs, rows, slots).start + slot] =
                    float_word(sampling.top_p);
                let uniforms = meta_range(Field::Uniforms, rows, slots).start + slot * block;
                for offset in 1..block {
                    let uniform = draft_uniform(sampling.seed, sampling.request, position + offset);
                    upload[uniforms + offset] = float_word(narrow_uniform(uniform));
                }
            }
        }
        propose
            .uploads
            .copy(device, &propose.buffers.meta, upload)?;
        device.tile().submit(&propose.graph)?;
        Ok(slots)
    }
}

/// The bits of a float in an integer metadata field.
const fn float_word(value: f32) -> i32 {
    value.to_bits().cast_signed()
}

/// A uniform at the precision the walk draws with.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the walk accumulates F32 weights, so its uniform needs no more precision"
)]
const fn narrow_uniform(uniform: f64) -> f32 {
    uniform as f32
}

/// The distributions of `support` the sampled `requests` drew their tokens from, by verify lane:
/// lane `slot * block + offset` verifies the token after it.
fn drawn_from<'a>(
    geometry: &Geometry,
    support: &[i32],
    slots: usize,
    requests: impl Iterator<Item = &'a BlockRequest>,
) -> Result<DraftTable> {
    let Geometry { block, top_k, .. } = *geometry;
    let mut sampled = requests
        .filter(|request| request.sampling.is_some())
        .peekable();
    if sampled.peek().is_none() {
        return Ok(DraftTable::default());
    }
    let mut drafts = DraftTable::new(slots * block, top_k);
    for request in sampled {
        for row in request.slot * block + 1..(request.slot + 1) * block {
            let (tokens, probabilities) =
                support[2 * row * top_k..2 * (row + 1) * top_k].split_at(top_k);
            // A walk that took the best candidate leaves no probabilities.
            if probabilities.iter().all(|&word| word == 0) {
                continue;
            }
            drafts.set(
                row - 1,
                tokens.iter().zip(probabilities).map(|(&token, &word)| {
                    (token.cast_unsigned(), f32::from_bits(word.cast_unsigned()))
                }),
            )?;
        }
    }
    Ok(drafts)
}

fn zeros<T: DType>(device: &CudaDevice, shape: &[usize]) -> Result<Allocation<T>> {
    device.runtime().zeros(shape.iter().product())
}

impl Ingest {
    fn new(device: &CudaDevice, geometry: &Geometry, rows: usize) -> Result<Self> {
        let kv = geometry.kv_heads * geometry.head_dim;
        let mma_scratch = if (2..=MAX_DENSE_SEGMENT_ROWS).contains(&rows) {
            Some(zeros::<f32>(
                device,
                &[rows, DRAFT_MMA_SPLIT_SCRATCH_WIDTH],
            )?)
        } else {
            None
        };
        Ok(Self {
            rows,
            meta: zeros::<i32>(device, &[2 * rows])?,
            normed: zeros::<f32>(device, &[rows, geometry.hidden])?,
            k: zeros::<f32>(device, &[rows, kv])?,
            v: zeros::<f32>(device, &[rows, kv])?,
            k_normed: zeros::<f32>(device, &[rows * geometry.kv_heads, geometry.head_dim])?,
            k_rotated: zeros::<f32>(device, &[rows * geometry.kv_heads, geometry.head_dim])?,
            mma_scratch,
        })
    }
}

impl ContextSplit {
    fn new(
        device: &CudaDevice,
        geometry: &Geometry,
        slots: usize,
        multiprocessors: usize,
    ) -> Result<Option<Self>> {
        let Some(parts) = context_parts(geometry, slots, multiprocessors) else {
            return Ok(None);
        };
        let rows = context_rows(geometry, slots, parts)
            .ok_or_else(|| Error::invalid("block-draft attention partials overflow"))?;
        Ok(Some(Self {
            numerator: zeros::<f32>(device, &[rows, geometry.head_dim])?,
            maxima: zeros::<f32>(device, &[rows])?,
            sums: zeros::<f32>(device, &[rows])?,
            parts,
        }))
    }

    fn split(&self) -> Result<DraftContextSplit<'_>> {
        Ok(DraftContextSplit {
            partials: AttentionPartials {
                numerator: buffer(&self.numerator)?,
                maxima: buffer(&self.maxima)?,
                sums: buffer(&self.sums)?,
            },
            parts: self.parts,
        })
    }
}

impl ProposeBuffers {
    fn new(device: &CudaDevice, geometry: &Geometry, slots: usize) -> Result<Self> {
        let rows = slots * geometry.block;
        let multiprocessors = usize::try_from(device.profile()?.multiprocessors).map_err(error)?;
        let mut partials = BTreeMap::new();
        let query = geometry.heads * geometry.head_dim;
        let kv = geometry.kv_heads * geometry.head_dim;
        for (n, k) in [
            (query, geometry.hidden),
            (kv, geometry.hidden),
            (geometry.hidden, query),
            (geometry.hidden, geometry.intermediate),
        ] {
            if let Some((splits, k_tiles)) = split_plan(rows, n, k, multiprocessors) {
                partials.insert(
                    (n, k),
                    (
                        zeros::<f32>(device, &[splits * ROW_TILE, n])?,
                        splits,
                        k_tiles,
                    ),
                );
            }
        }
        let hidden = geometry.hidden;
        let query = geometry.heads * geometry.head_dim;
        let kv = geometry.kv_heads * geometry.head_dim;
        let top_blocks = geometry.vocabulary.div_ceil(TOP_BLOCK);
        let f = |shape: &[usize]| zeros::<f32>(device, shape);
        let (block_draft, spine) = if let Some(ds) = geometry.spine {
            (
                None,
                Some(spine::SpineProposeBuffers::new(
                    device,
                    ds,
                    (slots, geometry.block, geometry.top_k, hidden),
                )?),
            )
        } else {
            let coefficients = 2 * 2 * geometry.groups;
            (
                Some(BlockDraftProposeBuffers {
                    coefficients: f(&[rows, coefficients])?,
                    conv: f(&[rows, hidden])?,
                    selector: f(&[rows, geometry.rank])?,
                }),
                None,
            )
        };
        Ok(Self {
            slots,
            rows,
            meta: zeros::<i32>(device, &[meta_len(slots * geometry.block, slots)])?,
            stream: [f(&[rows, hidden])?, f(&[rows, hidden])?],
            normed: f(&[rows, hidden])?,
            block_draft,
            spine,
            q: f(&[rows, query])?,
            k: f(&[rows, kv])?,
            v: f(&[rows, kv])?,
            q_normed: f(&[rows * geometry.heads, geometry.head_dim])?,
            k_normed: f(&[rows * geometry.kv_heads, geometry.head_dim])?,
            q_rotated: f(&[rows * geometry.heads, geometry.head_dim])?,
            k_rotated: f(&[rows * geometry.kv_heads, geometry.head_dim])?,
            attention: f(&[
                rows,
                geometry.kv_heads,
                geometry.heads / geometry.kv_heads * geometry.head_dim,
            ])?,
            projected: f(&[rows, hidden])?,
            gate: f(&[rows, geometry.intermediate])?,
            up: f(&[rows, geometry.intermediate])?,
            activated: f(&[rows * geometry.intermediate])?,
            logits: f(&[rows, geometry.vocabulary])?,
            partial_values: f(&[rows, top_blocks * geometry.top_k])?,
            partial_ids: zeros::<i32>(device, &[rows, top_blocks * geometry.top_k])?,
            unary: f(&[rows, geometry.top_k])?,
            candidates: zeros::<i32>(device, &[rows, geometry.top_k])?,
            drawn: zeros::<i32>(device, &[drawn_len(rows, geometry.top_k)])?,
            partials,
            mma_scratch: if (2..=MAX_DENSE_SEGMENT_ROWS).contains(&rows) {
                Some(f(&[rows, DRAFT_MMA_SPLIT_SCRATCH_WIDTH])?)
            } else {
                None
            },
            exact_topk_ids: match exact_topk_id_elements(rows, geometry.vocabulary, geometry.top_k)
            {
                Some(len) => Some(zeros::<i32>(device, &[len])?),
                None => None,
            },
            context: ContextSplit::new(device, geometry, slots, multiprocessors)?,
        })
    }
}

impl ProposeBuffers {
    /// The token of each row.
    fn tokens(&self) -> Result<Buffer<'_, i32>> {
        buffer(&self.drawn)?.slice(0..self.rows).map_err(error)
    }

    /// The draws the metadata asks for and the distributions they leave.
    fn draws(&self) -> Result<DraftDraws<'_>> {
        let field = |field| meta_field(&self.meta, meta_range(field, self.rows, self.slots));
        Ok(DraftDraws {
            temperatures: field(Field::Temperatures)?,
            top_ps: field(Field::TopPs)?,
            uniforms: field(Field::Uniforms)?,
            support: buffer(&self.drawn)?
                .slice(self.rows..self.drawn.len())
                .map_err(error)?,
        })
    }
}

/// Where one capture's draft launches go.
struct Recorder<'a> {
    draft: &'a dyn Draft,
    projection: &'a dyn Projection,
    kernels: &'a Kernels,
    recording: &'a Recording<'a>,
    vendor: Vendor<'a>,
    /// The shared vocabulary head, which stays on the draft kernel: its vendor warmup would
    /// allocate a vocabulary-wide F32 matrix while the pool attaches.
    head: &'a ProjectionWeight,
}

/// One dense BF16 projection shape `(rows, weight, outputs, columns)` a capture may delegate.
type VendorShape = (usize, Matrix<bf16>, usize, usize);

/// How one capture records the dense BF16 projections the vendor GEMM takes.
enum Vendor<'a> {
    /// On the draft kernels, noting each shape so the vendor can warm it.
    Collect(&'a RefCell<Vec<VendorShape>>),
    /// Through the vendor GEMM, every shape it accepts warmed beforehand.
    Record(&'a RefCell<Support>),
}

/// Capture `record` with the vendor GEMM taking the wide dense projections it serves.
///
/// cuBLAS picks its algorithm the first time it sees a shape, which capture forbids. A first
/// capture on the draft kernels collects every dense shape, the vendor warms the ones it
/// accepts, and the second capture records through it; the vendor declines any other shape the
/// same way during both, so the two captures agree.
///
/// # Errors
/// Propagates recording, warmup and capture failures.
fn capture_delegated(
    device: &CudaDevice,
    (kernels, vendor, head): (&Kernels, &RefCell<Support>, &ProjectionWeight),
    record: impl Fn(&Recorder<'_>) -> Result<()>,
) -> Result<Graph> {
    let capture = |mode: Vendor<'_>| {
        device.runtime().capture(|recording| {
            record(&Recorder {
                draft: &*kernels.draft,
                projection: &*kernels.projection,
                kernels,
                recording,
                vendor: mode,
                head,
            })
            .map_err(error)
        })
    };
    if vendor.borrow().is_enabled() {
        let shapes = RefCell::new(Vec::new());
        drop(capture(Vendor::Collect(&shapes))?);
        let mut vendor = vendor.borrow_mut();
        for (rows, weight, outputs, columns) in shapes.into_inner() {
            vendor.warm(rows, &weight, outputs, columns)?;
        }
    }
    capture(Vendor::Record(vendor))
}

/// One field of the metadata buffer.
fn meta_field(meta: &Allocation<i32>, field: Range<usize>) -> Result<Buffer<'_, i32>> {
    buffer(meta)?.slice(field).map_err(error)
}

/// Try recording one or more BF16 projections sharing `input` (`2 <= rows <= 16`) through the
/// deterministic multi-segment BF16 MMA + Split-K kernel; returns `false` for non-BF16 weights or
/// wide prompt batches.
fn try_record_dense_group(
    r: &Recorder<'_>,
    input: Buffer<'_, f32>,
    items: &[(&ProjectionWeight, Buffer<'_, f32>)],
    rows: usize,
    scratch: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    if !(2..=MAX_DENSE_SEGMENT_ROWS).contains(&rows) {
        return Ok(false);
    }
    let mut segments = Vec::with_capacity(items.len());
    for &(weight, out) in items {
        let Some(dense) = weight.dense() else {
            return Ok(false);
        };
        segments.push(DenseSegment {
            weight: SegmentWeight::Bf16(buffer(dense)?),
            out,
        });
    }
    r.projection
        .dense_segments_rows(r.recording, rows, input, &segments, scratch)
        .map_err(error)
}

/// Record `out[rows, N] = input[rows, K] · weightᵀ` with the prompt GEMM tiles, or the
/// grouped-int row kernel when the shared target head is GGUF-quantized.
fn record_gemm(
    r: &Recorder<'_>,
    weight: &ProjectionWeight,
    input: Buffer<'_, f32>,
    out: Buffer<'_, f32>,
    (rows, columns): (usize, usize),
) -> Result<()> {
    if let Some(dense) = weight.dense() {
        let outputs = out.len() / rows;
        match &r.vendor {
            Vendor::Collect(shapes) => {
                shapes
                    .borrow_mut()
                    .push((rows, dense.clone(), outputs, columns));
            }
            Vendor::Record(vendor) => {
                let mut vendor = vendor.borrow_mut();
                // Draft kernels rewrite activations between projections, so no narrowed input
                // is reused across them.
                vendor.clear_narrow_cache();
                let recorded = vendor.record_dense(
                    (r.kernels, r.recording),
                    input,
                    dense,
                    out,
                    (rows, outputs, columns),
                )?;
                vendor.clear_narrow_cache();
                if recorded {
                    return Ok(());
                }
            }
        }
    }
    if matches!(weight, ProjectionWeight::GroupedInt { .. }) {
        return r
            .projection
            .rows(
                r.recording,
                &RowsPlan {
                    kernel: RowsKernel::GroupedInt,
                    rows,
                    outputs: out.len() / rows,
                    columns,
                },
                out,
                input,
                weight.weight_ref()?,
            )
            .map_err(error);
    }
    r.draft
        .project(
            r.recording,
            weight.draft_weight()?,
            DraftProjection {
                out,
                input,
                rows,
                columns,
            },
        )
        .map_err(error)
}

/// Split-K geometry `(splits, k_tiles)` for a projection whose output tiles alone would
/// leave most multiprocessors idle; `None` when one row tile cannot use it or the grid is wide.
fn split_plan(rows: usize, n: usize, k: usize, multiprocessors: usize) -> Option<(usize, usize)> {
    let tiles = n / KEY_TILE;
    if rows > ROW_TILE || tiles == 0 || 2 * tiles >= multiprocessors {
        return None;
    }
    let total = k.div_ceil(KEY_TILE);
    let k_tiles = total.div_ceil(multiprocessors.div_ceil(tiles).min(total));
    Some((total.div_ceil(k_tiles), k_tiles))
}

/// [`record_gemm`] that splits K across idle multiprocessors for narrow per-channel FP8
/// outputs, when the proposal owns a partial buffer for this output width.
fn record_projection(
    r: &Recorder<'_>,
    weight: &ProjectionWeight,
    input: Buffer<'_, f32>,
    out: Buffer<'_, f32>,
    (rows, k, partials): (usize, usize, &Partials),
) -> Result<()> {
    let n = out.len() / rows;
    let partial = partials.get(&(n, k));
    let mode = Mode::Draft {
        split: partial.is_some(),
    };
    if lower(Format::of(weight), None, mode, [rows, n, k])? != Lowering::DraftSplit {
        return record_gemm(r, weight, input, out, (rows, k));
    }
    let Some((codes, scales)) = weight.fp8() else {
        return Err(error(
            "draft split projection lowered without its weight or partials",
        ));
    };
    let Some((partial, splits, k_tiles)) = partial else {
        return Err(error(
            "draft split projection lowered without its weight or partials",
        ));
    };
    r.draft
        .project_split(
            r.recording,
            DraftSplit {
                projection: DraftProjection {
                    out,
                    input,
                    rows,
                    columns: k,
                },
                weight: buffer(codes)?,
                scales: buffer(scales)?,
                partials: buffer(partial)?,
                splits: *splits,
                k_tiles: *k_tiles,
            },
        )
        .map_err(error)
}

fn record_head_norm(
    r: &Recorder<'_>,
    out: Buffer<'_, f32>,
    input: Buffer<'_, f32>,
    weight: Buffer<'_, f32>,
    geometry: &Geometry,
) -> Result<()> {
    r.draft
        .norm(
            r.recording,
            DraftNorm {
                out,
                input,
                weight,
                dim: geometry.head_dim,
                tile: geometry.head_dim,
                epsilon: geometry.epsilon,
            },
        )
        .map_err(error)
}

/// Normalization of `hidden` rows, written in whole power-of-two tiles.
const fn hidden_norm<'a>(
    out: Buffer<'a, f32>,
    input: Buffer<'a, f32>,
    weight: Buffer<'a, f32>,
    geometry: &Geometry,
) -> DraftNorm<'a> {
    DraftNorm {
        out,
        input,
        weight,
        dim: geometry.hidden,
        tile: geometry.hidden.next_power_of_two(),
        epsilon: geometry.epsilon,
    }
}

fn record_rope(
    r: &Recorder<'_>,
    (out, input): (Buffer<'_, f32>, Buffer<'_, f32>),
    weights: &DraftWeights,
    positions: Buffer<'_, i32>,
    heads: usize,
) -> Result<()> {
    r.draft
        .rope(
            r.recording,
            DraftRope {
                out,
                input,
                frequencies: buffer(&weights.frequencies)?,
                positions,
                dim: weights.geometry.head_dim,
                heads,
            },
        )
        .map_err(error)
}

/// Store one layer's keys and values, `[rows, kv_heads, head_dim]`, into its rings.
fn record_ring_stores(
    r: &Recorder<'_>,
    (rings, index): (&Rings, usize),
    (keys, values): (Buffer<'_, f32>, Buffer<'_, f32>),
    (ring_ids, positions): (Buffer<'_, i32>, Buffer<'_, i32>),
    (rows, geometry): (usize, &Geometry),
) -> Result<()> {
    for (ring, input) in [(&rings.keys[index], keys), (&rings.values[index], values)] {
        r.draft
            .ring_store(
                r.recording,
                DraftRingStore {
                    ring: buffer(ring)?,
                    input,
                    rings: ring_ids,
                    positions,
                    rows,
                    heads: geometry.kv_heads,
                    dim: geometry.head_dim,
                    capacity: rings.count * rings.ring,
                    ring_rows: rings.ring,
                },
            )
            .map_err(error)?;
    }
    Ok(())
}

/// `hidden_norm`, then each layer's K/V projection, K norm and `RoPE`, stored into the rings.
fn record_ingest(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    rings: &Rings,
    work: &Ingest,
    features: Buffer<'_, f32>,
) -> Result<()> {
    let geometry = weights.geometry;
    let rows = work.rows;
    let hidden = geometry.hidden;
    let normed = buffer(&work.normed)?;
    r.draft
        .norm(
            r.recording,
            hidden_norm(normed, features, buffer(&weights.hidden_norm)?, &geometry),
        )
        .map_err(error)?;
    let ring_ids = meta_field(&work.meta, 0..rows)?;
    let positions = meta_field(&work.meta, rows..2 * rows)?;
    let (values_k, values_v) = (buffer(&work.k)?, buffer(&work.v)?);
    let (k_normed, k_rotated) = (buffer(&work.k_normed)?, buffer(&work.k_rotated)?);
    let scratch = work.mma_scratch.as_ref().map(buffer).transpose()?;
    for (index, layer) in weights.layers.iter().enumerate() {
        if !try_record_dense_group(
            r,
            normed,
            &[(&layer.k, values_k), (&layer.v, values_v)],
            rows,
            scratch,
        )? {
            record_gemm(r, &layer.k, normed, values_k, (rows, hidden))?;
            record_gemm(r, &layer.v, normed, values_v, (rows, hidden))?;
        }
        record_head_norm(r, k_normed, values_k, buffer(&layer.k_norm)?, &geometry)?;
        record_rope(
            r,
            (k_rotated, k_normed),
            weights,
            positions,
            geometry.kv_heads,
        )?;
        record_ring_stores(
            r,
            (rings, index),
            (k_rotated, values_v),
            (ring_ids, positions),
            (rows, &geometry),
        )?;
    }
    Ok(())
}

fn record_conv(
    r: &Recorder<'_>,
    (out, input): (Buffer<'_, f32>, Buffer<'_, f32>),
    coefficients: Buffer<'_, f32>,
    base: Buffer<'_, f32>,
    (rows, side): (usize, i32),
    geometry: &Geometry,
) -> Result<()> {
    r.draft
        .conv(
            r.recording,
            DraftConv {
                out,
                input,
                coefficients,
                base,
                rows,
                hidden: geometry.hidden,
                tile: CHANNEL_TILE,
                group_size: geometry.group_size,
                groups: geometry.groups,
                block: geometry.block,
                side,
            },
        )
        .map_err(error)
}

/// Record the whole block proposal: embedding, every draft layer, candidates and the walk.
fn record_propose(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    rings: &Rings,
    (w, library): (&ProposeBuffers, Option<&LibraryHead>),
) -> Result<()> {
    let g = weights.geometry;
    let first = buffer(&w.stream[0])?;
    r.draft
        .embed(
            r.recording,
            [g.hidden, CHANNEL_TILE],
            first,
            buffer(&weights.embedding)?,
            meta_field(&w.meta, meta_range(Field::Tokens, w.rows, w.slots))?,
        )
        .map_err(error)?;
    r.draft
        .norm(
            r.recording,
            hidden_norm(
                buffer(&w.normed)?,
                first,
                buffer(&weights.layers[0].input_norm)?,
                &g,
            ),
        )
        .map_err(error)?;
    let mut current = 0;
    for index in 0..weights.layers.len() {
        record_attention_block(r, weights, rings, w, (index, current))?;
        current = 1 - current;
        record_mlp_block(r, weights, w, (index, current))?;
        current = 1 - current;
    }
    record_candidates(r, weights, w, library)
}

/// The attention block's inputs: the first dynamic convolution, Q/K/V with their norms and
/// `RoPE`, and the block's keys and values stored into the rings.
fn record_attention_inputs(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    rings: &Rings,
    w: &ProposeBuffers,
    index: usize,
) -> Result<()> {
    let g = weights.geometry;
    let (rows, slots, hidden) = (w.rows, w.slots, g.hidden);
    let layer = &weights.layers[index];
    let positions = meta_field(&w.meta, meta_range(Field::Positions, rows, slots))?;
    let row_rings = meta_field(&w.meta, meta_range(Field::RowRings, rows, slots))?;
    let normed = buffer(&w.normed)?;
    let scratch = w.mma_scratch.as_ref().map(buffer).transpose()?;
    let attn_in = if let Some(conv) = &layer.attention_conv {
        let block_draft = w
            .block_draft
            .as_ref()
            .ok_or_else(|| Error::invariant("block-draft convolution buffers missing"))?;
        let convolved = buffer(&block_draft.conv)?;
        let coefficients = buffer(&block_draft.coefficients)?;
        if !try_record_dense_group(
            r,
            normed,
            &[(&conv.projection, coefficients)],
            rows,
            scratch,
        )? {
            record_gemm(r, &conv.projection, normed, coefficients, (rows, hidden))?;
        }
        record_conv(
            r,
            (convolved, normed),
            coefficients,
            buffer(&conv.base)?,
            (rows, 0),
            &g,
        )?;
        convolved
    } else {
        normed
    };
    let split = (rows, hidden, &w.partials);
    let (queries, keys, values) = (buffer(&w.q)?, buffer(&w.k)?, buffer(&w.v)?);
    let (q_normed, k_normed) = (buffer(&w.q_normed)?, buffer(&w.k_normed)?);
    let (q_rotated, k_rotated) = (buffer(&w.q_rotated)?, buffer(&w.k_rotated)?);
    if !try_record_dense_group(
        r,
        attn_in,
        &[(&layer.q, queries), (&layer.k, keys), (&layer.v, values)],
        rows,
        scratch,
    )? {
        record_projection(r, &layer.q, attn_in, queries, split)?;
        record_projection(r, &layer.k, attn_in, keys, split)?;
        record_projection(r, &layer.v, attn_in, values, split)?;
    }
    record_head_norm(r, q_normed, queries, buffer(&layer.q_norm)?, &g)?;
    record_head_norm(r, k_normed, keys, buffer(&layer.k_norm)?, &g)?;
    record_rope(r, (q_rotated, q_normed), weights, positions, g.heads)?;
    record_rope(r, (k_rotated, k_normed), weights, positions, g.kv_heads)?;
    record_ring_stores(
        r,
        (rings, index),
        (k_rotated, values),
        (row_rings, positions),
        (rows, &g),
    )
}

/// The stream holding the residual and the one the update writes.
fn streams(w: &ProposeBuffers, current: usize) -> Result<(Buffer<'_, f32>, Buffer<'_, f32>)> {
    let [first, second] = &w.stream;
    let (first, second) = (buffer(first)?, buffer(second)?);
    Ok(if current == 0 {
        (first, second)
    } else {
        (second, first)
    })
}

/// One draft layer's attention block: dynamic convolution around the non-causal block
/// attention, then the residual update into the other stream buffer.
fn record_attention_block(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    rings: &Rings,
    w: &ProposeBuffers,
    (index, current): (usize, usize),
) -> Result<()> {
    let g = weights.geometry;
    let (rows, slots) = (w.rows, w.slots);
    let query = g.heads * g.head_dim;
    let layer = &weights.layers[index];
    record_attention_inputs(r, weights, rings, w, index)?;
    let (residual, next) = streams(w, current)?;
    r.draft
        .attend(
            r.recording,
            DraftAttention {
                out: buffer(&w.attention)?,
                queries: buffer(&w.q_rotated)?,
                keys: buffer(&rings.keys[index])?,
                values: buffer(&rings.values[index])?,
                bases: meta_field(&w.meta, meta_range(Field::Bases, rows, slots))?,
                rings: meta_field(&w.meta, meta_range(Field::SlotRings, rows, slots))?,
                rows,
                kv_heads: g.kv_heads,
                group: g.heads / g.kv_heads,
                dim: g.head_dim,
                capacity: rings.count * rings.ring,
                block: g.block,
                ring_rows: rings.ring,
                window: g.window,
                causal: g.causal,
                split: w.context.as_ref().map(ContextSplit::split).transpose()?,
            },
        )
        .map_err(error)?;
    let projected = buffer(&w.projected)?;
    let attention = buffer(&w.attention)?;
    let scratch = w.mma_scratch.as_ref().map(buffer).transpose()?;
    if !try_record_dense_group(r, attention, &[(&layer.o, projected)], rows, scratch)? {
        record_projection(
            r,
            &layer.o,
            attention,
            projected,
            (rows, query, &w.partials),
        )?;
    }
    let delta = if let Some(conv) = &layer.attention_conv {
        let block_draft = w
            .block_draft
            .as_ref()
            .ok_or_else(|| Error::invariant("block-draft convolution buffers missing"))?;
        let convolved = buffer(&block_draft.conv)?;
        record_conv(
            r,
            (convolved, projected),
            buffer(&block_draft.coefficients)?,
            buffer(&conv.base)?,
            (rows, 1),
            &g,
        )?;
        convolved
    } else {
        projected
    };
    r.draft
        .add_norm(
            r.recording,
            DraftAddNorm {
                norm: hidden_norm(buffer(&w.normed)?, residual, buffer(&layer.post_norm)?, &g),
                stream: next,
                delta,
            },
        )
        .map_err(error)
}

/// One draft layer's MLP block inside its optional dynamic convolution, then the residual
/// update (with optional `spine-draft` causal injection) and the next layer's (or final) norm.
fn record_mlp_block(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
    (index, current): (usize, usize),
) -> Result<()> {
    let g = weights.geometry;
    let (rows, hidden) = (w.rows, g.hidden);
    let layer = &weights.layers[index];
    let (residual, next) = streams(w, current)?;
    let normed = buffer(&w.normed)?;
    let (gate, up) = (buffer(&w.gate)?, buffer(&w.up)?);
    let (activated, projected) = (buffer(&w.activated)?, buffer(&w.projected)?);
    let scratch = w.mma_scratch.as_ref().map(buffer).transpose()?;
    let mlp_in = if let Some(conv) = &layer.mlp_conv {
        let block_draft = w
            .block_draft
            .as_ref()
            .ok_or_else(|| Error::invariant("block-draft convolution buffers missing"))?;
        let convolved = buffer(&block_draft.conv)?;
        let coefficients = buffer(&block_draft.coefficients)?;
        if !try_record_dense_group(
            r,
            normed,
            &[(&conv.projection, coefficients)],
            rows,
            scratch,
        )? {
            record_gemm(r, &conv.projection, normed, coefficients, (rows, hidden))?;
        }
        record_conv(
            r,
            (convolved, normed),
            coefficients,
            buffer(&conv.base)?,
            (rows, 0),
            &g,
        )?;
        convolved
    } else {
        normed
    };
    if !try_record_dense_group(
        r,
        mlp_in,
        &[(&layer.gate, gate), (&layer.up, up)],
        rows,
        scratch,
    )? {
        record_gemm(r, &layer.gate, mlp_in, gate, (rows, hidden))?;
        record_gemm(r, &layer.up, mlp_in, up, (rows, hidden))?;
    }
    r.draft
        .gated_product(r.recording, activated, gate, up)
        .map_err(error)?;
    if !try_record_dense_group(r, activated, &[(&layer.down, projected)], rows, scratch)? {
        record_projection(
            r,
            &layer.down,
            activated,
            projected,
            (rows, g.intermediate, &w.partials),
        )?;
    }
    let norm = weights
        .layers
        .get(index + 1)
        .map_or(&weights.norm, |layer| &layer.input_norm);
    record_mlp_residual(r, weights, w, (index, residual, next), projected, norm)
}

fn record_mlp_residual(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
    (index, residual, next): (usize, Buffer<'_, f32>, Buffer<'_, f32>),
    projected: Buffer<'_, f32>,
    norm: &Allocation<f32>,
) -> Result<()> {
    let g = weights.geometry;
    let layer = &weights.layers[index];
    let normed = buffer(&w.normed)?;
    if let Some(conv) = &layer.mlp_conv {
        let block_draft = w
            .block_draft
            .as_ref()
            .ok_or_else(|| Error::invariant("block-draft convolution buffers missing"))?;
        let convolved = buffer(&block_draft.conv)?;
        record_conv(
            r,
            (convolved, projected),
            buffer(&block_draft.coefficients)?,
            buffer(&conv.base)?,
            (w.rows, 1),
            &g,
        )?;
        return r
            .draft
            .add_norm(
                r.recording,
                DraftAddNorm {
                    norm: hidden_norm(normed, residual, buffer(norm)?, &g),
                    stream: next,
                    delta: convolved,
                },
            )
            .map_err(error);
    }
    if let (DraftSelector::Spine(ds), Some(ds_geom), Some(ds_bufs)) =
        (&weights.selector, g.spine, &w.spine)
    {
        r.draft
            .prepare_read(
                r.recording,
                DraftPrepareRead {
                    raw: buffer(&ds_bufs.final_pre)?,
                    normed: buffer(&ds_bufs.pre_rms)?,
                    residual,
                    delta: projected,
                    rows: w.rows,
                    dim: g.hidden,
                    eps: ds_geom.transfer_eps,
                },
            )
            .map_err(error)?;
        let anchors = meta_field(&w.meta, meta_range(Field::Anchors, w.rows, w.slots))?;
        spine::record_injection(
            r,
            weights,
            w,
            (ds, ds_geom),
            ds_bufs,
            (index, anchors, next),
        )?;
        return r
            .draft
            .norm(r.recording, hidden_norm(normed, next, buffer(norm)?, &g))
            .map_err(error);
    }
    r.draft
        .add_norm(
            r.recording,
            DraftAddNorm {
                norm: hidden_norm(normed, residual, buffer(norm)?, &g),
                stream: next,
                delta: projected,
            },
        )
        .map_err(error)
}

/// Top candidates of every row from the target head, then the selector or causal transition walk.
fn record_candidates(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
    library: Option<&LibraryHead>,
) -> Result<()> {
    let g = weights.geometry;
    let (rows, slots, hidden) = (w.rows, w.slots, g.hidden);
    let normed = buffer(&w.normed)?;
    let logits = buffer(&w.logits)?;
    let scratch = w.mma_scratch.as_ref().map(buffer).transpose()?;
    let fused_int8_topk = try_record_exact_topk(r, weights, w)?;
    match &weights.selector {
        DraftSelector::Block {
            selector: selector_w,
            predecessor,
            successor,
        } => {
            let block_draft = w
                .block_draft
                .as_ref()
                .ok_or_else(|| Error::invariant("block-draft selector buffer missing"))?;
            let selector = buffer(&block_draft.selector)?;
            let selector_w = selector_w.as_ref();
            if fused_int8_topk {
                if !try_record_dense_group(r, normed, &[(selector_w, selector)], rows, scratch)? {
                    record_gemm(r, selector_w, normed, selector, (rows, hidden))?;
                }
            } else {
                let fused = try_record_dense_group(
                    r,
                    normed,
                    &[(&weights.head, logits), (selector_w, selector)],
                    rows,
                    scratch,
                )?;
                if !fused {
                    record_head(r, library, normed, logits, (rows, hidden))?;
                }
                record_top_candidates(r, w, logits, g)?;
                if !fused {
                    record_gemm(r, selector_w, normed, selector, (rows, hidden))?;
                }
            }
            r.draft
                .walk(
                    r.recording,
                    DraftWalk {
                        tokens: w.tokens()?,
                        candidates: buffer(&w.candidates)?,
                        unary: buffer(&w.unary)?,
                        selector,
                        predecessor: buffer(predecessor)?,
                        successor: buffer(successor)?,
                        anchors: meta_field(&w.meta, meta_range(Field::Anchors, rows, slots))?,
                        draws: w.draws()?,
                        rows,
                        slots,
                        rank: g.rank,
                        top_k: g.top_k,
                        block: g.block,
                    },
                )
                .map_err(error)
        }
        DraftSelector::Spine(ds) => {
            if !fused_int8_topk {
                if !try_record_dense_group(r, normed, &[(&weights.head, logits)], rows, scratch)? {
                    record_head(r, library, normed, logits, (rows, hidden))?;
                }
                record_top_candidates(r, w, logits, g)?;
            }
            let (ds_geom, ds_bufs) = (
                g.spine
                    .ok_or_else(|| Error::invariant("spine-draft geometry missing"))?,
                w.spine
                    .as_ref()
                    .ok_or_else(|| Error::invariant("spine-draft propose buffers missing"))?,
            );
            spine::record_candidates(
                r,
                weights,
                w,
                (ds, ds_geom),
                ds_bufs,
                meta_field(&w.meta, meta_range(Field::Anchors, rows, slots))?,
            )
        }
    }
}

/// Record the vocabulary logits of every proposal row, through the library when it serves the head.
fn record_head(
    r: &Recorder<'_>,
    library: Option<&LibraryHead>,
    normed: Buffer<'_, f32>,
    logits: Buffer<'_, f32>,
    extents: (usize, usize),
) -> Result<()> {
    if let Some(library) = library {
        return library.record(r, r.head, normed, logits);
    }
    record_gemm(r, r.head, normed, logits, extents)
}

fn try_record_exact_topk(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
) -> Result<bool> {
    let g = weights.geometry;
    let (Some(index), Some(exact_ids)) = (&weights.exact_head, &w.exact_topk_ids) else {
        return Ok(false);
    };
    if index.vocab != g.vocabulary || index.columns != g.hidden {
        return Ok(false);
    }
    let logits = buffer(&w.logits)?;
    let stats_len = w.rows * 2;
    let partial_len = exact_ids.len();
    r.projection
        .draft_lm_head_topk(
            r.recording,
            index.buffers()?,
            LmHeadTopKBuffers {
                unary: buffer(&w.unary)?,
                candidates: buffer(&w.candidates)?,
                x: buffer(&w.normed)?,
                x_stats: logits.slice(0..stats_len).map_err(error)?,
                partial_values: logits
                    .slice(stats_len..stats_len + partial_len)
                    .map_err(error)?,
                partial_ids: buffer(exact_ids)?,
                rows: w.rows,
                top_k: g.top_k,
            },
        )
        .map_err(error)
}

fn record_top_candidates(
    r: &Recorder<'_>,
    w: &ProposeBuffers,
    logits: Buffer<'_, f32>,
    g: Geometry,
) -> Result<()> {
    r.draft
        .top_candidates(
            r.recording,
            DraftTop {
                partial_values: buffer(&w.partial_values)?,
                partial_ids: buffer(&w.partial_ids)?,
                unary: buffer(&w.unary)?,
                candidates: buffer(&w.candidates)?,
                logits,
                rows: w.rows,
                vocabulary: g.vocabulary,
                top_block: TOP_BLOCK,
                top_k: g.top_k,
            },
        )
        .map_err(error)
}

#[cfg(test)]
mod tests;
