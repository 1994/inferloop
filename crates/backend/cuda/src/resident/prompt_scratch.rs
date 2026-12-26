//! Prompt-graph scratch shared by every sequence of one program.
//!
//! A sequence's prompt graphs need a full-width activation arena, NVFP4 split partials, the
//! chunked recurrent workspace and the draft fusion workspace: about 1 GB at 2048 lanes for the
//! target and as much again for the draft. Sequences replay their prompt graphs one at a time on
//! the device stream and read nothing from this scratch after their own replay, so one
//! allocation per prompt width serves every admitted sequence instead of one per sequence.
use crate::constants::PREFILL_SPLIT_K;
use crate::device::{ColdPath, CudaDevice, DeviceProfile};
use crate::kernel_source::runtime::Allocation;
use crate::mlp::ProjectionWeight;
use crate::resident::extent::{bytes_of, elements, total};
use crate::resident::fusion_batch;
use crate::resident::geometry::ProgramGeometry;
use crate::resident::readout::activations::take_readout;
use crate::resident::readout::prompt_logits;
use crate::resident::recurrent_lowering::ordered_width;
use crate::resident::recurrent_prefill;
use crate::resident::{ActivationArena, ActivationDtype, ProgramWeights};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::Buffer;
use infer_ir::{DataflowGraph, TensorOp};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// F32 copies of activation readouts, by the tensor they copy.
type Readouts = BTreeMap<TensorId, Allocation<f32>>;

/// NVFP4 split-K partials the prompt GEMMs accumulate into: one `[PREFILL_SPLIT_K * lanes, rows]`
/// window per projection output width. A narrower prompt rung shares a wider rung's memory and
/// addresses only its leading windows.
#[derive(Clone, Default)]
pub(super) struct Partials {
    memory: BTreeMap<usize, Allocation<f32>>,
    lanes: usize,
}

impl Partials {
    /// Zeroed partials of `lanes` prompt lanes for every split projection of `graph`.
    /// # Errors
    /// Rejects overflowing sizes and failed allocation.
    pub(super) fn allocate(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        lanes: usize,
    ) -> Result<Self> {
        let memory = Self::extents(graph, weights, lanes)?
            .into_iter()
            .map(|(rows, len)| Ok((rows, device.tile().zeros::<f32>(len)?)))
            .collect::<Result<_>>()?;
        Ok(Self { memory, lanes })
    }

    /// Device bytes of [`Self::allocate`].
    /// # Errors
    /// Rejects overflowing sizes.
    fn required_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        lanes: usize,
    ) -> Result<u64> {
        bytes_of::<f32>(Self::extents(graph, weights, lanes)?.into_values())
    }

    /// Elements per output width: one buffer for all NVFP4 projections of that width.
    fn extents(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        lanes: usize,
    ) -> Result<BTreeMap<usize, usize>> {
        let mut extents = BTreeMap::new();
        for node in &graph.nodes {
            if node.op != TensorOp::Linear
                || weights.input_scales.contains_key(&node.inputs[1])
                || !weights
                    .projections
                    .get(&node.inputs[1])
                    .is_some_and(ProjectionWeight::is_nvfp4)
            {
                continue;
            }
            let rows = tensor_elements(graph, node.outputs[0])?;
            extents.insert(rows, elements(&[PREFILL_SPLIT_K, lanes, rows])?);
        }
        Ok(extents)
    }

    /// The leading windows of `lanes` prompt lanes; the memory is shared.
    /// # Errors
    /// Rejects more lanes than these partials hold.
    pub(super) fn narrowed(&self, lanes: usize) -> Result<Self> {
        if lanes > self.lanes {
            return Err(Error::invalid("narrowed prefill split partials"));
        }
        Ok(Self {
            memory: self.memory.clone(),
            lanes,
        })
    }

    /// The partials for an output `rows` wide.
    /// # Errors
    /// Rejects a width the graph has no split projection for.
    pub(super) fn buffer(&self, rows: usize) -> Result<Buffer<'_, f32>> {
        let memory = self
            .memory
            .get(&rows)
            .ok_or_else(|| Error::invalid("prefill split partials"))?;
        memory
            .buffer()
            .slice(0..PREFILL_SPLIT_K * self.lanes * rows)
    }
}

/// The scratch one prompt width's graphs capture against.
pub(super) struct PromptScratch {
    /// Master arena; each program captures through [`ActivationArena::shared_view`].
    pub(super) arena: ActivationArena,
    /// Final prompt row the one-row logits projection reads, when the vocabulary projection
    /// supports it.
    pub(super) row: Option<Allocation<f32>>,
    pub(super) partials: Partials,
    pub(super) recurrent: recurrent_prefill::Workspace,
    pub(super) fusion: Option<fusion_batch::Workspace>,
    /// F32 copies of the readouts a BF16 arena holds, for the widest graph; narrower graphs view
    /// their leading rows.
    pub(super) readouts: Readouts,
    /// The wider scratch whose storage this one's arena, partials and fusion rows view; kept
    /// alive with them and declared last so the views drop first.
    _wider: Option<Arc<Mutex<Self>>>,
}

impl PromptScratch {
    pub(super) const fn new(
        arena: ActivationArena,
        row: Option<Allocation<f32>>,
        partials: Partials,
        recurrent: recurrent_prefill::Workspace,
        fusion: Option<fusion_batch::Workspace>,
    ) -> Self {
        Self {
            arena,
            row,
            partials,
            recurrent,
            fusion,
            readouts: BTreeMap::new(),
            _wider: None,
        }
    }

    /// The F32 rows of readout `id`: the arena's own, or a copy a widen graph fills, listed in
    /// `entries`. Like the arena, copies are shared by every graph replayed on the stream.
    /// # Errors
    /// Rejects a missing readout and reports a failed allocation.
    pub(super) fn readout(
        &mut self,
        device: &CudaDevice,
        arena: &ActivationArena,
        id: Option<TensorId>,
        entries: &mut Vec<(TensorId, Allocation<f32>)>,
    ) -> Result<Allocation<f32>> {
        let id = id.ok_or_else(|| Error::invalid("batch readout binding"))?;
        let Some(owned) = self.readouts.get(&id) else {
            let rows = take_readout(device, arena, Some(id), entries)?;
            if entries.last().is_some_and(|(copied, _)| *copied == id) {
                self.readouts.insert(id, rows.clone());
            }
            return Ok(rows);
        };
        let rows = owned.slice(0..arena.memory(arena.slot(id)?)?.len())?;
        entries.push((id, rows.clone()));
        Ok(rows)
    }

    /// Scratch for a narrower prompt rung whose arena, partials and fusion rows view `wider`'s
    /// storage; holding `wider` keeps that storage alive for as long as the views exist.
    pub(super) fn viewing(
        (arena, row, partials, readouts): (
            ActivationArena,
            Option<Allocation<f32>>,
            Partials,
            Readouts,
        ),
        recurrent: recurrent_prefill::Workspace,
        fusion: Option<fusion_batch::Workspace>,
        wider: Arc<Mutex<Self>>,
    ) -> Self {
        Self {
            arena,
            row,
            partials,
            recurrent,
            fusion,
            readouts,
            _wider: Some(wider),
        }
    }
}

/// Device bytes of the scratch one program's prompt widths allocate, or of those widths absent
/// from `held` when a registry is given.
/// # Errors
/// Rejects invalid graphs, overflowing sizes and a poisoned registry.
pub fn required_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    held: Option<&Registry>,
    geometry: ProgramGeometry,
    profile: &DeviceProfile,
) -> Result<u64> {
    let widths = geometry.prompt_widths();
    let widest = widths.first().copied().unwrap_or(0);
    total(widths.into_iter().map(|width| {
        if let Some(registry) = held
            && registry.is_allocated(width)?
        {
            return Ok(0);
        }
        width_bytes(graph, weights, (width, widest), profile)
    }))
}

/// Scratch one prompt width allocates. Every width projects its own row onto the vocabulary; only
/// the widest owns its arena, split partials and fusion rows. Narrower rungs view them, and its
/// recurrent workspace too when both widths run the recurrence in whole chunks.
fn width_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (width, widest): (usize, usize),
    profile: &DeviceProfile,
) -> Result<u64> {
    let row = bytes_of::<f32>(prompt_logits::row_elements(graph, weights));
    if width != widest && ordered_width(width) && ordered_width(widest) {
        return row;
    }
    let recurrent = recurrent_prefill::required_bytes(graph, weights, width);
    if width != widest {
        return total([row, recurrent]);
    }
    total([
        row,
        recurrent,
        bytes_of::<u8>([prompt_logits::required_bytes(graph, weights, width)?]),
        Ok(fusion_batch::required_bytes(weights, width, profile)),
        Partials::required_bytes(graph, weights, width),
        recurrent_prefill::boundary_bytes(graph, weights, width),
        readout_bytes(graph, weights, width),
    ])
}

/// F32 copies of the hidden and feature rows a BF16 prompt arena widens for its readers
/// ([`PromptScratch::readout`]).
fn readout_bytes(graph: &DataflowGraph, weights: &ProgramWeights, width: usize) -> Result<u64> {
    if weights.activation_dtype != ActivationDtype::Bf16 {
        return Ok(0);
    }
    total(
        [graph.hidden, graph.features]
            .into_iter()
            .flatten()
            .map(|id| bytes_of::<f32>([elements(&[tensor_elements(graph, id)?, width])?])),
    )
}

fn tensor_elements(graph: &DataflowGraph, id: TensorId) -> Result<usize> {
    graph
        .tensors
        .iter()
        .find(|tensor| tensor.id == id)
        .ok_or_else(|| Error::invalid("prompt scratch tensor"))?
        .elements()
}

/// Shared prompt scratch of one program, keyed by prompt width.
#[derive(Default)]
pub struct Registry(Mutex<BTreeMap<usize, Arc<Mutex<PromptScratch>>>>);

impl Registry {
    /// Whether a width's storage is already physically allocated, including idle cache entries.
    fn is_allocated(&self, width: usize) -> Result<bool> {
        let entries = self
            .0
            .lock()
            .map_err(|_| Error::invariant("prompt scratch registry poisoned"))?;
        Ok(entries.contains_key(&width))
    }

    /// Release only entries no captured program owns, after draining detached replays.
    /// # Errors
    /// Reports a poisoned registry or failure to synchronize deferred device work.
    pub(crate) fn reclaim_unused(&self, device: &CudaDevice) -> Result<usize> {
        device.reclaim_barrier(ColdPath::legacy_step_boundary())?;
        let mut entries = self
            .0
            .lock()
            .map_err(|_| Error::invariant("prompt scratch registry poisoned"))?;
        let before = entries.len();
        entries.retain(|_, entry| Arc::strong_count(entry) > 1);
        let released = before - entries.len();
        drop(entries);
        if released != 0 {
            device.reclaim_barrier(ColdPath::legacy_step_boundary())?;
        }
        Ok(released)
    }

    /// The widest allocated scratch of at least `rows` lanes, which another graph may view.
    /// # Errors
    /// Reports a poisoned registry.
    pub(super) fn covering(&self, rows: usize) -> Result<Option<Arc<Mutex<PromptScratch>>>> {
        let entries = self
            .0
            .lock()
            .map_err(|_| Error::invariant("prompt scratch registry poisoned"))?;
        Ok(entries
            .range(rows..)
            .next_back()
            .map(|(_, s)| Arc::clone(s)))
    }

    /// The scratch for `width`, allocated by `allocate` on first use. `allocate` receives the
    /// widest allocated scratch wider than `width`, which a narrower ladder rung views.
    /// # Errors
    /// Propagates allocation failures; a failed allocation is retried by the next caller.
    pub(super) fn get_or_allocate(
        &self,
        width: usize,
        allocate: impl FnOnce(Option<&Arc<Mutex<PromptScratch>>>) -> Result<PromptScratch>,
    ) -> Result<Arc<Mutex<PromptScratch>>> {
        let mut entries = self
            .0
            .lock()
            .map_err(|_| Error::invariant("prompt scratch registry poisoned"))?;
        let scratch = if let Some(scratch) = entries.get(&width) {
            Arc::clone(scratch)
        } else {
            let wider = entries
                .range(width + 1..)
                .next_back()
                .map(|(_, wider)| wider);
            let scratch = Arc::new(Mutex::new(allocate(wider)?));
            entries.insert(width, Arc::clone(&scratch));
            scratch
        };
        drop(entries);
        Ok(scratch)
    }
}
