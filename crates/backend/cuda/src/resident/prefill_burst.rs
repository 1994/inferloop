//! One prompt graph for many sequences: every weight is read once per replay.
//!
//! Row-independent nodes (embedding, norm, projections, elementwise) run once over
//! `segments * SEGMENT_ROWS` rows. Sequential nodes (convolution, gated delta, attention, `RoPE`)
//! record once per segment, against that segment's rows and the resident slot's own state, so no
//! state moves through a worker. A segment with a zero token count writes nothing.
use super::attention_decode;
use super::batch;
use super::batch::{BatchBuilder, States};
use super::narrow_kv::NarrowCaches;
use super::nvfp4_gemm::{self, scale_tile_bytes};
use super::planning::metadata;
use super::planning::profile;
use super::planning::prompt_scratch::{Partials, PromptScratch};
use super::program;
use super::recurrent_prefill;
use super::{ActivationArena, ProgramWeights};
use crate::constants::METADATA_FIELDS;
use crate::device::{CudaDevice, PinnedUpload, ReadbackSource, Readbacks, device_error};
use crate::kernel_source::runtime::DType;
use crate::kernel_source::runtime::{Allocation, Graph};
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, OutputReadout};
use infer_spi::media::mrope::ROTARY_AXES;
use std::iter::successors;
use std::slice::from_ref;
use std::sync::{Arc, Mutex};

/// Rows per sequence: one chunk of the tensor-core recurrent rule.
pub const SEGMENT_ROWS: usize = 64;
/// Columns one `last_rows` block copies.
pub(super) const ROW_TILE: usize = 256;
/// The state position sequential kernels skip.
const INACTIVE_STATE_POSITION: i32 = -1;

/// Narrowest multi-sequence graph; narrower ones cost as much as the worker.
const MIN_SEGMENTS: usize = 4;
/// Segment counts of the graphs for a pool, narrowest first.
#[must_use]
pub fn rungs(width: usize) -> Vec<usize> {
    let mut rungs: Vec<usize> = successors(Some(MIN_SEGMENTS), |n| n.checked_mul(2))
        .take_while(|&segments| segments < width)
        .collect();
    if width >= 2 {
        rungs.push(width);
    }
    rungs
}

/// Device bytes of every rung: their rows when no prompt worker of `worker_rows` covers them,
/// and what each rung owns regardless.
/// # Errors
/// Rejects invalid graphs or overflowing sizes.
pub fn required_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (width, worker_rows): (usize, usize),
    (hidden, vocabulary): (usize, usize),
) -> Result<u64> {
    let overflow = || Error::invalid("prompt burst size overflow");
    let mut bytes = recurrent_prefill::required_bytes(graph, weights, SEGMENT_ROWS)?
        .checked_mul(u64::try_from(rungs(width).len()).map_err(device_error)?)
        .ok_or_else(overflow)?;
    for segments in rungs(width) {
        let rows = segments * SEGMENT_ROWS;
        let tensors =
            segments * hidden * size_of::<f32>() + rows * METADATA_FIELDS * size_of::<i32>();
        bytes = bytes
            .checked_add(u64::try_from(tensors).map_err(device_error)?)
            .ok_or_else(overflow)?;
    }
    // Narrower rungs view the widest rung's logits.
    let widest = width * SEGMENT_ROWS;
    let mut shared = width * vocabulary * size_of::<f32>();
    if widest > worker_rows {
        // A covering worker lends its rows and external storage instead.
        shared +=
            ActivationArena::required_prompt_bytes_for(graph, widest, weights.activation_dtype)?;
        shared += ActivationArena::required_bridge_bytes(
            graph,
            weights,
            weights.activation_dtype,
            widest,
        )?;
        shared += widest * hidden * size_of::<f32>();
        // Wider than the worker's tiles, whose graphs keep the ones they recorded.
        bytes = bytes
            .checked_add(scale_tile_bytes(graph, weights, widest)?)
            .ok_or_else(overflow)?;
    }
    bytes
        .checked_add(u64::try_from(shared).map_err(device_error)?)
        .ok_or_else(overflow)
}

/// What a graph borrows at capture instead of owning: everything replays on one stream.
pub struct Shared<'a> {
    /// The worker's projection workspace, holding its quantization rows.
    pub nvfp4: &'a mut nvfp4_gemm::Workspace,
    /// The widest rung, whose rows and logits narrower rungs view.
    pub wider: Option<&'a PromptBurst>,
    /// The worker's external hidden rows.
    pub worker_external: &'a Allocation<f32>,
}

/// One sequence's view of the graph while it is captured.
pub(super) struct Segment<'a> {
    pub arena: ActivationArena,
    pub states: &'a mut States,
    pub fp8: &'a mut NarrowCaches,
    pub table: &'a Allocation<i32>,
    pub info: &'a Allocation<i32>,
    /// Per-row `(t, h, w)` when the graph's `RoPE` reads absolute coordinates.
    pub rotary: Option<&'a Allocation<i32>>,
}

/// Everything a multi-sequence capture records beyond an ordinary prompt graph.
pub(super) struct Binding<'a> {
    pub segments: Vec<Segment<'a>>,
    pub recurrent: recurrent_prefill::Workspace,
    pub info_batch: &'a Allocation<i32>,
    pub last_rows: &'a Allocation<f32>,
    pub logits: &'a Allocation<f32>,
    pub segment_rows: usize,
}

/// One sequence's tokens for a replay.
pub struct Lane<'a> {
    pub segment: usize,
    pub tokens: &'a [u32],
    pub position: usize,
    /// What the lane's task reads back: a chunk that does not end its prompt reads nothing.
    pub readout: OutputReadout,
}
impl Lane<'_> {
    fn reads_logits(&self) -> bool {
        self.readout != OutputReadout::None
    }
}

/// A captured multi-sequence prompt graph, retaining everything the graph addresses.
pub struct PromptBurst {
    graph: Graph,
    profile: Option<profile::PrefillProfile>,
    segments: usize,
    capacity: usize,
    vocabulary: usize,
    state_offset: i32,
    metadata: Allocation<i32>,
    metadata_upload: Vec<i32>,
    metadata_staging: PinnedUpload<i32>,
    info: Allocation<i32>,
    info_upload: Vec<i32>,
    info_staging: PinnedUpload<i32>,
    rotary: Option<Allocation<i32>>,
    rotary_upload: Vec<i32>,
    rotary_staging: PinnedUpload<i32>,
    logits: Allocation<f32>,
    /// The allocation `logits` views, which narrower rungs view too.
    logits_memory: Allocation<f32>,
    readbacks: Readbacks,
    _retained: Retained,
    keep: Keep,
}

/// Workspaces the graph addresses and nothing reads through this struct.
struct Retained {
    _segments: Vec<ActivationArena>,
    _partials: Partials,
    _recurrent: recurrent_prefill::Workspace,
    _attention: attention_decode::Workspace,
    _placeholder_states: States,
    _placeholder_fp8: NarrowCaches,
}

/// Device tensors the graph addresses and nothing reads through this struct.
struct Keep {
    arena: ActivationArena,
    _metadata_rows: Vec<Allocation<i32>>,
    _info_rows: Vec<Allocation<i32>>,
    _rotary_rows: Vec<Allocation<i32>>,
    _prompt_row: Allocation<f32>,
    _external_row: Allocation<f32>,
    _external: Allocation<f32>,
    _lane_external: Vec<Allocation<f32>>,
    _lane_fusion: Vec<Option<program::FusionWorkspace>>,
    _last_rows: Allocation<f32>,
    /// Declared last so the views above drop first.
    _scratch: Option<Arc<Mutex<PromptScratch>>>,
}

/// Everything a capture binds before the graph exists.
struct Storage {
    arena: ActivationArena,
    metadata: Allocation<i32>,
    metadata_rows: Vec<Allocation<i32>>,
    info: Allocation<i32>,
    info_rows: Vec<Allocation<i32>>,
    rotary: Option<Allocation<i32>>,
    rotary_rows: Vec<Allocation<i32>>,
    last_rows: Allocation<f32>,
    logits: Allocation<f32>,
    logits_memory: Allocation<f32>,
    prompt_row: Allocation<f32>,
    external_row: Allocation<f32>,
    external: Allocation<f32>,
    lane_external: Vec<Allocation<f32>>,
    lane_fusion: Vec<Option<program::FusionWorkspace>>,
    /// Split rows viewing the prompt worker's, when its scratch covers these rows.
    scratch_partials: Option<Partials>,
    /// Retains the storage the views alias.
    scratch: Option<Arc<Mutex<PromptScratch>>>,
}

/// Pair each resident program with its rows and metadata.
fn bind_segments<'a>(
    programs: &'a mut [&mut program::DeviceProgram],
    views: Vec<ActivationArena>,
    (info_rows, rotary_rows): (&'a [Allocation<i32>], &'a [Allocation<i32>]),
) -> Vec<Segment<'a>> {
    programs
        .iter_mut()
        .zip(views)
        .zip(info_rows)
        .enumerate()
        .map(|(segment, ((program, arena), info))| {
            let (states, fp8, table) = program.burst_binding();
            Segment {
                arena,
                states,
                fp8,
                table,
                info,
                rotary: rotary_rows.get(segment),
            }
        })
        .collect()
}

/// Fused inputs have no per-segment binding and a BF16 profile keeps its precise graphs for early
/// positions, which only the worker captures; media prompts stay on the worker too.
fn check_covered(segments: usize, weights: &ProgramWeights, hidden: usize) -> Result<()> {
    if segments == 0
        || weights.fusion.is_some()
        || weights.attention_profile.is_bf16()
        || !hidden.is_multiple_of(ROW_TILE)
    {
        return Err(Error::unsupported(
            "prompt burst covers plain canonical text graphs with tiled hidden rows",
        ));
    }
    Ok(())
}

/// Attention and recurrent workspaces of one capture over sequences of `capacity` positions
/// that reach at most `reach` of them.
fn workspaces(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (capacity, reach): (usize, usize),
) -> Result<(attention_decode::Workspace, recurrent_prefill::Workspace)> {
    let mut attention = attention_decode::Workspace::new(device, graph, capacity)?;
    attention.prepare_mma(device, graph, weights, reach, SEGMENT_ROWS)?;
    attention.prepare_sparse(device, graph, SEGMENT_ROWS)?;
    attention.prepare_prefill(device, graph, weights, SEGMENT_ROWS);
    let recurrent = recurrent_prefill::Workspace::new(device, graph, weights, SEGMENT_ROWS, None)?;
    Ok((attention, recurrent))
}

/// `len` zeroed elements the host owns, for views that hold their memory.
fn memory<T: DType>(device: &CudaDevice, len: usize) -> Result<Allocation<T>> {
    device.runtime().zeros(len)
}

impl Storage {
    /// Every view holds the memory it addresses: the worker's external rows and a wider rung's
    /// logits when they cover this burst, otherwise its own.
    fn allocate(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (segments, rows, hidden, vocabulary): (usize, usize, usize, usize),
        (wider, worker_external): (Option<&PromptBurst>, &Allocation<f32>),
    ) -> Result<Self> {
        let budget =
            usize::try_from(device.profile()?.arena_budget_bytes()).map_err(device_error)?;
        let scratch = weights.prompt_scratch.covering(rows)?;
        let mut scratch_partials = None;
        let arena = if let Some(shared) = scratch.as_ref() {
            let owner = shared
                .lock()
                .map_err(|_| Error::invariant("prompt scratch poisoned"))?;
            scratch_partials = Some(owner.partials.narrowed(rows)?);
            // Prompt replays are serialized on the device stream.
            let arena = owner.arena.narrowed(graph, rows, graph.logits)?;
            drop(owner);
            arena
        } else if let Some(wider) = wider {
            // Replays share one stream.
            wider.keep.arena.narrowed(graph, rows, graph.logits)?
        } else {
            let mut arena = ActivationArena::new_prompt_with_dtype(
                device,
                graph,
                rows,
                budget,
                weights.activation_dtype,
            )?;
            arena.allocate_bridge(
                device,
                ActivationArena::bridge_elements_for(
                    graph,
                    weights,
                    weights.activation_dtype,
                    rows,
                )?,
            )?;
            arena
        };
        let (metadata, metadata_rows) = batch::batched_metadata(device, rows)?;
        let (info, info_rows) = batch::batched_metadata(device, segments)?;
        let (rotary, rotary_rows) = if weights.mrope {
            let memory = memory::<i32>(device, rows * ROTARY_AXES)?;
            let rows = memory.rows(segments)?;
            (Some(memory), rows)
        } else {
            (None, Vec::new())
        };
        // A worker at least this wide lends its external rows: replays share one stream.
        let external_memory = if worker_external.len() >= rows * hidden {
            worker_external.clone()
        } else {
            memory::<f32>(device, rows * hidden)?
        };
        let external = external_memory.slice(0..rows * hidden)?;
        let lane_external = external.rows(rows)?;
        // Every rung lives with the worker, and replays share one stream.
        let logits_memory = match wider {
            Some(wider) => wider.logits_memory.clone(),
            None => memory::<f32>(device, segments * vocabulary)?,
        };
        let logits = logits_memory.slice(0..segments * vocabulary)?;
        Ok(Self {
            arena,
            metadata,
            metadata_rows,
            info,
            info_rows,
            rotary,
            rotary_rows,
            last_rows: memory(device, segments * hidden)?,
            logits,
            logits_memory,
            prompt_row: memory(device, hidden)?,
            external_row: memory(device, hidden)?,
            external,
            lane_external,
            lane_fusion: (0..rows).map(|_| None).collect(),
            scratch_partials,
            scratch,
        })
    }

    /// One arena per segment, over this burst's arena; replays share one stream.
    fn segment_views(
        &self,
        graph: &DataflowGraph,
        segments: usize,
    ) -> Result<Vec<ActivationArena>> {
        (0..segments)
            .map(|segment| {
                self.arena
                    .segment(graph, SEGMENT_ROWS, segment * SEGMENT_ROWS, graph.logits)
            })
            .collect()
    }
}

/// KV positions every segment's program can address: the narrowest program's reach.
fn shared_reach(capacity: usize, programs: &[&mut program::DeviceProgram]) -> usize {
    programs
        .iter()
        .map(|program| program::reach(capacity, program.fp8_states()))
        .min()
        .unwrap_or(capacity)
}

impl PromptBurst {
    /// Capture one graph over `programs`, each a resident slot's program.
    /// # Errors
    /// Rejects geometries the multi-sequence graph does not cover, and CUDA capture failures.
    pub fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (capacity, hidden, vocabulary): (usize, usize, usize),
        programs: &mut [&mut program::DeviceProgram],
        shared: Shared<'_>,
    ) -> Result<Self> {
        let Shared {
            nvfp4,
            wider,
            worker_external,
        } = shared;
        let segments = programs.len();
        let rows = segments * SEGMENT_ROWS;
        check_covered(segments, weights, hidden)?;
        let mut storage = Storage::allocate(
            device,
            graph,
            weights,
            (segments, rows, hidden, vocabulary),
            (wider, worker_external),
        )?;
        // The worker's workspace already holds its quantization rows; graphs share one stream.
        nvfp4.ensure_width(device, graph, weights, rows)?;
        nvfp4.ensure_width(device, graph, weights, segments)?;
        nvfp4.prepare_prompt_rows(device, graph, weights, rows, false)?;
        let reach = shared_reach(capacity, programs);
        let (mut attention, recurrent) = workspaces(device, graph, weights, (capacity, reach))?;
        let views = storage.segment_views(graph, segments)?;
        let bound = bind_segments(programs, views, (&storage.info_rows, &storage.rotary_rows));
        let mut placeholder_states = States::new();
        let mut placeholder_fp8 = NarrowCaches::new();
        let tables = [metadata::identity_table(device, capacity)?];
        let binding = Binding {
            segments: bound,
            recurrent,
            info_batch: &storage.info,
            last_rows: &storage.last_rows,
            logits: &storage.logits,
            segment_rows: SEGMENT_ROWS,
        };
        let mut builder = BatchBuilder {
            device,
            graph,
            weights,
            nvfp4,
            delegated: None,
            attention: &mut attention,
            states: &mut placeholder_states,
            fp8_states: &mut placeholder_fp8,
            external: &storage.external_row,
            lane_external: &mut storage.lane_external,
            lane_external_owner: Some(&storage.external),
            media_features: None,
            lane_fusion: &mut storage.lane_fusion,
            tables: &tables,
            capacity,
            width: rows,
            table_root: None,
            lanes_attention: None,
            burst: Some(binding),
            verify_vendor: None,
        };
        let partials = match storage.scratch_partials.take() {
            Some(partials) => partials,
            None => builder.burst_partials()?,
        };
        let mut profile = BatchBuilder::burst_profile(device, weights);
        // `info_rows[0]` is unused: every sequential node resolves through its segment.
        let captured = builder.capture_burst(
            &mut storage.arena,
            (
                &storage.metadata_rows,
                &storage.metadata,
                &storage.info_rows[0],
                None,
            ),
            &partials,
            &storage.prompt_row,
            &mut profile,
        )?;
        let Binding {
            recurrent,
            segments: bound,
            ..
        } = builder
            .burst
            .take()
            .ok_or_else(|| Error::invariant("prompt burst binding"))?;
        let segment_arenas = bound.into_iter().map(|segment| segment.arena).collect();
        Self::finish(
            device,
            storage,
            captured,
            profile,
            (segments, rows, capacity, vocabulary),
            BatchBuilder::burst_state_offset(weights),
            Retained {
                _segments: segment_arenas,
                _partials: partials,
                _recurrent: recurrent,
                _attention: attention,
                _placeholder_states: placeholder_states,
                _placeholder_fp8: placeholder_fp8,
            },
        )
    }

    fn finish(
        device: &CudaDevice,
        storage: Storage,
        graph: Graph,
        profile: Option<profile::PrefillProfile>,
        (segments, rows, capacity, vocabulary): (usize, usize, usize, usize),
        state_offset: i32,
        retained: Retained,
    ) -> Result<Self> {
        let (last_rows, logits) = (storage.last_rows, storage.logits);
        let readbacks = Readbacks::pairs(device, from_ref(&last_rows), from_ref(&logits))?;
        Ok(Self {
            graph,
            profile,
            segments,
            capacity,
            vocabulary,
            state_offset,
            metadata: storage.metadata,
            metadata_upload: Vec::with_capacity(rows * METADATA_FIELDS),
            metadata_staging: PinnedUpload::single(device, rows * METADATA_FIELDS)?,
            info: storage.info,
            info_upload: Vec::with_capacity(segments * METADATA_FIELDS),
            info_staging: PinnedUpload::single(device, segments * METADATA_FIELDS)?,
            rotary: storage.rotary,
            rotary_upload: Vec::with_capacity(rows * ROTARY_AXES),
            rotary_staging: PinnedUpload::single(device, rows * ROTARY_AXES)?,
            logits,
            logits_memory: storage.logits_memory,
            readbacks,
            _retained: retained,
            keep: Keep {
                arena: storage.arena,
                _metadata_rows: storage.metadata_rows,
                _info_rows: storage.info_rows,
                _rotary_rows: storage.rotary_rows,
                _prompt_row: storage.prompt_row,
                _external_row: storage.external_row,
                _external: storage.external,
                _lane_external: storage.lane_external,
                _lane_fusion: storage.lane_fusion,
                _last_rows: last_rows,
                _scratch: storage.scratch,
            },
        })
    }

    /// Sequences this graph covers: the first slots of the pool.
    #[must_use]
    pub const fn segments(&self) -> usize {
        self.segments
    }

    /// Replay every lane's tokens; returns each lane's final logits in lane order, empty for a
    /// lane whose readout reads none. The logits leave the device only when some lane reads them.
    /// # Errors
    /// Rejects duplicate or oversized lanes, positions past the KV arena and CUDA failures.
    pub async fn run_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[Lane<'_>],
    ) -> Result<Vec<Vec<f32>>> {
        self.stage(device, lanes)?;
        let sources = [
            None,
            lanes
                .iter()
                .any(Lane::reads_logits)
                .then(|| ReadbackSource::slice(&self.logits, 0, self.segments * self.vocabulary)),
        ];
        let mut rows = self
            .readbacks
            .run_async(device, &self.graph, None, &sources)
            .await?;
        if let Some(profile) = self.profile.as_ref() {
            let tokens = lanes.iter().map(|lane| lane.tokens.len()).sum();
            profile.report(true, tokens, 0);
        }
        let logits = rows
            .pop()
            .ok_or_else(|| Error::invariant("prompt burst readback"))?;
        lanes
            .iter()
            .map(|lane| {
                if !lane.reads_logits() {
                    return Ok(Vec::new());
                }
                let start = lane.segment * self.vocabulary;
                logits
                    .get(start..start + self.vocabulary)
                    .map(<[f32]>::to_vec)
                    .ok_or_else(|| Error::invariant("prompt burst logits row"))
            })
            .collect()
    }

    fn stage(&mut self, device: &CudaDevice, lanes: &[Lane<'_>]) -> Result<()> {
        let mut bound: Vec<Option<&Lane<'_>>> = vec![None; self.segments];
        for lane in lanes {
            let entry = bound
                .get_mut(lane.segment)
                .ok_or_else(|| Error::invalid("prompt burst segment"))?;
            if entry.is_some()
                || lane.tokens.is_empty()
                || lane.tokens.len() > SEGMENT_ROWS
                || lane.position + lane.tokens.len() > self.capacity
                || lane
                    .tokens
                    .iter()
                    .any(|&token| usize::try_from(token).map_or(true, |t| t >= self.vocabulary))
            {
                return Err(Error::invalid("prompt burst lane"));
            }
            *entry = Some(lane);
        }
        self.metadata_upload.clear();
        self.info_upload.clear();
        self.rotary_upload.clear();
        for lane in bound {
            let (tokens, position) = lane.map_or((&[][..], 0), |lane| (lane.tokens, lane.position));
            self.info_upload.extend_from_slice(&[
                i32::try_from(position).map_err(device_error)?,
                i32::try_from(tokens.len()).map_err(device_error)?,
                self.state_offset,
                0,
            ]);
            for row in 0..SEGMENT_ROWS {
                let rope = i32::try_from(position + row).map_err(device_error)?;
                let (token, state) =
                    tokens
                        .get(row)
                        .map_or(Ok((0, INACTIVE_STATE_POSITION)), |&token| {
                            i32::try_from(token)
                                .map(|token| (token, rope.saturating_add(self.state_offset)))
                                .map_err(device_error)
                        })?;
                self.metadata_upload
                    .extend_from_slice(&[rope, token, state, 0]);
                self.rotary_upload.extend_from_slice(&[rope; ROTARY_AXES]);
            }
        }
        self.metadata_staging
            .copy(device, &self.metadata, &self.metadata_upload)?;
        if let Some(rotary) = self.rotary.as_mut() {
            self.rotary_staging
                .copy(device, rotary, &self.rotary_upload)?;
        }
        self.info_staging
            .copy(device, &self.info, &self.info_upload)
    }
}
