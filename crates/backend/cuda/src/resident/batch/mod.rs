//! Node-major verification: consecutive projections reuse weights in cache.
//! Recurrent checkpoints stay on the device; KV rollback is a logical prefix.
//! Prefill width 32 keeps one batched arena: auxiliaries record once per node.
mod fusion;
mod lanes_attention;
mod prompt;
mod run;
mod slots;
pub(super) mod sparse;
mod verify_pair;

use super::ActivationArena;
use super::ProgramWeights;
use super::attention_decode;
use super::attention_lanes;
use super::batch_projection;
use super::capture::{Capture, CaptureMode, FusionWorkspace};
use super::fusion_batch;
use super::narrow_kv::NarrowCaches;
use super::nvfp4_gemm;
use super::profile;
use super::prompt_scratch::{Partials, PromptScratch, Registry};
use super::readout::activations::BatchOutput;
use super::readout::sample_readout::SampleReadout;
use super::readout::token_readout;
use super::recurrent_prefill;
use super::states::States;
use crate::buffers::{RowMajor, buffer};
use crate::constants::{METADATA_FIELDS, MTP_KV_OFFSET};
use crate::device::cublaslt::Support;
use crate::device::{CudaDevice, PinnedUpload, Readbacks};
use crate::kernel_source::runtime::{Allocation, Event, Graph};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Recording;
use infer_ir::DataflowGraph;
use infer_kernel_api::abi::SampleRow;
use infer_sampling::DraftTable;
use infer_speculation::LaneDecision;
use infer_spi::media::mrope::ROTARY_AXES;
#[cfg(test)]
pub use lanes_attention::recorded as lanes_attention_recorded;
#[cfg(test)]
pub(super) use run::{prompt_rotary_values, stage_metadata_batch};
use std::sync::{Arc, Mutex};

pub struct BatchReadout {
    pub rows: BatchOutput,
    pub tokens: Option<Vec<Option<u32>>>,
    /// Device sampling's decision per lane; a lane decided on the device has no logits row
    /// unless it fell back to the host.
    pub decisions: Option<Vec<LaneDecision>>,
}
impl BatchReadout {
    pub(super) const fn host(rows: BatchOutput) -> Self {
        Self {
            rows,
            tokens: None,
            decisions: None,
        }
    }
}

/// How a slot replay handles its hidden-state readout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenReadout {
    /// Neither host nor device consumes widened `hidden` rows after this replay.
    None,
    /// Keep widened `hidden` rows resident on device (run widening graph if any, skip `DtoH`).
    Device,
    /// Widen `hidden` rows and read them back to the host.
    Host,
}

/// How a slot replay's readout decides its lanes' tokens.
#[derive(Clone, Copy)]
pub enum LaneReadout<'a> {
    /// Read every active lane's logits; the host decides.
    Host,
    /// Every task is plain greedy; select each lane's greatest logit on the device.
    PlainGreedy,
    /// Sample or verify each lane on the device with these parameters, one per graph lane from
    /// lane zero; lanes past them are skipped. The table holds the distributions verified candidates were
    /// drawn from, if any were. A graph without device sampling reads logits.
    Sample(&'a [SampleRow], Option<&'a DraftTable>),
}

/// Per-lane embedding overrides and the rotary coordinates they run at.
#[derive(Clone, Copy)]
pub(super) struct PromptOverrides<'a> {
    /// `lanes[lane]` selects that lane's external embedding slot.
    pub lanes: &'a [bool],
    /// Absolute per-lane `(t, h, w)`; absent means `[position + lane; 3]`.
    pub rotary: Option<&'a [[usize; ROTARY_AXES]]>,
    /// Leading rows after which the graph stores the recurrent state; zero stores none.
    pub boundary: usize,
}

/// Which readouts a prompt width captures a graph for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptVariants {
    /// One graph for a prompt's middle chunks and one for its last.
    MiddleAndLast,
    /// Only the last chunk's graph, which middle chunks replay too.
    Last,
}

/// Prompt readout variants captured against the same shared scratch.
struct PromptGraphs {
    prefill: Option<Graph>,
    prefill_last: Graph,
    #[cfg(test)]
    state_prefill: Option<Graph>,
}

pub(super) struct ProgramCaptures {
    pub batch: Option<BatchGraph>,
    /// Prompt graphs, narrowest first; see [`super::program::ProgramGeometry::prompt_widths`].
    pub prompts: Vec<BatchGraph>,
    pub forward: Graph,
    pub prefill: Graph,
    pub profile: Option<profile::SlotProfile>,
}

pub(super) struct BatchGraph {
    graph: Option<Graph>,
    readout: Option<Graph>,
    readbacks: Readbacks,
    token_readout: Option<token_readout::TokenReadout>,
    /// Graph of a chunk that reads no logits; `prefill_last` stands in when absent.
    prefill: Option<Graph>,
    prefill_last: Graph,
    precise: Option<PromptGraphs>,
    #[cfg(test)]
    state_prefill: Option<Graph>,
    restore: Vec<Graph>,
    /// Snapshots the verification graph writes and the restore graphs read; graphs address
    /// contract buffers without holding them, so these outlive both.
    _checkpoints: Vec<States>,
    /// Pack and unpack matrices the verification graphs address; none on other paths.
    _projections: Option<batch_projection::Workspace>,
    /// Split-K partial windows the captured fp4 prompt GEMMs accumulate into;
    /// declared after the graphs so their executables drop first.
    _partials: Partials,
    /// Final prompt row the one-row logits projection reads; captured by the prompt graphs.
    prompt_row: Option<Allocation<f32>>,
    _recurrent: recurrent_prefill::Workspace,
    _fusion: Option<fusion_batch::Workspace>,
    /// Shared prompt scratch the prompt graphs captured against.
    _prompt_scratch: Option<Arc<Mutex<PromptScratch>>>,
    /// The scratch's boundary states, when these graphs store them.
    boundary: Option<States>,
    metadata: Vec<Allocation<i32>>,
    /// Owner of the batched metadata rows when the prompt graph uses one allocation.
    metadata_owner: Option<Allocation<i32>>,
    /// Prompt replay is awaited before either pinned staging owner is reused.
    metadata_upload: Vec<i32>,
    metadata_staging: PinnedUpload<i32>,
    rotary_staging: PinnedUpload<i32>,
    prefill_info: Option<Allocation<i32>>,
    /// Per-lane `(t, h, w)` rotary coordinates for prompt chunks; absent below prefill width 32.
    prefill_rotary: Option<Allocation<i32>>,
    hidden: Vec<Allocation<f32>>,
    logits: Vec<Allocation<f32>>,
    /// Prompt lanes' draft features, when the target graph carries them.
    features: Option<Allocation<f32>>,
    pub width: usize,
    /// Token capacity of the KV arena this graph's kernels address. Positions are rows in it,
    /// so a chunk that would write past the end is an internal inconsistency, not a request
    /// the engine may reject later.
    pub capacity: usize,
    /// Positions the state writes lag the `RoPE` position by, matching the MTP KV offset.
    state_offset: i32,
    /// Optional in-graph boundary events (the load's graph profile); declared after
    /// the graphs so their executables are destroyed before the events they record.
    profile: Option<profile::PrefillProfile>,
    precise_profile: Option<profile::PrefillProfile>,
    /// Lazy stream events bracketing chunk graph+widen execution when execution profiling is on.
    chunk_events: Option<(Event, Event)>,
    // Batched width-32 arena anchors every slot allocation past graph replays;
    // declared last so it drops after the graphs that reference its rows.
    _arena: Option<ActivationArena>,
}

pub(super) struct BatchBuilder<'a> {
    pub device: &'a CudaDevice,
    pub graph: &'a DataflowGraph,
    pub weights: &'a ProgramWeights,
    /// Scratch the program's sequences share; only a program's own prompt graphs need it.
    pub scratch: Option<&'a Registry>,
    pub nvfp4: &'a mut nvfp4_gemm::Workspace,
    pub delegated: Option<&'a mut Support>,
    /// Vendor GEMMs for the dense projections of pooled graphs wider than the multi-row kernels'
    /// sweet spot; their shapes are warmed before each graph is captured.
    pub pool_vendor: Option<&'a mut Support>,
    pub attention: &'a mut attention_decode::Workspace,
    pub states: &'a mut States,
    pub fp8_states: &'a mut NarrowCaches,
    pub external: &'a Allocation<f32>,
    pub lane_external: &'a mut Vec<Allocation<f32>>,
    /// Contiguous storage behind `lane_external`, one external hidden row per prompt lane.
    pub lane_external_owner: Option<&'a Allocation<f32>>,
    /// Media feature rows of the prompt lanes, `[feature][lane][hidden]` over the widest prompt
    /// graph; absent where no prompt carries media.
    pub media_features: Option<&'a Allocation<f32>>,
    pub lane_fusion: &'a mut Vec<Option<FusionWorkspace>>,
    /// One block table per lane, indexed exactly like `lane_external`; batched and prefill
    /// captures use entry 0 because their operators do not resolve KV positions.
    pub tables: &'a [Allocation<i32>],
    pub capacity: usize,
    pub width: usize,
    /// Every lane's block table in one tensor, set while capturing the full-width decode graph.
    pub table_root: Option<RowMajor<'a, i32>>,
    /// Scratch of that graph's lane-batched attention.
    pub lanes_attention: Option<&'a mut attention_lanes::Workspace>,
}

/// Decode-only slot graph: lane `i` reads and writes the slot pool's `i`-th state set,
/// so one replay advances every leased sequence through the same weight pass.
///
/// Inactive lanes are masked with a `-1` state position (the state kernels gate writes on
/// it); slot tenants never rewind, so no rollback checkpoints are captured.
pub(super) struct SlotDecodeGraph {
    graph: Graph,
    readout: Option<Graph>,
    state_only: Option<Graph>,
    readbacks: Readbacks,
    token_readout: Option<token_readout::TokenReadout>,
    /// Device sampling over the logits: decode draws, or a draft graph's proposals.
    sample_readout: Option<SampleReadout>,
    metadata_owner: Allocation<i32>,
    metadata_upload: Vec<i32>,
    metadata_staging: PinnedUpload<i32>,
    // Batched hidden rows stay allocated for the graph's writes but are never read back.
    hidden: Allocation<f32>,
    pub(super) external_hidden: bool,
    logits: Allocation<f32>,
    pub width: usize,
    /// Host-side state position each slot's next replay must continue at.
    cursors: Vec<usize>,
    /// Optional in-graph boundary events (the load's graph profile); declared after
    /// the graph so its executable is destroyed before the events it records.
    profile: Option<profile::SlotProfile>,
    // The shared batched arena anchors the graph's activations; declared last so the
    // graph drops first.
    _fusion: Option<fusion_batch::Workspace>,
    _arena: ActivationArena,
}

/// One active lane of a slot decode replay: slot index, token, `RoPE` position, state position.
pub type SlotLane = (usize, u32, usize, usize);

/// How a per-lane `Capture` addresses its activation arena.
#[derive(Clone, Copy)]
pub(in crate::resident) enum LaneMode {
    /// Separate flat per-lane arena (`CaptureMode::Flat`); index selects external and fusion rows.
    Flat(usize),
    /// Row inside a batched arena (`CaptureMode::Row(lane)`).
    Row(usize),
}

/// Which state set and KV block table a per-lane `Capture` binds.
pub(in crate::resident) enum LaneState<'a> {
    /// The program's own state set and single block table (`tables[0]`).
    Program,
    /// A pool slot's state set and block table (`tables[slot]`).
    Slot {
        slot: usize,
        states: &'a mut States,
        fp8_states: &'a mut NarrowCaches,
    },
}

impl BatchBuilder<'_> {
    /// State positions a fused program writes, relative to its `RoPE` positions.
    fn state_offset(weights: &ProgramWeights) -> i32 {
        if weights.fusion.is_some() {
            -i32::try_from(MTP_KV_OFFSET).unwrap_or(0)
        } else {
            0
        }
    }

    /// Build a `Capture` over the whole batch's rows using the builder's own state set and
    /// `tables[0]`.
    pub(in crate::resident) fn batch_capture<'a>(
        &'a mut self,
        scope: &'a Recording<'a>,
        arena: &'a mut ActivationArena,
        metadata: &'a Allocation<i32>,
        fusion: &'a mut Option<FusionWorkspace>,
        mode: CaptureMode,
    ) -> Result<Capture<'a>> {
        Ok(Capture {
            device: self.device,
            scope,
            arena,
            weights: self.weights,
            nvfp4: self.nvfp4,
            attention: self.attention,
            states: self.states,
            fp8_states: self.fp8_states,
            metadata: buffer(metadata)?,
            table: buffer(&self.tables[0])?,
            external: buffer(self.external)?,
            capacity: self.capacity,
            fusion,
            mode,
        })
    }

    /// Build a `Capture` for one lane, binding its external hidden row, fusion workspace, and
    /// either the program's own states (`tables[0]`) or a pool slot's states (`tables[slot]`).
    pub(in crate::resident) fn lane_capture<'a>(
        &'a mut self,
        scope: &'a Recording<'a>,
        arena: &'a mut ActivationArena,
        metadata: &'a Allocation<i32>,
        lane_mode: LaneMode,
        state: LaneState<'a>,
    ) -> Result<Capture<'a>> {
        let (lane, mode) = match lane_mode {
            LaneMode::Flat(lane) => (lane, CaptureMode::Flat),
            LaneMode::Row(lane) => (lane, CaptureMode::Row(lane)),
        };
        let (states, fp8_states, table) = match state {
            LaneState::Program => (&mut *self.states, &mut *self.fp8_states, &self.tables[0]),
            LaneState::Slot {
                slot,
                states,
                fp8_states,
            } => (states, fp8_states, &self.tables[slot]),
        };
        Ok(Capture {
            device: self.device,
            scope,
            arena,
            weights: self.weights,
            nvfp4: self.nvfp4,
            attention: self.attention,
            states,
            fp8_states,
            metadata: buffer(metadata)?,
            table: buffer(table)?,
            external: buffer(&self.lane_external[lane])?,
            capacity: self.capacity,
            fusion: &mut self.lane_fusion[lane],
            mode,
        })
    }
}

/// One allocation for every prompt lane's metadata, as one whole view and a row view per lane;
/// each view holds the allocation. The batched embedding gather reads token ids from the whole.
pub(super) fn batched_metadata(
    device: &CudaDevice,
    width: usize,
) -> Result<(Allocation<i32>, Vec<Allocation<i32>>)> {
    let fields = METADATA_FIELDS;
    let elements = width
        .checked_mul(fields)
        .ok_or_else(|| Error::invalid("metadata size overflow"))?;
    let memory = device.runtime().zeros(elements)?;
    let rows = memory.rows(width)?;
    Ok((memory, rows))
}
