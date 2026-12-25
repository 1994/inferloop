//! Node-major verification: consecutive projections reuse weights in cache.
//! Recurrent checkpoints stay on the device; KV rollback is a logical prefix.
//! Prefill width 32 keeps one batched arena: auxiliaries record once per node.
use super::ActivationDtype;
use super::attention_decode;
use super::attention_lanes;
use super::attention_lowering::{Lowering, Mode, lower};
use super::batch_projection;
use super::buffers::buffer;
use super::capture::checkpoint;
use super::fusion_batch;
use super::norm_rope;
use super::nvfp4_gemm;
use super::planning::metadata;
use super::prefill_burst;
use super::prefill_projection;
use super::prefill_projection::{DensePlan, record_fused_norm, record_narrow};
use super::program;
use super::readout::exact_lm_head::matches_hidden_lm_head;
use super::readout::prompt_logits;
#[cfg(test)]
use super::readout::sample_readout::count_decode_round;
use super::readout::sample_readout::{SampleReadout, host_rows};
use super::readout::token_readout;
use super::recurrent_lowering::Lowering as RecurrentLowering;
use super::recurrent_prefill;
use super::shaped::StateTensor;
use super::slot_batch::{rope, sparse::shared_index};
#[cfg(test)]
use super::tests::prefill_demand;
use super::{
    ActivationArena, ProgramWeights,
    buffers::RowMajor,
    capture::{Capture, CaptureMode, error},
    moe,
    narrow_kv::NarrowCaches,
    planning::profile,
    planning::prompt_scratch::{Partials, PromptScratch},
};
use crate::attention_profile::precise_prefix_positions;
use crate::constants::AUX_KERNEL_TILE;
use crate::constants::INACTIVE_LANE_STATE_POSITION;
use crate::constants::KV_BLOCK_TOKENS;
use crate::constants::MAX_POOL_SLOTS;
use crate::constants::MAX_VERIFICATION_WIDTH;
use crate::constants::METADATA_FIELDS;
use crate::constants::MTP_KV_OFFSET;
use crate::constants::PREFILL_LANES;
use crate::constants::WIDEST_PREFILL_LANES;
use crate::device::cublaslt::Support;
use crate::device::{CudaDevice, ReadbackSource, device_error};
use crate::device::{PinnedUpload, Readbacks};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::mlp::ProjectionWeight;
use infer_core::{Error, ErrorCode, Result, TensorId};
use infer_cuda_kernels::contract::MediaFeatureRowsPlan;
use infer_cuda_kernels::contract::{DecodePlan, VerifyDecodeBf16Buffers, VerifyDecodeBuffers};
use infer_cuda_kernels::contract::{
    EmbeddingBatchPlan, LMHEAD_MAX_BATCH_ROWS, LastRowsKind, LastRowsPlan, Recording,
};
use infer_ir::{
    DataflowGraph, FusedRun, RouteScoring, StateKind, TensorNode, TensorOp, TensorStorage,
};
use infer_kernel_api::abi::SampleRow;
use infer_speculation::LaneDecision;
use infer_spi::media::mrope::ROTARY_AXES;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::mem::take;
use std::sync::Arc;
use std::sync::Mutex;

pub type States = BTreeMap<TensorId, Vec<StateTensor>>;
pub type BatchOutput = Vec<(Vec<f32>, Vec<f32>)>;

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

/// Leading nodes of a routed-expert run whose quantized-activation roles rule the run out.
const ROUTED_RUN_ROLES: usize = 2;

/// How a slot replay's readout decides its lanes' tokens.
#[derive(Clone, Copy)]
pub enum LaneReadout<'a> {
    /// Read every active lane's logits; the host decides.
    Host,
    /// Every task is plain greedy; select each lane's greatest logit on the device.
    PlainGreedy,
    /// Sample or verify each lane on the device with these parameters, one per graph lane from
    /// lane zero; lanes past them are skipped. A graph without device sampling reads logits.
    Sample(&'a [SampleRow]),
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

/// Per-lane metadata plus the batched owner, the shared prompt sidecar and rotary table.
type PromptMetadata<'a> = (
    &'a [Allocation<i32>],
    &'a Allocation<i32>,
    &'a Allocation<i32>,
    Option<&'a Allocation<i32>>,
);

struct PromptCapture<'a> {
    arena: &'a mut ActivationArena,
    info: &'a Allocation<i32>,
    rotary: Option<&'a Allocation<i32>>,
    row: Option<&'a Allocation<f32>>,
}

pub(super) struct Lane {
    pub arena: ActivationArena,
    metadata: Allocation<i32>,
    checkpoints: States,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptReadout {
    Hidden,
    Logits,
    #[cfg(test)]
    StateOnly,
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

struct PromptCaptures {
    regular: PromptGraphs,
    precise: Option<PromptGraphs>,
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
    // Batched width-32 arena anchors every slot allocation past graph replays;
    // declared last so it drops after the graphs that reference its rows.
    _arena: Option<ActivationArena>,
}

pub(super) struct BatchBuilder<'a> {
    pub device: &'a CudaDevice,
    pub graph: &'a DataflowGraph,
    pub weights: &'a ProgramWeights,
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
    pub lane_fusion: &'a mut Vec<Option<program::FusionWorkspace>>,
    /// One block table per lane, indexed exactly like `lane_external`; batched and prefill
    /// captures use entry 0 because their operators do not resolve KV positions.
    pub tables: &'a [Allocation<i32>],
    pub capacity: usize,
    pub width: usize,
    /// Every lane's block table in one tensor, set while capturing the full-width decode graph.
    pub table_root: Option<RowMajor<'a, i32>>,
    /// Scratch of that graph's lane-batched attention.
    pub lanes_attention: Option<&'a mut attention_lanes::Workspace>,
    /// Set while capturing a multi-sequence prompt graph.
    pub burst: Option<prefill_burst::Binding<'a>>,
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

impl BatchBuilder<'_> {
    /// Batch graph plus every prompt graph the program captures, narrowest first.
    ///
    /// A prompt chunk costs one fixed-width replay whatever its token count, so a program
    /// captures a ladder of narrower prompt graphs and routes each chunk to the narrowest
    /// that holds it. The widest is captured first: the rungs view its scratch.
    /// Capture the verification graph (unless the sequence will speculate through the
    /// shared slot pool) plus whichever prompt graphs the configured widths select.
    /// Pool-bound geometry omits the wide prompt arena when a narrow prompt graph is available.
    pub fn build_pair(
        &mut self,
        geometry: program::ProgramGeometry,
    ) -> Result<(Option<BatchGraph>, Vec<BatchGraph>)> {
        if self.weights.batch_width > MAX_VERIFICATION_WIDTH {
            return Err(Error::invalid("verification width exceeds 9"));
        }
        let batch = if geometry.verification > 1 {
            self.width = geometry.verification;
            Some(self.build()?)
        } else {
            None
        };
        let wide = self.weights.prefill_width;
        if wide < PREFILL_LANES && wide > 1 && wide != self.weights.batch_width {
            return Err(Error::invalid(
                "prefill width must match verification width or be 32",
            ));
        }
        let mut prompts = Vec::new();
        for width in geometry.prompt_widths() {
            self.width = width;
            prompts.push(if geometry.stepped(width) {
                self.build32(PromptVariants::Last)?
            } else {
                self.build()?
            });
        }
        prompts.reverse();
        Ok((batch, prompts))
    }

    /// State positions a fused program writes, relative to its `RoPE` positions.
    fn state_offset(weights: &ProgramWeights) -> i32 {
        if weights.fusion.is_some() {
            -i32::try_from(MTP_KV_OFFSET).unwrap_or(0)
        } else {
            0
        }
    }

    /// Decode-only graph over per-slot state sets on one shared batched arena: Linear
    /// nodes read and write their `[width, size]` slots in place (no pack/unpack), pure
    /// activation nodes record once over every row, and state or metadata kernels record
    /// per lane against `lane_states[lane]`/`lane_fp8[lane]`. The builder's own
    /// `states`/`fp8_states` are placeholders
    /// and stay untouched.
    /// # Errors
    /// Rejects mismatched lane slices, a width outside `2..=MAX_POOL_SLOTS` or CUDA
    /// capture failures.
    pub fn build_slots(
        &mut self,
        lane_states: &mut [States],
        lane_fp8: &mut [NarrowCaches],
    ) -> Result<SlotDecodeGraph> {
        let width = lane_states.len();
        // A one-lane rung is valid: it replays exactly one busy slot, and the pool itself keeps
        // the two-slot minimum that plain batching needs.
        if !(1..=MAX_POOL_SLOTS).contains(&width)
            || lane_fp8.len() != width
            || self.lane_external.len() < width
            || self.lane_fusion.len() < width
        {
            return Err(Error::invalid("slot decode lanes"));
        }
        self.warm_pool_vendor(width)?;
        fusion_batch::warm(self, width)?;
        let mut arena = slot_arena(self.device, self.graph, self.weights, width)?;
        let (metadata_owner, metadata) = batched_metadata(self.device, width)?;
        let mut profile = profile::SlotProfile::for_weights(self.device, self.weights);
        let mut fusion = fusion_batch::Workspace::allocate(self.device, self.weights, width)?;
        let graph = self.capture_slots(
            &mut arena,
            (&metadata, &metadata_owner, &mut fusion),
            (lane_states, lane_fp8),
            &mut profile,
            true,
        )?;
        let use_exact_lm_head = self
            .weights
            .exact_lm_head
            .as_ref()
            .filter(|index| {
                profile.is_none()
                    && width <= LMHEAD_MAX_BATCH_ROWS
                    && matches_hidden_lm_head(self.graph, index)
            })
            .cloned();
        let state_only = if self.weights.fusion.is_some() || use_exact_lm_head.is_some() {
            Some(self.capture_slots(
                &mut arena,
                (&metadata, &metadata_owner, &mut fusion),
                (lane_states, lane_fp8),
                &mut profile,
                false,
            )?)
        } else {
            None
        };
        let mut readout_entries = Vec::new();
        let hidden = take_readout(self.device, &arena, self.graph.hidden, &mut readout_entries)?;
        let readout_refs: Vec<_> = readout_entries
            .iter()
            .map(|(id, out)| (&arena, *id, out))
            .collect();
        let readout = readout_graph(self.device, self.weights, &readout_refs)?;
        let logits = take_result(&arena, self.graph.logits)?;
        let token_readout = if let Some(index) = use_exact_lm_head {
            match token_readout::TokenReadout::exact_lm_head(self.device, &hidden, width, index)? {
                Some(readout) => Some(readout),
                None => token_readout::TokenReadout::contiguous(
                    self.device,
                    &logits,
                    width,
                    self.weights,
                )?,
            }
        } else {
            token_readout::TokenReadout::contiguous(self.device, &logits, width, self.weights)?
        };
        let external_hidden = self.weights.fusion.is_some();
        let sample_readout = SampleReadout::new(self.device, &logits, width)?;
        Ok(SlotDecodeGraph {
            token_readout,
            sample_readout,
            graph,
            readout,
            state_only,
            readbacks: Readbacks::contiguous(self.device, &hidden, &logits, width)?,
            metadata_owner,
            metadata_upload: Vec::with_capacity(width * METADATA_FIELDS),
            metadata_staging: PinnedUpload::chain(self.device, width * METADATA_FIELDS)?,
            hidden,
            external_hidden,
            logits,
            width,
            cursors: vec![0; width],
            profile,
            _fusion: fusion,
            _arena: arena,
        })
    }

    /// One launch for every lane of a sequential node, where this graph covers it.
    fn record_lanes_node(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        caches: &[NarrowCaches],
        metadata: &Allocation<i32>,
    ) -> Result<bool> {
        if self.record_lanes_attention(scope, node, arena, caches, (metadata, 1))? {
            return Ok(true);
        }
        if self.table_root.is_some() && rope::record(scope, node, arena, self.weights, metadata)? {
            return Ok(true);
        }
        // Pooled state roots let state nodes record one lane-batched kernel instead of one launch
        // per lane. The builder holds those roots in `states` for this graph only; per-lane and
        // verify graphs keep lane states there.
        if matches!(node.op, TensorOp::Delta { .. } | TensorOp::Conv { .. })
            && node
                .states
                .first()
                .is_some_and(|id| self.states.contains_key(id))
        {
            self.record_pooled_state(scope, node, arena, metadata)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Record one node over every pooled row at once: a state node over the pooled roots, or a
    /// stateless one, addressed through `metadata`.
    fn record_pooled_state(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
    ) -> Result<()> {
        let mut no_fusion = None;
        Capture {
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
            fusion: &mut no_fusion,
            mode: CaptureMode::Pooled,
        }
        .record(node)?;
        Ok(())
    }

    /// Record the fused run that opens at `index` over the pooled rows, as a flat capture when the
    /// pool holds one lane; return how many nodes it covered, zero unless `fusable`. Fused runs
    /// neither take nor feed a quantized-activation role.
    fn record_slot_run(
        &mut self,
        scope: &Recording<'_>,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
        (quant_plan, index, fusable): (&nvfp4_gemm::QuantPairPlan, usize, bool),
    ) -> Result<usize> {
        if !fusable || quant_plan.role(index).is_some() || quant_plan.role(index + 1).is_some() {
            return Ok(0);
        }
        let mut no_fusion = None;
        let mode = if arena.lanes() == 1 {
            CaptureMode::Flat
        } else {
            CaptureMode::Pooled
        };
        Capture {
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
            fusion: &mut no_fusion,
            mode,
        }
        .record_run(self.graph, index, false)
    }

    fn emit_slot_fused_norm(
        &mut self,
        scope: &Recording<'_>,
        (mlp, index, node): (&prefill_projection::MlpPlan, usize, &TensorNode),
        arena: &ActivationArena,
        profile: &mut Option<&mut profile::SlotProfile>,
    ) -> Result<(bool, Option<usize>)> {
        let Some(fused) =
            mlp.fused_norm((index, &self.graph.nodes), arena, self.weights, self.nvfp4)?
        else {
            return Ok((false, None));
        };
        if let Some(profile) = profile.as_mut() {
            profile.graph().boundary(scope, index, node)?;
            if let Some(second) = fused.absorbed_node() {
                profile
                    .graph()
                    .boundary(scope, second, &self.graph.nodes[second])?;
            }
        }
        record_fused_norm(scope, fused, self.weights, self.nvfp4)?;
        Ok((true, fused.absorbed_node()))
    }

    fn emit_slot_dispatch(
        &mut self,
        scope: &Recording<'_>,
        (mlp, index, node): (&prefill_projection::MlpPlan, usize, &TensorNode),
        arena: &mut ActivationArena,
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        (lane_states, lane_fp8): (&mut [States], &mut [NarrowCaches]),
    ) -> Result<()> {
        let width = lane_states.len();
        if node.op == TensorOp::Linear {
            if mlp.record(
                scope,
                (index, &self.graph.nodes),
                arena,
                self.weights,
                self.nvfp4,
                None,
            )? {
                return Ok(());
            }
            let vendor =
                batch_projection::pool_vendor_extents(self.graph, self.weights, node, width)
                    .and(self.pool_vendor.as_deref_mut());
            return batch_projection::record_slots(
                scope,
                node,
                arena,
                self.weights,
                (self.nvfp4, vendor),
                None,
            );
        }
        if self.record_lanes_node(scope, node, arena, lane_fp8, metadata_owner)? {
            return Ok(());
        }
        // Pooled roots are bound with the pool's table; narrower graphs keep one launch per lane.
        if self.table_root.is_some()
            && let Some(index) = shared_index(node, (lane_states, lane_fp8), self.states)
        {
            return self.record_slots_sparse(
                (scope, node, arena),
                (lane_states, lane_fp8),
                (metadata, metadata_owner),
                (1, Some(index)),
            );
        }
        match dispatch32(node, self.weights) {
            Dispatch32::Linear => Err(error("slot decode linear dispatch")),
            Dispatch32::Batched => self.record_pooled_state(scope, node, arena, &metadata[0]),
            Dispatch32::Row => {
                for lane in 0..width {
                    Capture {
                        device: self.device,
                        scope,
                        arena,
                        weights: self.weights,
                        nvfp4: self.nvfp4,
                        attention: self.attention,
                        states: &mut lane_states[lane],
                        fp8_states: &mut lane_fp8[lane],
                        metadata: buffer(&metadata[lane])?,
                        table: buffer(&self.tables[lane])?,
                        external: buffer(&self.lane_external[lane])?,
                        capacity: self.capacity,
                        fusion: &mut self.lane_fusion[lane],
                        mode: CaptureMode::Row(lane),
                    }
                    .record_row(node, lane)?;
                }
                Ok(())
            }
        }
    }

    fn capture_slots(
        &mut self,
        arena: &mut ActivationArena,
        metadata: (
            &[Allocation<i32>],
            &Allocation<i32>,
            &mut Option<fusion_batch::Workspace>,
        ),
        states: (&mut [States], &mut [NarrowCaches]),
        profile: &mut Option<profile::SlotProfile>,
        read_logits: bool,
    ) -> Result<Graph> {
        let (metadata, metadata_owner, fusion) = metadata;
        let (lane_states, lane_fp8) = states;
        let width = lane_states.len();
        let quant_plan = nvfp4_gemm::QuantPairPlan::new(self.graph, self.weights);
        let mut mlp =
            prefill_projection::MlpPlan::new(self.graph, self.weights, (width, &*self.nvfp4));
        mlp.prepare_library(self.device, self.graph, self.weights, arena, self.nvfp4)
            .map_err(device_error)?;
        self.nvfp4.begin_quant_capture();
        if let Some(delegated) = self.delegated.as_deref_mut() {
            delegated.clear_narrow_cache();
        }
        let result = self.device.tile().capture(|scope| {
            // Nodes before this index were recorded by a fused run that opened earlier.
            let mut covered = 0;
            let mut skip_through: Option<usize> = None;
            for (index, node) in self.graph.nodes.iter().enumerate() {
                if skip_through.is_some_and(|until| index <= until)
                    || mlp.absorbs(index)
                    || index < covered
                {
                    continue;
                }
                self.nvfp4.enter_quant_node(index, quant_plan.role(index));
                if !read_logits && node.outputs.iter().any(|id| Some(*id) == self.graph.logits) {
                    self.nvfp4.clear_quant_reuse();
                    continue;
                }
                let mut active_profile = if read_logits { profile.as_mut() } else { None };
                let (emitted, absorbed) = self.emit_slot_fused_norm(
                    scope,
                    (&mlp, index, node),
                    arena,
                    &mut active_profile,
                )?;
                if emitted {
                    skip_through = absorbed;
                    continue;
                }
                // A profiled graph keeps one boundary per node.
                let fusable = profile.is_none();
                covered = index
                    + self.record_slot_run(
                        scope,
                        arena,
                        metadata_owner,
                        (&quant_plan, index, fusable),
                    )?;
                if covered > index {
                    continue;
                }
                if read_logits && let Some(profile) = profile.as_mut() {
                    profile.graph().boundary(scope, index, node)?;
                }
                if let Some(workspace) = fusion.as_mut()
                    && fusion_batch::record(
                        self,
                        scope,
                        node,
                        arena,
                        metadata,
                        metadata_owner,
                        workspace,
                    )?
                {
                    continue;
                }
                self.emit_slot_dispatch(
                    scope,
                    (&mlp, index, node),
                    arena,
                    (metadata, metadata_owner),
                    (lane_states, lane_fp8),
                )?;
            }
            if read_logits && let Some(profile) = profile.as_mut() {
                profile.graph().finish(scope)?;
            }
            Ok(())
        });
        self.nvfp4.end_quant_capture();
        result.map_err(device_error)
    }

    pub(super) fn build_program(
        &mut self,
        geometry: program::ProgramGeometry,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
        fusion: &mut Option<program::FusionWorkspace>,
        forward_captured: bool,
    ) -> Result<ProgramCaptures> {
        let (batch, prompts) = self.build_pair(geometry)?;
        let mut profile = forward_captured
            .then(|| profile::SlotProfile::for_weights(self.device, self.weights))
            .flatten();
        let forward = if forward_captured {
            self.capture_single(arena, metadata, fusion, false, profile.as_mut())?
        } else {
            self.device.tile().capture(|_| Ok(()))?
        };
        let prefill = if forward_captured {
            self.capture_single(arena, metadata, fusion, true, None)?
        } else {
            self.device.tile().capture(|_| Ok(()))?
        };
        Ok(ProgramCaptures {
            batch,
            prompts,
            forward,
            prefill,
            profile,
        })
    }

    pub(super) fn capture_single(
        &mut self,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
        fusion: &mut Option<program::FusionWorkspace>,
        skip_logits: bool,
        profile: Option<&mut profile::SlotProfile>,
    ) -> Result<Graph> {
        self.device.tile().capture(|scope| {
            Capture {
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
                mode: CaptureMode::Flat,
            }
            .record_program(self.graph, skip_logits, profile)
        })
    }

    fn capture_restore(&self, lane: &Lane) -> Result<Graph> {
        self.device.tile().capture(|scope| {
            let recording = scope;
            for (id, tensors) in &lane.checkpoints {
                for (output, input) in self
                    .states
                    .get(id)
                    .ok_or_else(|| error("checkpoint state"))?
                    .iter()
                    .zip(tensors)
                {
                    output.record_copy(recording, input).map_err(error)?;
                }
            }
            Ok(())
        })
    }

    fn allocate_shared_arena(&self, width: usize) -> Result<ActivationArena> {
        let mut arena = ActivationArena::new_batched_with_dtype(
            self.device,
            self.graph,
            width,
            usize::try_from(self.device.profile()?.arena_budget_bytes()).map_err(device_error)?,
            self.weights.activation_dtype,
        )?;
        arena.allocate_bridge(
            self.device,
            ActivationArena::bridge_elements_for(
                self.graph,
                self.weights,
                self.weights.activation_dtype,
                width,
            )?,
        )?;
        Ok(arena)
    }

    pub fn build(&mut self) -> Result<BatchGraph> {
        let width = self.width;
        let verification = (2..=MAX_VERIFICATION_WIDTH).contains(&width);
        let prompt = (PREFILL_LANES..=WIDEST_PREFILL_LANES).contains(&width)
            && width.is_multiple_of(PREFILL_LANES);
        if !verification && !prompt {
            return Err(Error::invalid("verification width"));
        }
        if width >= PREFILL_LANES {
            return self.build32(PromptVariants::MiddleAndLast);
        }
        // Verification records stateless nodes once over a batched arena whose rows the lanes
        // alias; per-lane stateful nodes and the prompt captures keep their lane views.
        let mut shared = Some(self.allocate_shared_arena(width)?);
        let mut lanes = self.allocate_lanes(width, shared.as_ref())?;
        let projections = batch_projection::allocate(self.device, self.graph, width)?;
        let graph = Some(self.capture(&mut lanes, &projections, None, shared.as_mut())?);
        let prefill = self.capture(&mut lanes, &projections, Some(false), None)?;
        let prefill_last = self.capture(&mut lanes, &projections, Some(true), None)?;
        let mut restore = Vec::new();
        let (mut metadata, mut checkpoints, mut hidden, mut logits, mut readout_entries) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for lane in &mut lanes {
            restore.push(self.capture_restore(lane)?);
            hidden.push(take_readout(
                self.device,
                &lane.arena,
                self.graph.hidden,
                &mut readout_entries,
            )?);
            logits.push(take_result(&lane.arena, self.graph.logits)?);
            metadata.push(lane.metadata.clone());
            checkpoints.push(lane.checkpoints.clone());
        }
        let readout = readout_lane_graph(self.device, self.weights, &lanes, &readout_entries)?;
        let token_readout = token_readout::TokenReadout::new(
            self.device,
            &logits,
            width,
            logits[0].len(),
            self.weights,
        )?;
        Ok(BatchGraph {
            token_readout,
            graph,
            readout,
            state_offset: Self::state_offset(self.weights),
            readbacks: Readbacks::pairs(self.device, &hidden, &logits)?,
            prefill: Some(prefill),
            prefill_last,
            precise: None,
            #[cfg(test)]
            state_prefill: None,
            restore,
            _checkpoints: checkpoints,
            _partials: Partials::default(),
            prompt_row: None,
            _recurrent: recurrent_prefill::Workspace::default(),
            _fusion: None,
            _prompt_scratch: None,
            boundary: None,
            prefill_info: None,
            prefill_rotary: None,
            metadata,
            metadata_owner: None,
            metadata_upload: Vec::with_capacity(self.width * METADATA_FIELDS),
            metadata_staging: PinnedUpload::single(self.device, self.width * METADATA_FIELDS)?,
            rotary_staging: PinnedUpload::single(self.device, self.width * ROTARY_AXES)?,
            hidden,
            logits,
            features: None,
            width,
            capacity: self.capacity,
            profile: None,
            precise_profile: None,
            _projections: Some(projections),
            _arena: shared,
        })
    }

    /// Prefill width 32: one batched arena, one metadata tensor per lane.
    /// The prompt arena, with the one-row logits buffer its final chunk projects when the
    /// vocabulary projection supports it.
    fn prompt_arena(&self) -> Result<(ActivationArena, Option<Allocation<f32>>)> {
        let budget =
            usize::try_from(self.device.profile()?.arena_budget_bytes()).map_err(device_error)?;
        if !prompt_logits::supported(self.graph, self.weights) {
            let mut arena = ActivationArena::new_batched_with_dtype(
                self.device,
                self.graph,
                self.width,
                budget,
                self.weights.activation_dtype,
            )?;
            arena.allocate_bridge(
                self.device,
                ActivationArena::bridge_elements_for(
                    self.graph,
                    self.weights,
                    self.weights.activation_dtype,
                    self.width,
                )?,
            )?;
            return Ok((arena, None));
        }
        let mut arena = ActivationArena::new_prompt_with_dtype(
            self.device,
            self.graph,
            self.width,
            budget,
            self.weights.activation_dtype,
        )?;
        arena.allocate_bridge(
            self.device,
            ActivationArena::bridge_elements_for(
                self.graph,
                self.weights,
                self.weights.activation_dtype,
                self.width,
            )?,
        )?;
        Ok((arena, self.prompt_row()?))
    }

    /// Scratch for a narrower prompt rung that views `wider`'s storage, so a rung costs its own
    /// logits row and views the rest. Sharing is sound for the reason
    /// one width's scratch serves every sequence: prompt replays are serialized on the device
    /// stream and nothing reads the scratch after its replay.
    fn narrowed_scratch(
        &self,
        wider: &Arc<Mutex<PromptScratch>>,
        recurrent: recurrent_prefill::Workspace,
    ) -> Result<PromptScratch> {
        let row = self.prompt_row()?;
        let owner = wider
            .lock()
            .map_err(|_| Error::invariant("prompt scratch poisoned"))?;
        let (width, wide) = (self.width, owner.arena.lanes());
        if width >= wide || row.is_some() != owner.row.is_some() {
            return Err(Error::invalid("narrowed prompt scratch geometry"));
        }
        let single = if owner.row.is_some() {
            self.graph.logits
        } else {
            None
        };
        let arena = owner.arena.narrowed(self.graph, width, single)?;
        let partials = owner.partials.narrowed(width)?;
        let readouts = owner.readouts.clone();
        let fusion = match owner.fusion.as_ref() {
            Some(fusion) => Some(fusion.narrowed(width)?),
            None => None,
        };
        drop(owner);
        Ok(PromptScratch::viewing(
            (arena, row, partials, readouts),
            recurrent,
            fusion,
            Arc::clone(wider),
        ))
    }

    /// The one row the final prompt chunk projects onto the vocabulary, when supported.
    fn prompt_row(&self) -> Result<Option<Allocation<f32>>> {
        if !prompt_logits::supported(self.graph, self.weights) {
            return Ok(None);
        }
        self.device.runtime().zeros(self.external.len()).map(Some)
    }

    fn build32(&mut self, variants: PromptVariants) -> Result<BatchGraph> {
        #[cfg(test)]
        self.attention.taps.prepare(
            self.device,
            self.graph,
            self.weights,
            self.width,
            self.capacity,
        )?;
        self.attention
            .prepare_prefill(self.device, self.graph, self.weights, self.width);
        let scratch = self
            .weights
            .prompt_scratch
            .get_or_allocate(self.width, |wider| self.allocate_prompt_scratch(wider))?;
        let mut shared = scratch
            .lock()
            .map_err(|_| Error::invariant("prompt scratch poisoned"))?;
        let (mut arena, prompt_row) = shared_prompt_views(&shared)?;
        let (metadata_owner, metadata) = batched_metadata(self.device, self.width)?;
        let prefill_info = self.device.runtime().zeros(METADATA_FIELDS)?;
        let prefill_rotary = self.prompt_rotary()?;
        let is_draft = self.weights.fusion.is_some();
        let mut profile = profile::PrefillProfile::for_weights(self.device, self.weights);
        let mut precise_profile = if !is_draft && self.weights.attention_profile.is_bf16() {
            profile::PrefillProfile::for_weights(self.device, self.weights)
        } else {
            None
        };
        let boundary = shared.recurrent.boundary().cloned();
        let captures = self.capture_prompt_readouts(
            &mut arena,
            (
                metadata.as_slice(),
                &metadata_owner,
                &prefill_info,
                prefill_rotary.as_ref(),
            ),
            (&mut profile, &mut precise_profile),
            &mut shared,
            (prompt_row.as_ref(), variants),
        )?;
        let mut readout_entries = Vec::new();
        let hidden =
            vec![shared.readout(self.device, &arena, self.graph.hidden, &mut readout_entries)?];
        let logits = vec![take_result(&arena, self.graph.logits)?];
        let features = self
            .graph
            .features
            .map(|id| shared.readout(self.device, &arena, Some(id), &mut readout_entries))
            .transpose()?;
        drop(shared);
        let readout_refs: Vec<_> = readout_entries
            .iter()
            .map(|(id, out)| (&arena, *id, out))
            .collect();
        let readout = readout_graph(self.device, self.weights, &readout_refs)?;
        Ok(BatchGraph {
            token_readout: None,
            graph: None,
            readout,
            state_offset: Self::state_offset(self.weights),
            readbacks: Readbacks::pairs(self.device, &hidden, &logits)?,
            prefill: captures.regular.prefill,
            prefill_last: captures.regular.prefill_last,
            precise: captures.precise,
            #[cfg(test)]
            state_prefill: captures.regular.state_prefill,
            restore: Vec::new(),
            _checkpoints: Vec::new(),
            _projections: None,
            _partials: Partials::default(),
            prompt_row,
            _recurrent: recurrent_prefill::Workspace::default(),
            _fusion: None,
            _prompt_scratch: Some(Arc::clone(&scratch)),
            boundary,
            prefill_info: Some(prefill_info),
            prefill_rotary,
            metadata,
            metadata_owner: Some(metadata_owner),
            metadata_upload: Vec::with_capacity(self.width * METADATA_FIELDS),
            metadata_staging: PinnedUpload::single(self.device, self.width * METADATA_FIELDS)?,
            rotary_staging: PinnedUpload::single(self.device, self.width * ROTARY_AXES)?,
            hidden,
            logits,
            features,
            width: self.width,
            capacity: self.capacity,
            profile,
            precise_profile,
            _arena: Some(arena),
        })
    }

    fn capture_prompt_readouts(
        &mut self,
        arena: &mut ActivationArena,
        metadata: PromptMetadata<'_>,
        profiles: (
            &mut Option<profile::PrefillProfile>,
            &mut Option<profile::PrefillProfile>,
        ),
        scratch: &mut PromptScratch,
        readout: (Option<&Allocation<f32>>, PromptVariants),
    ) -> Result<PromptCaptures> {
        let (profile, precise_profile) = profiles;
        let regular = self.capture_prompt_graphs(arena, metadata, profile, scratch, readout)?;
        // Both variants retain the same arenas, state and metadata. A configured canonical
        // prefix needs its own graphs; without one the variant is never replayed.
        let precise = if self.weights.fusion.is_none()
            && self.weights.attention_profile.is_bf16()
            && precise_prefix_positions() > 0
        {
            self.attention.precise_prefill(true);
            let result =
                self.capture_prompt_graphs(arena, metadata, precise_profile, scratch, readout);
            self.attention.precise_prefill(false);
            Some(result?)
        } else {
            None
        };
        Ok(PromptCaptures { regular, precise })
    }

    fn capture_prompt_graphs(
        &mut self,
        arena: &mut ActivationArena,
        metadata: PromptMetadata<'_>,
        profile: &mut Option<profile::PrefillProfile>,
        scratch: &mut PromptScratch,
        (prompt_row, variants): (Option<&Allocation<f32>>, PromptVariants),
    ) -> Result<PromptGraphs> {
        let PromptScratch {
            partials,
            recurrent,
            fusion,
            ..
        } = scratch;
        let prefill = match variants {
            PromptVariants::MiddleAndLast => Some(self.capture32(
                arena,
                metadata,
                PromptReadout::Hidden,
                profile.as_mut(),
                (partials, recurrent, fusion),
                prompt_row,
            )?),
            PromptVariants::Last => None,
        };
        #[cfg(test)]
        let state_prefill = if prefill_demand::enabled() {
            Some(self.capture32(
                arena,
                metadata,
                PromptReadout::StateOnly,
                None,
                (partials, recurrent, fusion),
                prompt_row,
            )?)
        } else {
            None
        };
        let prefill_last = self.capture32(
            arena,
            metadata,
            PromptReadout::Logits,
            profile.as_mut(),
            (partials, recurrent, fusion),
            prompt_row,
        )?;
        Ok(PromptGraphs {
            prefill,
            prefill_last,
            #[cfg(test)]
            state_prefill,
        })
    }

    /// Only three-axis models need the per-lane table; text-only prompts keep the cheaper
    /// `prefill_info` path and avoid an upload per chunk.
    fn prompt_rotary(&self) -> Result<Option<Allocation<i32>>> {
        if !self.weights.mrope {
            return Ok(None);
        }
        self.device
            .runtime()
            .zeros(self.width * ROTARY_AXES)
            .map(Some)
    }

    /// Prompt scratch for this width, allocated once per program and shared by its sequences.
    fn allocate_prompt_scratch(
        &self,
        wider: Option<&Arc<Mutex<PromptScratch>>>,
    ) -> Result<PromptScratch> {
        let workspace = |wider: Option<&recurrent_prefill::Workspace>| {
            recurrent_prefill::Workspace::new(
                self.device,
                self.graph,
                self.weights,
                self.width,
                wider,
            )
        };
        let recurrent = match wider {
            Some(wider) => {
                let owner = wider
                    .lock()
                    .map_err(|_| Error::invariant("prompt scratch poisoned"))?;
                workspace(Some(&owner.recurrent))?.sharing_boundary(
                    &owner.recurrent,
                    self.graph,
                    self.weights,
                )
            }
            None => workspace(None)?.allocating_boundary(self.device, self.graph, self.weights)?,
        };
        // A ladder rung views the widest scratch, captured first, rather than allocating.
        if let Some(wider) = wider {
            return self.narrowed_scratch(wider, recurrent);
        }
        let (arena, row) = self.prompt_arena()?;
        Ok(PromptScratch::new(
            arena,
            row,
            self.allocate_prompt_partials()?,
            recurrent,
            fusion_batch::Workspace::allocate(self.device, self.weights, self.width)?,
        ))
    }

    fn allocate_prompt_partials(&self) -> Result<Partials> {
        let mut widths = BTreeSet::new();
        for node in &self.graph.nodes {
            if node.op != TensorOp::Linear
                || self.weights.input_scales.contains_key(&node.inputs[1])
                || !self
                    .weights
                    .projections
                    .get(&node.inputs[1])
                    .is_some_and(ProjectionWeight::is_nvfp4)
            {
                continue;
            }
            let rows = self
                .graph
                .tensors
                .iter()
                .find(|tensor| tensor.id == node.outputs[0])
                .ok_or_else(|| Error::invalid("prefill linear output"))?
                .elements()?;
            widths.insert(rows);
        }
        Partials::allocate(self.device, widths, self.width)
    }

    /// Record a verification node once over the batched arena the lanes alias: projections read
    /// and write every lane's row in place, and stateless nodes cover all rows in one launch.
    /// False leaves the node to the per-lane path.
    fn record_shared(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
    ) -> Result<bool> {
        match dispatch32(node, self.weights) {
            Dispatch32::Linear if !self.weights.constants.contains_key(&node.inputs[0]) => {
                batch_projection::record_slots(
                    scope,
                    node,
                    arena,
                    self.weights,
                    (self.nvfp4, None),
                    None,
                )?;
            }
            Dispatch32::Batched => {
                let mut no_fusion = None;
                Capture {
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
                    fusion: &mut no_fusion,
                    mode: CaptureMode::Batched,
                }
                .record(node)?;
            }
            Dispatch32::Linear | Dispatch32::Row => return Ok(false),
        }
        Ok(true)
    }

    /// How this attention node lowers across the verification lanes.
    fn verify_lowering(
        &self,
        node: &TensorNode,
        lanes: &[Lane],
        prefill: Option<bool>,
    ) -> Option<Lowering> {
        let TensorOp::Attention {
            query_heads,
            head_dim,
            window,
            sparse: None,
            ..
        } = node.op
        else {
            return None;
        };
        let &id = node.states.first()?;
        let operands = prefill.is_none()
            && !self.weights.constants.contains_key(&node.inputs[0])
            && self.fp8_states.contains_key(&id)
            && lanes.iter().all(|lane| !lane.checkpoints.contains_key(&id));
        let mode = Mode::Verify {
            lanes: lanes.len(),
            operands,
        };
        Some(lower(
            mode,
            window,
            self.attention.prepared(query_heads, head_dim),
        ))
    }

    /// Verification lanes append their rows, then attend in one grouped launch that reads each
    /// KV block once for all three lanes.
    fn record_verify_attention(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        lanes: &mut [Lane],
    ) -> Result<()> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            ..
        } = node.op
        else {
            return Err(error("expected attention"));
        };
        let id = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        for (index, lane) in lanes.iter_mut().enumerate() {
            Capture {
                device: self.device,
                scope,
                arena: &mut lane.arena,
                weights: self.weights,
                nvfp4: self.nvfp4,
                attention: self.attention,
                states: self.states,
                fp8_states: self.fp8_states,
                metadata: buffer(&lane.metadata)?,
                table: buffer(&self.tables[0])?,
                external: buffer(&self.lane_external[index])?,
                capacity: self.capacity,
                fusion: &mut self.lane_fusion[index],
                mode: CaptureMode::Flat,
            }
            .record_attention_append(node)?;
        }
        let state = self
            .fp8_states
            .get(&id)
            .ok_or_else(|| error("verification FP8 state"))?;
        let (query, output) = (node.inputs[0], node.outputs[0]);
        let decode = DecodePlan {
            heads: query_heads,
            kv_heads,
            dim: head_dim,
            window: i32::try_from(window.unwrap_or(0)).map_err(error)?,
            block: KV_BLOCK_TOKENS,
        };
        if lanes[0].arena.activation_bf16(output).is_ok() {
            let arena = |lane: usize, id| lanes[lane].arena.activation_bf16(id).map_err(error);
            return self.attention.record_verify_bf16(
                &*self.weights.kernels.attention,
                scope,
                decode,
                &VerifyDecodeBf16Buffers {
                    outputs: [arena(0, output)?, arena(1, output)?, arena(2, output)?],
                    queries: [arena(0, query)?, arena(1, query)?, arena(2, query)?],
                    metadata: [
                        buffer(&lanes[0].metadata)?,
                        buffer(&lanes[1].metadata)?,
                        buffer(&lanes[2].metadata)?,
                    ],
                    cache: state.cache(self.weights.kv_scales[&id]),
                    table: buffer(&self.tables[0])?,
                },
            );
        }
        let arena = |lane: usize, id| lanes[lane].arena.activation(id).map_err(error);
        self.attention.record_verify(
            &*self.weights.kernels.attention,
            scope,
            decode,
            &VerifyDecodeBuffers {
                outputs: [arena(0, output)?, arena(1, output)?, arena(2, output)?],
                queries: [arena(0, query)?, arena(1, query)?, arena(2, query)?],
                metadata: [
                    buffer(&lanes[0].metadata)?,
                    buffer(&lanes[1].metadata)?,
                    buffer(&lanes[2].metadata)?,
                ],
                cache: state.cache(self.weights.kv_scales[&id]),
                table: buffer(&self.tables[0])?,
            },
        )
    }

    fn capture(
        &mut self,
        lanes: &mut [Lane],
        projections: &batch_projection::Workspace,
        prefill: Option<bool>,
        mut shared: Option<&mut ActivationArena>,
    ) -> Result<Graph> {
        let width = lanes.len();
        let device = self.device;
        self.nvfp4.end_quant_capture();
        let result = device.tile().capture(|scope| {
            for node in &self.graph.nodes {
                let logits = node.outputs.iter().any(|id| Some(*id) == self.graph.logits);
                if logits && prefill == Some(false) {
                    continue;
                }
                if let Some(arena) = shared.as_deref_mut()
                    && self.record_shared(scope, node, arena, &lanes[0].metadata)?
                {
                    continue;
                }
                if width > 1
                    && node.op == TensorOp::Linear
                    && !(logits && prefill.is_some())
                    && lanes[0].arena.activation_bf16(node.inputs[0]).is_err()
                {
                    batch_projection::record(
                        scope,
                        node,
                        lanes,
                        self.weights,
                        projections,
                        self.nvfp4,
                    )?;
                    continue;
                }
                if self.verify_lowering(node, lanes, prefill) == Some(Lowering::Grouped) {
                    self.record_verify_attention(scope, node, lanes)?;
                    continue;
                }
                for (index, lane) in lanes.iter_mut().enumerate() {
                    if logits && prefill.is_some() && index + 1 != width {
                        continue;
                    }
                    let mut capture = Capture {
                        device: self.device,
                        scope,
                        arena: &mut lane.arena,
                        weights: self.weights,
                        nvfp4: self.nvfp4,
                        attention: self.attention,
                        states: self.states,
                        fp8_states: self.fp8_states,
                        metadata: buffer(&lane.metadata)?,
                        // Flat lanes share the program's single cache, so they share its table.
                        table: buffer(&self.tables[0])?,
                        external: buffer(&self.lane_external[index])?,
                        capacity: self.capacity,
                        fusion: &mut self.lane_fusion[index],
                        mode: CaptureMode::Flat,
                    };
                    let snapshot = prefill
                        .is_none()
                        .then(|| node.states.first())
                        .flatten()
                        .and_then(|id| lane.checkpoints.get_mut(id));
                    if let Some(snapshot) = snapshot {
                        if checkpoint::flat_checkpoint_enabled() {
                            capture.record_flat_checkpoint(node, snapshot)?;
                        } else {
                            capture.record(node)?;
                            let recording = scope;
                            for (output, input) in
                                snapshot.iter().zip(&capture.states[&node.states[0]])
                            {
                                output.record_copy(recording, input).map_err(error)?;
                            }
                        }
                    } else {
                        capture.record(node)?;
                    }
                }
            }
            Ok(())
        });
        self.nvfp4.end_quant_capture();
        result.map_err(device_error)
    }

    /// One graph covering all 32 lanes: Linear reads batched slots directly,
    /// shape-agnostic auxiliaries record once, state/metadata kernels stay per-lane.
    fn record_prompt_pair(
        &self,
        scope: &Recording<'_>,
        first: &TensorNode,
        second: &TensorNode,
        arena: &ActivationArena,
    ) -> Result<bool> {
        let profile = self.device.profile().map_err(error)?;
        prefill_projection::record_pair(scope, first, second, arena, (self.weights, profile))
    }

    fn record_prompt_narrow(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
    ) -> Result<bool> {
        let profile = self.device.profile().map_err(error)?;
        record_narrow(scope, node, arena, (self.weights, profile))
    }

    /// A sequential node of a multi-sequence prompt graph records once per segment, against
    /// that segment's rows, slot state and block table. Row-independent nodes never come here.
    fn record_burst_state(&mut self, scope: &Recording<'_>, node: &TensorNode) -> Result<bool> {
        let dynamic = !node
            .inputs
            .iter()
            .any(|id| self.weights.constants.contains_key(id));
        let sequential = match node.op {
            TensorOp::Conv { .. } | TensorOp::Delta { .. } => true,
            TensorOp::Rope { .. } | TensorOp::Attention { .. } => dynamic,
            _ => !node.states.is_empty(),
        };
        if !sequential {
            return Ok(false);
        }
        let mut binding = self
            .burst
            .take()
            .ok_or_else(|| error("prompt burst binding"))?;
        let result = binding.segments.iter_mut().try_for_each(|segment| {
            if let Some(lowered) = binding.recurrent.lowering(node, self.weights)? {
                if lowered.1 == RecurrentLowering::Rows {
                    return Err(error("prompt burst needs the chunked recurrent path"));
                }
                return binding.recurrent.record(
                    scope,
                    node,
                    &segment.arena,
                    self.weights,
                    segment.states,
                    segment.info,
                    lowered,
                );
            }
            let mut no_fusion = None;
            let (metadata, mode) = match (&node.op, segment.rotary) {
                (TensorOp::Rope { .. }, Some(rotary)) => (rotary, CaptureMode::PrefillRotary),
                _ => (segment.info, CaptureMode::Prefill),
            };
            Capture {
                device: self.device,
                scope,
                arena: &mut segment.arena,
                weights: self.weights,
                nvfp4: self.nvfp4,
                attention: self.attention,
                states: segment.states,
                fp8_states: segment.fp8,
                metadata: buffer(metadata)?,
                table: buffer(segment.table)?,
                external: buffer(self.external)?,
                capacity: self.capacity,
                fusion: &mut no_fusion,
                mode,
            }
            .record(node)
        });
        self.burst = Some(binding);
        result.map(|()| true)
    }

    fn record_prompt_row(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        row: &Allocation<f32>,
        prefill_info: &Allocation<i32>,
    ) -> Result<()> {
        if self.burst.is_some() {
            return self.record_burst_logits(scope, node, arena);
        }
        prompt_logits::record(
            scope,
            node,
            arena,
            self.weights,
            self.nvfp4,
            (row, prefill_info),
        )
        .map(drop)
    }

    /// Project only each segment's last row onto the vocabulary, one weight read for all.
    fn record_burst_logits(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
    ) -> Result<()> {
        let binding = self
            .burst
            .as_mut()
            .ok_or_else(|| error("prompt burst binding"))?;
        let columns = arena.get(node.inputs[0]).map_err(error)?.len() / arena.lanes();
        let plan = LastRowsPlan {
            kind: LastRowsKind::Segments {
                segment_rows: binding.segment_rows,
            },
            lanes: arena.lanes(),
            hidden: columns,
        };
        if let Ok(input) = arena.activation_bf16(node.inputs[0]) {
            self.weights
                .kernels
                .projection
                .last_rows_bf16(
                    scope,
                    &plan,
                    binding.last_rows.operand(),
                    input,
                    buffer(binding.info_batch)?,
                )
                .map_err(error)?;
        } else {
            let input = arena.get(node.inputs[0]).map_err(error)?;
            self.weights
                .kernels
                .projection
                .last_rows(
                    scope,
                    &plan,
                    binding.last_rows.operand(),
                    buffer(&input)?,
                    buffer(binding.info_batch)?,
                )
                .map_err(error)?;
        }
        let segments = binding.segments.len();
        let weight = self
            .weights
            .projections
            .get(&node.inputs[1])
            .ok_or_else(|| error("prompt burst vocabulary weight"))?;
        let last = binding
            .last_rows
            .operand()
            .slice(0..segments * columns)
            .map_err(error)?;
        batch_projection::record_rows(
            (&self.weights.kernels, scope),
            self.nvfp4,
            weight,
            self.weights.activation_quantization(node.inputs[1]),
            RowMajor::new(last, segments, columns)?,
            RowMajor::new(
                binding.logits.operand(),
                segments,
                binding.logits.len() / segments,
            )?,
            segments,
        )
    }

    /// Capture a multi-sequence prompt graph over `self.width` rows.
    pub(super) fn capture_burst(
        &mut self,
        arena: &mut ActivationArena,
        metadata: PromptMetadata<'_>,
        partials: &Partials,
        prompt_row: &Allocation<f32>,
        profile: &mut Option<profile::PrefillProfile>,
    ) -> Result<Graph> {
        let mut recurrent = recurrent_prefill::Workspace::default();
        let mut fusion = None;
        self.capture32(
            arena,
            metadata,
            PromptReadout::Logits,
            profile.as_mut(),
            (partials, &mut recurrent, &mut fusion),
            Some(prompt_row),
        )
    }

    pub(super) fn burst_profile(
        device: &CudaDevice,
        weights: &ProgramWeights,
    ) -> Option<profile::PrefillProfile> {
        profile::PrefillProfile::for_weights(device, weights)
    }

    pub(super) fn burst_partials(&self) -> Result<Partials> {
        self.allocate_prompt_partials()
    }

    pub(super) fn burst_state_offset(weights: &ProgramWeights) -> i32 {
        Self::state_offset(weights)
    }

    fn clear_narrow_cache(&mut self) {
        if let Some(delegated) = self.delegated.as_deref_mut() {
            delegated.clear_narrow_cache();
        }
    }

    fn capture32(
        &mut self,
        arena: &mut ActivationArena,
        metadata: PromptMetadata<'_>,
        readout: PromptReadout,
        profile: Option<&mut profile::PrefillProfile>,
        workspaces: (
            &Partials,
            &mut recurrent_prefill::Workspace,
            &mut Option<fusion_batch::Workspace>,
        ),
        prompt_row: Option<&Allocation<f32>>,
    ) -> Result<Graph> {
        let (metadata, metadata_batch, prefill_info, prefill_rotary) = metadata;
        let (partials, recurrent, fusion) = workspaces;
        let last = readout == PromptReadout::Logits;
        #[cfg(test)]
        let demand = (readout == PromptReadout::StateOnly)
            .then(|| prefill_demand::StateDemand::new(self.graph));
        let quant_plan = nvfp4_gemm::QuantPairPlan::new(self.graph, self.weights);
        let dense = DensePlan::new(self.graph, prompt_row.and(self.graph.logits));
        let mut mlp = prefill_projection::MlpPlan::new(
            self.graph,
            self.weights,
            (arena.lanes(), &*self.nvfp4),
        );
        mlp.prepare_library(self.device, self.graph, self.weights, arena, self.nvfp4)
            .map_err(device_error)?;
        self.nvfp4.begin_quant_capture();
        self.clear_narrow_cache();
        let result = self.device.tile().capture(|scope| {
            let mut boundaries = profile.map(|profile| profile.graph(last));
            let mut skip_through = None;
            for (index, node) in self.graph.nodes.iter().enumerate() {
                if skip_through.is_some_and(|until| index <= until) || mlp.absorbs(index) {
                    continue;
                }
                let logits = node.outputs.iter().any(|id| Some(*id) == self.graph.logits);
                let skip = logits && !last;
                #[cfg(test)]
                let skip = skip || demand.as_ref().is_some_and(|plan| !plan.retains(index));
                if self.skip_quant(&quant_plan, index, skip) {
                    continue;
                }
                // A profiled graph keeps one boundary per node, so it records these per node.
                if boundaries.is_none() {
                    let covered = self.record_prompt_row_run(
                        scope,
                        arena,
                        (&quant_plan, &mlp, index),
                        metadata_batch,
                    )?;
                    if covered > 0 {
                        // The run writes arena slots a cached narrowed input may share.
                        self.clear_narrow_cache();
                        skip_through = Some(index + covered - 1);
                        continue;
                    }
                }
                if let Some(boundaries) = boundaries.as_mut() {
                    boundaries.boundary(scope, index, node)?;
                }
                let mut prompt_target = PromptCapture {
                    arena,
                    info: prefill_info,
                    rotary: prefill_rotary,
                    row: prompt_row,
                };
                if !self.capture32_specialized_node(
                    scope,
                    (index, node, logits, skip, last),
                    (&dense, &mlp, &mut skip_through),
                    &mut prompt_target,
                    boundaries.as_deref_mut(),
                    #[cfg(test)]
                    demand.as_ref(),
                )? {
                    // Only a projection over an activation manages the narrowed-input cache itself;
                    // a constant-input projection takes the row path and writes arena slots too.
                    if node.op != TensorOp::Linear
                        || node
                            .inputs
                            .first()
                            .is_some_and(|input| self.weights.constants.contains_key(input))
                    {
                        self.clear_narrow_cache();
                    }
                    self.record_prompt_node(
                        scope,
                        node,
                        arena,
                        (metadata, metadata_batch, prefill_info, prefill_rotary),
                        (partials, recurrent, fusion),
                    )?;
                }
            }
            if let Some(boundaries) = boundaries.as_mut() {
                boundaries.finish(scope)?;
            }
            Ok(())
        });
        self.clear_narrow_cache();
        self.nvfp4.end_quant_capture();
        result.map_err(device_error)
    }

    /// Record the fused routed-expert, stream-residual or gated-product run that opens at `index` over every
    /// prompt row; return how many nodes it covered. The run neither takes nor feeds a
    /// quantized-activation role, and holds no node of a planned MLP.
    fn record_prompt_row_run(
        &mut self,
        scope: &Recording<'_>,
        arena: &mut ActivationArena,
        (quant_plan, mlp, index): (
            &nvfp4_gemm::QuantPairPlan,
            &prefill_projection::MlpPlan,
            usize,
        ),
        metadata: &Allocation<i32>,
    ) -> Result<usize> {
        let experts = matches!(
            self.graph.nodes[index].op,
            TensorOp::MoeRoute { .. } | TensorOp::ExpertLinear { .. }
        );
        let nodes = if experts {
            ROUTED_RUN_ROLES
        } else {
            FusedRun::at(self.graph, index).map_or(0, |run| run.nodes())
        };
        // A constant data input and the graph's logits hold one row, not the chunk's.
        let single_row = |member: usize| {
            let Some(node) = self.graph.nodes.get(member) else {
                return true;
            };
            node.outputs.iter().any(|id| Some(*id) == self.graph.logits)
                || node
                    .inputs
                    .first()
                    .is_some_and(|id| self.weights.constants.contains_key(id))
        };
        if nodes == 0
            || (index..index + nodes).any(|member| {
                quant_plan.role(member).is_some() || mlp.absorbs(member) || single_row(member)
            })
        {
            return Ok(0);
        }
        let mut no_fusion = None;
        let capture = Capture {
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
            fusion: &mut no_fusion,
            mode: CaptureMode::Batched,
        };
        let covered = if experts {
            capture.record_moe_fused_run(self.graph, index)?
        } else {
            match capture.record_hc_fused_run(self.graph, index)? {
                0 => capture.record_product_run(self.graph, index)?,
                covered => covered,
            }
        };
        if covered == 0 {
            return Ok(0);
        }
        self.nvfp4.clear_quant_reuse();
        for member in index + 1..index + covered {
            self.nvfp4.enter_quant_node(member, None);
        }
        Ok(covered)
    }

    fn record_prompt_norm_rope(
        &mut self,
        scope: &Recording<'_>,
        index: usize,
        prompt: &PromptCapture<'_>,
        boundaries: &mut Option<&mut profile::GraphProfile>,
        fused_second: &mut Option<usize>,
        #[cfg(test)] demand: Option<&prefill_demand::StateDemand>,
    ) -> Result<bool> {
        if self.burst.is_some() {
            return Ok(false);
        }
        let Some(consumed) = norm_rope::record_prompt(
            scope,
            (index, self.graph),
            prompt.arena,
            self.weights,
            (prompt.info, prompt.rotary),
            #[cfg(test)]
            demand,
        )?
        else {
            return Ok(false);
        };
        self.clear_narrow_cache();
        for member in index + 1..index + consumed {
            if let Some(active_boundaries) = boundaries.as_deref_mut() {
                active_boundaries.boundary(scope, member, &self.graph.nodes[member])?;
            }
        }
        *fused_second = Some(index + consumed - 1);
        Ok(true)
    }

    fn capture32_specialized_node(
        &mut self,
        scope: &Recording<'_>,
        (index, node, logits, skip, last): (usize, &TensorNode, bool, bool, bool),
        (dense, mlp, fused_second): (&DensePlan, &prefill_projection::MlpPlan, &mut Option<usize>),
        prompt: &mut PromptCapture<'_>,
        mut boundaries: Option<&mut profile::GraphProfile>,
        #[cfg(test)] demand: Option<&prefill_demand::StateDemand>,
    ) -> Result<bool> {
        if !skip
            && self.record_prompt_norm_rope(
                scope,
                index,
                prompt,
                &mut boundaries,
                fused_second,
                #[cfg(test)]
                demand,
            )?
        {
            return Ok(true);
        }
        let PromptCapture {
            arena,
            info: prefill_info,
            row: prompt_row,
            ..
        } = prompt;
        let arena = &mut **arena;
        let prefill_info = *prefill_info;
        let prompt_row = *prompt_row;
        if let Some(fused) =
            mlp.fused_norm((index, &self.graph.nodes), arena, self.weights, self.nvfp4)?
        {
            self.clear_narrow_cache();
            record_fused_norm(scope, fused, self.weights, self.nvfp4)?;
            if let Some(second) = fused.absorbed_node() {
                if let Some(boundaries) = boundaries {
                    boundaries.boundary(scope, second, &self.graph.nodes[second])?;
                }
                *fused_second = Some(second);
            }
            return Ok(true);
        }
        if !skip && let Some(second) = dense.pair(index) {
            let paired = &self.graph.nodes[second];
            let paired_skip = paired
                .outputs
                .iter()
                .any(|id| Some(*id) == self.graph.logits)
                && !last;
            #[cfg(test)]
            let paired_skip =
                paired_skip || demand.as_ref().is_some_and(|plan| !plan.retains(second));
            if !paired_skip && self.record_prompt_pair(scope, node, paired, arena)? {
                self.clear_narrow_cache();
                if let Some(boundaries) = boundaries {
                    boundaries.boundary(scope, second, paired)?;
                }
                *fused_second = Some(second);
                return Ok(true);
            }
        }
        if !skip && dense.narrow(index) && self.record_prompt_narrow(scope, node, arena)? {
            self.clear_narrow_cache();
            return Ok(true);
        }
        if logits && let Some(row) = prompt_row {
            self.clear_narrow_cache();
            self.record_prompt_row(scope, node, arena, row, prefill_info)?;
            return Ok(true);
        }
        if let Some(until) = mlp.record_multi_linear(
            scope,
            index,
            arena,
            self.weights,
            self.nvfp4,
            self.burst
                .is_none()
                .then(|| buffer(prefill_info))
                .transpose()?,
        )? {
            self.clear_narrow_cache();
            *fused_second = Some(until);
            return Ok(true);
        }
        if mlp.record(
            scope,
            (index, &self.graph.nodes),
            arena,
            self.weights,
            self.nvfp4,
            self.burst
                .is_none()
                .then(|| buffer(prefill_info))
                .transpose()?,
        )? {
            self.clear_narrow_cache();
            return Ok(true);
        }
        Ok(false)
    }

    /// Gather every lane of a target prompt chunk in one launch instead of one per lane.
    /// False leaves draft programs and geometries without contiguous external rows to the
    /// per-lane kernel.
    fn record_prompt_embedding(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        metadata_batch: &Allocation<i32>,
    ) -> Result<bool> {
        let lanes = arena.lanes();
        let (TensorOp::Embedding, None, Some(external)) =
            (&node.op, &self.weights.fusion, self.lane_external_owner)
        else {
            return Ok(false);
        };
        let Some(weight) = self.weights.embeddings.get(&node.inputs[0]) else {
            return Ok(false);
        };
        let slot = arena.slot(node.outputs[0]).map_err(error)?;
        let size = arena.get(node.outputs[0]).map_err(error)?.len();
        let dimension = size / lanes;
        if size != lanes * dimension
            || !dimension.is_multiple_of(AUX_KERNEL_TILE)
            || external.len() < size
            || metadata_batch.len() < lanes * METADATA_FIELDS
        {
            return Ok(false);
        }
        // The owner holds rows for the widest prompt graph; this chunk reads its first lanes.
        let external = buffer(external)?.slice(0..size).map_err(error)?;
        let plan = EmbeddingBatchPlan {
            dimension,
            fields: METADATA_FIELDS,
            tile: AUX_KERNEL_TILE,
        };
        if let Ok(output) = arena.activation_bf16(node.outputs[0]) {
            self.weights
                .kernels
                .projection
                .embedding_batch_bf16(
                    scope,
                    &plan,
                    output,
                    buffer(weight)?,
                    Some(external),
                    buffer(metadata_batch)?,
                )
                .map_err(error)?;
            return Ok(true);
        }
        let output = arena.buffer(slot).map_err(error)?;
        self.weights
            .kernels
            .projection
            .embedding_batch(
                scope,
                &plan,
                output,
                buffer(weight)?,
                Some(external),
                buffer(metadata_batch)?,
            )
            .map_err(error)?;
        Ok(true)
    }

    /// Add each media lane's feature row in one launch; without a feature store the node falls
    /// through to the generic copy, because no lane of that graph carries media.
    fn record_prompt_media_feature(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        metadata_batch: &Allocation<i32>,
    ) -> Result<bool> {
        let (TensorOp::MediaFeature { index }, Some(store)) = (&node.op, self.media_features)
        else {
            return Ok(false);
        };
        let lanes = arena.lanes();
        let size = arena.get(node.outputs[0]).map_err(error)?.len();
        let dimension = size / lanes;
        let levels = self.graph.media_features();
        let store_lanes = store.len() / (levels * dimension).max(1);
        if size != lanes * dimension || lanes > store_lanes || *index >= levels {
            return Err(error("media feature store geometry"));
        }
        let start = index * store_lanes * dimension;
        let feature = buffer(store)?.slice(start..start + size).map_err(error)?;
        let plan = MediaFeatureRowsPlan {
            rows: lanes,
            dimension,
            fields: METADATA_FIELDS,
        };
        if arena.dtype() == ActivationDtype::Bf16 {
            let output = arena.activation_bf16(node.outputs[0]).map_err(error)?;
            let input = arena.activation_bf16(node.inputs[0]).map_err(error)?;
            self.weights
                .kernels
                .state
                .media_feature_rows_bf16(
                    scope,
                    &plan,
                    output,
                    input,
                    (feature, buffer(metadata_batch)?),
                )
                .map_err(error)?;
        } else {
            let output = arena.activation(node.outputs[0]).map_err(error)?;
            let input = arena.activation(node.inputs[0]).map_err(error)?;
            self.weights
                .kernels
                .state
                .media_feature_rows(
                    scope,
                    &plan,
                    output,
                    input,
                    (feature, buffer(metadata_batch)?),
                )
                .map_err(error)?;
        }
        Ok(true)
    }

    fn record_prompt_node(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        metadata: PromptMetadata<'_>,
        workspaces: (
            &Partials,
            &mut recurrent_prefill::Workspace,
            &mut Option<fusion_batch::Workspace>,
        ),
    ) -> Result<()> {
        let (metadata, metadata_batch, prefill_info, prefill_rotary) = metadata;
        let (partials, recurrent, fusion) = workspaces;
        if self.burst.is_some() && self.record_burst_state(scope, node)? {
            return Ok(());
        }
        if self.record_prompt_embedding(scope, node, arena, metadata_batch)?
            || self.record_prompt_media_feature(scope, node, arena, metadata_batch)?
        {
            return Ok(());
        }
        if let Some(workspace) = fusion.as_mut()
            && fusion_batch::record(
                self,
                scope,
                node,
                arena,
                metadata,
                metadata_batch,
                workspace,
            )?
        {
            return Ok(());
        }
        recurrent.record_boundary_history(
            scope,
            node,
            arena,
            self.weights,
            self.states,
            prefill_info,
        )?;
        if let Some(lowered) = recurrent.lowering(node, self.weights)?
            && lowered.1 != RecurrentLowering::Rows
        {
            return recurrent.record(
                scope,
                node,
                arena,
                self.weights,
                self.states,
                prefill_info,
                lowered,
            );
        }
        if self.record_prompt_dynamic(scope, node, arena, prefill_info, prefill_rotary)? {
            return Ok(());
        }
        self.record_prompt_dispatch(scope, node, arena, (metadata, prefill_info), partials)
    }

    /// Record the width-32 dispatch for a node whose special prefill cases did not apply.
    fn record_prompt_dispatch(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        (metadata, prefill_info): (&[Allocation<i32>], &Allocation<i32>),
        partials: &Partials,
    ) -> Result<()> {
        let mut no_fusion = None;
        match dispatch32(node, self.weights) {
            Dispatch32::Linear => {
                prefill_projection::record_active(
                    scope,
                    node,
                    arena,
                    self.weights,
                    partials,
                    self.nvfp4,
                    self.delegated.as_deref_mut(),
                    self.burst
                        .is_none()
                        .then(|| buffer(prefill_info))
                        .transpose()?,
                )?;
            }
            Dispatch32::Batched => {
                Capture {
                    device: self.device,
                    scope,
                    arena: &mut *arena,
                    weights: self.weights,
                    nvfp4: self.nvfp4,
                    attention: self.attention,
                    states: self.states,
                    fp8_states: self.fp8_states,
                    metadata: buffer(&metadata[0])?,
                    table: buffer(&self.tables[0])?,
                    external: buffer(self.external)?,
                    capacity: self.capacity,
                    fusion: &mut no_fusion,
                    mode: CaptureMode::Batched,
                }
                .record(node)?;
            }
            Dispatch32::Row => {
                // Row kernels take scalar per-lane inputs, so a fused program records
                // its embedding and normalization against that lane's own hidden.
                for (lane, meta) in metadata.iter().enumerate().take(self.width) {
                    Capture {
                        device: self.device,
                        scope,
                        arena: &mut *arena,
                        weights: self.weights,
                        nvfp4: self.nvfp4,
                        attention: self.attention,
                        states: self.states,
                        fp8_states: self.fp8_states,
                        metadata: buffer(meta)?,
                        // Every lane of a prompt chunk appends into the one cache this
                        // program owns, so they all resolve through one table.
                        table: buffer(&self.tables[0])?,
                        external: buffer(&self.lane_external[lane])?,
                        capacity: self.capacity,
                        fusion: &mut self.lane_fusion[lane],
                        mode: CaptureMode::Row(lane),
                    }
                    .record_row(node, lane)?;
                }
            }
        }
        Ok(())
    }

    /// Record a prompt-wide sequence kernel for dynamic `RoPE`, attention, short-convolution or
    /// sigmoid-routing nodes.
    fn record_prompt_dynamic(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        prefill_info: &Allocation<i32>,
        prefill_rotary: Option<&Allocation<i32>>,
    ) -> Result<bool> {
        let dynamic = !node
            .inputs
            .iter()
            .any(|id| self.weights.constants.contains_key(id));
        // Sequence operators may read learned constants (a bias bank, sinks, taps, a routing
        // correction) after their data rows; the data rows decide.
        let rows_dynamic = node
            .inputs
            .first()
            .is_some_and(|id| !self.weights.constants.contains_key(id));
        match node.op {
            TensorOp::Rope { .. } if dynamic => {
                let (metadata, mode) = prefill_rotary
                    .map_or((prefill_info, CaptureMode::Prefill), |rotary| {
                        (rotary, CaptureMode::PrefillRotary)
                    });
                self.record_prompt_sequence(scope, node, arena, metadata, mode)?;
            }
            // One launch takes the chunk's rows under `[base, count, offset]`: attention appends
            // and attends every real row, a convolution carries its history through the chunk,
            // and sigmoid routing sends padding rows to no expert.
            TensorOp::Attention { .. }
            | TensorOp::ShortConv { .. }
            | TensorOp::DilatedConv { .. }
            | TensorOp::MoeRoute {
                scoring: RouteScoring::Sigmoid { .. },
                ..
            } if rows_dynamic => {
                self.record_prompt_sequence(
                    scope,
                    node,
                    arena,
                    prefill_info,
                    CaptureMode::Prefill,
                )?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Record one prompt-wide sequence kernel against a chosen metadata binding.
    fn record_prompt_sequence(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
        mode: CaptureMode,
    ) -> Result<()> {
        let mut no_fusion = None;
        Capture {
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
            fusion: &mut no_fusion,
            mode,
        }
        .record(node)
    }

    fn skip_quant(&mut self, plan: &nvfp4_gemm::QuantPairPlan, index: usize, skip: bool) -> bool {
        self.nvfp4
            .enter_quant_node(index, (!skip).then(|| plan.role(index)).flatten());
        skip
    }

    fn allocate_lanes(&self, width: usize, shared: Option<&ActivationArena>) -> Result<Vec<Lane>> {
        let mut lanes = Vec::new();
        let mut bytes = 0u64;
        for _ in 0..width {
            let mut checkpoints = BTreeMap::new();
            for spec in &self.graph.tensors {
                if !matches!(
                    spec.storage,
                    TensorStorage::State {
                        kind: StateKind::Conv | StateKind::LinearAttention,
                        ..
                    }
                ) {
                    continue;
                }
                let mut copies = Vec::new();
                for source in &self.states[&spec.id] {
                    bytes = bytes
                        .checked_add(source.bytes())
                        .ok_or_else(|| Error::invalid("checkpoint overflow"))?;
                    if bytes > self.device.profile()?.checkpoint_budget_bytes() {
                        return Err(Error::invalid("verification checkpoints exceed budget"));
                    }
                    copies.push(source.zeros_like(self.device)?);
                }
                checkpoints.insert(spec.id, copies);
            }
            let arena = if let Some(shared) = shared {
                // Per-lane and whole-slot nodes are recorded in sequence on one stream.
                shared.lane_view(lanes.len())?
            } else {
                let mut arena = ActivationArena::new_with_dtype(
                    self.device,
                    self.graph,
                    usize::try_from(self.device.profile()?.arena_budget_bytes())
                        .map_err(device_error)?,
                    self.weights.activation_dtype,
                )?;
                arena.allocate_bridge(
                    self.device,
                    ActivationArena::bridge_elements_for(
                        self.graph,
                        self.weights,
                        self.weights.activation_dtype,
                        1,
                    )?,
                )?;
                arena
            };
            lanes.push(Lane {
                arena,
                metadata: self.device.runtime().zeros(METADATA_FIELDS)?,
                checkpoints,
            });
        }
        Ok(lanes)
    }
}

/// Node dispatch for prefill width 32 captures.
pub(super) enum Dispatch32 {
    Linear,
    Batched,
    Row,
}

/// Batched recording needs every data input as a `[32, size]` slot; a constant
/// data input is a single row and degrades the node to per-lane recording.
/// Norm weights stay shared constants and never degrade the node.
pub(super) fn dispatch32(node: &TensorNode, weights: &ProgramWeights) -> Dispatch32 {
    let constant = |index: usize| weights.constants.contains_key(&node.inputs[index]);
    let batched = match &node.op {
        TensorOp::Linear => return Dispatch32::Linear,
        TensorOp::Silu
        | TensorOp::Sigmoid
        | TensorOp::Add
        | TensorOp::Multiply
        | TensorOp::MediaFeature { .. } => !node
            .inputs
            .iter()
            .any(|id| weights.constants.contains_key(id)),
        // Block-residual operators without per-row state or positions take every row at once;
        // their constant inputs are learned weights, not data rows.
        TensorOp::Norm { .. }
        | TensorOp::GroupedRmsNorm { .. }
        | TensorOp::ScaleConst { .. }
        | TensorOp::StreamBroadcast { .. }
        | TensorOp::Split { .. }
        | TensorOp::Softcap { .. }
        | TensorOp::SoftcapGlu { .. }
        | TensorOp::HeadClip {
            log_scale: None, ..
        }
        | TensorOp::MoeRoute { .. } => !constant(0),
        TensorOp::PleEmbed { .. } => true,
        TensorOp::GatedNorm { .. }
        | TensorOp::StreamGateMean { .. }
        | TensorOp::MoeCombine { .. }
        | TensorOp::Subtract
        | TensorOp::Concat
        // One gate per row scales every row of the pooled activation in one launch.
        | TensorOp::Scale => !constant(0) && !constant(1),
        TensorOp::StreamScatterAdd { .. } | TensorOp::PleGate { .. } => {
            !constant(0) && !constant(1) && !constant(2)
        }
        TensorOp::UnitNorm { .. } | TensorOp::GatedUpdate => !node
            .inputs
            .iter()
            .any(|id| weights.constants.contains_key(id)),
        TensorOp::DepthMix { .. } => !node.inputs[1..]
            .iter()
            .any(|id| weights.constants.contains_key(id)),
        // Packed banks, dense BF16, and FP8 banks project every routed row in one launch.
        TensorOp::ExpertLinear { .. } => {
            !constant(0)
                && weights
                    .expert_banks
                    .get(&node.inputs[2])
                    .is_some_and(|bank| match &bank.projection {
                        moe::ExpertStorage::Projection(
                            ProjectionWeight::Dense(_)
                            | ProjectionWeight::Fp8(..)
                            | ProjectionWeight::Fp8Block(..),
                        ) => true,
                        moe::ExpertStorage::Projection(_) => false,
                        _ => true,
                    })
        }
        _ => false,
    };
    if batched {
        Dispatch32::Batched
    } else {
        Dispatch32::Row
    }
}

/// A BF16 readout gets a private F32 allocation filled by a widen tail graph.
pub(super) fn take_readout(
    device: &CudaDevice,
    arena: &ActivationArena,
    id: Option<TensorId>,
    entries: &mut Vec<(TensorId, Allocation<f32>)>,
) -> Result<Allocation<f32>> {
    let id = id.ok_or_else(|| Error::invalid("batch readout binding"))?;
    let slot = arena.slot(id)?;
    let memory = arena.memory(slot)?;
    if memory.dtype() == ActivationDtype::Bf16 {
        let out = device.runtime().zeros(memory.len())?;
        entries.push((id, out.clone()));
        return Ok(out);
    }
    memory.allocation()
}

pub(super) fn readout_graph<'a>(
    device: &CudaDevice,
    weights: &ProgramWeights,
    entries: &[(&'a ActivationArena, TensorId, &'a Allocation<f32>)],
) -> Result<Option<Graph>> {
    if entries.is_empty() {
        return Ok(None);
    }
    let graph = device.tile().capture(|scope| {
        for (arena, id, out) in entries {
            let input = arena.activation_bf16(*id).map_err(error)?;
            weights
                .kernels
                .state
                .widen_bf16(scope, out.operand(), input)
                .map_err(error)?;
        }
        Ok(())
    })?;
    Ok(Some(graph))
}

fn readout_lane_graph(
    device: &CudaDevice,
    weights: &ProgramWeights,
    lanes: &[Lane],
    entries: &[(TensorId, Allocation<f32>)],
) -> Result<Option<Graph>> {
    let refs: Vec<_> = entries
        .iter()
        .enumerate()
        .map(|(lane_index, (id, out))| (&lanes[lane_index].arena, *id, out))
        .collect();
    readout_graph(device, weights, &refs)
}

/// One captured output, sharing the arena slot that holds it.
pub(super) fn take_result(
    arena: &ActivationArena,
    id: Option<TensorId>,
) -> Result<Allocation<f32>> {
    let slot = arena.slot(id.ok_or_else(|| Error::invalid("batch result binding"))?)?;
    arena.memory(slot)?.allocation()
}

impl BatchGraph {
    /// Device hidden rows of this graph's prompt lanes, valid after a replay.
    pub(crate) fn hidden_rows(&self) -> Allocation<f32> {
        self.hidden[0].clone()
    }

    /// Device draft features of this graph's prompt lanes, valid after a replay.
    pub(crate) fn feature_rows(&self) -> Option<Allocation<f32>> {
        self.features.clone()
    }

    /// The storage of the recurrent state at a chunk's boundary, when these graphs store it.
    pub(crate) const fn boundary_states(&self) -> Option<&States> {
        self.boundary.as_ref()
    }

    /// Replay one prompt chunk, storing the recurrent state after its first `boundary` rows.
    pub(crate) async fn run_prompt_async(
        &mut self,
        device: &CudaDevice,
        (tokens, position): (&[u32], usize),
        (read_logits, read_hidden): (bool, bool),
        boundary: usize,
    ) -> Result<BatchOutput> {
        if boundary == 0 {
            return self
                .run_async(device, tokens, position, Some(read_logits), read_hidden)
                .await;
        }
        let overrides = PromptOverrides {
            lanes: &[],
            rotary: None,
            boundary,
        };
        self.run32_async(
            device,
            tokens,
            position,
            Some(read_logits),
            read_hidden,
            overrides,
        )
        .await
    }

    pub(crate) async fn run_async(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        prefill: Option<bool>,
        read_hidden: bool,
    ) -> Result<BatchOutput> {
        Ok(self
            .run_readout_async(device, tokens, position, prefill, read_hidden, false)
            .await?
            .rows)
    }

    pub(crate) async fn run_readout_async(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        prefill: Option<bool>,
        read_hidden: bool,
        plain_greedy: bool,
    ) -> Result<BatchReadout> {
        if self.width >= PREFILL_LANES {
            return self
                .run32_async(
                    device,
                    tokens,
                    position,
                    prefill,
                    read_hidden,
                    PromptOverrides {
                        lanes: &[],
                        rotary: None,
                        boundary: 0,
                    },
                )
                .await
                .map(BatchReadout::host);
        }
        let device_tokens = plain_greedy && prefill.is_none() && self.token_readout.is_some();
        let graph = match prefill {
            None => self
                .graph
                .as_ref()
                .ok_or_else(|| Error::invalid("prompt-only batch cannot verify"))?,
            Some(false) => self.prefill.as_ref().unwrap_or(&self.prefill_last),
            Some(true) => &self.prefill_last,
        };
        Self::update_metadata(
            graph,
            &mut self.metadata,
            self.width,
            self.capacity,
            tokens,
            position,
            self.state_offset,
            PromptOverrides {
                lanes: &[],
                rotary: None,
                boundary: 0,
            },
        )?;
        if prefill.is_some() {
            // A prompt graph's append and recurrent kernels resolve positions from this sidecar
            // rather than from the per-lane metadata. run32 writes it; this narrow path replayed
            // the same graphs without writing it, so they read the previous chunk's base - which
            // silently placed KV rows outside the chunk and, with a block table, out of the arena.
            // A verification-only graph has no sidecar: it reads the per-lane metadata above.
            Self::validate_prefill_state(tokens.len(), position, self.state_offset, self.capacity)?;
            if let Some(info) = self.prefill_info.as_ref() {
                metadata::update(
                    graph,
                    info.buffer(),
                    [
                        i32::try_from(position).map_err(device_error)?,
                        i32::try_from(tokens.len()).map_err(device_error)?,
                        self.state_offset,
                        0,
                    ],
                )?;
            }
        }
        let mut sources = Vec::with_capacity(2 * tokens.len());
        for lane in 0..tokens.len() {
            let logits = !device_tokens
                && (prefill.is_none() || prefill == Some(true) && lane + 1 == tokens.len());
            sources.push(read_hidden.then(|| ReadbackSource::all(&self.hidden[lane])));
            sources.push(logits.then(|| ReadbackSource::all(&self.logits[lane])));
        }
        if device_tokens {
            let active: Vec<_> = (0..tokens.len()).collect();
            let readout = self
                .token_readout
                .as_mut()
                .ok_or_else(|| Error::invariant("batch token readout"))?;
            let widen = (read_hidden || readout.uses_exact_lm_head())
                .then_some(self.readout.as_ref())
                .flatten();
            let (rows, tokens) = readout
                .run_async(device, graph, widen, &mut self.readbacks, &sources, &active)
                .await?;
            return Ok(BatchReadout {
                rows,
                tokens: Some(tokens.into_iter().map(Some).collect()),
                decisions: None,
            });
        }
        let mut rows = self
            .readbacks
            .run_async(device, graph, self.readout.as_ref(), &sources)
            .await?
            .into_iter();
        (0..tokens.len())
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch logits readback"))?,
                ))
            })
            .collect::<Result<_>>()
            .map(BatchReadout::host)
    }

    /// State positions this graph lags its `RoPE` position by.
    fn validate_prefill_state(
        count: usize,
        position: usize,
        state_offset: i32,
        capacity: usize,
    ) -> Result<()> {
        let last_row = i64::try_from(position).map_err(device_error)?
            + i64::try_from(count).map_err(device_error)?
            - 1
            + i64::from(state_offset);
        if last_row >= i64::try_from(capacity).map_err(device_error)? {
            return Err(Error::new(
                ErrorCode::Capacity,
                format!(
                    "prompt state rows end at {last_row} (base {position}, {count} tokens, offset {state_offset}), past the {capacity}-token KV arena"
                ),
            ));
        }
        Ok(())
    }
    #[must_use]
    pub const fn state_offset(&self) -> i32 {
        self.state_offset
    }

    /// One lane's metadata tuple, with the same inactive-tail and capacity contract as the
    /// per-lane updater. Both the scalar and the batched staging paths consume this function.
    fn metadata_rows(
        width: usize,
        capacity: usize,
        tokens: &[u32],
        position: usize,
        state_offset: i32,
        overrides: PromptOverrides<'_>,
    ) -> Result<Vec<[i32; METADATA_FIELDS]>> {
        let mut rows = Vec::with_capacity(width);
        for lane in 0..width {
            let token = tokens.get(lane).copied().unwrap_or(0);
            let pos = i32::try_from(position + lane).map_err(device_error)?;
            let state_pos = if width >= PREFILL_LANES && lane >= tokens.len() {
                -1
            } else {
                pos.saturating_add(state_offset)
            };
            // A KV row past the arena would be written out of bounds by the state kernels, and
            // the earlier kernels only report that on a checked load. Refuse it here, where the
            // numbers are still host-side.
            // `-1` is the inactive sentinel the kernels skip; anything below it, or at or past
            // the arena depth, would address a row the state kernels do not check on store.
            if state_pos < -1 || state_pos >= i32::try_from(capacity).map_err(device_error)? {
                return Err(Error::new(
                    ErrorCode::Capacity,
                    format!(
                        "state position {state_pos} (base {position}, lane {lane}, offset {state_offset}) \
                         exceeds the {capacity}-token KV arena"
                    ),
                ));
            }
            rows.push([
                pos,
                i32::try_from(token).map_err(device_error)?,
                state_pos,
                i32::from(overrides.lanes.get(lane).copied().unwrap_or(false)),
            ]);
        }
        Ok(rows)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Launch fields are independent scalars; bundling them would hide the metadata contract"
    )]
    fn update_metadata(
        graph: &Graph,
        metadata: &mut [Allocation<i32>],
        width: usize,
        capacity: usize,
        tokens: &[u32],
        position: usize,
        state_offset: i32,
        overrides: PromptOverrides<'_>,
    ) -> Result<()> {
        let rows = Self::metadata_rows(width, capacity, tokens, position, state_offset, overrides)?;
        for (metadata, values) in metadata.iter_mut().take(width).zip(rows) {
            metadata::update(graph, metadata.buffer(), values)?;
        }
        Ok(())
    }

    /// Stage all prompt lanes' metadata in one host-to-device copy instead of one tiny
    /// `graph.update` kernel per lane. The rows stay in the same owner the captured graph
    /// already points at, so only the transfer granularity changes.
    fn update_metadata_batch(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        overrides: PromptOverrides<'_>,
    ) -> Result<()> {
        let owner = self
            .metadata_owner
            .as_mut()
            .ok_or_else(|| Error::invariant("batched metadata owner"))?;
        stage_metadata_batch(
            device,
            owner,
            (&mut self.metadata_upload, &mut self.metadata_staging),
            self.width,
            self.capacity,
            tokens,
            position,
            self.state_offset,
            overrides,
        )
    }

    fn validate_prompt_positions(&self, count: usize, position: usize) -> Result<()> {
        // The slot-decode path already refuses a state position past the arena
        // (`stage_lanes`); the prompt path has to as well, because the prefill append and
        // decode kernels address that many rows of KV without a checked load.
        let last_row = i64::try_from(position).map_err(device_error)?
            + i64::try_from(count).map_err(device_error)?
            - 1
            + i64::from(self.state_offset);
        if last_row >= i64::try_from(self.capacity).map_err(device_error)? {
            return Err(Error::new(
                ErrorCode::Capacity,
                format!(
                    "prompt state rows end at {last_row} (base {position}, {} tokens, offset {}), \
                     past the {}-token KV arena",
                    count, self.state_offset, self.capacity
                ),
            ));
        }
        Ok(())
    }

    fn prompt_readout_graph<'a>(
        regular: (Option<&'a Graph>, &'a Graph),
        selected: Option<&'a PromptGraphs>,
        state: Option<&'a Graph>,
        readout: Option<bool>,
        read_hidden: bool,
    ) -> Result<&'a Graph> {
        let last = selected.map_or(regular.1, |graphs| &graphs.prefill_last);
        let prefill = selected
            .map_or(regular.0, |graphs| graphs.prefill.as_ref())
            .unwrap_or(last);
        match readout {
            Some(false) => {
                #[cfg(test)]
                if !read_hidden && prefill_demand::enabled() {
                    let state = selected.map_or(state, |graphs| graphs.state_prefill.as_ref());
                    return Ok(state.unwrap_or(prefill));
                }
                #[cfg(not(test))]
                let _ = (read_hidden, state);
                Ok(prefill)
            }
            Some(true) => Ok(last),
            None => Err(Error::invalid("prompt-only batch cannot verify")),
        }
    }

    /// Batched slots read back in one copy each; per-lane rows are split on host.
    async fn run32_async(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        prefill: Option<bool>,
        read_hidden: bool,
        overrides: PromptOverrides<'_>,
    ) -> Result<BatchOutput> {
        self.validate_prompt_positions(tokens.len(), position)?;
        self.update_prompt_rotary(device, tokens.len(), position, overrides.rotary)?;
        // Stage batched metadata before taking the graph borrow; the owner is a disjoint
        // field and the copy is ordered on the same stream as the later replay.
        let staged_metadata = self.metadata_owner.is_some();
        if staged_metadata {
            self.update_metadata_batch(device, tokens, position, overrides)?;
        }
        let precise = self.precise.is_some()
            && position
                .checked_add(tokens.len())
                .is_some_and(|end| end <= precise_prefix_positions());
        #[cfg(test)]
        let state = self.state_prefill.as_ref();
        #[cfg(not(test))]
        let state = None;
        let graph = Self::prompt_readout_graph(
            (self.prefill.as_ref(), &self.prefill_last),
            self.precise.as_ref().filter(|_| precise),
            state,
            prefill,
            read_hidden,
        )?;
        if !staged_metadata {
            Self::update_metadata(
                graph,
                &mut self.metadata,
                self.width,
                self.capacity,
                tokens,
                position,
                self.state_offset,
                overrides,
            )?;
        }
        metadata::update(
            graph,
            self.prefill_info
                .as_ref()
                .ok_or_else(|| Error::invariant("prefill metadata"))?
                .buffer(),
            [
                i32::try_from(position).map_err(device_error)?,
                i32::try_from(tokens.len()).map_err(device_error)?,
                self.state_offset,
                i32::try_from(overrides.boundary).map_err(device_error)?,
            ],
        )?;
        let hidden_dim = self.hidden[0].len() / self.width;
        // A one-row logits slot already holds the final lane.
        let single_logits = self.prompt_row.is_some();
        let vocabulary = self.logits[0].len() / if single_logits { 1 } else { self.width };
        let sources = [
            read_hidden
                .then(|| ReadbackSource::slice(&self.hidden[0], 0, tokens.len() * hidden_dim)),
            (prefill == Some(true)).then(|| {
                ReadbackSource::slice(
                    &self.logits[0],
                    if single_logits {
                        0
                    } else {
                        (tokens.len() - 1) * vocabulary
                    },
                    vocabulary,
                )
            }),
        ];
        let profile = if precise {
            &self.precise_profile
        } else {
            &self.profile
        };
        if sources.iter().all(Option::is_none) && profile.is_none() {
            // The host reads nothing, but a draft on the device reads every chunk's widened rows.
            match self.readout.as_ref() {
                Some(widen) => {
                    device.tile().submit(graph)?;
                    device.tile().run(widen.launch()).await?;
                }
                None => device.tile().run(graph.launch()).await?,
            }
            return Ok(vec![(Vec::new(), Vec::new()); tokens.len()]);
        }
        let rows = self
            .readbacks
            .run_async(device, graph, self.readout.as_ref(), &sources)
            .await;
        if rows.is_ok()
            && let Some(profile) = profile
        {
            let last = prefill == Some(true) || self.prefill.is_none();
            profile.report(last, tokens.len(), position);
        }
        Self::prompt_rows(rows?, (tokens.len(), hidden_dim), read_hidden)
    }

    fn prompt_rows(
        rows: Vec<Vec<f32>>,
        (lanes, hidden_dim): (usize, usize),
        read_hidden: bool,
    ) -> Result<BatchOutput> {
        let mut rows = rows.into_iter();
        let hidden_rows = rows
            .next()
            .ok_or_else(|| Error::invariant("batch hidden readback"))?;
        let mut logits = rows
            .next()
            .ok_or_else(|| Error::invariant("batch logits readback"))?;
        (0..lanes)
            .map(|lane| {
                let hidden = if read_hidden {
                    hidden_rows[lane * hidden_dim..(lane + 1) * hidden_dim].to_vec()
                } else {
                    Vec::new()
                };
                let logits = if lane + 1 == lanes {
                    take(&mut logits)
                } else {
                    Vec::new()
                };
                Ok((hidden, logits))
            })
            .collect()
    }

    /// Write the per-lane `(t, h, w)` table a prompt chunk's M-RoPE kernel reads.
    fn update_prompt_rotary(
        &mut self,
        device: &CudaDevice,
        lanes: usize,
        position: usize,
        rotary: Option<&[[usize; ROTARY_AXES]]>,
    ) -> Result<()> {
        let Some(table) = self.prefill_rotary.as_mut() else {
            return Ok(());
        };
        let values = prompt_rotary_values(self.width, lanes, position, rotary)?;
        self.rotary_staging.copy(device, table, &values)
    }

    /// Replay one prompt chunk whose media lanes carry precomputed embeddings.
    ///
    /// The caller has already copied each media row into its lane's external slot on the device
    /// stream; `overrides[lane]` selects that slot in the embedding kernel.
    pub(crate) async fn run_media_async(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        read_logits: bool,
        overrides: PromptOverrides<'_>,
    ) -> Result<BatchOutput> {
        if overrides.lanes.len() != tokens.len() {
            return Err(Error::invalid("media prefill overrides"));
        }
        self.run32_async(
            device,
            tokens,
            position,
            Some(read_logits),
            false,
            overrides,
        )
        .await
    }

    #[cfg(test)]
    #[expect(
        clippy::used_underscore_binding,
        reason = "Test observes the retained graph owner allocation"
    )]
    pub(super) fn test_fusion_scratch_bytes(&self) -> usize {
        // Prompt graphs share their fusion rows through the program's scratch.
        let scratch = self._prompt_scratch.as_ref().map_or(0, |scratch| {
            scratch.lock().map_or(0, |scratch| {
                scratch
                    .fusion
                    .as_ref()
                    .map_or(0, fusion_batch::Workspace::bytes)
            })
        });
        scratch
            + self
                ._fusion
                .as_ref()
                .map_or(0, fusion_batch::Workspace::bytes)
    }

    /// Passive readback of the most recent prompt replay; never launches a graph.
    #[cfg(test)]
    pub(super) fn test_retained_prompt_hidden(
        &self,
        device: &CudaDevice,
        position: usize,
        rows: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if rows == 0 || rows > self.width || self.hidden.len() != 1 {
            return Err(Error::invalid("test retained prompt rows"));
        }
        let info = device.runtime().read(
            self.prefill_info
                .as_ref()
                .ok_or_else(|| Error::invariant("test retained prompt metadata"))?,
        )?;
        let expected = [
            i32::try_from(position).map_err(device_error)?,
            i32::try_from(rows).map_err(device_error)?,
        ];
        if info.get(..2) != Some(expected.as_slice()) {
            return Err(Error::invalid(
                "test retained prompt is not the requested replay",
            ));
        }
        let values = device.runtime().read(&self.hidden[0])?;
        let columns = values.len() / self.width;
        if columns == 0 || values.len() % self.width != 0 {
            return Err(Error::invariant("test retained prompt hidden shape"));
        }
        Ok(values
            .chunks_exact(columns)
            .take(rows)
            .map(<[f32]>::to_vec)
            .collect())
    }

    pub(crate) fn restore_async<'a>(
        &self,
        device: &'a CudaDevice,
        count: usize,
    ) -> impl Future<Output = Result<()>> + Send + 'a {
        let launch = self
            .restore
            .get(count - 1)
            .map(Graph::launch)
            .ok_or_else(|| Error::invalid("batch commit count"));
        async move { device.tile().run(launch?).await }
    }
}

pub(super) fn prompt_rotary_values(
    width: usize,
    lanes: usize,
    position: usize,
    rotary: Option<&[[usize; ROTARY_AXES]]>,
) -> Result<Vec<i32>> {
    if lanes > width || rotary.is_some_and(|values| values.len() != lanes) {
        return Err(Error::invalid("prompt rotary table width"));
    }
    let elements = width
        .checked_mul(ROTARY_AXES)
        .ok_or_else(|| Error::invalid("prompt rotary table overflow"))?;
    let mut values = vec![0_i32; elements];
    for lane in 0..lanes {
        let axes = if let Some(rotary) = rotary {
            rotary[lane]
        } else {
            let value = position
                .checked_add(lane)
                .ok_or_else(|| Error::invalid("prompt rotary position overflow"))?;
            [value; ROTARY_AXES]
        };
        for (target, axis) in values[lane * ROTARY_AXES..][..ROTARY_AXES]
            .iter_mut()
            .zip(axes)
        {
            *target = i32::try_from(axis).map_err(device_error)?;
        }
    }
    Ok(values)
}

/// Stage one prompt chunk's batched metadata rows into their existing owner.
///
/// The pinned source remains owned by the graph. The caller awaits replay completion
/// before the next prompt chunk can overwrite this staging storage.
#[expect(
    clippy::too_many_arguments,
    reason = "The staging contract names each launch scalar explicitly instead of hiding them"
)]
pub(super) fn stage_metadata_batch(
    device: &CudaDevice,
    owner: &Allocation<i32>,
    (upload, staging): (&mut Vec<i32>, &mut PinnedUpload<i32>),
    width: usize,
    capacity: usize,
    tokens: &[u32],
    position: usize,
    state_offset: i32,
    overrides: PromptOverrides<'_>,
) -> Result<()> {
    let rows =
        BatchGraph::metadata_rows(width, capacity, tokens, position, state_offset, overrides)?;
    upload.clear();
    for row in rows {
        upload.extend_from_slice(&row);
    }
    staging.copy(device, owner, upload)
}

/// One active lane of a slot decode replay: slot index, token, `RoPE` position, state position.
pub type SlotLane = (usize, u32, usize, usize);

impl SlotDecodeGraph {
    #[cfg(test)]
    pub(super) fn test_hidden(&self, device: &CudaDevice, slot: usize) -> Result<Vec<f32>> {
        if slot >= self.width {
            return Err(Error::invalid("test hidden slot"));
        }
        let values = device.runtime().read(&self.hidden)?;
        let columns = values.len() / self.width;
        Ok(values[slot * columns..(slot + 1) * columns].to_vec())
    }

    /// Validate the lane set against the cursors, then stage every slot's metadata for
    /// the next replay. `graph` only retains the metadata writes until that replay.
    fn stage_lanes(
        metadata: &mut Vec<i32>,
        cursors: &[usize],
        width: usize,
        external_hidden: bool,
        lanes: &[SlotLane],
        capacity: usize,
        vocabulary: usize,
    ) -> Result<()> {
        if lanes.is_empty() || lanes.len() > width {
            return Err(Error::invalid("slot decode lane count"));
        }
        let mut per_slot = vec![None; width];
        for &(slot, token, rope_pos, state_pos) in lanes {
            if slot >= width
                || per_slot[slot].is_some()
                || usize::try_from(token).map_err(device_error)? >= vocabulary
                || state_pos >= capacity
            {
                return Err(Error::invalid("slot decode slot, token or position"));
            }
            if state_pos != cursors[slot] {
                return Err(Error::invalid("nonsequential slot state position"));
            }
            per_slot[slot] = Some((token, rope_pos, state_pos));
        }
        metadata.clear();
        for entry in per_slot.iter().take(width) {
            let values = match *entry {
                Some((token, rope_pos, state_pos)) => [
                    i32::try_from(rope_pos).map_err(device_error)?,
                    i32::try_from(token).map_err(device_error)?,
                    i32::try_from(state_pos).map_err(device_error)?,
                    i32::from(external_hidden),
                ],
                None => [0, 0, INACTIVE_LANE_STATE_POSITION, 0],
            };
            metadata.extend_from_slice(&values);
        }
        Ok(())
    }

    /// Replay one decode step for the active lanes in `lanes` (output order); every other
    /// lane is masked with a `-1` state position so its slot's state stays untouched.
    ///
    /// Each active lane's state position must equal the slot cursor (same nonsequential
    /// rejection as the single-step path) and advances it by one on success. Returns one
    /// `(hidden, logits)` pair per active lane; external-hidden draft graphs return
    /// hidden rows for their next step, while target decode uses logits-only readout.
    /// # Errors
    /// Rejects empty/oversized lane sets, duplicate or unknown slots, out-of-vocabulary
    /// tokens, out-of-capacity state positions, stale cursors and CUDA replay failures.
    pub(crate) async fn run_lanes_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        capacity: usize,
        vocabulary: usize,
        read_logits: bool,
    ) -> Result<BatchOutput> {
        Ok(self
            .run_lanes_readout_async(
                device,
                lanes,
                (capacity, vocabulary),
                read_logits,
                LaneReadout::Host,
            )
            .await?
            .rows)
    }

    /// Whether the graph samples its lanes on the device instead of reading their logits.
    pub(super) const fn samples_on_device(&self) -> bool {
        self.sample_readout.is_some()
    }

    /// [`Self::run_lanes_async`] with the lanes' tokens decided as `readout` asks: plain-greedy
    /// selection or device sampling reads hidden rows plus a token per lane instead of logits.
    /// # Errors
    /// As [`Self::run_lanes_async`], plus rejected device decisions.
    async fn run_lane_tokens(
        &mut self,
        device: &CudaDevice,
        sources: &[Option<ReadbackSource>],
        active: &[usize],
        read_logits: bool,
    ) -> Result<(BatchOutput, Vec<u32>)> {
        let graph = if read_logits {
            &self.graph
        } else {
            self.state_only
                .as_ref()
                .ok_or_else(|| Error::invalid("state-only draft graph"))?
        };
        let readout = self
            .token_readout
            .as_mut()
            .ok_or_else(|| Error::invariant("slot token readout"))?;
        let needs_hidden = read_logits && self.external_hidden;
        let widen = (needs_hidden || readout.uses_exact_lm_head())
            .then_some(self.readout.as_ref())
            .flatten();
        let readout_base = if readout.uses_exact_lm_head() {
            self.state_only
                .as_ref()
                .ok_or_else(|| Error::invariant("exact lm_head state-only graph missing"))?
        } else {
            graph
        };
        readout
            .run_async(
                device,
                readout_base,
                widen,
                &mut self.readbacks,
                sources,
                active,
            )
            .await
    }

    pub(crate) async fn run_lanes_readout_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        (capacity, vocabulary): (usize, usize),
        read_logits: bool,
        readout: LaneReadout<'_>,
    ) -> Result<BatchReadout> {
        let device_tokens = read_logits
            && matches!(readout, LaneReadout::PlainGreedy)
            && self.token_readout.is_some();
        let sample_rows = match readout {
            LaneReadout::Sample(rows) if read_logits && self.sample_readout.is_some() => Some(rows),
            _ => None,
        };
        Self::stage_lanes(
            &mut self.metadata_upload,
            &self.cursors,
            self.width,
            self.external_hidden,
            lanes,
            capacity,
            vocabulary,
        )?;
        self.metadata_staging
            .copy(device, &self.metadata_owner, &self.metadata_upload)?;
        let vocabulary = self.logits.len() / self.width;
        let mut sources = Vec::with_capacity(2 * lanes.len());
        for &(slot, ..) in lanes {
            sources.push((read_logits && self.external_hidden).then(|| {
                ReadbackSource::slice(
                    &self.hidden,
                    slot * (self.hidden.len() / self.width),
                    self.hidden.len() / self.width,
                )
            }));
            sources.push(
                (read_logits && !device_tokens && sample_rows.is_none())
                    .then(|| ReadbackSource::slice(&self.logits, slot * vocabulary, vocabulary)),
            );
        }
        if let Some(rows) = sample_rows {
            return self.sample_lanes(device, &sources, lanes, rows).await;
        }
        let (output, tokens) = if device_tokens {
            let active: Vec<_> = lanes.iter().map(|&(slot, ..)| slot).collect();
            let (rows, tokens) = self
                .run_lane_tokens(device, &sources, &active, read_logits)
                .await?;
            (Some(rows), Some(tokens.into_iter().map(Some).collect()))
        } else {
            (None, None)
        };
        let rows = if output.is_none() {
            let graph = if read_logits {
                &self.graph
            } else {
                self.state_only
                    .as_ref()
                    .ok_or_else(|| Error::invalid("state-only draft graph"))?
            };
            self.readbacks
                .run_async(device, graph, self.readout.as_ref(), &sources)
                .await?
        } else {
            Vec::new()
        };
        self.advance(lanes, read_logits);
        let mut rows = rows.into_iter();
        if let Some(rows) = output {
            return Ok(BatchReadout {
                rows,
                tokens,
                decisions: None,
            });
        }
        lanes
            .iter()
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("slot hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("slot logits readback"))?,
                ))
            })
            .collect::<Result<_>>()
            .map(BatchReadout::host)
    }

    /// Replay with device sampling over `rows` (one per graph lane), read each lane's hidden row
    /// and decision, then the logits of lanes the kernel left to the host.
    async fn sample_lanes(
        &mut self,
        device: &CudaDevice,
        sources: &[Option<ReadbackSource>],
        lanes: &[SlotLane],
        rows: &[SampleRow],
    ) -> Result<BatchReadout> {
        let active = |slot: usize| lanes.iter().any(|&(lane, ..)| lane == slot);
        let sample = self
            .sample_readout
            .as_mut()
            .ok_or_else(|| Error::invariant("slot decode sample readout"))?;
        sample.upload(device, rows, active)?;
        #[cfg(test)]
        count_decode_round();
        let widen = sources
            .iter()
            .step_by(2)
            .any(Option::is_some)
            .then_some(self.readout.as_ref())
            .flatten();
        let (read, words) = self
            .readbacks
            .run_with_tokens_async(device, &self.graph, widen, sources, sample.tail())
            .await?;
        // The replay advanced the slots even if reading the rest fails.
        self.advance(lanes, true);
        let words = words
            .first()
            .ok_or_else(|| Error::invariant("slot decode sample results"))?;
        let by_slot = self
            .sample_readout
            .as_ref()
            .ok_or_else(|| Error::invariant("slot decode sample readout"))?
            .decisions(rows, words, active)?;
        let decisions: Vec<_> = lanes
            .iter()
            .map(|&(slot, ..)| by_slot.get(slot).copied().unwrap_or(LaneDecision::Fallback))
            .collect();
        let fallback: Vec<_> = lanes
            .iter()
            .zip(&decisions)
            .map(|(&(slot, ..), decision)| (*decision == LaneDecision::Fallback).then_some(slot))
            .collect();
        let vocabulary = self.logits.len() / self.width;
        let rows = host_rows(
            device,
            &mut self.readbacks,
            read,
            (&self.logits, vocabulary),
            &fallback,
        )
        .await?;
        Ok(BatchReadout {
            rows,
            tokens: None,
            decisions: Some(decisions),
        })
    }

    /// Advance the cursors of `lanes` past a replay, and report its profile when it read logits.
    fn advance(&mut self, lanes: &[SlotLane], read_logits: bool) {
        if read_logits
            && let Some(profile) = &self.profile
            && let Some(&(.., rope_pos, _)) = lanes.first()
        {
            profile.report("slot_decode", lanes.len(), rope_pos);
        }
        for &(slot, ..) in lanes {
            self.cursors[slot] += 1;
        }
    }

    /// Replay the state-only graph for `lanes` without a readback or a stream sync: a
    /// draft catch-up needs the state writes, never the outputs. Completion is carried
    /// by the next readback on this stream or the pool's drop barrier.
    /// # Errors
    /// Rejects the same lane/position errors as [`Self::run_lanes`], a missing state-only
    /// graph, and CUDA launch failures detected at enqueue time.
    pub fn replay_detached(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        capacity: usize,
        vocabulary: usize,
    ) -> Result<()> {
        let graph = self
            .state_only
            .as_ref()
            .ok_or_else(|| Error::invalid("state-only draft graph"))?;
        Self::stage_lanes(
            &mut self.metadata_upload,
            &self.cursors,
            self.width,
            self.external_hidden,
            lanes,
            capacity,
            vocabulary,
        )?;
        self.metadata_staging
            .copy(device, &self.metadata_owner, &self.metadata_upload)?;
        device.tile().submit(graph)?;
        for &(slot, ..) in lanes {
            self.cursors[slot] += 1;
        }
        Ok(())
    }

    /// Drain the capture stream: the pool's teardown barrier for detached replays.
    /// # Errors
    /// Returns the driver error when the stream cannot be synchronized.
    pub(super) fn barrier(&self) -> Result<()> {
        self.graph.drain()
    }

    /// Host-side state cursors of every slot.
    #[must_use]
    pub fn cursors(&self) -> &[usize] {
        &self.cursors
    }

    /// Seed a slot's cursor after binding a sequence's covered prefix into it.
    /// # Errors
    /// Rejects unknown slot indices.
    pub fn set_cursor(&mut self, slot: usize, position: usize) -> Result<()> {
        let cursor = self
            .cursors
            .get_mut(slot)
            .ok_or_else(|| Error::invalid("slot decode cursor"))?;
        *cursor = position;
        Ok(())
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

/// Views of the shared prompt arena and logits row for one program's prompt graphs. Sequences
/// replay prompt graphs one at a time on the device stream, reading their outputs before
/// another starts.
fn shared_prompt_views(
    shared: &PromptScratch,
) -> Result<(ActivationArena, Option<Allocation<f32>>)> {
    Ok((shared.arena.shared_view()?, shared.row.clone()))
}

fn slot_arena(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    width: usize,
) -> Result<ActivationArena> {
    let mut arena = ActivationArena::new_batched_with_dtype(
        device,
        graph,
        width,
        usize::try_from(device.profile()?.arena_budget_bytes()).map_err(device_error)?,
        weights.activation_dtype,
    )?;
    arena.allocate_bridge(
        device,
        ActivationArena::bridge_elements_for(graph, weights, weights.activation_dtype, width)?,
    )?;
    Ok(arena)
}
