//! Decode-only slot-pool graph construction and capture.
use super::fusion;
use super::sparse::shared_index;
use super::{BatchBuilder, LaneMode, LaneState, SlotDecodeGraph, batched_metadata};
use crate::constants::{MAX_POOL_SLOTS, METADATA_FIELDS};
use crate::device::cublaslt::Support;
use crate::device::{CudaDevice, PinnedUpload, Readbacks, device_error as error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::batch_projection;
use crate::resident::capture::{CaptureMode, RunState};
use crate::resident::dense_attention::{AttentionKind, AttentionNode};
use crate::resident::fusion_batch;
use crate::resident::lowered::facts::{ModelFacts, PreparedFacts};
use crate::resident::lowered::{
    AttentionPlan, FusedLaunch, LoweredGraph, LoweringMode, NodePlan, ProjectionPlan, RecurrentPlan,
};
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::profile;
use crate::resident::readout::activations::{readout_graph, take_readout, take_result};
use crate::resident::readout::sample_readout::SampleReadout;
use crate::resident::readout::token_readout;
use crate::resident::recurrent_lowering::Lowering as RecurrentLowering;
use crate::resident::rope;
use crate::resident::states::States;
use crate::resident::walk::{GraphWalk, MlpMerging, QuantReuse};
use crate::resident::weights::exact_lm_head::matches_hidden_lm_head;
use crate::resident::{ActivationArena, ProgramWeights};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{LMHEAD_MAX_BATCH_ROWS, Recording};
use infer_ir::{DataflowGraph, TensorNode};
use infer_kernel_api::abi::NodeArgs;

impl BatchBuilder<'_> {
    /// Decode-only graph over per-slot state sets on one shared batched arena: Linear
    /// nodes read and write their `[width, size]` slots in place (no pack/unpack), pure
    /// activation nodes record once over every row, and state or metadata kernels record
    /// per lane against `lane_states[lane]`/`lane_fp8[lane]`. The builder's own
    /// `states`/`fp8_states` are placeholders
    /// and stay untouched.
    /// # Errors
    /// Rejects mismatched lane slices, a width outside `1..=MAX_POOL_SLOTS` or CUDA
    /// capture failures.
    pub fn build_slots(
        &mut self,
        lane_states: &mut [States],
        lane_fp8: &mut [NarrowCaches],
    ) -> Result<SlotDecodeGraph> {
        let width = lane_states.len();
        // One lane replays exactly one busy slot.
        if !(1..=MAX_POOL_SLOTS).contains(&width)
            || lane_fp8.len() != width
            || self.lane_external.len() < width
            || self.lane_fusion.len() < width
        {
            return Err(Error::invalid("slot decode lanes"));
        }
        self.warm_pool_vendor(width)?;
        fusion::warm(self, width)?;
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

    fn lower_slots_graph(
        &self,
        lanes: usize,
        (read_logits, profiled, has_fusion): (bool, bool, bool),
        (lane_states, lane_fp8): (&[States], &[NarrowCaches]),
    ) -> Result<LoweredGraph> {
        let profile = self.device.profile().map_err(error)?;
        let model = ModelFacts::from_weights(self.weights, profile);
        let mut prepared =
            PreparedFacts::from_workspaces(self.graph, &model, self.nvfp4, self.attention, lanes);
        prepared.pool_vendor_enabled = self.pool_vendor.as_deref().is_some_and(Support::is_enabled);
        prepared.delegated_vendor_enabled =
            self.delegated.as_deref().is_some_and(Support::is_enabled);
        prepared.draft_fusion_vendor_enabled = match &self.delegated {
            Some(d) => d.is_enabled(),
            None => prepared.pool_vendor_enabled,
        };
        prepared.has_draft_fusion_workspace = has_fusion;
        prepared
            .populate_lanes_attention(self.table_root.is_some(), self.lanes_attention.as_deref());
        prepared.populate_pool_states(self.graph, &model, self.states, lane_states, lane_fp8);
        LoweredGraph::lower(
            self.graph,
            &model,
            &prepared,
            &LoweringMode::Slots {
                lanes,
                read_logits,
                profiled,
                has_external_rows: self.lane_external_owner.is_some(),
            },
        )
    }

    fn emit_slot_fused(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        (index, node, launch): (usize, &TensorNode, FusedLaunch),
        arena: &mut ActivationArena,
        (metadata, metadata_owner, fusion): (
            &[Allocation<i32>],
            &Allocation<i32>,
            Option<&fusion_batch::Workspace>,
        ),
    ) -> Result<()> {
        match launch {
            FusedLaunch::QuantizedNorm { nodes, .. } => {
                walk.record_fused_norm(scope, index, arena, self.weights, self.nvfp4, nodes)
            }
            FusedLaunch::DraftFusion { wide } => {
                let workspace = fusion.ok_or_else(|| error("missing draft fusion workspace"))?;
                fusion::record_planned(
                    self,
                    scope,
                    node,
                    arena,
                    metadata,
                    metadata_owner,
                    workspace,
                    wide,
                )
            }
            FusedLaunch::MlpGateUp { .. } | FusedLaunch::MlpDown { .. } => {
                if !walk.mlp.record(
                    scope,
                    (index, &self.graph.nodes),
                    arena,
                    self.weights,
                    self.nvfp4,
                    None,
                )? {
                    return Err(error("lowered slot MLP launch declined"));
                }
                Ok(())
            }
            other => {
                let (kind, expected) = other
                    .fused_run()
                    .ok_or_else(|| error("unexpected slot fused launch"))?;
                let mode = if arena.lanes() == 1 {
                    CaptureMode::Flat
                } else {
                    CaptureMode::Pooled
                };
                let graph = self.graph;
                let covered = self
                    .batch_capture(scope, arena, metadata_owner, &mut None, mode)?
                    .record_fused_run(graph, index, walk.all_args(), kind, RunState::External)?;
                if covered != expected {
                    return Err(error("lowered slot fused run span mismatch"));
                }
                walk.cover_through(scope, index + covered - 1)
            }
        }
    }

    fn emit_slot_attention(
        &mut self,
        scope: &Recording<'_>,
        (node, plan): (&TensorNode, AttentionPlan),
        arena: &mut ActivationArena,
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        (lane_states, lane_fp8): (&mut [States], &mut [NarrowCaches]),
    ) -> Result<()> {
        match plan {
            AttentionPlan::Lanes { backing, stacked } => {
                let Some(AttentionKind::Dense(dense)) =
                    AttentionNode::of(node).map(|attn| attn.kind)
                else {
                    return Err(error("expected dense attention for lanes plan"));
                };
                self.record_lanes_with(
                    scope,
                    (node, dense),
                    arena,
                    (lane_fp8, self.states),
                    (metadata_owner, 1),
                    (backing, stacked),
                )
            }
            AttentionPlan::Sparse { shared_index: true } => {
                let shared = shared_index(node, (lane_states, lane_fp8), self.states)
                    .ok_or_else(|| error("missing shared sparse index for lowered plan"))?;
                self.record_slots_sparse(
                    (scope, node, arena),
                    (lane_states, lane_fp8),
                    (metadata, metadata_owner),
                    (1, Some(shared)),
                )
            }
            AttentionPlan::PerLane(kind) => {
                let lowering = kind.capture_lowering();
                for lane in 0..lane_states.len() {
                    self.lane_capture(
                        scope,
                        arena,
                        &metadata[lane],
                        LaneMode::Row(lane),
                        LaneState::Slot {
                            slot: lane,
                            states: &mut lane_states[lane],
                            fp8_states: &mut lane_fp8[lane],
                        },
                    )?
                    .record_row_attention_lowering(node, lane, lowering)?;
                }
                Ok(())
            }
            _ => Err(error("unexpected slot decode attention plan")),
        }
    }

    fn emit_slot_node(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        (index, node, plan): (usize, &TensorNode, NodePlan),
        arena: &mut ActivationArena,
        (metadata, metadata_owner, fusion): (
            &[Allocation<i32>],
            &Allocation<i32>,
            Option<&fusion_batch::Workspace>,
        ),
        (lane_states, lane_fp8): (&mut [States], &mut [NarrowCaches]),
    ) -> Result<()> {
        match plan {
            NodePlan::Fused(launch) => self.emit_slot_fused(
                scope,
                walk,
                (index, node, launch),
                arena,
                (metadata, metadata_owner, fusion),
            ),
            NodePlan::Projection(ProjectionPlan::Slots { vendor, .. }) => {
                let vendor = vendor.then_some(()).and(self.pool_vendor.as_deref_mut());
                batch_projection::record_slots(
                    scope,
                    node,
                    arena,
                    self.weights,
                    (self.nvfp4, vendor),
                    None,
                )
            }
            NodePlan::Attention(attn_plan) => self.emit_slot_attention(
                scope,
                (node, attn_plan),
                arena,
                (metadata, metadata_owner),
                (lane_states, lane_fp8),
            ),
            NodePlan::Recurrent(RecurrentPlan::ConvLanes | RecurrentPlan::DeltaLanes) => {
                let args = walk.args(index)?;
                self.batch_capture(scope, arena, metadata_owner, &mut None, CaptureMode::Pooled)?
                    .record_recurrent_lowering(node, args, RecurrentLowering::Lanes)
            }
            NodePlan::Batched => {
                let args = walk.args(index)?;
                if let NodeArgs::Rope(rope) = args {
                    if !rope::record(scope, node, rope, arena, self.weights, metadata_owner)? {
                        return Err(error("lowered slot rope declined"));
                    }
                    return Ok(());
                }
                self.batch_capture(scope, arena, &metadata[0], &mut None, CaptureMode::Pooled)?
                    .record(node, args)
            }
            NodePlan::PerLane => {
                let args = walk.args(index)?;
                for lane in 0..lane_states.len() {
                    self.lane_capture(
                        scope,
                        arena,
                        &metadata[lane],
                        LaneMode::Row(lane),
                        LaneState::Slot {
                            slot: lane,
                            states: &mut lane_states[lane],
                            fp8_states: &mut lane_fp8[lane],
                        },
                    )?
                    .record_row(node, args, lane)?;
                }
                Ok(())
            }
            NodePlan::Projection(_) | NodePlan::Recurrent(_) => {
                Err(error("unexpected slot decode node plan"))
            }
            NodePlan::Omitted | NodePlan::Covered { .. } => Ok(()),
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
        let profiled = profile.is_some();
        let graph = self.graph;
        let mlp = GraphWalk::prepare_mlp(
            (self.device, graph),
            self.weights,
            arena,
            self.nvfp4,
            MlpMerging::Library,
        )?;
        let lowered = self.lower_slots_graph(
            arena.lanes(),
            (read_logits, profiled, fusion.is_some()),
            (lane_states, lane_fp8),
        )?;
        let mut walk = GraphWalk::from_lowered(
            graph,
            self.weights,
            lowered,
            mlp,
            QuantReuse::Enabled,
            profile
                .as_mut()
                .filter(|_| read_logits)
                .map(profile::SlotProfile::graph),
        );
        self.nvfp4.begin_quant_capture();
        if let Some(delegated) = self.delegated.as_deref_mut() {
            delegated.clear_narrow_cache();
        }
        let result = self.device.tile().capture(|scope| {
            while let Some((index, node, plan)) = walk.next(scope, self.nvfp4)? {
                self.emit_slot_node(
                    scope,
                    &mut walk,
                    (index, node, plan),
                    arena,
                    (metadata, metadata_owner, fusion.as_ref()),
                    (lane_states, lane_fp8),
                )?;
            }
            Ok(())
        });
        self.nvfp4.end_quant_capture();
        result.map_err(error)
    }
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
        usize::try_from(device.profile()?.arena_budget_bytes()).map_err(error)?,
        weights.activation_dtype,
    )?;
    arena.allocate_bridge(
        device,
        ActivationArena::bridge_elements_for(graph, weights, weights.activation_dtype, width)?,
    )?;
    Ok(arena)
}
