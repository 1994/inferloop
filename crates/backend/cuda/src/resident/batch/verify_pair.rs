//! Verification, single-lane program, and paired prompt/verify graph construction.
use super::{BatchBuilder, BatchGraph, LaneMode, LaneState, ProgramCaptures, PromptVariants};
use crate::buffers::buffer;
use crate::constants::{
    KV_BLOCK_TOKENS, MAX_VERIFICATION_WIDTH, METADATA_FIELDS, PREFILL_LANES, WIDEST_PREFILL_LANES,
};
use crate::device::{CudaDevice, PinnedUpload, Readbacks, device_error as error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::attention_lowering::Lowering as AttentionLowering;
use crate::resident::batch_projection::{self, Lane};
use crate::resident::capture::{CaptureMode, FusionWorkspace, checkpoint};
use crate::resident::geometry::ProgramGeometry;
use crate::resident::lowered::facts::{ModelFacts, PreparedFacts};
use crate::resident::lowered::{
    AttentionPlan, LoweredGraph, LoweringMode, NodePlan, ProjectionPlan,
};
use crate::resident::profile;
use crate::resident::prompt_scratch::Partials;
use crate::resident::readout::activations::{readout_graph, take_readout, take_result};
use crate::resident::readout::token_readout;
use crate::resident::recurrent_prefill;
use crate::resident::walk::{GraphWalk, QuantReuse, writes_logits};
use crate::resident::{ActivationArena, ProgramWeights};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    DecodePlan, Recording, VerifyDecodeBf16Buffers, VerifyDecodeBuffers,
};
use infer_ir::{StateKind, TensorNode, TensorStorage};
use infer_kernel_api::abi::NodeArgs;
use infer_spi::media::mrope::ROTARY_AXES;
use std::collections::{BTreeMap, BTreeSet};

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
        geometry: ProgramGeometry,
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

    pub(in crate::resident) fn build_program(
        &mut self,
        geometry: ProgramGeometry,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
        fusion: &mut Option<FusionWorkspace>,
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

    pub(in crate::resident) fn capture_single(
        &mut self,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
        fusion: &mut Option<FusionWorkspace>,
        skip_logits: bool,
        profile: Option<&mut profile::SlotProfile>,
    ) -> Result<Graph> {
        let graph = self.graph;
        let device = self.device;
        device.tile().capture(|scope| {
            self.batch_capture(scope, arena, metadata, fusion, CaptureMode::Flat)?
                .record_program(graph, skip_logits, profile)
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
            usize::try_from(self.device.profile()?.arena_budget_bytes()).map_err(error)?,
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
            chunk_events: None,
            _projections: Some(projections),
            _arena: shared,
        })
    }

    /// Verification lanes append their rows, then attend in one grouped launch that reads each
    /// KV block once for all three lanes.
    fn record_verify_attention(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        args: &NodeArgs,
        lanes: &mut [Lane],
    ) -> Result<()> {
        let NodeArgs::Attention { attention, .. } = args else {
            return Err(error("expected attention"));
        };
        let id = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        for (index, lane) in lanes.iter_mut().enumerate() {
            self.lane_capture(
                scope,
                &mut lane.arena,
                &lane.metadata,
                LaneMode::Flat(index),
                LaneState::Program,
            )?
            .record_attention_append(node)?;
        }
        let state = self
            .fp8_states
            .get(&id)
            .ok_or_else(|| error("verification FP8 state"))?;
        let (query, output) = (node.inputs[0], node.outputs[0]);
        let decode = DecodePlan {
            heads: attention.query_heads as usize,
            kv_heads: attention.kv_heads as usize,
            dim: attention.head_dim as usize,
            window: i32::try_from(attention.window).map_err(error)?,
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

    fn lower_verify_pair(
        &self,
        lanes: &[Lane],
        prefill: Option<bool>,
        shared_arena: bool,
    ) -> Result<LoweredGraph> {
        let profile = self.device.profile().map_err(error)?;
        let model = ModelFacts::from_weights(self.weights, profile);
        let mut prepared = PreparedFacts::from_workspaces(
            self.graph,
            &model,
            self.nvfp4,
            self.attention,
            lanes.len(),
        );
        let checkpointed: BTreeSet<TensorId> = lanes
            .iter()
            .flat_map(|lane| lane.checkpoints.keys().copied())
            .collect();
        prepared.populate_program_states(
            self.graph,
            &model,
            self.states,
            self.fp8_states,
            &checkpointed,
        );
        LoweredGraph::lower(
            self.graph,
            &model,
            &prepared,
            &LoweringMode::VerifyPair {
                lanes: lanes.len(),
                prefill,
                shared_arena,
            },
        )
    }

    fn record_verify_pair_lanes(
        &mut self,
        scope: &Recording<'_>,
        (node, args): (&TensorNode, &NodeArgs),
        lanes: &mut [Lane],
        logits: bool,
        prefill: Option<bool>,
        attention_lowering: Option<AttentionLowering>,
    ) -> Result<()> {
        let width = lanes.len();
        for (index, lane) in lanes.iter_mut().enumerate() {
            if logits && prefill.is_some() && index + 1 != width {
                continue;
            }
            let mut capture = self.lane_capture(
                scope,
                &mut lane.arena,
                &lane.metadata,
                LaneMode::Flat(index),
                LaneState::Program,
            )?;
            if let Some(lowering) = attention_lowering {
                capture.record_attention_lowering(node, lowering)?;
                continue;
            }
            let snapshot = prefill
                .is_none()
                .then(|| node.states.first())
                .flatten()
                .and_then(|id| lane.checkpoints.get_mut(id));
            if let Some(snapshot) = snapshot {
                if checkpoint::flat_checkpoint_enabled() {
                    capture.record_flat_checkpoint(node, args, snapshot)?;
                } else {
                    capture.record(node, args)?;
                    let recording = scope;
                    for (output, input) in snapshot.iter().zip(&capture.states[&node.states[0]]) {
                        output.record_copy(recording, input).map_err(error)?;
                    }
                }
            } else {
                capture.record(node, args)?;
            }
        }
        Ok(())
    }

    fn capture(
        &mut self,
        lanes: &mut [Lane],
        projections: &batch_projection::Workspace,
        prefill: Option<bool>,
        mut shared: Option<&mut ActivationArena>,
    ) -> Result<Graph> {
        let device = self.device;
        let graph = self.graph;
        let lowered = self.lower_verify_pair(lanes, prefill, shared.is_some())?;
        let mut walk =
            GraphWalk::unmerged(graph, self.weights, lowered, QuantReuse::Disabled, None);
        self.nvfp4.end_quant_capture();
        let result = device.tile().capture(|scope| {
            while let Some((index, node, plan)) = walk.next(scope, self.nvfp4)? {
                let logits = writes_logits(graph, node);
                match plan {
                    NodePlan::Projection(ProjectionPlan::Slots { .. }) => {
                        let arena = shared
                            .as_deref_mut()
                            .ok_or_else(|| error("missing shared arena for lowered verify slot"))?;
                        batch_projection::record_slots(
                            scope,
                            node,
                            arena,
                            self.weights,
                            (self.nvfp4, None),
                            None,
                        )?;
                    }
                    NodePlan::Batched => {
                        let args = walk.args(index)?;
                        let arena = shared.as_deref_mut().ok_or_else(|| {
                            error("missing shared arena for lowered verify batch")
                        })?;
                        self.batch_capture(
                            scope,
                            arena,
                            &lanes[0].metadata,
                            &mut None,
                            CaptureMode::Batched,
                        )?
                        .record(node, args)?;
                    }
                    NodePlan::Projection(ProjectionPlan::GatheredRows) => {
                        batch_projection::record(
                            scope,
                            node,
                            lanes,
                            self.weights,
                            projections,
                            self.nvfp4,
                        )?;
                    }
                    NodePlan::Attention(AttentionPlan::Grouped) => {
                        let args = walk.args(index)?;
                        self.record_verify_attention(scope, node, args, lanes)?;
                    }
                    NodePlan::Attention(AttentionPlan::PerLane(kind)) => {
                        let args = walk.args(index)?;
                        self.record_verify_pair_lanes(
                            scope,
                            (node, args),
                            lanes,
                            logits,
                            prefill,
                            Some(kind.capture_lowering()),
                        )?;
                    }
                    NodePlan::PerLane => {
                        let args = walk.args(index)?;
                        self.record_verify_pair_lanes(
                            scope,
                            (node, args),
                            lanes,
                            logits,
                            prefill,
                            None,
                        )?;
                    }
                    NodePlan::Fused(_)
                    | NodePlan::Projection(_)
                    | NodePlan::Attention(_)
                    | NodePlan::Recurrent(_) => {
                        return Err(error("unexpected verify pair node plan"));
                    }
                    NodePlan::Omitted | NodePlan::Covered { .. } => {}
                }
            }
            Ok(())
        });
        self.nvfp4.end_quant_capture();
        result.map_err(error)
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
                    usize::try_from(self.device.profile()?.arena_budget_bytes()).map_err(error)?,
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
