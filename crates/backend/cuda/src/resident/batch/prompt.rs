//! Width-32+ prompt graph construction, shared scratch, and capture.
use super::fusion;
use super::{
    BatchBuilder, BatchGraph, LaneMode, LaneState, PromptGraphs, PromptVariants, batched_metadata,
};
use crate::attention_profile::precise_prefix_positions;
use crate::buffers::buffer;
use crate::constants::{AUX_KERNEL_TILE, METADATA_FIELDS};
#[cfg(test)]
use crate::device::cublaslt::Support;
use crate::device::{PinnedUpload, Readbacks, device_error as error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::arena::operand_elements;
use crate::resident::capture::{CaptureMode, RunState};
use crate::resident::dispatch::{Dispatch32, dispatch32};
use crate::resident::fusion_batch;
#[cfg(test)]
use crate::resident::lowered::facts::{ModelFacts, PreparedFacts};
#[cfg(test)]
use crate::resident::lowered::parity::{
    CaptureTracker, is_active as parity_active, take_prefill_attention_actual,
};
#[cfg(test)]
use crate::resident::lowered::{
    FusedLaunch, LoweringMode, NodePlan, ProjectionPlan, RecurrentPlan,
};
use crate::resident::prefill_projection::{self, DensePlan};
use crate::resident::profile;
use crate::resident::prompt_nodes::{PromptNodeParams, PromptNodes};
use crate::resident::prompt_scratch::{Partials, PromptScratch};
use crate::resident::readout::activations::{readout_graph, take_result};
use crate::resident::readout::prompt_logits;
use crate::resident::recurrent_lowering::Lowering as RecurrentLowering;
use crate::resident::recurrent_prefill;
#[cfg(test)]
use crate::resident::tests::prefill_demand;
use crate::resident::walk::{GraphWalk, writes_logits};
use crate::resident::{ActivationArena, ActivationDtype};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{EmbeddingBatchPlan, MediaFeatureRowsPlan, Recording};
use infer_ir::{FusedRun, RouteScoring, TensorNode, TensorOp};
use infer_spi::media::mrope::ROTARY_AXES;
#[cfg(test)]
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

/// Leading nodes of a routed-expert run whose quantized-activation roles rule the run out.
const ROUTED_RUN_ROLES: usize = 2;

/// Per-lane metadata plus the batched owner, the shared prompt sidecar and rotary table.
type PromptMetadata<'a> = (
    &'a [Allocation<i32>],
    &'a Allocation<i32>,
    &'a Allocation<i32>,
    Option<&'a Allocation<i32>>,
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptReadout {
    Hidden,
    Logits,
    #[cfg(test)]
    StateOnly,
}

struct PromptCaptures {
    regular: PromptGraphs,
    precise: Option<PromptGraphs>,
}

impl BatchBuilder<'_> {
    /// Prefill width 32: one batched arena, one metadata tensor per lane.
    /// The prompt arena, with the one-row logits buffer its final chunk projects when the
    /// vocabulary projection supports it.
    fn prompt_arena(&self) -> Result<(ActivationArena, Option<Allocation<f32>>)> {
        let budget = usize::try_from(self.device.profile()?.arena_budget_bytes()).map_err(error)?;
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
        prompt_logits::row_elements(self.graph, self.weights)
            .map(|elements| self.device.runtime().zeros(elements))
            .transpose()
    }

    pub(super) fn build32(&mut self, variants: PromptVariants) -> Result<BatchGraph> {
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
            .scratch
            .ok_or_else(|| Error::invariant("prompt graph without shared scratch"))?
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
            Partials::allocate(self.device, self.graph, self.weights, self.width)?,
            recurrent,
            fusion_batch::Workspace::allocate(self.device, self.weights, self.width)?,
        ))
    }

    fn clear_narrow_cache(&mut self) {
        if let Some(delegated) = self.delegated.as_deref_mut() {
            delegated.clear_narrow_cache();
        }
    }

    #[cfg(test)]
    fn start_prompt_parity(
        &self,
        walk: &GraphWalk<'_>,
        lanes: usize,
        (include_logits, profiled, single_row_logits): (bool, bool, bool),
        (recurrent, has_fusion, demand): (
            &recurrent_prefill::Workspace,
            bool,
            Option<&prefill_demand::StateDemand>,
        ),
    ) -> Result<Option<CaptureTracker>> {
        if !parity_active() {
            return Ok(None);
        }
        let profile = self.device.profile().map_err(error)?;
        let model = ModelFacts::from_weights(self.weights, profile);
        let mut prepared =
            PreparedFacts::from_workspaces(self.graph, &model, self.nvfp4, self.attention, lanes);
        prepared.delegated_vendor_enabled =
            self.delegated.as_deref().is_some_and(Support::is_enabled);
        prepared.pool_vendor_enabled = self.pool_vendor.as_deref().is_some_and(Support::is_enabled);
        prepared.draft_fusion_vendor_enabled = match &self.delegated {
            Some(d) => d.is_enabled(),
            None => prepared.pool_vendor_enabled,
        };
        prepared.has_draft_fusion_workspace = has_fusion;
        prepared.populate_program_states(
            self.graph,
            &model,
            self.states,
            self.fp8_states,
            &BTreeSet::new(),
        );
        prepared.populate_prefill_attention(
            self.graph,
            &model,
            self.attention,
            self.states,
            self.fp8_states,
            (lanes, self.capacity),
        );
        prepared.populate_recurrent_prefill(recurrent, lanes);
        let retained = demand.map(|plan| {
            (0..self.graph.nodes.len())
                .filter(|&idx| plan.retains(idx))
                .collect()
        });
        let external_rows_len = self.lane_external_owner.map_or(0, Allocation::len);
        let mode = LoweringMode::Prompt {
            lanes,
            include_logits,
            profiled,
            single_row_logits,
            has_external_rows: self.lane_external_owner.is_some(),
            external_rows_len,
            has_media_features: self.media_features.is_some(),
            retained,
        };
        let mut tracker = CaptureTracker::start("prompt", self.graph, &model, &prepared, &mode);
        tracker.mark_mlp_absorbed(&walk.mlp);
        Ok(Some(tracker))
    }

    fn try_prompt_fused_run(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        arena: &mut ActivationArena,
        metadata_batch: &Allocation<i32>,
        index: usize,
        #[cfg(test)] parity: &mut Option<CaptureTracker>,
    ) -> Result<bool> {
        let graph = self.graph;
        let covered = self
            .batch_capture(
                scope,
                arena,
                metadata_batch,
                &mut None,
                CaptureMode::Batched,
            )?
            .record_fused_run(graph, index, RunState::External)?;
        let Some((kind, covered)) = covered else {
            return Ok(false);
        };
        #[cfg(test)]
        if let Some(tracker) = parity.as_mut() {
            tracker.set_fused_run(index, kind, covered);
        }
        let _ = kind;
        // The run writes arena slots a cached narrowed input may share.
        self.clear_narrow_cache();
        walk.cover_through(scope, index + covered - 1)?;
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches one prompt node through specialized PromptNodes or fallback lowering"
    )]
    fn record_prompt_step(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        (index, node): (usize, &TensorNode),
        arena: &mut ActivationArena,
        (dense, params): (&DensePlan, PromptNodeParams<'_>),
        metadata: PromptMetadata<'_>,
        workspaces: (
            &Partials,
            &mut recurrent_prefill::Workspace,
            &mut Option<fusion_batch::Workspace>,
        ),
        #[cfg(test)] parity: &mut Option<CaptureTracker>,
    ) -> Result<()> {
        let specialized = PromptNodes {
            device: self.device,
            graph: self.graph,
            weights: self.weights,
            arena,
            dense,
            nvfp4: self.nvfp4,
            delegated: self.delegated.as_deref_mut(),
            params,
            #[cfg(test)]
            tracker: parity.as_mut(),
        }
        .record(scope, walk, index, node)?;
        if specialized {
            return Ok(());
        }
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
            metadata,
            workspaces,
            #[cfg(test)]
            index,
            #[cfg(test)]
            parity,
        )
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
        let (metadata_rows, metadata_batch, prefill_info, prefill_rotary) = metadata;
        let (partials, recurrent, fusion) = workspaces;
        let last = readout == PromptReadout::Logits;
        #[cfg(test)]
        let demand = (readout == PromptReadout::StateOnly)
            .then(|| prefill_demand::StateDemand::new(self.graph));
        let graph = self.graph;
        let omit = |index: usize, node: &TensorNode| {
            #[cfg(test)]
            if demand.as_ref().is_some_and(|plan| !plan.retains(index)) {
                return true;
            }
            #[cfg(not(test))]
            let _ = index;
            !last && writes_logits(graph, node)
        };
        let dense = DensePlan::new(graph, prompt_row.and(graph.logits));
        let params = PromptNodeParams::prompt(
            prefill_info,
            prefill_rotary,
            prompt_row,
            #[cfg(test)]
            demand.as_ref(),
        )?;
        let profiled = profile.is_some();
        let mut walk = GraphWalk::new(
            (self.device, graph),
            self.weights,
            arena,
            self.nvfp4,
            profile.map(|profile| profile.graph(last)),
            omit,
        )?;
        #[cfg(test)]
        let mut parity = self.start_prompt_parity(
            &walk,
            arena.lanes(),
            (last, profiled, prompt_row.is_some()),
            (recurrent, fusion.is_some(), demand.as_ref()),
        )?;
        self.nvfp4.begin_quant_capture();
        self.clear_narrow_cache();
        let result = self.device.tile().capture(|scope| {
            while let Some((index, node)) = walk.next(scope, self.nvfp4)? {
                // A profiled graph keeps one boundary per node, so it records these per node.
                if !profiled
                    && self.prompt_fused_run_eligible(&walk, index)
                    && self.try_prompt_fused_run(
                        scope,
                        &mut walk,
                        arena,
                        metadata_batch,
                        index,
                        #[cfg(test)]
                        &mut parity,
                    )?
                {
                    continue;
                }
                self.record_prompt_step(
                    scope,
                    &mut walk,
                    (index, node),
                    arena,
                    (&dense, params),
                    (metadata_rows, metadata_batch, prefill_info, prefill_rotary),
                    (partials, recurrent, fusion),
                    #[cfg(test)]
                    &mut parity,
                )?;
            }
            Ok(())
        });
        #[cfg(test)]
        if result.is_ok()
            && let Some(tracker) = parity
        {
            tracker.finish(graph);
        }
        self.clear_narrow_cache();
        self.nvfp4.end_quant_capture();
        result.map_err(error)
    }

    /// Whether a fused run opening at `index` may run over every prompt row: it neither takes
    /// nor feeds a quantized-activation role, holds no node of a planned MLP, and reads no
    /// single-row constant or logits tensor.
    fn prompt_fused_run_eligible(&self, walk: &GraphWalk<'_>, index: usize) -> bool {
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
            writes_logits(self.graph, node)
                || node
                    .inputs
                    .first()
                    .is_some_and(|id| self.weights.constants.contains_key(id))
        };
        nodes > 0
            && walk.readable(index)
            && !(index..index + nodes).any(|member| {
                walk.quantizes(member) || walk.mlp.absorbs(member) || single_row(member)
            })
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
        let Some(size) = operand_elements(
            &self.graph.tensors,
            false,
            arena.single_row(),
            node.outputs[0],
            lanes,
        ) else {
            return Ok(false);
        };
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

    #[cfg_attr(
        test,
        expect(
            clippy::too_many_arguments,
            reason = "Forwards test-only parity tracker alongside prompt capture operands"
        )
    )]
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
        #[cfg(test)] index: usize,
        #[cfg(test)] parity: &mut Option<CaptureTracker>,
    ) -> Result<()> {
        let (metadata, metadata_batch, prefill_info, prefill_rotary) = metadata;
        let (partials, recurrent, fusion) = workspaces;
        if self.record_prompt_embedding(scope, node, arena, metadata_batch)?
            || self.record_prompt_media_feature(scope, node, arena, metadata_batch)?
        {
            #[cfg(test)]
            if let Some(tracker) = parity.as_mut() {
                tracker.set(index, NodePlan::Batched);
            }
            return Ok(());
        }
        if let Some(workspace) = fusion.as_mut()
            && fusion::record(
                self,
                scope,
                node,
                arena,
                metadata,
                metadata_batch,
                workspace,
            )?
        {
            #[cfg(test)]
            if let Some(tracker) = parity.as_mut() {
                let wide = fusion_batch::uses_wide_path(
                    arena.lanes(),
                    [workspace.hidden, workspace.columns],
                );
                tracker.set(index, NodePlan::Fused(FusedLaunch::DraftFusion { wide }));
            }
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
            #[cfg(test)]
            if let Some(tracker) = parity.as_mut() {
                let plan = match lowered.1 {
                    RecurrentLowering::Chunked { block, wy } => {
                        RecurrentPlan::DeltaChunked { block, wy }
                    }
                    _ => RecurrentPlan::ConvPrefill,
                };
                tracker.set(index, NodePlan::Recurrent(plan));
            }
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
        #[cfg(test)]
        let _ = take_prefill_attention_actual();
        if self.record_prompt_dynamic(scope, node, arena, prefill_info, prefill_rotary)? {
            #[cfg(test)]
            if let Some(tracker) = parity.as_mut() {
                let plan = match node.op {
                    TensorOp::ShortConv { .. } => {
                        Some(NodePlan::Recurrent(RecurrentPlan::ShortConv))
                    }
                    TensorOp::DilatedConv { .. } => {
                        Some(NodePlan::Recurrent(RecurrentPlan::DilatedConv))
                    }
                    TensorOp::Rope { .. } | TensorOp::MoeRoute { .. } => Some(NodePlan::Batched),
                    _ => take_prefill_attention_actual().map(NodePlan::Attention),
                };
                if let Some(plan) = plan {
                    tracker.set(index, plan);
                }
            }
            return Ok(());
        }
        #[cfg(test)]
        if let Some(tracker) = parity.as_mut() {
            let plan = match dispatch32(node, self.weights) {
                Dispatch32::Linear => NodePlan::Projection(ProjectionPlan::Prompt {
                    bf16_input: arena.tensor_dtype(node.inputs[0]) == Some(ActivationDtype::Bf16),
                }),
                Dispatch32::Batched => NodePlan::Batched,
                Dispatch32::Row => NodePlan::PerLane,
            };
            tracker.set(index, plan);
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
                    Some(buffer(prefill_info)?),
                )?;
            }
            Dispatch32::Batched => {
                self.batch_capture(scope, arena, &metadata[0], &mut None, CaptureMode::Batched)?
                    .record(node)?;
            }
            Dispatch32::Row => {
                // Row kernels take scalar per-lane inputs, so a fused program records
                // its embedding and normalization against that lane's own hidden.
                for (lane, meta) in metadata.iter().enumerate().take(self.width) {
                    self.lane_capture(scope, arena, meta, LaneMode::Row(lane), LaneState::Program)?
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
        self.batch_capture(scope, arena, metadata, &mut None, mode)?
            .record(node)
    }
}

/// Views of the shared prompt arena and logits row for one program's prompt graphs. Sequences
/// replay prompt graphs one at a time on the device stream, reading their outputs before
/// another starts.
fn shared_prompt_views(
    shared: &PromptScratch,
) -> Result<(ActivationArena, Option<Allocation<f32>>)> {
    Ok((shared.arena.shared_view()?, shared.row.clone()))
}
