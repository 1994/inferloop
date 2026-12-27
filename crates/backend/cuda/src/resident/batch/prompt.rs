//! Width-32+ prompt graph construction, shared scratch, and capture.
use super::fusion;
use super::{
    BatchBuilder, BatchGraph, LaneMode, LaneState, PromptGraphs, PromptVariants, batched_metadata,
};
use crate::attention_profile::precise_prefix_positions;
use crate::buffers::buffer;
use crate::constants::{AUX_KERNEL_TILE, METADATA_FIELDS};
use crate::device::cublaslt::Support;
use crate::device::{PinnedUpload, Readbacks, device_error as error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::arena::operand_elements;
use crate::resident::capture::{CaptureMode, RunState};
use crate::resident::fusion_batch;
use crate::resident::lowered::facts::{ModelFacts, PreparedFacts};
use crate::resident::lowered::{
    AttentionPlan, FusedLaunch, LoweredGraph, LoweringMode, NodePlan, RecurrentPlan,
};
use crate::resident::prefill_projection;
use crate::resident::profile;
use crate::resident::prompt_nodes::{PromptNodeParams, PromptNodes};
use crate::resident::prompt_scratch::{Partials, PromptScratch};
use crate::resident::readout::activations::{readout_graph, take_result};
use crate::resident::readout::prompt_logits;
use crate::resident::recurrent_lowering::{Lowering as RecurrentLowering, Recurrence};
use crate::resident::recurrent_prefill;
#[cfg(test)]
use crate::resident::tests::prefill_demand;
use crate::resident::walk::{GraphWalk, MlpMerging, QuantReuse};
use crate::resident::{ActivationArena, ActivationDtype};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{EmbeddingBatchPlan, MediaFeatureRowsPlan, Recording};
use infer_ir::TensorNode;
use infer_kernel_api::abi::{MediaFeatureArgs, NodeArgs};
use infer_spi::media::mrope::ROTARY_AXES;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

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
            chunk_events: None,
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

    fn lower_prompt_graph(
        &self,
        lanes: usize,
        (include_logits, profiled, single_row_logits): (bool, bool, bool),
        (recurrent, has_fusion, retained): (
            &recurrent_prefill::Workspace,
            bool,
            Option<BTreeSet<usize>>,
        ),
    ) -> Result<LoweredGraph> {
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
        let external_rows_len = self.lane_external_owner.map_or(0, Allocation::len);
        LoweredGraph::lower(
            self.graph,
            &model,
            &prepared,
            &LoweringMode::Prompt {
                lanes,
                include_logits,
                profiled,
                single_row_logits,
                has_external_rows: self.lane_external_owner.is_some(),
                external_rows_len,
                has_media_features: self.media_features.is_some(),
                retained,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits one lowered prompt node with shared metadata and workspaces"
    )]
    fn emit_prompt_step(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        (index, node, plan): (usize, &TensorNode, NodePlan),
        arena: &mut ActivationArena,
        params: PromptNodeParams<'_>,
        metadata: PromptMetadata<'_>,
        workspaces: (
            &Partials,
            &mut recurrent_prefill::Workspace,
            Option<&fusion_batch::Workspace>,
        ),
    ) -> Result<()> {
        let (metadata_rows, metadata_batch, prefill_info, prefill_rotary) = metadata;
        let (partials, recurrent, fusion) = workspaces;
        match plan {
            NodePlan::Fused(FusedLaunch::DraftFusion { wide }) => {
                self.clear_narrow_cache();
                let workspace = fusion.ok_or_else(|| error("missing draft fusion workspace"))?;
                fusion::record_planned(
                    self,
                    scope,
                    node,
                    arena,
                    metadata_rows,
                    metadata_batch,
                    workspace,
                    wide,
                )
            }
            NodePlan::Fused(launch) => {
                if let Some((kind, expected)) = launch.fused_run()
                    && !matches!(launch, FusedLaunch::NormRope { .. })
                {
                    let graph = self.graph;
                    let covered = self
                        .batch_capture(
                            scope,
                            arena,
                            metadata_batch,
                            &mut None,
                            CaptureMode::Batched,
                        )?
                        .record_fused_run(
                            graph,
                            index,
                            walk.all_args(),
                            kind,
                            RunState::External,
                        )?;
                    if covered != expected {
                        return Err(error("lowered prompt fused run span mismatch"));
                    }
                    self.clear_narrow_cache();
                    return walk.cover_through(scope, index + covered - 1);
                }
                PromptNodes {
                    device: self.device,
                    graph: self.graph,
                    weights: self.weights,
                    arena,
                    nvfp4: self.nvfp4,
                    delegated: self.delegated.as_deref_mut(),
                    params,
                }
                .emit_fused(scope, walk, index, node, launch)
            }
            NodePlan::Projection(proj_plan) => {
                let handled = PromptNodes {
                    device: self.device,
                    graph: self.graph,
                    weights: self.weights,
                    arena,
                    nvfp4: self.nvfp4,
                    delegated: self.delegated.as_deref_mut(),
                    params,
                }
                .emit_projection(scope, node, proj_plan)?;
                if !handled {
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
                Ok(())
            }
            other => {
                self.clear_narrow_cache();
                let args = walk.args(index)?;
                self.emit_prompt_non_fused(
                    scope,
                    (node, args, other),
                    arena,
                    (metadata_rows, metadata_batch, prefill_info, prefill_rotary),
                    recurrent,
                )
            }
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
        let (metadata_rows, metadata_batch, prefill_info, prefill_rotary) = metadata;
        let (partials, recurrent, fusion) = workspaces;
        let last = readout == PromptReadout::Logits;
        #[cfg(test)]
        let retained: Option<BTreeSet<usize>> = (readout == PromptReadout::StateOnly).then(|| {
            let demand = prefill_demand::StateDemand::new(self.graph);
            (0..self.graph.nodes.len())
                .filter(|&idx| demand.retains(idx))
                .collect()
        });
        #[cfg(not(test))]
        let retained = None;
        let graph = self.graph;
        let params = PromptNodeParams::prompt(prefill_info, prefill_rotary, prompt_row)?;
        let profiled = profile.is_some();
        let mlp = GraphWalk::prepare_mlp(
            (self.device, graph),
            self.weights,
            arena,
            self.nvfp4,
            MlpMerging::Library,
        )?;
        let lowered = self.lower_prompt_graph(
            arena.lanes(),
            (last, profiled, prompt_row.is_some()),
            (recurrent, fusion.is_some(), retained),
        )?;
        let mut walk = GraphWalk::from_lowered(
            graph,
            self.weights,
            lowered,
            mlp,
            QuantReuse::Enabled,
            profile.map(|profile| profile.graph(last)),
        );
        self.nvfp4.begin_quant_capture();
        self.attention.begin_prefill_capture();
        self.clear_narrow_cache();
        let result = self.device.tile().capture(|scope| {
            while let Some((index, node, plan)) = walk.next(scope, self.nvfp4)? {
                self.emit_prompt_step(
                    scope,
                    &mut walk,
                    (index, node, plan),
                    arena,
                    params,
                    (metadata_rows, metadata_batch, prefill_info, prefill_rotary),
                    (partials, recurrent, fusion.as_ref()),
                )?;
            }
            Ok(())
        });
        self.clear_narrow_cache();
        self.attention.end_prefill_capture();
        self.nvfp4.end_quant_capture();
        result.map_err(error)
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
        let (None, Some(external)) = (&self.weights.fusion, self.lane_external_owner) else {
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
        media: &MediaFeatureArgs,
        arena: &ActivationArena,
        metadata_batch: &Allocation<i32>,
    ) -> Result<bool> {
        let Some(store) = self.media_features else {
            return Ok(false);
        };
        let index = media.index as usize;
        let lanes = arena.lanes();
        let size = arena.get(node.outputs[0]).map_err(error)?.len();
        let dimension = size / lanes;
        let levels = self.graph.media_features();
        let store_lanes = store.len() / (levels * dimension).max(1);
        if size != lanes * dimension || lanes > store_lanes || index >= levels {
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

    fn emit_prompt_recurrent(
        &mut self,
        scope: &Recording<'_>,
        (node, args, rec_plan): (&TensorNode, &NodeArgs, RecurrentPlan),
        arena: &mut ActivationArena,
        prefill_info: &Allocation<i32>,
        recurrent: &mut recurrent_prefill::Workspace,
    ) -> Result<()> {
        recurrent.record_boundary_history(
            scope,
            node,
            arena,
            self.weights,
            self.states,
            prefill_info,
        )?;
        match rec_plan {
            RecurrentPlan::ConvPrefill => {
                let recurrence = Recurrence::from_args(args)?
                    .ok_or_else(|| error("expected conv recurrence for ConvPrefill"))?;
                recurrent.record(
                    scope,
                    node,
                    arena,
                    self.weights,
                    self.states,
                    prefill_info,
                    (recurrence, RecurrentLowering::ConvPrefill),
                )
            }
            RecurrentPlan::DeltaChunked { block, wy } => {
                let recurrence = Recurrence::from_args(args)?
                    .ok_or_else(|| error("expected delta recurrence for DeltaChunked"))?;
                recurrent.record(
                    scope,
                    node,
                    arena,
                    self.weights,
                    self.states,
                    prefill_info,
                    (recurrence, RecurrentLowering::Chunked { block, wy }),
                )
            }
            RecurrentPlan::ShortConv | RecurrentPlan::DilatedConv => self
                .batch_capture(scope, arena, prefill_info, &mut None, CaptureMode::Prefill)?
                .record_recurrent_lowering(node, args, RecurrentLowering::Step),
            _ => Err(error("unexpected prompt recurrent plan")),
        }
    }

    fn emit_prompt_non_fused(
        &mut self,
        scope: &Recording<'_>,
        (node, args, plan): (&TensorNode, &NodeArgs, NodePlan),
        arena: &mut ActivationArena,
        metadata: PromptMetadata<'_>,
        recurrent: &mut recurrent_prefill::Workspace,
    ) -> Result<()> {
        let (metadata_rows, metadata_batch, prefill_info, prefill_rotary) = metadata;
        match plan {
            NodePlan::Recurrent(rec_plan) => self.emit_prompt_recurrent(
                scope,
                (node, args, rec_plan),
                arena,
                prefill_info,
                recurrent,
            ),
            NodePlan::Attention(attn_plan) => {
                if let AttentionPlan::PerLane(kind) = attn_plan {
                    let lowering = kind.capture_lowering();
                    for (lane, meta) in metadata_rows.iter().enumerate().take(self.width) {
                        self.lane_capture(
                            scope,
                            arena,
                            meta,
                            LaneMode::Row(lane),
                            LaneState::Program,
                        )?
                        .record_row_attention_lowering(node, lane, lowering)?;
                    }
                    Ok(())
                } else {
                    let lowering = attn_plan
                        .capture_lowering()
                        .ok_or_else(|| error("unexpected prompt attention plan"))?;
                    self.batch_capture(scope, arena, prefill_info, &mut None, CaptureMode::Prefill)?
                        .record_attention_lowering(node, lowering)
                }
            }
            NodePlan::Batched => self.emit_prompt_batched(
                scope,
                node,
                args,
                arena,
                (metadata_rows, metadata_batch, prefill_info, prefill_rotary),
            ),
            NodePlan::PerLane => {
                recurrent.record_boundary_history(
                    scope,
                    node,
                    arena,
                    self.weights,
                    self.states,
                    prefill_info,
                )?;
                for (lane, meta) in metadata_rows.iter().enumerate().take(self.width) {
                    self.lane_capture(scope, arena, meta, LaneMode::Row(lane), LaneState::Program)?
                        .record_row(node, args, lane)?;
                }
                Ok(())
            }
            _ => Err(error("unexpected non-fused prompt node plan")),
        }
    }

    fn emit_prompt_batched(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        args: &NodeArgs,
        arena: &mut ActivationArena,
        (metadata_rows, metadata_batch, prefill_info, prefill_rotary): PromptMetadata<'_>,
    ) -> Result<()> {
        match args {
            NodeArgs::Embedding(_) => {
                if !self.record_prompt_embedding(scope, node, arena, metadata_batch)? {
                    return Err(error("lowered prompt embedding declined"));
                }
                Ok(())
            }
            NodeArgs::MediaFeature(media) if self.media_features.is_some() => {
                if !self.record_prompt_media_feature(scope, node, media, arena, metadata_batch)? {
                    return Err(error("lowered prompt media feature declined"));
                }
                Ok(())
            }
            NodeArgs::Rope(_) => {
                let (metadata, mode) = prefill_rotary
                    .map_or((prefill_info, CaptureMode::Prefill), |rotary| {
                        (rotary, CaptureMode::PrefillRotary)
                    });
                self.batch_capture(scope, arena, metadata, &mut None, mode)?
                    .record(node, args)
            }
            NodeArgs::MoeRoute(route) if route.sigmoid != 0 => self
                .batch_capture(scope, arena, prefill_info, &mut None, CaptureMode::Prefill)?
                .record(node, args),
            _ => self
                .batch_capture(
                    scope,
                    arena,
                    &metadata_rows[0],
                    &mut None,
                    CaptureMode::Batched,
                )?
                .record(node, args),
        }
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
