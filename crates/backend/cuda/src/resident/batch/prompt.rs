//! Width-32+ prompt graph construction, shared scratch, and capture.
use super::fusion;
use super::{BatchBuilder, BatchGraph, PromptGraphs, PromptVariants, batched_metadata};
use crate::attention_profile::precise_prefix_positions;
use crate::buffers::buffer;
use crate::constants::{AUX_KERNEL_TILE, METADATA_FIELDS};
use crate::device::{PinnedUpload, Readbacks, device_error as error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::capture::{Capture, CaptureMode};
use crate::resident::dispatch::{Dispatch32, dispatch32};
use crate::resident::fusion_batch;
use crate::resident::norm_rope;
use crate::resident::prefill_projection::{self, DensePlan, record_narrow};
use crate::resident::profile;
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

struct PromptCapture<'a> {
    arena: &'a mut ActivationArena,
    info: &'a Allocation<i32>,
    rotary: Option<&'a Allocation<i32>>,
    row: Option<&'a Allocation<f32>>,
}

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
        let profiled = profile.is_some();
        let mut walk = GraphWalk::new(
            (self.device, graph),
            self.weights,
            arena,
            self.nvfp4,
            profile.map(|profile| profile.graph(last)),
            omit,
        )?;
        self.nvfp4.begin_quant_capture();
        self.clear_narrow_cache();
        let result = self.device.tile().capture(|scope| {
            while let Some((index, node)) = walk.next(scope, self.nvfp4)? {
                // A profiled graph keeps one boundary per node, so it records these per node.
                if !profiled {
                    let covered =
                        self.record_prompt_row_run(scope, arena, (&walk, index), metadata_batch)?;
                    if covered > 0 {
                        // The run writes arena slots a cached narrowed input may share.
                        self.clear_narrow_cache();
                        walk.cover_through(scope, index + covered - 1)?;
                        continue;
                    }
                }
                let mut prompt_target = PromptCapture {
                    arena,
                    info: prefill_info,
                    rotary: prefill_rotary,
                    row: prompt_row,
                };
                if !self.capture32_specialized_node(
                    scope,
                    (index, node),
                    (&dense, &mut walk),
                    &mut prompt_target,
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
            Ok(())
        });
        self.clear_narrow_cache();
        self.nvfp4.end_quant_capture();
        result.map_err(error)
    }

    /// Record the fused routed-expert, stream-residual or gated-product run that opens at `index` over every
    /// prompt row; return how many nodes it covered. The run neither takes nor feeds a
    /// quantized-activation role, and holds no node of a planned MLP.
    fn record_prompt_row_run(
        &mut self,
        scope: &Recording<'_>,
        arena: &mut ActivationArena,
        (walk, index): (&GraphWalk<'_>, usize),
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
            writes_logits(self.graph, node)
                || node
                    .inputs
                    .first()
                    .is_some_and(|id| self.weights.constants.contains_key(id))
        };
        if nodes == 0
            || !walk.readable(index)
            || (index..index + nodes).any(|member| {
                walk.quantizes(member) || walk.mlp.absorbs(member) || single_row(member)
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
        if experts {
            return capture.record_moe_fused_run(self.graph, index);
        }
        match capture.record_hc_fused_run(self.graph, index)? {
            0 => capture.record_product_run(self.graph, index),
            covered => Ok(covered),
        }
    }

    fn capture32_specialized_node(
        &mut self,
        scope: &Recording<'_>,
        (index, node): (usize, &TensorNode),
        (dense, walk): (&DensePlan, &mut GraphWalk<'_>),
        prompt: &mut PromptCapture<'_>,
        #[cfg(test)] demand: Option<&prefill_demand::StateDemand>,
    ) -> Result<bool> {
        if let Some(consumed) = norm_rope::record_prompt(
            scope,
            (index, self.graph),
            prompt.arena,
            self.weights,
            (prompt.info, prompt.rotary),
            #[cfg(test)]
            demand,
        )? {
            self.clear_narrow_cache();
            walk.cover_through(scope, index + consumed - 1)?;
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
        if walk.fused_norm(scope, index, arena, self.weights, self.nvfp4)? {
            self.clear_narrow_cache();
            return Ok(true);
        }
        if let Some(second) = dense.pair(index)
            && !walk.omits(second)
            && self.record_prompt_pair(scope, node, &self.graph.nodes[second], arena)?
        {
            self.clear_narrow_cache();
            walk.cover_through(scope, second)?;
            return Ok(true);
        }
        if dense.narrow(index) && self.record_prompt_narrow(scope, node, arena)? {
            self.clear_narrow_cache();
            return Ok(true);
        }
        if writes_logits(self.graph, node)
            && let Some(row) = prompt_row
        {
            self.clear_narrow_cache();
            prompt_logits::record(
                scope,
                node,
                arena,
                self.weights,
                self.nvfp4,
                (row, prefill_info),
            )?;
            return Ok(true);
        }
        if let Some(until) = walk.mlp.record_multi_linear(
            scope,
            index,
            arena,
            self.weights,
            self.nvfp4,
            Some(buffer(prefill_info)?),
        )? {
            self.clear_narrow_cache();
            walk.cover_through(scope, until)?;
            return Ok(true);
        }
        if walk.mlp.record(
            scope,
            (index, &self.graph.nodes),
            arena,
            self.weights,
            self.nvfp4,
            Some(buffer(prefill_info)?),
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
        if self.record_prompt_embedding(scope, node, arena, metadata_batch)?
            || self.record_prompt_media_feature(scope, node, arena, metadata_batch)?
        {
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
                    Some(buffer(prefill_info)?),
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
}

/// Views of the shared prompt arena and logits row for one program's prompt graphs. Sequences
/// replay prompt graphs one at a time on the device stream, reading their outputs before
/// another starts.
fn shared_prompt_views(
    shared: &PromptScratch,
) -> Result<(ActivationArena, Option<Allocation<f32>>)> {
    Ok((shared.arena.shared_view()?, shared.row.clone()))
}
