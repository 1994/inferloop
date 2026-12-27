//! Decode-only slot-pool graph construction and capture.
use super::fusion;
use super::sparse::shared_index;
use super::{BatchBuilder, SlotDecodeGraph, batched_metadata};
use crate::buffers::buffer;
use crate::constants::{MAX_POOL_SLOTS, METADATA_FIELDS};
use crate::device::{CudaDevice, PinnedUpload, Readbacks, device_error as error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::batch_projection;
use crate::resident::capture::{Capture, CaptureMode};
use crate::resident::dispatch::{Dispatch32, dispatch32};
use crate::resident::fusion_batch;
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::nvfp4_gemm::mlp_plan::MlpPlan;
use crate::resident::pool_vendor::pool_vendor_extents;
use crate::resident::profile;
use crate::resident::readout::activations::{readout_graph, take_readout, take_result};
use crate::resident::readout::sample_readout::SampleReadout;
use crate::resident::readout::token_readout;
use crate::resident::rope;
use crate::resident::states::States;
use crate::resident::walk::{GraphWalk, writes_logits};
use crate::resident::weights::exact_lm_head::matches_hidden_lm_head;
use crate::resident::{ActivationArena, ProgramWeights};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{LMHEAD_MAX_BATCH_ROWS, Recording};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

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
    /// pool holds one lane; return how many nodes it covered. Fused runs neither take nor feed a
    /// quantized-activation role, and none reads an unwritten row.
    fn record_slot_run(
        &mut self,
        scope: &Recording<'_>,
        arena: &mut ActivationArena,
        metadata: &Allocation<i32>,
        (walk, index): (&GraphWalk<'_>, usize),
    ) -> Result<usize> {
        if walk.quantizes(index) || walk.quantizes(index + 1) || !walk.readable(index) {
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

    fn emit_slot_dispatch(
        &mut self,
        scope: &Recording<'_>,
        (mlp, index, node): (&MlpPlan, usize, &TensorNode),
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
            let vendor = self
                .weights
                .projection(self.graph, node)
                .and_then(|projection| pool_vendor_extents(self.weights, &projection, width))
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
        // A profiled graph keeps one boundary per node.
        let fusable = profile.is_none();
        let graph = self.graph;
        let mut walk = GraphWalk::new(
            (self.device, graph),
            self.weights,
            arena,
            self.nvfp4,
            profile
                .as_mut()
                .filter(|_| read_logits)
                .map(profile::SlotProfile::graph),
            |_, node| !read_logits && writes_logits(graph, node),
        )?;
        self.nvfp4.begin_quant_capture();
        if let Some(delegated) = self.delegated.as_deref_mut() {
            delegated.clear_narrow_cache();
        }
        let result = self.device.tile().capture(|scope| {
            while let Some((index, node)) = walk.next(scope, self.nvfp4)? {
                if walk.fused_norm(scope, index, arena, self.weights, self.nvfp4)? {
                    continue;
                }
                if fusable {
                    let covered =
                        self.record_slot_run(scope, arena, metadata_owner, (&walk, index))?;
                    if covered > 0 {
                        walk.cover_through(scope, index + covered - 1)?;
                        continue;
                    }
                }
                if let Some(workspace) = fusion.as_mut()
                    && fusion::record(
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
                    (&walk.mlp, index, node),
                    arena,
                    (metadata, metadata_owner),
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
