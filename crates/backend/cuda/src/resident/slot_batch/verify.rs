//! Cross-sequence target verification with per-slot recurrent rollback.
use super::commit::CapturedCommit;
use super::convolution;
use super::lead::{is_embedding, lead_nodes, opening_end};
use super::recurrent;
use super::recurrent::ValueDevice;
use super::replay::{self, ReplayLog, ReplayRings};
use super::states;
use crate::constants::INACTIVE_LANE_STATE_POSITION;
use crate::constants::MAX_POOL_SLOTS;
use crate::constants::MAX_VERIFICATION_WIDTH;
use crate::constants::METADATA_FIELDS;
use crate::constants::MIB;
use crate::device::PinnedUpload;
use crate::device::Readbacks;
#[cfg(test)]
use crate::device::cublaslt::Support;
use crate::device::{CudaDevice, ReadbackSource, device_error};
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::Graph;
#[cfg(test)]
use crate::resident::attention_lowering::{
    Lowering as AttentionLowering, Mode as AttentionMode, Prepared as AttentionPrepared,
    lower as lower_attention, slot_verify_eligibility,
};
use crate::resident::batch;
#[cfg(test)]
use crate::resident::batch::sparse::shared_index;
use crate::resident::batch::{
    BatchBuilder, BatchReadout, HiddenReadout, LaneMode, LaneReadout, LaneState,
};
use crate::resident::batch_projection;
use crate::resident::capture::{CaptureMode, RunState};
#[cfg(test)]
use crate::resident::dense_attention::AttentionKind;
use crate::resident::dispatch::{Dispatch32, dispatch32};
#[cfg(test)]
use crate::resident::lowered::facts::{ModelFacts, PreparedFacts, SlotVerifyRecurrentPrepared};
#[cfg(test)]
use crate::resident::lowered::parity::{
    CaptureTracker, classify_mlp_launch, is_active as parity_active,
};
#[cfg(test)]
use crate::resident::lowered::{
    AttentionPlan, FusedLaunch, LoweringMode, NodePlan, ProjectionPlan, RecurrentPlan,
    SlotVerifyRecurrentKind, VerifySection,
};
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::nvfp4_gemm::mlp_plan::MlpPlan;
use crate::resident::pool_vendor::{self, pool_vendor_extents};
use crate::resident::profile;
use crate::resident::readout::activations::{
    BatchOutput, readout_graph, take_readout, take_result,
};
use crate::resident::readout::sample_readout::{SampleReadout, host_rows};
use crate::resident::readout::token_readout;
use crate::resident::recurrent_parameters::RecurrentParameters;
use crate::resident::recurrent_parameters::covers;
use crate::resident::recurrent_parameters::prepare_parameters;
use crate::resident::rope;
use crate::resident::states::States;
use crate::resident::walk::{GraphWalk, writes_logits};
#[cfg(test)]
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::exact_lm_head::{ExactLmHeadIndex, matches_hidden_lm_head};
use crate::resident::{ActivationArena, ProgramWeights};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{LMHEAD_MAX_BATCH_ROWS, Recording};
use infer_ir::{DataflowGraph, StateKind, TensorNode, TensorOp, TensorStorage};
use infer_kernel_api::abi::SampleRow;
use infer_speculation::LaneDecision;
use std::collections::BTreeSet;
use std::slice::from_ref;
use std::sync::Arc;

/// Pooled speculation graph: `slots` state sets × `verify` contiguous candidate lanes each,
/// flattened into one batched arena so every weight still loads once per replay. Lane
/// `slot * verify + position` verifies position `cursors[slot] + position` of its slot's own
/// state set — the vLLM-style flattening of (sequence × draft depth) into the batch axis.
///
/// Conv/delta snapshots are recorded after every lane but each slot's last, so a partial
/// acceptance rolls one slot back to its longest accepted prefix without touching the other
/// slots; KV rollback is the cursor rewind, exactly like the single-sequence verify graph.
type SlotVerifyReadout = (
    Allocation<f32>,
    Allocation<f32>,
    Option<Allocation<f32>>,
    Option<Graph>,
);

fn slot_verify_readout(
    device: &CudaDevice,
    arena: &ActivationArena,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Result<SlotVerifyReadout> {
    let mut readout_entries = Vec::new();
    let hidden = take_readout(device, arena, graph.hidden, &mut readout_entries)?;
    let logits = take_result(arena, graph.logits)?;
    let features = graph
        .features
        .map(|id| take_readout(device, arena, Some(id), &mut readout_entries))
        .transpose()?;
    let readout_refs: Vec<_> = readout_entries
        .iter()
        .map(|(id, out)| (arena, *id, out))
        .collect();
    let readout = readout_graph(device, weights, &readout_refs)?;
    Ok((hidden, logits, features, readout))
}

pub(in crate::resident) struct SlotVerifyGraph {
    /// The layers that run while the host looks up the n-gram embedding rows, when the target
    /// reads such rows; the graphs below then continue after them.
    lead: Option<Graph>,
    /// The first layers of what follows the lead: they run while the driver launches the graphs
    /// below, whose launch takes longer the more kernels they hold.
    opening: Option<Graph>,
    graph: Graph,
    readout: Option<Graph>,
    /// Body-only verification graph skipping BF16 `lm_head` when exact INT8-pruned `token_readout`
    /// handles plain-greedy token selection directly from `hidden`.
    state_only: Option<Graph>,
    /// `restore[slot][accepted]` reinstates the conv/delta snapshot taken after that many
    /// candidate lanes of the slot committed; a fully accepted chain never restores. With
    /// [`Self::fused`] it instead applies the `accepted + 1` committed lanes to the untouched
    /// slot state, and runs on every commit.
    restore: Vec<Vec<Graph>>,
    /// Per-slot snapshot restores for uncovered recurrent states (such as `DilatedConv`) when
    /// [`Self::fused`] handles the remaining recurrent nodes via snapshot-free commits.
    checkpoint_restore: Vec<Vec<Graph>>,
    batched_commit: Option<CapturedCommit>,
    /// Recurrent nodes verify without writing state (`slot_recurrent`), so commits re-apply
    /// the accepted prefix instead of restoring snapshots.
    fused: bool,
    readbacks: Readbacks,
    token_readout: Option<token_readout::TokenReadout>,
    /// Device sampling over `logits`, when the kernel source provides it.
    sample_readout: Option<SampleReadout>,
    metadata_owner: Allocation<i32>,
    metadata_upload: Vec<i32>,
    metadata_staging: PinnedUpload<i32>,
    hidden: Allocation<f32>,
    logits: Allocation<f32>,
    /// Per-lane draft features `[lanes, hidden]`, when the target graph carries them.
    features: Option<Allocation<f32>>,
    /// Slot state sets the graph interleaves.
    pub slots: usize,
    /// Candidate lanes each slot runs per replay (submitted token plus draft proposals).
    pub verify: usize,
    /// Host-side state position each slot's next replay continues at.
    cursors: Vec<usize>,
    pending: Vec<usize>,
    /// Lanes of the round whose lead graph was launched and whose rest was not.
    begun: Option<Vec<VerifyMetadata>>,
    /// Optional in-graph boundary events (the load's graph profile); declared after
    /// the graph so its executable is destroyed before the events it records.
    profile: Option<profile::SlotProfile>,
    /// Commit inputs the verify graph copies out and the commit graphs read.
    recurrent: RecurrentCapture,
    /// Rollback snapshots the verify graph writes and the restore graphs read; graphs address
    /// contract buffers without holding them, so these outlive both.
    _checkpoints: Vec<Vec<States>>,
    // The shared batched arena anchors the graph's activations; declared last so the graph
    // and the restore graphs drop before it.
    _arena: ActivationArena,
}

/// Whether a verification capture includes or skips the final logits-producing `lm_head` node.
#[derive(Clone, Copy, Eq, PartialEq)]
enum LogitsCapture {
    Include,
    Skip,
}

/// The part of the target one verification capture records.
#[derive(Clone, Copy, Eq, PartialEq)]
struct Section {
    start: usize,
    end: usize,
    /// Whether it publishes the n-gram embedding rows, wherever their node stands.
    embeds: bool,
}

impl Section {
    /// Whether this section records node `index`, which publishes embedding rows if `embedding`.
    const fn holds(self, index: usize, embedding: bool) -> bool {
        if embedding {
            self.embeds
        } else {
            index >= self.start && index < self.end
        }
    }
}

/// The consecutive parts one verification launches.
struct Sections {
    lead: Option<Section>,
    opening: Option<Section>,
    body: Section,
}

impl Sections {
    /// Split `graph`, unless its timeline is `profiled` and needs one start.
    fn of(graph: &DataflowGraph, profiled: bool) -> Self {
        let end = graph.nodes.len();
        let lead = lead_nodes(graph).filter(|_| !profiled);
        let start = lead.unwrap_or(0);
        let opening = opening_end(graph, start).filter(|_| !profiled);
        Self {
            lead: lead.map(|end| Section {
                start: 0,
                end,
                embeds: false,
            }),
            opening: opening.map(|end| Section {
                start,
                end,
                embeds: true,
            }),
            body: Section {
                start: opening.unwrap_or(start),
                end,
                embeds: opening.is_none(),
            },
        }
    }
}

/// Commit and rollback graphs captured alongside a pooled verification graph.
struct VerifyRestores {
    batched_commit: Option<CapturedCommit>,
    restore: Vec<Vec<Graph>>,
    checkpoint_restore: Vec<Vec<Graph>>,
}

/// Captured verification and commits retain all recurrent scratch, staged inputs and the
/// `ReplaySSM` rings of replayed delta nodes.
struct RecurrentCapture {
    staging: recurrent::Staging,
    parameters: RecurrentParameters,
    replay: Option<ReplayLog>,
}
impl RecurrentCapture {
    /// Allocate commit inputs; a replaying graph also views or allocates the pool's rings, and
    /// the pool-wide graph (`shared` is `None`) captures their settle graph over `roots`.
    fn new(
        builder: &BatchBuilder<'_>,
        (arena, roots): (&ActivationArena, &States),
        (slots, verify): (usize, usize),
        fused: bool,
        shared: Option<&Self>,
    ) -> Result<Self> {
        let replays = fused && replay::replays(&builder.graph.nodes, verify);
        let staging = if fused {
            recurrent::allocate_staging(
                builder.device,
                &builder.graph.nodes,
                arena,
                (slots, verify),
                (shared.map(|full| &full.staging), replays),
            )?
        } else {
            recurrent::Staging::new()
        };
        let parameters = if fused {
            prepare_parameters(builder.device, &builder.graph.nodes, builder.weights)?
        } else {
            RecurrentParameters::new()
        };
        let replay = if replays {
            let full = shared.and_then(|full| full.replay.as_ref());
            let rings = ReplayRings::allocate(
                builder.device,
                &builder.graph.nodes,
                (slots, verify),
                full.map(|log| &log.rings),
            )?;
            let settle = if full.is_none() {
                Some(replay::capture_settle(
                    builder.device,
                    &builder.weights.kernels,
                    &builder.graph.nodes,
                    roots,
                    &rings,
                )?)
            } else {
                None
            };
            Some(ReplayLog::new(builder.device, rings, settle)?)
        } else {
            None
        };
        Ok(Self {
            staging,
            parameters,
            replay,
        })
    }
}

/// One active lane of a slot verify replay: slot, candidate position inside the slot's
/// chain, token, `RoPE` position and state position.
pub(in crate::resident) type SlotVerifyLane = (usize, usize, u32, usize, usize);

/// One slot's verification lanes of the pooled arena with their metadata.
fn slot_lanes(slot: usize, metadata: &[Allocation<i32>]) -> Result<recurrent::SlotLanes<'_>> {
    let base = slot * recurrent::LANES;
    let [first, second, third] = [base, base + 1, base + 2];
    let lane = |index: usize| {
        metadata
            .get(index)
            .ok_or_else(|| device_error("slot verify lane metadata"))
    };
    Ok(recurrent::SlotLanes {
        lanes: [first, second, third],
        metadata: [lane(first)?, lane(second)?, lane(third)?],
    })
}

pub(in crate::resident) fn validate_commits(
    pending: &[usize],
    commits: &[(usize, usize)],
) -> Result<()> {
    let mut seen = vec![false; pending.len()];
    for &(slot, accepted) in commits {
        let Some(&count) = pending.get(slot) else {
            return Err(Error::invalid("slot verify commit"));
        };
        if accepted >= count || seen[slot] {
            return Err(Error::invalid("slot verify commit count or duplicate"));
        }
        seen[slot] = true;
    }
    Ok(())
}

/// Whether a graph's covered recurrent writers use snapshot-free pooled verification.
///
/// Any remaining non-covered recurrent states (for example `DilatedConv`) fall back to per-lane
/// checkpoints through [`checkpoint_state_ids`], keeping the covered GDN states snapshot-free.
pub(in crate::resident) fn fused_recurrent(graph: &DataflowGraph, verify: usize) -> bool {
    if !(2..=MAX_VERIFICATION_WIDTH).contains(&verify) {
        return false;
    }
    let has_recurrent_state = graph.tensors.iter().any(|spec| {
        matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::Conv | StateKind::LinearAttention,
                ..
            }
        )
    });
    !has_recurrent_state || graph.nodes.iter().any(covers)
}

/// Recurrent state tensors that require per-lane rollback checkpoints under `fused`.
pub(in crate::resident) fn checkpoint_state_ids(
    graph: &DataflowGraph,
    fused: bool,
) -> BTreeSet<TensorId> {
    let mut ids = BTreeSet::new();
    for spec in &graph.tensors {
        if !matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::Conv | StateKind::LinearAttention,
                ..
            }
        ) {
            continue;
        }
        let covered = fused
            && graph
                .nodes
                .iter()
                .filter(|node| node.states.contains(&spec.id))
                .all(covers);
        if !covered {
            ids.insert(spec.id);
        }
    }
    ids
}

impl BatchBuilder<'_> {
    /// Per slot, one graph per committed lane count that applies the accepted prefix of the
    /// snapshot-free recurrent verification to the slot's state.
    fn capture_commits(
        &self,
        lane_states: &mut [States],
        arena: &ActivationArena,
        metadata: &[Allocation<i32>],
        (verify, staging): (usize, &recurrent::Staging),
    ) -> Result<Vec<Vec<Graph>>> {
        let mut commits = Vec::with_capacity(lane_states.len());
        let hardware = ValueDevice::new(self.device)?;
        for (slot, states) in lane_states.iter_mut().enumerate() {
            let lanes = slot_lanes(slot, metadata).map_err(device_error)?;
            let mut graphs = Vec::with_capacity(verify);
            for count in 1..=verify {
                graphs.push(self.device.tile().capture(|scope| {
                    for (index, node) in self.graph.nodes.iter().enumerate() {
                        if covers(node) {
                            let staged = staging
                                .get(&(slot, index))
                                .ok_or_else(|| device_error("slot commit staging"))?;
                            recurrent::record_commit(
                                scope,
                                node,
                                arena,
                                states,
                                &lanes,
                                self.weights,
                                hardware,
                                (staged, count),
                            )?;
                        }
                    }
                    Ok(())
                })?);
            }
            commits.push(graphs);
        }
        Ok(commits)
    }

    /// Per slot, one graph per snapshot that reinstates it in the slot's state.
    fn capture_restores(
        &self,
        lane_states: &mut [States],
        checkpoints: &[Vec<States>],
    ) -> Result<Vec<Vec<Graph>>> {
        let mut restore = Vec::with_capacity(checkpoints.len());
        for (states, per_slot) in lane_states.iter_mut().zip(checkpoints) {
            let mut graphs = Vec::with_capacity(per_slot.len());
            for snapshot in per_slot {
                graphs.push(self.device.tile().capture(|scope| {
                    let recording = scope;
                    for (id, tensors) in snapshot {
                        for (output, input) in states
                            .get(id)
                            .ok_or_else(|| device_error("slot verify restore state"))?
                            .iter()
                            .zip(tensors)
                        {
                            output.record_copy(recording, input).map_err(device_error)?;
                        }
                    }
                    Ok(())
                })?);
            }
            restore.push(graphs);
        }
        Ok(restore)
    }

    fn slot_checkpoints(
        &self,
        lane_states: &[States],
        verify: usize,
        checkpoint_ids: &BTreeSet<TensorId>,
    ) -> Result<Vec<Vec<States>>> {
        let budget = usize::try_from(self.device.profile()?.checkpoint_budget_bytes())
            .map_err(device_error)?;
        let mut checkpoints: Vec<Vec<States>> = Vec::with_capacity(lane_states.len());
        let mut bytes = 0usize;
        for slot_states in lane_states {
            let mut per_slot = Vec::with_capacity(verify - 1);
            for _ in 0..verify - 1 {
                let mut snapshot = States::new();
                for spec in &self.graph.tensors {
                    if !checkpoint_ids.contains(&spec.id) {
                        continue;
                    }
                    let mut copies = Vec::new();
                    for source in slot_states
                        .get(&spec.id)
                        .ok_or_else(|| Error::invariant("slot verify checkpoint source"))?
                    {
                        bytes = usize::try_from(source.bytes())
                            .ok()
                            .and_then(|n| bytes.checked_add(n))
                            .ok_or_else(|| Error::invalid("slot verify checkpoint overflow"))?;
                        if bytes > budget {
                            return Err(Error::new(
                                infer_core::ErrorCode::Capacity,
                                format!(
                                    "slot verify checkpoints exceed budget: need {} MiB, \
                                     budget {} MiB at {} slots x {} lanes",
                                    bytes / MIB,
                                    budget / MIB,
                                    lane_states.len(),
                                    verify
                                ),
                            ));
                        }
                        copies.push(source.zeros_like(self.device)?);
                    }
                    snapshot.insert(spec.id, copies);
                }
                per_slot.push(snapshot);
            }
            checkpoints.push(per_slot);
        }
        Ok(checkpoints)
    }

    /// Bind one recurrent node to each slot's independent state and commit staging.
    #[cfg_attr(
        test,
        expect(
            clippy::too_many_arguments,
            reason = "Forwards test-only parity tracker alongside recurrent capture state"
        )
    )]
    fn record_slot_recurrent(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        (states, metadata): (&[States], &[Allocation<i32>]),
        (staging, rings, index): (&mut recurrent::Staging, Option<&ReplayRings>, usize),
        (hardware, batch): (ValueDevice, &states::VerifyBatch<'_>),
        #[cfg(test)] tracker: Option<&mut CaptureTracker>,
    ) -> Result<()> {
        if let Some(rings) = rings
            && states::record_batch_replay(scope, node, (arena, batch, hardware), rings, index)?
        {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(
                    index,
                    NodePlan::Recurrent(RecurrentPlan::SlotVerify(SlotVerifyRecurrentKind::Replay)),
                );
            }
            return Ok(());
        }
        if convolution::record_staged(scope, node, arena, batch, self.weights, staging, index)? {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(
                    index,
                    NodePlan::Recurrent(RecurrentPlan::SlotVerify(
                        SlotVerifyRecurrentKind::ConvStaged,
                    )),
                );
            }
            return Ok(());
        }
        if states::record_batch_staged(scope, node, arena, batch, hardware, staging, index)? {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(
                    index,
                    NodePlan::Recurrent(RecurrentPlan::SlotVerify(
                        SlotVerifyRecurrentKind::DeltaStaged,
                    )),
                );
            }
            return Ok(());
        }
        staging.record_node(scope, node, arena, &self.weights.kernels, index)?;
        if convolution::record(scope, node, arena, batch, self.weights)? {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(
                    index,
                    NodePlan::Recurrent(RecurrentPlan::SlotVerify(
                        SlotVerifyRecurrentKind::ConvBatch,
                    )),
                );
            }
            return Ok(());
        }
        if states::record_batch(scope, node, arena, batch, hardware)? {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(
                    index,
                    NodePlan::Recurrent(RecurrentPlan::SlotVerify(
                        SlotVerifyRecurrentKind::DeltaBatch,
                    )),
                );
            }
            return Ok(());
        }
        if batch.lanes != recurrent::LANES {
            return Err(device_error(
                "wide slot verification requires the batched recurrent path",
            ));
        }
        #[cfg(test)]
        if let Some(tracker) = tracker {
            tracker.set(
                index,
                NodePlan::Recurrent(RecurrentPlan::SlotVerify(
                    SlotVerifyRecurrentKind::FusedPerSlot,
                )),
            );
        }
        for (slot, states) in states.iter().enumerate() {
            let lanes = slot_lanes(slot, metadata)?;
            recurrent::record_verify(scope, node, arena, states, &lanes, self.weights, hardware)?;
        }
        Ok(())
    }

    fn verification_mode(&self) -> CaptureMode {
        self.graph
            .features
            .map_or(CaptureMode::Batched, |_| CaptureMode::Verification {
                slots: self.width,
            })
    }

    /// Record a per-lane row operation across every verification lane, checkpointing
    /// non-final lanes that mutate an uncovered recurrent state.
    fn record_verify_row_lanes(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        (lane_states, lane_fp8): (&mut [States], &mut [NarrowCaches]),
        (verify, metadata, checkpoints): (usize, &[Allocation<i32>], &mut [Vec<States>]),
    ) -> Result<()> {
        for (lane, lane_metadata) in metadata.iter().enumerate() {
            let slot = lane / verify;
            let position = lane % verify;
            let mut capture = self.lane_capture(
                scope,
                arena,
                lane_metadata,
                LaneMode::Row(lane),
                LaneState::Slot {
                    slot,
                    states: &mut lane_states[slot],
                    fp8_states: &mut lane_fp8[slot],
                },
            )?;
            // The state's writer saves its computed value before the next
            // candidate can modify it. Inactive lanes skip both stores.
            // The last candidate has no rollback snapshot.
            if position + 1 < verify
                && let Some(id) = node.states.first()
                && let Some(snapshot) = checkpoints
                    .get_mut(slot)
                    .and_then(|per_slot| per_slot.get_mut(position))
                    .and_then(|snapshot| snapshot.get_mut(id))
            {
                capture.record_row_checkpoint(node, lane, snapshot)?;
            } else {
                capture.record_row(node, lane)?;
            }
        }
        Ok(())
    }

    fn emit_verify_linear(
        &mut self,
        scope: &Recording<'_>,
        (mlp, index, node): (&MlpPlan, usize, &TensorNode),
        arena: &ActivationArena,
        #[cfg(test)] tracker: Option<&mut CaptureTracker>,
    ) -> Result<()> {
        if mlp.record(
            scope,
            (index, &self.graph.nodes),
            arena,
            self.weights,
            self.nvfp4,
            None,
        )? {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(
                    index,
                    NodePlan::Fused(classify_mlp_launch(mlp, index, node, arena)),
                );
            }
            return Ok(());
        }
        let vendor = self
            .weights
            .projection(self.graph, node)
            .and_then(|projection| pool_vendor_extents(self.weights, &projection, arena.lanes()))
            .and(self.pool_vendor.as_deref_mut());
        #[cfg(test)]
        if let Some(tracker) = tracker {
            let bf16_input = !self.weights.constants.contains_key(&node.inputs[0])
                && arena.tensor_dtype(node.inputs[0]) == Some(ActivationDtype::Bf16);
            let vendor_on = vendor.as_deref().is_some_and(Support::is_enabled);
            tracker.set(
                index,
                NodePlan::Projection(ProjectionPlan::Slots {
                    bf16_input,
                    vendor: vendor_on,
                    arithmetic_rows: self.graph.features.map(|_| self.width),
                    lora_overlay: false,
                }),
            );
        }
        batch_projection::record_slots(
            scope,
            node,
            arena,
            self.weights,
            (self.nvfp4, vendor),
            // Candidate lanes must not change the target head's reduction policy.
            // Use the ordinary pool's slot count even in a narrow verification.
            self.graph.features.map(|_| self.width),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Captures one slot-verify linear, attention, recurrent, or row node"
    )]
    fn emit_verify_dispatch(
        &mut self,
        scope: &Recording<'_>,
        (mlp, index, node, mode): (&MlpPlan, usize, &TensorNode, CaptureMode),
        (lane_states, lane_fp8): (&mut [States], &mut [NarrowCaches]),
        (verify, fused, metadata, batch): (
            usize,
            bool,
            &[Allocation<i32>],
            &states::VerifyBatch<'_>,
        ),
        arena: &mut ActivationArena,
        (checkpoints, staging, rings): (
            &mut [Vec<States>],
            &mut recurrent::Staging,
            Option<&ReplayRings>,
        ),
        hardware: ValueDevice,
        #[cfg(test)] tracker: Option<&mut CaptureTracker>,
    ) -> Result<()> {
        if node.op == TensorOp::Linear {
            return self.emit_verify_linear(
                scope,
                (mlp, index, node),
                arena,
                #[cfg(test)]
                tracker,
            );
        }
        if rope::record(scope, node, arena, self.weights, batch.metadata)? {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(index, NodePlan::Batched);
            }
            return Ok(());
        }
        if self.record_pool_verify_attention(
            (scope, node, arena),
            (lane_states, lane_fp8),
            (metadata, batch.metadata),
            (verify, batch.roots),
        )? {
            #[cfg(test)]
            if let Some(tracker) = tracker {
                tracker.set(
                    index,
                    self.classify_slot_verify_attention_actual(
                        node,
                        (lane_states, lane_fp8),
                        batch.roots,
                        verify,
                    ),
                );
            }
            return Ok(());
        }
        match dispatch32(node, self.weights) {
            Dispatch32::Linear => Err(device_error("slot verify linear dispatch")),
            Dispatch32::Batched => {
                #[cfg(test)]
                if let Some(tracker) = tracker {
                    tracker.set(index, NodePlan::Batched);
                }
                self.batch_capture(scope, arena, &metadata[0], &mut None, mode)?
                    .record(node)
            }
            Dispatch32::Row if fused && covers(node) => self.record_slot_recurrent(
                scope,
                node,
                arena,
                (lane_states, metadata),
                (staging, rings, index),
                (hardware, batch),
                #[cfg(test)]
                tracker,
            ),
            Dispatch32::Row => {
                #[cfg(test)]
                if let Some(tracker) = tracker {
                    tracker.set(index, NodePlan::PerLane);
                }
                self.record_verify_row_lanes(
                    scope,
                    node,
                    arena,
                    (lane_states, lane_fp8),
                    (verify, metadata, checkpoints),
                )
            }
        }
    }

    #[cfg(test)]
    fn classify_slot_verify_attention_actual(
        &self,
        node: &TensorNode,
        (lane_states, caches): (&[States], &[NarrowCaches]),
        roots: &States,
        verify: usize,
    ) -> NodePlan {
        let Some((attention, eligibility)) = slot_verify_eligibility(
            node,
            self.weights,
            (self.states, caches),
            (self.table_root.is_some(), self.lanes_attention.as_deref()),
            verify,
        ) else {
            return NodePlan::PerLane;
        };
        let prepared = match attention.kind {
            AttentionKind::Dense(dense) => {
                self.attention.prepared(dense.query_heads, dense.head_dim)
            }
            _ => AttentionPrepared::default(),
        };
        match lower_attention(
            AttentionMode::SlotVerify(eligibility),
            attention.kind.window(),
            prepared,
        ) {
            AttentionLowering::Sparse => {
                let shared_index = self.table_root.is_some()
                    && shared_index(node, (lane_states, caches), roots).is_some();
                NodePlan::Attention(AttentionPlan::Sparse { shared_index })
            }
            AttentionLowering::Lanes { backing, stacked } => {
                NodePlan::Attention(AttentionPlan::Lanes { backing, stacked })
            }
            AttentionLowering::Grouped => NodePlan::Attention(AttentionPlan::Grouped),
            _ => NodePlan::PerLane,
        }
    }

    #[cfg(test)]
    fn start_slot_verify_parity(
        &self,
        walk: &GraphWalk<'_>,
        (slots, verify, fused, logits, section): (usize, usize, bool, bool, Section),
        (lane_states, lane_fp8): (&[States], &[NarrowCaches]),
        (batch, staging, rings, hardware): (
            &states::VerifyBatch<'_>,
            &recurrent::Staging,
            Option<&ReplayRings>,
            ValueDevice,
        ),
    ) -> Result<Option<CaptureTracker>> {
        if !parity_active() {
            return Ok(None);
        }
        let lanes = slots * verify;
        let profile = self.device.profile().map_err(device_error)?;
        let model = ModelFacts::from_weights(self.weights, profile);
        let mut prepared =
            PreparedFacts::from_workspaces(self.graph, &model, self.nvfp4, self.attention, lanes);
        prepared.pool_vendor_enabled = self.pool_vendor.as_deref().is_some_and(Support::is_enabled);
        prepared
            .populate_lanes_attention(self.table_root.is_some(), self.lanes_attention.as_deref());
        prepared.populate_pool_states(self.graph, &model, batch.roots, lane_states, lane_fp8);
        prepared.test_overrides.conv_verify_disabled = convolution::disabled();
        let mut sv = SlotVerifyRecurrentPrepared {
            has_replay_rings: rings.is_some(),
            delta_parameters: batch.parameters.keys().copied().collect(),
            ..SlotVerifyRecurrentPrepared::default()
        };
        for (idx, node) in self.graph.nodes.iter().enumerate() {
            if staging.root(idx, 0).is_some() {
                sv.staged_conv_nodes.insert(idx);
            }
            if staging.root(idx, 0).is_some()
                && staging.root(idx, 1).is_some()
                && staging.root(idx, 2).is_some()
            {
                sv.staged_delta_nodes.insert(idx);
            }
            if let TensorOp::Delta {
                value_heads,
                value_dim,
                ..
            } = node.op
                && let Ok(split) = recurrent::value_split(hardware, value_heads, value_dim, slots)
            {
                sv.delta_value_blocks
                    .insert(node.id, recurrent::fused_block(value_dim, split));
            }
        }
        prepared.slot_verify_recurrent = sv;
        let mode = LoweringMode::SlotVerify {
            slots,
            verify,
            full_pool_slots: self.width,
            include_logits: logits,
            section: VerifySection {
                start: section.start,
                end: section.end,
                embeds: section.embeds,
            },
            fused_recurrent: fused,
        };
        let mut tracker =
            CaptureTracker::start("slot_verify", self.graph, &model, &prepared, &mode);
        tracker.mark_mlp_absorbed(&walk.mlp);
        Ok(Some(tracker))
    }

    fn capture_slot_verify(
        &mut self,
        (lane_states, lane_fp8): (&mut [States], &mut [NarrowCaches]),
        geometry: (usize, &[Allocation<i32>], &states::VerifyBatch<'_>),
        arena: &mut ActivationArena,
        (checkpoints, staging, rings): (
            &mut [Vec<States>],
            &mut recurrent::Staging,
            Option<&ReplayRings>,
        ),
        profile: &mut Option<profile::SlotProfile>,
        (logits_capture, section): (LogitsCapture, Section),
    ) -> Result<Graph> {
        let (verify, metadata, batch) = geometry;
        let fused = fused_recurrent(self.graph, verify);
        let hardware = ValueDevice::new(self.device)?;
        let mode = self.verification_mode();
        let logits = logits_capture == LogitsCapture::Include;
        let graph = self.graph;
        let mut walk = GraphWalk::new(
            (self.device, graph),
            self.weights,
            arena,
            self.nvfp4,
            profile
                .as_mut()
                .filter(|_| logits)
                .map(profile::SlotProfile::graph),
            |index, node| {
                !section.holds(index, is_embedding(&node.op))
                    || !logits && writes_logits(graph, node)
            },
        )?;
        #[cfg(test)]
        let mut tracker = self.start_slot_verify_parity(
            &walk,
            (lane_states.len(), verify, fused, logits, section),
            (lane_states, lane_fp8),
            (batch, staging, rings, hardware),
        )?;
        self.nvfp4.begin_quant_capture();
        let result = self.device.tile().capture(|scope| {
            while let Some((index, node)) = walk.next(scope, self.nvfp4)? {
                #[cfg(test)]
                if let Some((nodes, kind)) =
                    walk.fused_norm_tracked(scope, index, arena, self.weights, self.nvfp4)?
                {
                    if let Some(tracker) = tracker.as_mut() {
                        tracker.set_fused(
                            index,
                            index + nodes - 1,
                            FusedLaunch::QuantizedNorm { nodes, kind },
                        );
                    }
                    continue;
                }
                #[cfg(not(test))]
                if walk.fused_norm(scope, index, arena, self.weights, self.nvfp4)? {
                    continue;
                }
                if walk.readable(index)
                    && let Some((kind, covered)) = self
                        .batch_capture(scope, arena, &metadata[0], &mut None, mode)?
                        .record_fused_run(graph, index, RunState::External)?
                {
                    #[cfg(test)]
                    if let Some(tracker) = tracker.as_mut() {
                        tracker.set_fused_run(index, kind, covered);
                    }
                    let _ = kind;
                    walk.cover_through(scope, index + covered - 1)?;
                    continue;
                }
                self.emit_verify_dispatch(
                    scope,
                    (&walk.mlp, index, node, mode),
                    (lane_states, lane_fp8),
                    (verify, fused, metadata, batch),
                    arena,
                    (checkpoints, staging, rings),
                    hardware,
                    #[cfg(test)]
                    tracker.as_mut(),
                )?;
            }
            Ok(())
        });
        #[cfg(test)]
        if result.is_ok()
            && let Some(tracker) = tracker
        {
            tracker.finish(graph);
        }
        self.nvfp4.end_quant_capture();
        result
    }

    /// Capture the pooled speculation graph over per-slot state sets. Lane rows of the
    /// shared arena feed the row-grouped fused GEMV directly; pure activation nodes record
    /// once across every lane; state, metadata and checkpoint copies record per lane
    /// against `lane_states[lane / verify]`.
    /// # Errors
    /// Rejects mismatched lane slices, a slot count outside `2..=MAX_POOL_SLOTS`, a verify
    /// width outside `2..=MAX_VERIFICATION_WIDTH`, an exceeded checkpoint budget or CUDA
    /// capture failures.
    pub fn build_slot_verify(
        &mut self,
        lane_states: &mut states::SlotStates,
        lane_fp8: &mut [NarrowCaches],
        verify: usize,
    ) -> Result<SlotVerifyGraph> {
        self.build_slot_verify_parts(lane_states.parts(), lane_fp8, verify, None)
    }

    /// Lanes of a `slots`-slot, `verify`-wide graph, after checking the geometry fits.
    pub(in crate::resident) fn verify_lanes(
        &self,
        slots: usize,
        verify: usize,
        caches: usize,
    ) -> Result<usize> {
        let lanes = slots
            .checked_mul(verify)
            .ok_or_else(|| Error::invalid("slot verify width overflow"))?;
        let geometry =
            (1..=MAX_POOL_SLOTS).contains(&slots) && (2..=MAX_VERIFICATION_WIDTH).contains(&verify);
        let owners =
            caches == slots && self.lane_external.len() >= lanes && self.lane_fusion.len() >= lanes;
        if !geometry || !owners {
            return Err(Error::invalid("slot verify lanes"));
        }
        Ok(lanes)
    }

    /// Build commit and rollback graphs for a slot verification graph.
    fn build_verify_restores(
        &self,
        (lane_states, roots): (&mut [States], &mut States),
        arena: &ActivationArena,
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        (recurrent, checkpoints, has_checkpoints): (&RecurrentCapture, &[Vec<States>], bool),
        (slots, verify, fused): (usize, usize, bool),
    ) -> Result<VerifyRestores> {
        let replay = recurrent.replay.is_some();
        let batched_commit = if fused
            && CapturedCommit::supported(
                &self.graph.nodes,
                &recurrent.parameters,
                roots,
                (slots, replay),
            ) {
            Some(CapturedCommit::new(
                self.device,
                &self.weights.kernels,
                &self.graph.nodes,
                roots,
                (&recurrent.staging, &recurrent.parameters, metadata_owner),
                (slots, verify, replay),
            )?)
        } else {
            None
        };
        // Replay rings replace the delta staging that per-slot commit graphs read, so a
        // replaying pool commits batched at every width, like a wide one.
        let wide =
            fused && (verify != recurrent::LANES || replay) && self.graph.nodes.iter().any(covers);
        if wide && batched_commit.is_none() {
            return Err(Error::unsupported(
                "wide or replaying slot verification needs a batched commit",
            ));
        }
        let restore = if wide {
            Vec::new()
        } else if fused && verify == recurrent::LANES {
            self.capture_commits(lane_states, arena, metadata, (verify, &recurrent.staging))?
        } else if !fused {
            self.capture_restores(lane_states, checkpoints)?
        } else {
            Vec::new()
        };
        let checkpoint_restore = if fused && has_checkpoints {
            self.capture_restores(lane_states, checkpoints)?
        } else {
            Vec::new()
        };
        Ok(VerifyRestores {
            batched_commit,
            restore,
            checkpoint_restore,
        })
    }

    fn build_verify_token_readout(
        &self,
        hidden: &Allocation<f32>,
        logits: &Allocation<f32>,
        lanes: usize,
        exact: Option<Arc<ExactLmHeadIndex>>,
    ) -> Result<Option<token_readout::TokenReadout>> {
        if let Some(index) = exact
            && let Some(readout) =
                token_readout::TokenReadout::exact_lm_head(self.device, hidden, lanes, index)?
        {
            return Ok(Some(readout));
        }
        token_readout::TokenReadout::new(
            self.device,
            from_ref(logits),
            lanes,
            logits.len() / lanes,
            self.weights,
        )
    }

    /// Warm the vendor GEMM shapes a `lanes`-row pooled graph records.
    pub(in crate::resident) fn warm_pool_vendor(&mut self, lanes: usize) -> Result<()> {
        self.pool_vendor.as_deref_mut().map_or(Ok(()), |vendor| {
            pool_vendor::warm(vendor, self.graph, self.weights, lanes)
        })
    }

    fn allocate_verify_arena(&self, lanes: usize) -> Result<ActivationArena> {
        let mut arena = ActivationArena::new_batched_with_dtype(
            self.device,
            self.graph,
            lanes,
            usize::try_from(self.device.profile()?.arena_budget_bytes()).map_err(device_error)?,
            self.weights.activation_dtype,
        )?;
        arena.allocate_bridge(
            self.device,
            ActivationArena::bridge_elements_for(
                self.graph,
                self.weights,
                self.weights.activation_dtype,
                lanes,
            )?,
        )?;
        Ok(arena)
    }

    /// The exactly pruned head a `lanes`-row graph reads its tokens through, if it may use one.
    fn pruned_head(&self, lanes: usize, profiled: bool) -> Option<Arc<ExactLmHeadIndex>> {
        self.weights
            .exact_lm_head
            .as_ref()
            .filter(|index| {
                !profiled
                    && lanes <= LMHEAD_MAX_BATCH_ROWS
                    && matches_hidden_lm_head(self.graph, index)
            })
            .cloned()
    }

    /// [`Self::build_slot_verify`] over the pool's first `lane_states.len()` slots, whose
    /// contiguous state families `roots` cover exactly those slots. A narrower graph over the
    /// low slots of a pool replays fewer lanes when only those slots are busy, and stages its
    /// commit inputs in `full`'s leading rows when given the pool-wide graph.
    /// # Errors
    /// As [`Self::build_slot_verify`], with one slot allowed.
    pub(in crate::resident) fn build_slot_verify_parts(
        &mut self,
        (lane_states, roots): (&mut [States], &mut States),
        lane_fp8: &mut [NarrowCaches],
        verify: usize,
        full: Option<&SlotVerifyGraph>,
    ) -> Result<SlotVerifyGraph> {
        let slots = lane_states.len();
        let lanes = self.verify_lanes(slots, verify, lane_fp8.len())?;
        let fused = fused_recurrent(self.graph, verify);
        let checkpoint_ids = checkpoint_state_ids(self.graph, fused);
        let mut checkpoints = if checkpoint_ids.is_empty() {
            Vec::from_fn(slots, |_| Vec::new())
        } else {
            self.slot_checkpoints(lane_states, verify, &checkpoint_ids)?
        };
        self.warm_pool_vendor(lanes)?;
        let mut arena = self.allocate_verify_arena(lanes)?;
        let (metadata_owner, metadata) = batch::batched_metadata(self.device, lanes)?;
        let mut profile = profile::SlotProfile::for_weights(self.device, self.weights);
        let shared = full.map(|graph| &graph.recurrent);
        let mut recurrent =
            RecurrentCapture::new(self, (&arena, roots), (slots, verify), fused, shared)?;
        let batch = states::VerifyBatch {
            kernels: &self.weights.kernels,
            roots,
            parameters: &recurrent.parameters,
            metadata: &metadata_owner,
            lanes: verify,
        };
        // Field borrows: the rings stay shared while the staging is recorded into.
        let rings = recurrent.replay.as_ref().map(|log| &log.rings);
        // A profiled graph stays whole: its timeline has one start.
        let profiled = profile.is_some();
        let sections = Sections::of(self.graph, profiled);
        let mut capture = |builder: &mut Self, logits, section| {
            builder.capture_slot_verify(
                (lane_states, lane_fp8),
                (verify, &metadata, &batch),
                &mut arena,
                (&mut checkpoints, &mut recurrent.staging, rings),
                &mut profile,
                (logits, section),
            )
        };
        let mut part = |builder: &mut Self, section: Option<Section>| {
            section
                .map(|section| capture(builder, LogitsCapture::Skip, section))
                .transpose()
        };
        let lead = part(self, sections.lead)?;
        let opening = part(self, sections.opening)?;
        let graph = capture(self, LogitsCapture::Include, sections.body)?;
        let exact_lm_head = self.pruned_head(lanes, profiled);
        let state_only = if exact_lm_head.is_some() {
            Some(capture(self, LogitsCapture::Skip, sections.body)?)
        } else {
            None
        };
        let VerifyRestores {
            batched_commit,
            restore,
            checkpoint_restore,
        } = self.build_verify_restores(
            (lane_states, roots),
            &arena,
            (&metadata, &metadata_owner),
            (&recurrent, &checkpoints, !checkpoint_ids.is_empty()),
            (slots, verify, fused),
        )?;
        let (hidden, logits, features, readout) =
            slot_verify_readout(self.device, &arena, self.graph, self.weights)?;
        let token_readout =
            self.build_verify_token_readout(&hidden, &logits, slots * verify, exact_lm_head)?;
        let sample_readout = SampleReadout::new(self.device, &logits, lanes)?;
        Ok(SlotVerifyGraph {
            token_readout,
            sample_readout,
            lead,
            opening,
            graph,
            readout,
            state_only,
            restore,
            checkpoint_restore,
            batched_commit,
            fused,
            readbacks: Readbacks::contiguous(self.device, &hidden, &logits, lanes)?,
            metadata_owner,
            metadata_upload: Vec::with_capacity(lanes * METADATA_FIELDS),
            metadata_staging: PinnedUpload::single(self.device, lanes * METADATA_FIELDS)?,
            hidden,
            logits,
            features,
            slots,
            verify,
            cursors: vec![0; slots],
            pending: vec![0; slots],
            begun: None,
            profile,
            recurrent,
            _checkpoints: checkpoints,
            _arena: arena,
        })
    }
}

impl SlotVerifyGraph {
    /// Replay one speculation step. Every slot runs all `verify` lanes: active lanes carry
    /// the submitted token plus its draft candidates, inactive slots mask their lanes with
    /// a `-1` state position. Returns one `(hidden, logits)` row per lane in lane order; a lane
    /// the device decided carries no logits.
    ///
    /// `readout` selects the device decisions; a graph without the requested readout reads
    /// every lane's logits for the host instead.
    ///
    /// A round [`Self::begin`] started continues; otherwise this starts it.
    /// # Errors
    /// Rejects unknown slots, duplicate lanes, out-of-vocabulary tokens, cursors without
    /// room for the whole chain, positions out of capacity, more sample rows than lanes and
    /// CUDA replay failures.
    async fn run_verify_tokens(
        &mut self,
        device: &CudaDevice,
        sources: &[Option<ReadbackSource>],
        active: &[usize],
        needs_widen: bool,
    ) -> Result<(BatchOutput, Vec<u32>)> {
        let readout = self
            .token_readout
            .as_mut()
            .ok_or_else(|| Error::invariant("slot verify token readout"))?;
        let widen = (needs_widen || readout.uses_exact_lm_head())
            .then_some(self.readout.as_ref())
            .flatten();
        let readout_base = if readout.uses_exact_lm_head() {
            self.state_only
                .as_ref()
                .ok_or_else(|| Error::invariant("slot verify exact lm_head body graph missing"))?
        } else {
            &self.graph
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

    pub(crate) async fn run_verify_readout_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
        (capacity, vocabulary): (usize, usize),
        readout: LaneReadout<'_>,
        hidden_readout: HiddenReadout,
    ) -> Result<BatchReadout> {
        let device_tokens =
            matches!(readout, LaneReadout::PlainGreedy) && self.token_readout.is_some();
        let sample_rows = match readout {
            LaneReadout::Sample(rows) if self.sample_readout.is_some() => Some(rows),
            LaneReadout::Host | LaneReadout::PlainGreedy | LaneReadout::Sample(_) => None,
        };
        let needs_widen = hidden_readout != HiddenReadout::None || self.features.is_some();
        let reads_hidden = hidden_readout == HiddenReadout::Host;
        let per_lane = verify_lanes(lanes, &self.cursors, self.verify, capacity, vocabulary)?;
        match self.begun.take() {
            Some(begun) if begun == per_lane => {}
            Some(_) => return Err(Error::invariant("slot verification began other lanes")),
            None => self.launch_lead(device, &per_lane)?,
        }
        let total = self.slots * self.verify;
        if let (Some(rows), Some(sample)) = (sample_rows, self.sample_readout.as_mut()) {
            sample.upload(device, rows, |lane| per_lane[lane].is_some())?;
        }
        let hidden_size = self.hidden.len() / total;
        let vocabulary = self.logits.len() / total;
        let mut sources = Vec::with_capacity(2 * total);
        for (lane, entry) in per_lane.iter().enumerate() {
            let active = entry.is_some();
            sources.push(
                (active && reads_hidden)
                    .then(|| ReadbackSource::slice(&self.hidden, lane * hidden_size, hidden_size)),
            );
            sources.push(
                (active && !device_tokens && sample_rows.is_none())
                    .then(|| ReadbackSource::slice(&self.logits, lane * vocabulary, vocabulary)),
            );
        }
        if let Some(opening) = &self.opening {
            device.runtime().submit(opening)?;
        }
        if let Some(rows) = sample_rows {
            return self
                .sample_verify(device, &sources, (lanes, rows), &per_lane, needs_widen)
                .await;
        }
        let (output, tokens) = if device_tokens {
            let active: Vec<_> = per_lane
                .iter()
                .enumerate()
                .filter_map(|(row, entry)| entry.as_ref().map(|_| row))
                .collect();
            let (rows, selected) = self
                .run_verify_tokens(device, &sources, &active, needs_widen)
                .await?;
            let mut tokens = vec![None; total];
            for (&row, token) in active.iter().zip(selected) {
                tokens[row] = Some(token);
            }
            (Some(rows), Some(tokens))
        } else {
            (None, None)
        };
        let rows = if output.is_none() {
            let widen = needs_widen.then_some(self.readout.as_ref()).flatten();
            self.readbacks
                .run_async(device, &self.graph, widen, &sources)
                .await?
        } else {
            Vec::new()
        };
        self.finish_round(lanes, &per_lane);
        if let Some(rows) = output {
            return Ok(BatchReadout {
                rows,
                tokens,
                decisions: None,
            });
        }
        let mut rows = rows.into_iter();
        (0..total)
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("slot verify hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("slot verify logits readback"))?,
                ))
            })
            .collect::<Result<_>>()
            .map(BatchReadout::host)
    }

    /// Start a round over `lanes`: the device works on the layers that need no n-gram embedding
    /// rows, while the caller uploads those rows. Running the same lanes finishes the round. A
    /// target that reads no such rows starts when it runs.
    /// # Errors
    /// Rejects the lanes a run rejects and fails as uploads and launches do.
    pub(in crate::resident) fn begin(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotVerifyLane],
        (capacity, vocabulary): (usize, usize),
    ) -> Result<()> {
        self.begun = None;
        if self.lead.is_none() {
            return Ok(());
        }
        let per_lane = verify_lanes(lanes, &self.cursors, self.verify, capacity, vocabulary)?;
        self.launch_lead(device, &per_lane)?;
        self.begun = Some(per_lane);
        Ok(())
    }

    /// Launch the rest of a round that [`Self::begin`] started, without reading it.
    /// # Errors
    /// Returns the driver error when the launch cannot be enqueued.
    pub(in crate::resident) fn abandon(&mut self, device: &CudaDevice) -> Result<()> {
        if self.begun.take().is_none() {
            return Ok(());
        }
        self.opening
            .iter()
            .chain([&self.graph])
            .try_for_each(|graph| device.runtime().submit(graph))
    }

    /// Upload the round's inputs and launch the lead graph, when there is one.
    fn launch_lead(&mut self, device: &CudaDevice, per_lane: &[VerifyMetadata]) -> Result<()> {
        if self.pending.iter().any(|&count| count != 0) {
            return Err(Error::invalid("uncommitted slot verification"));
        }
        self.wait_commit(device)?;
        self.upload_metadata(device, per_lane)?;
        if let Some(replay) = self.recurrent.replay.as_mut() {
            replay.begin_round(device, self.verify)?;
        }
        self.lead
            .as_ref()
            .map_or(Ok(()), |lead| device.runtime().submit(lead))
    }

    /// Enqueue each lane's token, rotary position and state position, masking inactive lanes.
    fn upload_metadata(&mut self, device: &CudaDevice, per_lane: &[VerifyMetadata]) -> Result<()> {
        self.metadata_upload.clear();
        for entry in per_lane {
            let values = match *entry {
                Some((token, rope_pos, state_pos)) => [
                    i32::try_from(rope_pos).map_err(device_error)?,
                    i32::try_from(token).map_err(device_error)?,
                    i32::try_from(state_pos).map_err(device_error)?,
                    0,
                ],
                None => [0, 0, INACTIVE_LANE_STATE_POSITION, 0],
            };
            self.metadata_upload.extend_from_slice(&values);
        }
        self.metadata_staging
            .copy(device, &self.metadata_owner, &self.metadata_upload)?;
        Ok(())
    }

    /// Whether the graph captured a separate lead launch for overlapping n-gram uploads.
    pub(in crate::resident) const fn has_lead(&self) -> bool {
        self.lead.is_some()
    }

    /// Whether the graph captured device sampling over its logits.
    pub(in crate::resident) const fn samples_on_device(&self) -> bool {
        self.sample_readout.is_some()
    }

    /// Report the round and mark each slot's active lanes pending until its commit.
    fn finish_round(&mut self, lanes: &[SlotVerifyLane], per_lane: &[VerifyMetadata]) {
        if let Some(profile) = &self.profile
            && let Some(&(.., rope_pos, _)) = lanes.first()
        {
            profile.report("slot_verify", lanes.len(), rope_pos);
        }
        for (slot, group) in per_lane.chunks_exact(self.verify).enumerate() {
            self.pending[slot] = group.iter().flatten().count();
        }
    }

    /// Replay the verify graph and the sampling launch, then read the logits of only the active
    /// lanes the device left to the host.
    async fn sample_verify(
        &mut self,
        device: &CudaDevice,
        sources: &[Option<ReadbackSource>],
        (lanes, rows): (&[SlotVerifyLane], &[SampleRow]),
        per_lane: &[VerifyMetadata],
        needs_widen: bool,
    ) -> Result<BatchReadout> {
        let sample = self
            .sample_readout
            .as_mut()
            .ok_or_else(|| Error::invariant("slot verify sample readout"))?;
        let widen = (needs_widen || sources.iter().step_by(2).any(Option::is_some))
            .then_some(self.readout.as_ref())
            .flatten();
        let (read, words) = self
            .readbacks
            .run_with_tokens_async(device, &self.graph, widen, sources, sample.tail())
            .await?;
        // The replay advanced the slots: they await their commit even if reading the rest fails.
        self.finish_round(lanes, per_lane);
        let words = words
            .first()
            .ok_or_else(|| Error::invariant("slot verify sample results"))?;
        let mut decisions = self
            .sample_readout
            .as_ref()
            .ok_or_else(|| Error::invariant("slot verify sample readout"))?
            .decisions(rows, words, |lane| per_lane[lane].is_some())?;
        decisions.resize(per_lane.len(), LaneDecision::Fallback);
        let fallback: Vec<_> = per_lane
            .iter()
            .zip(&decisions)
            .enumerate()
            .map(|(lane, (entry, decision))| {
                (entry.is_some() && *decision == LaneDecision::Fallback).then_some(lane)
            })
            .collect();
        let vocabulary = self.logits.len() / per_lane.len();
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

    /// Commit `accepted` candidate lanes of `slot` (not counting the submitted token, which
    /// always commits): a partial chain restores the conv/delta snapshot taken after the
    /// last accepted lane; a full chain keeps the live state. The cursor advances past the
    /// submitted token plus the accepted candidates.
    /// # Errors
    /// Rejects unknown slots, out-of-range counts and CUDA restore failures.
    pub fn commit(&mut self, device: &CudaDevice, slot: usize, accepted: usize) -> Result<()> {
        self.commit_many(device, from_ref(&(slot, accepted)))
    }

    /// Apply independently accepted prefixes together, after validating the complete batch.
    /// # Errors
    /// Rejects unknown, duplicate or non-pending slots, invalid counts and CUDA failures.
    pub fn commit_many(&mut self, device: &CudaDevice, commits: &[(usize, usize)]) -> Result<()> {
        validate_commits(&self.pending, commits)?;
        if commits.is_empty() {
            return Ok(());
        }
        if let Some(replay) = self.recurrent.replay.as_mut() {
            for &(slot, accepted) in commits {
                replay.cursors.commit(slot, accepted + 1)?;
            }
        }
        // Wide or replaying pools capture no per-slot commit graphs: every commit runs batched.
        let batched = commits.len() > 1 || self.restore.is_empty();
        if let Some(batch) = self.batched_commit.as_mut().filter(|_| batched) {
            batch.submit(device, commits)?;
        } else {
            for &(slot, accepted) in commits {
                if let Some(restore) = self
                    .restore
                    .get(slot)
                    .and_then(|per_slot| per_slot.get(accepted))
                    .filter(|_| self.fused || accepted + 1 < self.verify)
                {
                    device.tile().submit(restore)?;
                }
            }
        }
        for &(slot, accepted) in commits {
            if accepted + 1 < self.verify
                && let Some(restore) = self
                    .checkpoint_restore
                    .get(slot)
                    .and_then(|per_slot| per_slot.get(accepted))
            {
                device.tile().submit(restore)?;
            }
        }
        for &(slot, accepted) in commits {
            self.cursors[slot] += 1 + accepted;
            self.pending[slot] = 0;
        }
        Ok(())
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(in crate::resident) const fn has_batched_commit(&self) -> bool {
        self.batched_commit.is_some()
    }

    /// Host-side state cursors of every slot.
    #[must_use]
    pub fn cursors(&self) -> &[usize] {
        &self.cursors
    }

    /// Adopt `source`'s cursors and pending counts for the slots both graphs cover; the
    /// pool keeps one timeline per slot across its graphs of different widths.
    pub(in crate::resident) fn sync_from(&mut self, source: &Self) {
        let slots = self.slots.min(source.slots);
        self.cursors[..slots].copy_from_slice(&source.cursors[..slots]);
        self.pending[..slots].copy_from_slice(&source.pending[..slots]);
        if let (Some(target), Some(origin)) = (
            self.recurrent.replay.as_mut(),
            source.recurrent.replay.as_ref(),
        ) {
            target.cursors.sync_from(&origin.cursors);
        }
    }

    /// Device hidden buffer and per-lane row width in `f32` elements.
    pub(in crate::resident) fn hidden_allocation(&self) -> (&Allocation<f32>, usize) {
        let total = self.slots * self.verify;
        (&self.hidden, self.hidden.len() / total)
    }

    /// Device draft features of every lane, valid after a replay; lane `slot * verify + i`
    /// holds the feature of the slot's `i`-th verified token.
    pub(crate) fn features(&self) -> Option<Allocation<f32>> {
        self.features.clone()
    }

    /// Order `device`'s stream after any pending auxiliary commit without stalling the host.
    /// # Errors
    /// Returns the driver error when the stream wait cannot be enqueued.
    pub(in crate::resident) fn wait_commit(&self, device: &CudaDevice) -> Result<()> {
        if let Some(batch) = &self.batched_commit {
            batch.wait_on(device)?;
        }
        Ok(())
    }

    /// Drain the auxiliary commit stream alone, when a caller is about to inspect or alias state
    /// without going through `device`'s main stream.
    /// # Errors
    /// Returns the driver error when the auxiliary stream cannot be synchronized.
    pub(in crate::resident) fn drain_commit(&self) -> Result<()> {
        if let Some(batch) = &self.batched_commit {
            batch.drain()?;
        }
        Ok(())
    }

    /// Drain the capture stream and auxiliary commit stream: the pool's teardown barrier.
    /// # Errors
    /// Returns the driver error when a stream cannot be synchronized.
    pub(in crate::resident) fn barrier(&self) -> Result<()> {
        self.drain_commit()?;
        self.graph.drain()
    }

    /// Forget a failed replay when the owning sequence releases its lease.
    pub fn discard(&mut self, slot: usize) {
        if let Some(pending) = self.pending.get_mut(slot) {
            *pending = 0;
        }
        if let Some(replay) = self.recurrent.replay.as_mut() {
            replay.cursors.reset(slot);
        }
    }

    /// Uncommitted lanes a slot holds after a replay.
    #[must_use]
    pub(in crate::resident) fn pending(&self, slot: usize) -> usize {
        self.pending.get(slot).copied().unwrap_or(0)
    }

    /// Seed a slot's cursor after binding a sequence's covered prefix into it.
    /// # Errors
    /// Rejects unknown slot indices.
    pub fn set_cursor(&mut self, slot: usize, position: usize) -> Result<()> {
        let cursor = self
            .cursors
            .get_mut(slot)
            .ok_or_else(|| Error::invalid("slot verify cursor"))?;
        *cursor = position;
        self.pending[slot] = 0;
        if let Some(replay) = self.recurrent.replay.as_mut() {
            replay.cursors.reset(slot);
        }
        Ok(())
    }

    /// Records `slot` holds beyond its recurrent checkpoint; nonzero means readers outside
    /// verification must [`Self::settle`] it first.
    pub(in crate::resident) fn replay_held(&self, slot: usize) -> usize {
        self.recurrent
            .replay
            .as_ref()
            .map_or(0, |replay| replay.cursors.held(slot))
    }

    /// Fold `slot`'s committed records (every slot's with `None`) into the recurrent
    /// checkpoints on `device`'s stream.
    /// # Errors
    /// Rejects a narrow graph holding records and launch failures.
    pub(in crate::resident) fn settle(
        &mut self,
        device: &CudaDevice,
        slot: Option<usize>,
    ) -> Result<()> {
        self.recurrent
            .replay
            .as_mut()
            .map_or(Ok(()), |replay| replay.settle(device, slot))
    }
}

type VerifyMetadata = Option<(u32, usize, usize)>;

/// Validate each active slot's state cursor before updating device metadata. Rotary
/// coordinates are independent of the state cursor for multimodal prompts.
pub(in crate::resident) fn verify_lanes(
    lanes: &[SlotVerifyLane],
    cursors: &[usize],
    verify: usize,
    capacity: usize,
    vocabulary: usize,
) -> Result<Vec<VerifyMetadata>> {
    let total = cursors.len() * verify;
    if lanes.is_empty() || lanes.len() > total {
        return Err(Error::invalid("slot verify lane count"));
    }
    let mut per_lane = vec![None; total];
    for &(slot, position, token, rope_pos, state_pos) in lanes {
        if slot >= cursors.len() || position >= verify {
            return Err(Error::invalid("slot verify lane"));
        }
        let lane = slot * verify + position;
        if per_lane[lane].is_some()
            || usize::try_from(token).map_err(device_error)? >= vocabulary
            || state_pos >= capacity
            || cursors[slot].checked_add(position) != Some(state_pos)
        {
            return Err(Error::invalid("slot verify token or position"));
        }
        per_lane[lane] = Some((token, rope_pos, state_pos));
    }
    for group in per_lane.chunks_exact(verify) {
        let prefix = group.iter().take_while(|entry| entry.is_some()).count();
        if group[prefix..].iter().any(Option::is_some) {
            return Err(Error::invalid("slot verify chain is not a prefix"));
        }
    }
    Ok(per_lane)
}
