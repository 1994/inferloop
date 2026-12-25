//! The draft beside the slot pool. A pooled speculative step asks it for candidate chains,
//! verifies them on the target, then lets it settle what the target accepted; the step itself
//! does not know which draft is loaded.
use super::Sequence;
use super::drafting::{self, CatchUp};
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::{
    device::CudaDevice,
    loading::LoadedModel,
    resident::{
        ProgramWeights,
        block_draft::{
            BlockRequest, Cursor, DraftWeights, Engine, HostRingSnapshot, RingSnapshot,
            VerifiedRows,
        },
        planning::draft_quote::DraftQuote,
        self_draft::SelfDraftWeights,
        slot_batch::SlotPool,
    },
};
use infer_core::{Error, Fault, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, TaskOutput};
use infer_models::QuantizedPackage;
use infer_speculation::{DraftPooling, ProposalGate, SharedProposal, settle_shared};
use std::collections::BTreeMap;
use std::mem::take;
use std::sync::Arc;

/// Block-draft ring cursor owned by one speculating sequence.
pub(super) type DraftCursor = Cursor;
/// Device snapshot of one block-draft ring.
pub(super) type DraftRingSnapshot = RingSnapshot;
/// Host-resident snapshot of one block-draft ring.
pub(super) type HostDraftRingSnapshot = HostRingSnapshot;
/// Committed target feature run ingested by a block-draft model.
pub(super) type DraftVerifiedRows = VerifiedRows;
/// Resident block-draft engine handle kept behind [`Drafter`].
pub(super) type DraftModelEngine = Engine;

/// Resident block-draft weights kept opaque outside the draft entry point.
pub struct LoadedBlockDraft(Arc<DraftWeights>);

impl LoadedBlockDraft {
    /// Upload and bind the attached block draft against `weights`, returning `None` if absent.
    ///
    /// # Errors
    /// Propagates weight upload or draft validation errors.
    pub fn load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        weights: &ProgramWeights,
    ) -> Result<Option<Self>> {
        if package.block_draft_width().is_none() {
            return Ok(None);
        }
        let draft = DraftWeights::load(device, package, weights)?;
        Ok(Some(Self(Arc::new(draft))))
    }

    #[must_use]
    pub fn quote(&self) -> Arc<dyn DraftQuote> {
        Arc::clone(&self.0) as Arc<dyn DraftQuote>
    }

    #[must_use]
    pub fn depth(&self) -> usize {
        self.0.geometry.block - 1
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.0.bytes()
    }

    /// The same draft reading the target's token embedding from `embedding`.
    #[must_use]
    pub fn with_embedding(&self, embedding: Allocation<bf16>) -> Self {
        let mut weights = DraftWeights::clone(&self.0);
        weights.embedding = embedding;
        Self(Arc::new(weights))
    }

    const fn weights(&self) -> &Arc<DraftWeights> {
        &self.0
    }
}

/// Resident two-pass self-draft weights (adapter overlay + learned tree scorer).
pub struct LoadedSelfDraft(Arc<SelfDraftWeights>);

impl LoadedSelfDraft {
    /// Upload and bind the attached self-draft package, returning `None` if absent.
    ///
    /// # Errors
    /// Propagates adapter, tree scorer, or CUDA upload errors.
    pub fn load(device: &CudaDevice, package: &mut QuantizedPackage) -> Result<Option<Self>> {
        let Some(weights) = SelfDraftWeights::load(device, package)? else {
            return Ok(None);
        };
        Ok(Some(Self(Arc::new(weights))))
    }

    #[must_use]
    pub fn quote(&self) -> Arc<dyn DraftQuote> {
        Arc::clone(&self.0) as Arc<dyn DraftQuote>
    }

    #[must_use]
    pub fn tree_budget(&self) -> usize {
        self.0.tree_budget
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.0.bytes()
    }

    pub(crate) const fn weights(&self) -> &Arc<SelfDraftWeights> {
        &self.0
    }
}

/// Lifecycle and coordination policy for one loaded draft strategy.
pub(super) trait DraftStrategy: Send {
    const POOLING: DraftPooling;
    const WANTS_POOL: bool = false;
    fn idle(&self) -> bool {
        true
    }
    fn attach(
        &mut self,
        device: &CudaDevice,
        target: &SlotPool,
        head: Option<SlotPool>,
    ) -> Result<()>;
    fn detach(&mut self);
    fn settles_after_verify(&self) -> bool {
        false
    }
    fn settle(
        &mut self,
        target: &SlotPool,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
        verified: &Verified<'_>,
    ) -> Result<()>;
}

/// No speculative draft attached.
pub(super) struct NoDraftStrategy;

impl DraftStrategy for NoDraftStrategy {
    const POOLING: DraftPooling = DraftPooling::Separate;

    fn attach(&mut self, _: &CudaDevice, _: &SlotPool, _: Option<SlotPool>) -> Result<()> {
        Ok(())
    }

    fn detach(&mut self) {}

    fn settle(
        &mut self,
        _: &SlotPool,
        _: &mut BTreeMap<StateId, Sequence>,
        _: &CudaDevice,
        _: &Verified<'_>,
    ) -> Result<()> {
        Ok(())
    }
}

/// Multi-token prediction head strategy backed by a side [`SlotPool`].
pub(super) struct MtpHeadStrategy {
    pool: Option<Box<SlotPool>>,
    /// Accepted tokens the heads take in once the running step has ended.
    catch_up: CatchUp,
}

impl MtpHeadStrategy {
    fn new() -> Self {
        Self {
            pool: None,
            catch_up: CatchUp::default(),
        }
    }
}

impl DraftStrategy for MtpHeadStrategy {
    const POOLING: DraftPooling = DraftPooling::Separate;
    const WANTS_POOL: bool = true;

    fn idle(&self) -> bool {
        self.pool
            .as_deref()
            .is_none_or(|pool| pool.free_slots() == pool.width())
    }

    fn attach(&mut self, _: &CudaDevice, _: &SlotPool, head: Option<SlotPool>) -> Result<()> {
        self.pool = head.map(Box::new);
        Ok(())
    }

    fn detach(&mut self) {
        drop(self.pool.take());
        self.catch_up.clear();
    }

    fn settles_after_verify(&self) -> bool {
        true
    }

    fn settle(
        &mut self,
        _: &SlotPool,
        _: &mut BTreeMap<StateId, Sequence>,
        _: &CudaDevice,
        verified: &Verified<'_>,
    ) -> Result<()> {
        if self.pool.is_some() && verified.settles_after {
            self.catch_up.record(verified)?;
        }
        Ok(())
    }
}

/// Separate block-draft model strategy (block-draft) backed by resident [`Engine`].
pub(super) struct BlockDraftStrategy {
    engine: Box<Engine>,
    /// Blocks the sequences of the running step ask for next, drafted once it has ended.
    next: Vec<BlockRequest>,
}

impl BlockDraftStrategy {
    fn new(engine: Engine) -> Self {
        Self {
            engine: Box::new(engine),
            next: Vec::new(),
        }
    }
}

impl DraftStrategy for BlockDraftStrategy {
    const POOLING: DraftPooling = DraftPooling::Pooled;

    fn attach(
        &mut self,
        device: &CudaDevice,
        target: &SlotPool,
        _: Option<SlotPool>,
    ) -> Result<()> {
        target
            .verify_features()
            .ok_or_else(|| Error::invariant("pooled verification carries no draft features"))
            .and_then(|graphs| self.engine.attach_pool(device, &graphs))?;
        tracing::info!(
            target: "infer::executor",
            width = target.width(),
            "pooled draft proposal captured"
        );
        Ok(())
    }

    fn detach(&mut self) {
        self.engine.detach_pool();
    }

    fn settle(
        &mut self,
        target: &SlotPool,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
        verified: &Verified<'_>,
    ) -> Result<()> {
        if !self.engine.attached() || verified.features.is_empty() {
            return Ok(());
        }
        self.engine
            .ingest_verified(device, verified.features, target.verified_slots())?;
        if verified.proposed {
            self.next = next_blocks(states, verified)?;
        }
        Ok(())
    }
}

/// Two-pass self-draft strategy sharing the target [`SlotPool`].
pub(super) struct SelfDraftStrategy;

impl DraftStrategy for SelfDraftStrategy {
    const POOLING: DraftPooling = DraftPooling::Pooled;

    fn attach(&mut self, _: &CudaDevice, _: &SlotPool, _: Option<SlotPool>) -> Result<()> {
        Ok(())
    }

    fn detach(&mut self) {}

    fn settle(
        &mut self,
        _: &SlotPool,
        _: &mut BTreeMap<StateId, Sequence>,
        _: &CudaDevice,
        _: &Verified<'_>,
    ) -> Result<()> {
        Ok(())
    }
}

/// The loaded draft, exclusive at load: no draft, a head over the target's own layers, a
/// separate draft model, or a two-pass self-draft adapter.
pub(super) enum Drafter {
    None,
    /// Multi-token-prediction layers of the target.
    Head(MtpHeadStrategy),
    /// A separate block-draft model (block-draft).
    Model(BlockDraftStrategy),
    /// A two-pass self-draft adapter sharing the target pool.
    SelfDraft(SelfDraftStrategy),
}

/// What one pooled verify step leaves for the draft to settle.
pub(super) struct Verified<'a> {
    pub(super) tasks: &'a [ExecutionTask],
    /// Task index and slot of each sequence in the step.
    pub(super) participants: &'a [(usize, usize)],
    pub(super) outputs: &'a [Option<TaskOutput>],
    /// Target rows of the step: hidden state and logits per verify lane.
    pub(super) rows: &'a [(Vec<f32>, Vec<f32>)],
    /// Verify lanes per slot.
    pub(super) width: usize,
    /// Committed feature runs a draft model reads as context.
    pub(super) features: &'a [VerifiedRows],
    /// The proposal deferred its timeline rebuild to this point.
    pub(super) settles_after: bool,
    /// Whether any chain of the step held drafted tokens.
    pub(super) proposed: bool,
}

/// Candidate chains for one pooled verify step: each starts with the submitted token.
pub(super) struct Proposal {
    pub(super) chains: Vec<Vec<u32>>,
    /// The draft rebuilds its timelines once after verification instead of per sequence.
    pub(super) settles_after: bool,
}

impl Drafter {
    pub(super) fn new(head_depth: usize, model: Option<Engine>) -> Self {
        match model {
            Some(engine) => Self::Model(BlockDraftStrategy::new(engine)),
            None if head_depth > 0 => Self::Head(MtpHeadStrategy::new()),
            None => Self::None,
        }
    }

    /// Fund and construct the model's draft strategy from the remaining device state budget.
    /// # Errors
    /// Rejects a draft engine whose ring allocations do not fit in `state_budget`, or driver
    /// initialization failures.
    pub(super) fn from_loaded(
        loaded: &LoadedModel,
        maximum_states: usize,
        state_budget: u64,
    ) -> Result<(Self, u64)> {
        if loaded.self_draft().is_some() {
            return Ok((Self::SelfDraft(SelfDraftStrategy), state_budget));
        }
        let (engine, remaining) = match loaded.block_draft() {
            Some(block_draft) => {
                let weights = block_draft.weights();
                let rings = maximum_states;
                let bytes = weights.fixed_bytes(rings)?;
                if bytes >= state_budget {
                    return Err(Error::from_fault(Fault::DeviceMemoryShort {
                        what: format!(
                            "the pooled draft engine (rings for {rings} resident sequences)"
                        ),
                        needed: bytes,
                        available: state_budget,
                    }));
                }
                let engine = Engine::new(loaded.device(), Arc::clone(weights), rings)?;
                tracing::info!(
                    target: "infer::executor",
                    rings,
                    engine_bytes = bytes,
                    "pooled draft engine ready"
                );
                (Some(engine), state_budget - bytes)
            }
            None => (None, state_budget),
        };
        Ok((Self::new(loaded.mtp_depth(), engine), remaining))
    }

    /// Lease one block-draft ring cursor when a draft model is loaded and has a free ring.
    pub(super) fn acquire_cursor(&mut self) -> Option<DraftCursor> {
        self.model().and_then(Engine::acquire)
    }

    /// How the draft `loaded` carries runs beside the slot pool, before its engine exists.
    pub(super) const fn pooling_of(loaded: &LoadedModel) -> DraftPooling {
        if loaded.block_draft().is_some() {
            BlockDraftStrategy::POOLING
        } else if loaded.mtp_depth() > 0 {
            MtpHeadStrategy::POOLING
        } else {
            NoDraftStrategy::POOLING
        }
    }

    /// How this draft runs beside the slot pool; the pool policy that differs by draft
    /// follows from it.
    pub(super) const fn pooling(&self) -> DraftPooling {
        match self {
            Self::Model(_) => BlockDraftStrategy::POOLING,
            Self::SelfDraft(_) => SelfDraftStrategy::POOLING,
            Self::Head(_) => MtpHeadStrategy::POOLING,
            Self::None => NoDraftStrategy::POOLING,
        }
    }

    /// Whether this draft takes a slot pool of its own beside the target's.
    pub(super) const fn wants_pool(&self) -> bool {
        match self {
            Self::Head(_) => MtpHeadStrategy::WANTS_POOL,
            Self::Model(_) => BlockDraftStrategy::WANTS_POOL,
            Self::SelfDraft(_) => SelfDraftStrategy::WANTS_POOL,
            Self::None => NoDraftStrategy::WANTS_POOL,
        }
    }

    /// The draft's own slot pool, which homes and prefix snapshots bind beside the target's.
    pub(super) fn pool(&self) -> Option<&SlotPool> {
        match self {
            Self::Head(strategy) => strategy.pool.as_deref(),
            Self::None | Self::Model(_) | Self::SelfDraft(_) => None,
        }
    }

    pub(super) fn pool_mut(&mut self) -> Option<&mut SlotPool> {
        match self {
            Self::Head(strategy) => strategy.pool.as_deref_mut(),
            Self::None | Self::Model(_) | Self::SelfDraft(_) => None,
        }
    }

    /// Lease the draft slot the pages for `tokens` positions beside its target slot, replacing
    /// what it owned. True without a draft pool.
    /// # Errors
    /// As [`SlotPool::assign`].
    pub(super) fn assign_pages(
        &mut self,
        slot: usize,
        tokens: usize,
        device: &CudaDevice,
    ) -> Result<bool> {
        self.pool_mut()
            .map_or(Ok(true), |pool| pool.assign(slot, tokens, device))
    }

    /// Grow the draft slot's pages to `tokens` positions beside its target slot. True without
    /// a draft pool.
    /// # Errors
    /// As [`SlotPool::grow`].
    pub(super) fn grow_pages(
        &mut self,
        slot: usize,
        tokens: usize,
        device: &CudaDevice,
    ) -> Result<bool> {
        self.pool_mut()
            .map_or(Ok(true), |pool| pool.grow(slot, tokens, device))
    }

    /// Return the draft slot's pages when its target slot is released or reset.
    pub(super) fn release_pages(&mut self, slot: usize) {
        if let Some(pool) = self.pool_mut()
            && let Err(error) = pool.shed_pages(slot)
        {
            tracing::error!(target: "infer::executor", %error, slot, "draft slot pages not released");
        }
    }

    /// The draft model, which the serial path primes and which leases sequence rings.
    pub(super) fn model(&mut self) -> Option<&mut Engine> {
        match self {
            Self::Model(strategy) => Some(&mut strategy.engine),
            Self::None | Self::Head(_) | Self::SelfDraft(_) => None,
        }
    }

    /// Read-only access to the draft model for prefix snapshot export and restoration.
    pub(super) fn model_ref(&self) -> Option<&Engine> {
        match self {
            Self::Model(strategy) => Some(&strategy.engine),
            Self::None | Self::Head(_) | Self::SelfDraft(_) => None,
        }
    }

    /// Draft pool handle or draft model handle for prefix restoration.
    pub(super) fn prefix_handles(&mut self) -> (Option<&mut SlotPool>, Option<&mut Engine>) {
        match self {
            Self::Head(strategy) => (strategy.pool.as_deref_mut(), None),
            Self::Model(strategy) => (None, Some(&mut *strategy.engine)),
            Self::None | Self::SelfDraft(_) => (None, None),
        }
    }

    /// Run the draft work that follows the step that just ended: a head takes in the accepted
    /// tokens, a block draft starts the next proposal. The caller has marked the end of that
    /// step on the device already, so its results do not wait for this work. A step that failed
    /// is followed by nothing.
    /// # Errors
    /// Reports CUDA failures.
    pub(super) fn follow(
        &mut self,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
        succeeded: bool,
    ) -> Result<()> {
        match self {
            Self::Head(strategy) => match strategy.pool.as_deref_mut() {
                Some(pool) if succeeded => strategy.catch_up.run(pool, states, device),
                _ => {
                    strategy.catch_up.clear();
                    Ok(())
                }
            },
            Self::Model(strategy) => {
                let next = take(&mut strategy.next);
                if succeeded {
                    strategy.engine.propose_ahead(device, next)
                } else {
                    Ok(())
                }
            }
            Self::None | Self::SelfDraft(_) => Ok(()),
        }
    }

    /// No sequence holds any of the draft's pooled storage.
    pub(super) fn idle(&self) -> bool {
        match self {
            Self::None => NoDraftStrategy.idle(),
            Self::Head(strategy) => strategy.idle(),
            Self::Model(strategy) => strategy.idle(),
            Self::SelfDraft(strategy) => strategy.idle(),
        }
    }

    /// Bind the draft to a newly captured target pool.
    pub(super) fn attach(
        &mut self,
        device: &CudaDevice,
        target: &SlotPool,
        head: Option<SlotPool>,
    ) -> Result<()> {
        match self {
            Self::None => NoDraftStrategy.attach(device, target, head),
            Self::Head(strategy) => strategy.attach(device, target, head),
            Self::Model(strategy) => strategy.attach(device, target, head),
            Self::SelfDraft(strategy) => strategy.attach(device, target, head),
        }
    }

    /// Whether the pooled capture holds everything this draft needs.
    pub(super) const fn attached(&self) -> bool {
        match self {
            Self::Head(strategy) => strategy.pool.is_some(),
            Self::None | Self::Model(_) | Self::SelfDraft(_) => true,
        }
    }

    /// Drop the draft's pooled storage before the target pool goes.
    pub(super) fn detach(&mut self) {
        match self {
            Self::None => NoDraftStrategy.detach(),
            Self::Head(strategy) => strategy.detach(),
            Self::Model(strategy) => strategy.detach(),
            Self::SelfDraft(strategy) => strategy.detach(),
        }
    }

    /// Propose one chain per participant, or `None` when this step drafts per sequence.
    pub(super) async fn propose(
        &mut self,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
        tasks: &[ExecutionTask],
        participants: &[(usize, usize)],
        width: usize,
    ) -> Result<Option<Proposal>> {
        let (chains, settles_after) = match self {
            Self::Model(strategy) if strategy.engine.attached() => (
                Some(
                    model_chains(
                        &mut strategy.engine,
                        states,
                        device,
                        tasks,
                        participants,
                        width,
                    )
                    .await?,
                ),
                strategy.settles_after_verify(),
            ),
            Self::Head(strategy) => (
                match strategy.pool.as_deref_mut() {
                    Some(pool) => {
                        drafting::propose(pool, states, device, tasks, participants, width).await?
                    }
                    None => None,
                },
                strategy.settles_after_verify(),
            ),
            Self::None | Self::Model(_) | Self::SelfDraft(_) => (None, false),
        };
        Ok(chains.map(|chains| Proposal {
            chains,
            settles_after,
        }))
    }

    /// After the target committed a verify step: settle draft state.
    pub(super) fn settle(
        &mut self,
        target: &SlotPool,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
        verified: &Verified<'_>,
    ) -> Result<()> {
        match self {
            Self::None => NoDraftStrategy.settle(target, states, device, verified),
            Self::Head(strategy) => strategy.settle(target, states, device, verified),
            Self::Model(strategy) => strategy.settle(target, states, device, verified),
            Self::SelfDraft(strategy) => strategy.settle(target, states, device, verified),
        }
    }
}

/// The blocks the sequences of a verified step ask for if each of them continues.
fn next_blocks(
    states: &BTreeMap<StateId, Sequence>,
    verified: &Verified<'_>,
) -> Result<Vec<BlockRequest>> {
    let mut requests = Vec::with_capacity(verified.participants.len());
    for &(index, slot) in verified.participants {
        let task = &verified.tasks[index];
        let state = states
            .get(&task.state)
            .ok_or_else(|| Error::invariant("pooled draft state"))?;
        let next = verified.outputs[index]
            .as_ref()
            .and_then(|output| output.output.next_token);
        let (Some(token), Some(draft)) = (next, &state.draft) else {
            continue;
        };
        let position = state.history.len();
        let candidates = ProposalGate {
            depth: usize::MAX,
            lanes: verified.width,
            position,
            capacity: state.capacity,
            aligned: !draft.stale && draft.cursor.context == position,
        }
        .candidates(task.sampling.as_ref());
        if candidates > 0 {
            requests.push((slot, draft.cursor.ring, token, position));
        }
    }
    Ok(requests)
}

/// One draft-model block per eligible participant: the submitted token followed by the draft's
/// proposals, cut to the sequence's remaining capacity. Other participants verify their
/// submitted token alone.
async fn model_chains(
    engine: &mut Engine,
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    width: usize,
) -> Result<Vec<Vec<u32>>> {
    let mut chains = Vec::with_capacity(participants.len());
    let mut rows = Vec::with_capacity(participants.len());
    let mut proposals = Vec::with_capacity(participants.len());
    for (row, &(index, slot)) in participants.iter().enumerate() {
        let task = &tasks[index];
        let ExecutionInput::Decode { token, position } = task.tokens else {
            return Err(Error::invariant("pooled draft decode task"));
        };
        let state = states
            .get_mut(&task.state)
            .ok_or_else(|| Error::invariant("pooled draft state"))?;
        chains.push(vec![token]);
        let capacity = state.capacity;
        let Some(draft) = state.draft.as_mut() else {
            continue;
        };
        draft.timeline.anchor(position);
        // Parallel fixed-graph drafting generates all `width - 1` candidates in one pass and
        // replays the same fixed-width verify graph, so scaling depth down with batch size would
        // discard free candidates without reducing graph work (unlike serial MTP drafting).
        let paused = !draft.adaptive.should_propose();
        let candidates = ProposalGate {
            depth: usize::MAX,
            lanes: width,
            position,
            capacity,
            aligned: !draft.stale && draft.cursor.context == position,
        }
        .candidates(task.sampling.as_ref());
        rows.push((row, (slot, draft.cursor.ring, token, position)));
        proposals.push(SharedProposal { candidates, paused });
    }
    settle_shared(&mut proposals);
    let mut requests = Vec::with_capacity(participants.len());
    let mut lengths = Vec::with_capacity(participants.len());
    for ((row, request), proposal) in rows.into_iter().zip(proposals) {
        if proposal.candidates > 0 {
            requests.push(request);
            lengths.push((row, proposal.candidates));
        }
    }
    if requests.is_empty() {
        return Ok(chains);
    }
    let proposals = engine.propose(device, &requests).await?;
    for ((row, count), proposal) in lengths.into_iter().zip(proposals) {
        chains[row].extend_from_slice(&proposal[..count.min(proposal.len())]);
    }
    Ok(chains)
}
