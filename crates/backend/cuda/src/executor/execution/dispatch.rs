//! CUDA adapter over the platform `Ragged -> Slot -> Serial` wave-dispatch policy in
//! [`infer_executor`].
use super::super::{CudaExecutor, Sequence};
use crate::constants::KV_BLOCK_TOKENS;
use crate::resident::ragged_program::RaggedProgram;
use crate::resident::slot_batch::SlotPool;
use infer_executor::{
    BatchDispatch, RaggedLimits, RaggedSequenceState, SequenceDispatchFacts, SlotPoolDispatch,
    TaskDispatch, classify_dispatch_task, select_dispatch,
};
use infer_ir::ExecutionTask;

pub(super) const fn ragged_limits(program: &RaggedProgram) -> RaggedLimits {
    RaggedLimits {
        bucket: program.max_bucket(),
        segments: program.max_segments(),
        readouts: program.max_readouts(),
        kv_pages: program.max_kv_pages(),
    }
}

pub(super) fn slot_pool_dispatch(pool: &SlotPool) -> SlotPoolDispatch {
    SlotPoolDispatch::for_pool(
        pool.free_slots(),
        pool.verify().is_some() || pool.has_self_draft(),
    )
}

fn sequence_facts(state: &Sequence, pool: Option<&SlotPool>) -> SequenceDispatchFacts {
    let ragged_state = if state.poisoned {
        RaggedSequenceState::Poisoned
    } else if state.speculation.is_some() || state.draft.is_some() {
        RaggedSequenceState::Speculative
    } else if state.holds_media() {
        RaggedSequenceState::MediaHeld
    } else {
        RaggedSequenceState::Eligible
    };
    SequenceDispatchFacts {
        cursor: state.record.tokens.len(),
        capacity: state.record.capacity,
        readout: state.record.readout,
        slot_lease: state
            .slot
            .as_ref()
            .map(|lease| (lease.slot, lease.position, lease.batched)),
        home: state.home,
        slot_admitted: pool.is_none_or(|pool| pool.admits(state.record.capacity)),
        ragged_state,
    }
}

impl CudaExecutor {
    pub(super) fn classify_dispatch_tasks(
        &self,
        tasks: &[ExecutionTask],
    ) -> (Vec<TaskDispatch>, Vec<bool>) {
        let ragged_max_bucket = self.ragged.as_ref().map(RaggedProgram::max_bucket);
        let pool = self.slots.as_ref();
        let mut dispatch_tasks = Vec::with_capacity(tasks.len());
        let mut slot_eligible = Vec::with_capacity(tasks.len());
        for (index, task) in tasks.iter().enumerate() {
            let state = self
                .states
                .get(&task.state)
                .map(|sequence| sequence_facts(sequence, pool));
            let (entry, eligible) =
                classify_dispatch_task(index, task, state, ragged_max_bucket, KV_BLOCK_TOKENS);
            dispatch_tasks.push(entry);
            slot_eligible.push(eligible);
        }
        (dispatch_tasks, slot_eligible)
    }

    pub(super) fn next_dispatch<T>(
        &self,
        tasks: &[TaskDispatch],
        slot_eligible: &[bool],
        outputs: &[Option<T>],
    ) -> Option<BatchDispatch> {
        let ragged = self.ragged.as_ref().map(ragged_limits);
        let slots = self.slots.as_ref().map(slot_pool_dispatch);
        select_dispatch(tasks, slot_eligible, outputs, ragged, slots)
    }
}

#[cfg(test)]
mod tests;
