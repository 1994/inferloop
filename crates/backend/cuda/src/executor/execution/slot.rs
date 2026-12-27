//! Pooled slot decode execution, slot leasing, and segment batching.
use super::super::drafter::Drafter;
use super::super::profiling::{self, ExecutionPhase};
use super::super::{CudaExecutor, ModelOutput, Sequence, SlotLease, sample_rows};
use super::snapshot::PendingSnapshot;
use super::speculation::{slot_speculate, slot_speculate_tree};
use crate::device::CudaDevice;
use crate::loading::LoadedModel;
use crate::resident::slot_batch::SlotPool;
use crate::resident::{HiddenReadout, LaneReadout};
use infer_core::{Error, ErrorCode, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, IdleCause, OutputReadout, TaskOutput};
use infer_speculation::StepTimingCalibrator;
use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Instant;

/// The consecutive pooled decodes starting at `start` that still lack an output. A mixed step may
/// have completed tasks in the middle of a run, and running one twice would move its cursor twice.
pub(in crate::executor) fn pending_run<T>(
    start: usize,
    eligible: &[bool],
    outputs: &[Option<T>],
) -> Range<usize> {
    let length = eligible[start..]
        .iter()
        .zip(&outputs[start..])
        .take_while(|(eligible, output)| **eligible && output.is_none())
        .count();
    start..start + length
}

/// Positions a task writes through its slot: a decode step's verify lanes, or a prompt
/// chunk's end, within the sequence's capacity.
pub(super) fn reach(task: &ExecutionTask, lanes: usize, capacity: usize) -> usize {
    match task.tokens {
        ExecutionInput::Decode { position, .. } => position.saturating_add(lanes),
        _ => task.tokens.len(),
    }
    .min(capacity)
}

/// The engine schedules a step only when its pages are free, so a slot that cannot grow means
/// the reported growth and the ledger disagree.
pub(in crate::executor) fn pages_exhausted() -> Error {
    Error::new(ErrorCode::Capacity, "slot KV pages exhausted")
}

/// Lease free slots, with their target and draft pages, to the `unbound` tasks while the pool
/// has room beside its `bound` sequences, stopping at the first whose pages are not free.
fn lease_slots(
    (pool, drafter): (&mut SlotPool, &mut Drafter),
    (states, tasks, unbound): (&BTreeMap<StateId, Sequence>, &[ExecutionTask], &[usize]),
    (bound, lanes, device): (usize, usize, &CudaDevice),
) -> Result<Vec<(usize, usize)>> {
    let mut newly = Vec::new();
    for &index in unbound {
        if bound + newly.len() >= pool.width() {
            break;
        }
        let Some(slot) = pool.take_free() else {
            break;
        };
        let cap = if pool.has_self_draft() {
            pool.capacity()
        } else {
            states[&tasks[index].state].record.capacity
        };
        let tokens = reach(&tasks[index], lanes, cap);
        let assigned = pool
            .assign(slot, tokens, device)
            .and_then(|assigned| Ok(assigned && drafter.assign_pages(slot, tokens, device)?));
        match assigned {
            Ok(true) => newly.push((index, slot)),
            Ok(false) => {
                pool.release(slot);
                drafter.release_pages(slot);
                break;
            }
            Err(error) => {
                pool.release(slot);
                drafter.release_pages(slot);
                return Err(error);
            }
        }
    }
    Ok(newly)
}

type SlotPartition = (Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<usize>);

fn partition_segment(
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    segment: Range<usize>,
) -> Result<SlotPartition> {
    let mut participants = Vec::new();
    let mut homed = Vec::new();
    let mut unbound = Vec::new();
    for index in segment {
        let state = states
            .get(&tasks[index].state)
            .ok_or_else(|| Error::invariant("validated CUDA state"))?;
        match (&state.slot, state.home) {
            (Some(lease), _) => participants.push((index, lease.slot)),
            (None, Some(slot)) => homed.push((index, slot)),
            (None, None) => unbound.push(index),
        }
    }
    Ok((participants, homed, unbound))
}

fn can_self_draft(
    pool: &SlotPool,
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
) -> bool {
    let Some(budget) = pool.self_draft_budget() else {
        return false;
    };
    participants.iter().all(|&(i, _)| tasks[i].plain_greedy)
        && participants.iter().all(|&(i, _)| {
            states.get(&tasks[i].state).is_some_and(|s| {
                s.record.tokens.len() < s.record.capacity
                    && s.record.tokens.len() + budget <= pool.capacity()
            })
        })
}

fn bind_new_slots(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    newly: &[(usize, usize)],
    device: &CudaDevice,
) -> Result<()> {
    for &(index, slot) in newly {
        let state = states
            .get_mut(&tasks[index].state)
            .ok_or_else(|| Error::invariant("validated CUDA state"))?;
        let rows = state.record.tokens.len();
        pool.bind(
            slot,
            state.program.states(),
            state.program.fp8_states(),
            rows,
            device,
        )?;
        state.program.retire_verification();
        // Only a serial-priced admission charged for private verification storage; crediting
        // a pooled price with released bytes it never included would underflow the account.
        let credit = if state.verification_priced {
            state.program.released_verification_bytes()
        } else {
            0
        };
        state.budget = state
            .budget
            .checked_sub(credit)
            .ok_or_else(|| Error::invariant("private verification admission credit"))?;
        state.slot = Some(SlotLease {
            slot,
            position: rows,
            batched: true,
        });
    }
    Ok(())
}

/// Bind newly assigned sequences into their slots, replay one decode step for every
/// participant and commit each lane's token, logits and cursor in task order.
async fn slot_replay(
    (pool, drafter, timings): (&mut SlotPool, &mut Drafter, &mut StepTimingCalibrator),
    states: &mut BTreeMap<StateId, Sequence>,
    loaded: &LoadedModel,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    newly: &[(usize, usize)],
    outputs: &mut [Option<TaskOutput>],
) -> Result<()> {
    let device = loaded.device();
    profiling::idle_cause(IdleCause::InputPreparation, || {
        bind_new_slots(pool, states, tasks, newly, device)
    })?;
    if let Some(width) = pool.verify() {
        return slot_speculate(
            (pool, drafter, timings),
            states,
            loaded,
            tasks,
            participants,
            outputs,
            width,
        )
        .await;
    }
    if can_self_draft(pool, states, tasks, participants) {
        return slot_speculate_tree(pool, states, loaded, tasks, participants, outputs).await;
    }
    let step_start = Instant::now();
    let (lanes, plain_greedy, draws) = profiling::idle_cause(IdleCause::InputPreparation, || {
        let mut lanes = Vec::with_capacity(participants.len());
        for &(index, slot) in participants {
            let state = states
                .get(&tasks[index].state)
                .ok_or_else(|| Error::invariant("validated CUDA state"))?;
            let &ExecutionInput::Decode { token, .. } = &tasks[index].tokens else {
                return Err(Error::invariant("slot decode task"));
            };
            let position = state.record.tokens.len();
            // Media prompts use an independent rotary coordinate after their visual span.
            lanes.push((slot, token, state.rotary_at(position), position));
        }
        let plain_greedy = participants
            .iter()
            .all(|&(index, _)| tasks[index].plain_greedy);
        let draws = if plain_greedy || !pool.decode_samples_on_device() {
            None
        } else {
            sample_rows::decode(tasks, participants)?
        };
        Ok((lanes, plain_greedy, draws))
    })?;
    let lane_readout = match &draws {
        _ if plain_greedy => LaneReadout::PlainGreedy,
        Some(draws) => LaneReadout::Sample(draws),
        None => LaneReadout::Host,
    };
    let readout = profiling::phase_async(
        ExecutionPhase::SlotDecode,
        pool.run_lanes_readout_async(device, &lanes, lane_readout, HiddenReadout::None),
    )
    .await?;
    profiling::idle_cause(IdleCause::Completion, || -> Result<()> {
        for (row, ((_, logits), &(index, _))) in
            readout.rows.into_iter().zip(participants).enumerate()
        {
            let next_token = sample_rows::device_token(
                readout.decisions.as_deref(),
                readout.tokens.as_deref(),
                row,
            )?;
            let state = states
                .get_mut(&tasks[index].state)
                .ok_or_else(|| Error::invariant("validated CUDA state"))?;
            tasks[index].tokens.commit(&mut state.record.tokens)?;
            if let Some(lease) = &mut state.slot {
                lease.position += 1;
            }
            outputs[index] = Some(TaskOutput {
                request: tasks[index].request,
                output: ModelOutput {
                    next_token,
                    logits,
                    hidden: Vec::new(),
                    tokens: Vec::new(),
                    audio_pcm24k: Vec::new(),
                },
            });
        }
        Ok(())
    })?;
    if participants.len() == 1 {
        let elapsed_us = u64::try_from(step_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        timings.record_plain(elapsed_us);
    }
    Ok(())
}

impl CudaExecutor {
    /// A task rides the slot graph when it is a decode at the sequence cursor, the
    /// sequence reads logits only, and it either already leases a
    /// slot or its KV fits the slot capacity. Sampling is irrelevant: the batched path
    /// leaves token decisions to the engine, exactly like a non-speculative serial step.
    pub(in crate::executor) fn decode_eligible(&self, task: &ExecutionTask) -> bool {
        let Some(state) = self.states.get(&task.state) else {
            return false;
        };
        if !matches!(task.tokens, ExecutionInput::Decode { position, .. } if position == state.record.tokens.len())
            || state.record.readout != OutputReadout::Logits
        {
            return false;
        }
        state.slot.as_ref().map_or_else(
            || {
                self.slots
                    .as_ref()
                    .is_none_or(|pool| pool.admits(state.record.capacity))
            },
            |lease| lease.batched && lease.position == state.record.tokens.len(),
        )
    }

    /// One consecutive run of eligible decode tasks: batched through the slot pool when
    /// one exists, serial otherwise.
    pub(super) async fn run_segment(
        &mut self,
        tasks: &[ExecutionTask],
        segment: Range<usize>,
        outputs: &mut [Option<TaskOutput>],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<()> {
        if self.slots.is_none() {
            for index in segment {
                self.run_serial(tasks, index, outputs, snapshots).await?;
            }
            return Ok(());
        }
        let batched = self
            .execute_slot_segment(tasks, segment.clone(), outputs)
            .await?;
        for index in segment {
            if !batched.contains(&index) {
                self.run_serial(tasks, index, outputs, snapshots).await?;
            }
        }
        Ok(())
    }

    /// Assign slots to one eligible segment, replay it and commit the results.
    /// Returns the batched task indices; unassigned tasks are left for the serial path.
    /// Bound sequences always batch (their state lives in the slot), while unbound ones
    /// only bind when at least two lanes share a plain decode replay. An existing
    /// verification pool can accept one lane without recreating private checkpoints.
    async fn execute_slot_segment(
        &mut self,
        tasks: &[ExecutionTask],
        segment: Range<usize>,
        outputs: &mut [Option<TaskOutput>],
    ) -> Result<Vec<usize>> {
        let pool = self
            .slots
            .as_mut()
            .ok_or_else(|| Error::invariant("CUDA slot pool"))?;
        let (mut participants, homed, unbound) = partition_segment(&self.states, tasks, segment)?;
        // Slots lease pages as their sequences reach them, so every bound sequence first grows
        // to cover this step's rows.
        let lanes = pool
            .verify()
            .or_else(|| pool.self_draft_budget())
            .unwrap_or(1);
        let device = self.loaded.device();
        let self_draft_cap = pool.has_self_draft().then(|| pool.capacity());
        for &(index, slot) in participants.iter().chain(&homed) {
            let state = &self.states[&tasks[index].state];
            let tokens = reach(
                &tasks[index],
                lanes,
                self_draft_cap.unwrap_or(state.record.capacity),
            );
            if !pool.grow(slot, tokens, device)?
                || !self.drafter.grow_pages(slot, tokens, device)?
            {
                return Err(pages_exhausted());
            }
        }
        let mut newly = lease_slots(
            (pool, &mut self.drafter),
            (&self.states, tasks, &unbound),
            (participants.len() + homed.len(), lanes, device),
        )?;
        let minimum = if pool.verify().is_some() || pool.has_self_draft() {
            1
        } else {
            2
        };
        if participants.is_empty() && homed.is_empty() && newly.len() < minimum {
            for (_, slot) in newly {
                pool.release(slot);
                self.drafter.release_pages(slot);
            }
            return Ok(Vec::new());
        }
        // Binding a slot-resident sequence copies nothing: its program's views are the slot.
        newly.extend_from_slice(&homed);
        participants.extend_from_slice(&newly);
        participants.sort_unstable_by_key(|&(index, _)| index);
        let verifying = pool.verify().is_some();
        if self.loaded.sparse_attention_budget().is_some() || (!verifying && self.loaded.has_ple())
        {
            let mut ple_entries = Vec::with_capacity(participants.len());
            for &(index, slot) in &participants {
                let state = &self.states[&tasks[index].state];
                let ExecutionInput::Decode { position, token } = tasks[index].tokens else {
                    return Err(Error::invalid("non-decode task in slot segment"));
                };
                self.loaded.check_sparse_budget(position + 1)?;
                if !verifying {
                    ple_entries.push((slot, state.record.tokens.as_slice(), token));
                }
            }
            if !verifying {
                profiling::idle_cause(IdleCause::InputPreparation, || {
                    self.loaded.upload_ple_slots(pool.width(), &ple_entries)
                })?;
            }
        }
        if let Err(error) = slot_replay(
            (pool, &mut self.drafter, &mut self.step_timings),
            &mut self.states,
            &self.loaded,
            tasks,
            &participants,
            &newly,
            outputs,
        )
        .await
        {
            // A failed replay poisons the participating sequences, never the pool.
            for &(index, slot) in &participants {
                let Some(state) = self.states.get_mut(&tasks[index].state) else {
                    continue;
                };
                state.poisoned = true;
                // A home slot stays leased to its sequence until that sequence is released;
                // returning it here would let another request bind the same storage.
                if state.home == Some(slot) {
                    continue;
                }
                state.slot = None;
                pool.release(slot);
                self.drafter.release_pages(slot);
                self.slots_dirty = true;
            }
            return Err(error);
        }
        Ok(participants.iter().map(|&(index, _)| index).collect())
    }
}
