//! Step execution coordinator over pool creation, slot/serial/ragged paths, speculation, media,
//! and prefix snapshots.
mod dispatch;
mod media;
mod pool;
mod serial;
mod slot;
mod snapshot;
mod speculation;

use super::profiling;
pub(super) use super::{CudaExecutor, prefix};
#[cfg(test)]
pub(super) use crate::resident::slot_batch::SlotPool;
use infer_core::{Error, Result};
use infer_executor::{BatchDispatch, CutTasks};
use infer_ir::{ExecutionTask, IdleCause, TaskOutput};

pub(super) use pool::widest_funded;
pub(super) use slot::pages_exhausted;
pub(super) use snapshot::{
    DraftRingExport, PendingSnapshot, SnapshotPositions, SnapshotSync, cacheable_prefix,
    export_draft_ring, reusable_prefix, should_skip_intermediate_snapshot_for, slot_prefix,
    slot_prefix_observed,
};
pub(super) use speculation::Pace;
#[cfg(test)]
pub(super) use speculation::{chunk_needs_draft_features, prompt_chunk_hidden_readout};

impl CudaExecutor {
    pub(super) async fn execute(&mut self, tasks: &[ExecutionTask]) -> Result<Vec<TaskOutput>> {
        self.busy = true;
        if let Some(runner) = self.encoder_runner.as_mut() {
            return runner.run_batch(tasks, &mut self.encoder_states).await;
        }
        let mut snapshots: Vec<PendingSnapshot> = Vec::new();
        let result = if self.keeps_rows_inside_replay() {
            self.run_grouped(tasks, &mut snapshots).await
        } else {
            let cut = CutTasks::new(tasks, |task| self.passes_boundary(task, tasks.len() == 1));
            self.run_grouped(&cut.tasks, &mut snapshots)
                .await
                .map(|outputs| cut.outputs(outputs))
        };
        let has_snapshots = !snapshots.is_empty();
        let step_snapshot_bytes = snapshots.iter().fold(0_u64, |sum, pending| {
            sum.saturating_add(pending.snapshot.bytes)
        });
        let published = profiling::span(
            |spans, us| spans.snapshot_publish_us = spans.snapshot_publish_us.saturating_add(us),
            || {
                self.sync_ledger_dynamic();
                let device = self.loaded.device();
                profiling::idle_cause(IdleCause::Transfer, || {
                    snapshots.into_iter().try_for_each(|pending| {
                        let available = self.ledger.available_bytes();
                        let outcome = if pending.coalesce_pin {
                            self.prefix.publish_pinned_for_session(
                                device,
                                self.slots.as_mut(),
                                pending.snapshot,
                                pending.session,
                                available,
                            )
                        } else {
                            self.prefix.publish_for_session(
                                device,
                                self.slots.as_mut(),
                                pending.snapshot,
                                pending.session,
                                available,
                            )
                        };
                        self.ledger.set_hot_prefix_bytes(self.prefix.bytes());
                        match outcome {
                            Err(error) if prefix::classify_best_effort_prefix_error(&error) => {
                                tracing::warn!(
                                    target: "infer::cuda",
                                    %error,
                                    "prefix snapshot publication skipped due to capacity; keeping completed step output"
                                );
                                Ok(())
                            }
                            other => other,
                        }
                    })
                })
            },
        );
        let result = result
            .and_then(|outputs| published.map(|()| outputs))
            .and_then(|outputs| {
                profiling::span(
                    |spans, us| {
                        spans.prefix_relieve_us = spans.prefix_relieve_us.saturating_add(us);
                    },
                    || {
                        profiling::idle_cause(IdleCause::Memory, || {
                            self.relieve_prefix_pressure(step_snapshot_bytes)?;
                            if has_snapshots {
                                self.release_unheld_pages()?;
                            }
                            Ok(())
                        })
                    },
                )
                .map(|()| outputs)
            });
        if result.is_err() {
            for task in tasks {
                if let Some(state) = self.states.get_mut(&task.state) {
                    state.poisoned = true;
                }
            }
        }
        result
    }

    pub(super) fn prepare_execution(&mut self) -> Result<()> {
        if self.loaded.is_encoder() {
            return Ok(());
        }
        self.ensure_slot_pool();
        for state in self.states.values_mut() {
            state.program.release_retired_verification();
            if !state.poisoned {
                state.prepare_verification(&self.loaded)?;
            }
        }
        Ok(())
    }

    /// Execute one step's tasks by repeatedly selecting the next wave (`Ragged -> Slot -> Serial`)
    /// and dispatching strictly on the chosen variant.
    async fn run_grouped(
        &mut self,
        tasks: &[ExecutionTask],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<Vec<TaskOutput>> {
        if self.slots_dirty {
            self.compact_slots()?;
            self.slots_dirty = false;
        }
        let mut outputs: Vec<Option<TaskOutput>> = tasks.iter().map(|_| None).collect();
        let (mut dispatch_tasks, mut slot_eligible) = self.classify_dispatch_tasks(tasks);
        // Pool capture belongs to admission; submission only replays prepared graphs.
        while let Some(dispatch) = self.next_dispatch(&dispatch_tasks, &slot_eligible, &outputs) {
            match dispatch {
                BatchDispatch::Ragged(items) => {
                    self.execute_ragged(tasks, &items, &mut outputs, snapshots)
                        .await?;
                    // The part of a cut chunk past its boundary starts where this wave ended.
                    (dispatch_tasks, slot_eligible) = self.classify_dispatch_tasks(tasks);
                }
                BatchDispatch::Slot(segment) => {
                    let batched = self
                        .execute_slot_segment(tasks, segment.clone(), &mut outputs)
                        .await?;
                    for index in segment {
                        if !batched.contains(&index) {
                            slot_eligible[index] = false;
                        }
                    }
                }
                BatchDispatch::Serial(index) => {
                    self.run_serial(tasks, index, &mut outputs, snapshots)
                        .await?;
                }
            }
        }
        outputs
            .into_iter()
            .map(|output| output.ok_or_else(|| Error::invariant("CUDA task output missing")))
            .collect()
    }
}
