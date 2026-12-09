use super::pass::PassRun;
use super::{MetalBackend, PendingPrefix};
use crate::constants::MAX_DECODE_BATCH;
use crate::constants::MAX_PREFIX_ENTRIES;
use infer_core::{Error, Result, StateId};
use infer_ir::{BackboneKind, ExecutionProgram, ExecutionTask, StepPlan};
use infer_state::blocks::BlockLease;

pub(super) struct EncodingUndo {
    pages: Vec<(StateId, Vec<BlockLease>)>,
    pinned_tails: Vec<BlockLease>,
}
pub(super) struct EncodedBatch {
    pub starts: Vec<usize>,
    pub dispatches: usize,
    pub pending_cache: Vec<PendingPrefix>,
}
impl MetalBackend {
    pub(super) fn begin_encoding(&mut self, tasks: &[ExecutionTask]) -> Result<EncodingUndo> {
        let mut pages = Vec::with_capacity(tasks.len());
        for task in tasks {
            let s = &self.sequences[&task.state];
            pages.push((task.state, s.blocks.clone()));
        }
        let pinned_tails = self.kv.pin_shared_tails(tasks.iter().map(|task| {
            let s = &self.sequences[&task.state];
            (s.blocks.as_slice(), s.tokens.len())
        }))?;
        // Protect old shared tails from cache eviction until commit or rollback.
        // Unshared tails stay unpinned so this guard does not introduce extra COW.
        Ok(EncodingUndo {
            pages,
            pinned_tails,
        })
    }
    pub(super) fn rollback_encoding(&mut self, undo: EncodingUndo) -> Result<()> {
        for (id, old) in undo.pages {
            let sequence = self
                .sequences
                .get_mut(&id)
                .ok_or_else(|| Error::invariant("encoding rollback sequence missing"))?;
            self.kv.rollback_append(&mut sequence.blocks, old)?;
            self.update_table(id)?;
        }
        self.kv.release(&undo.pinned_tails)
    }
    pub(super) fn finish_encoding(&mut self, undo: EncodingUndo) {
        // Source pages of queued COW copies remain pinned until GPU completion.
        self.inflight_pins = undo.pinned_tails;
    }
    pub(super) fn release_encoding_pins(&mut self) -> Result<()> {
        self.kv.release(&self.inflight_pins)?;
        self.inflight_pins.clear();
        Ok(())
    }
    pub(super) fn encode_batch(
        &mut self,
        command: &metal::CommandBufferRef,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<EncodedBatch> {
        let words = self.table_words(tasks)?;
        self.step_tables.reset(&self.gpu, words)?;
        let mut starts = Vec::with_capacity(tasks.len());
        for task in tasks {
            self.grow_pages(task.state, task.tokens.len(), command)?;
            let s = &self.sequences[&task.state];
            self.encode_pending_prefix(command, s)?;
            starts.push(s.tokens.len());
        }
        let mut dispatches = 0;
        let mut pending = PendingCache::default();
        // Single-token tasks share batched passes; layer probes copy per-sequence rows mid-pass,
        // so a probing step keeps the per-sequence path.
        let probing = tasks
            .iter()
            .any(|task| self.sequences[&task.state].probes.is_some());
        if self.model.backbone == BackboneKind::Encoder {
            let limit = self.config.prefill_chunk_tokens;
            let mut batch: Vec<PassRun<'_>> = Vec::new();
            let mut rows = 0usize;
            for (index, task) in tasks.iter().enumerate() {
                let start = starts[index];
                let len = task.tokens.len().saturating_sub(start);
                if len > limit {
                    return Err(Error::invalid(
                        "encoder sequence exceeds Metal scratch token capacity",
                    ));
                }
                if !batch.is_empty() && (probing || rows + len > limit) {
                    dispatches += self.encode_pass(command, program, step, &batch)?;
                    batch.clear();
                    rows = 0;
                }
                batch.push(PassRun {
                    task,
                    slot: index,
                    chunk: start..task.tokens.len(),
                });
                rows += len;
            }
            if !batch.is_empty() {
                dispatches += self.encode_pass(command, program, step, &batch)?;
            }
            return Ok(EncodedBatch {
                starts,
                dispatches,
                pending_cache: pending.entries,
            });
        }
        let decodes: Vec<usize> = (0..tasks.len())
            .filter(|&index| !probing && tasks[index].tokens.len() == starts[index] + 1)
            .collect();
        let batched = if decodes.len() > 1 { decodes } else { vec![] };
        let width = self.config.prefill_chunk_tokens.min(MAX_DECODE_BATCH);
        for group in batched.chunks(width) {
            let runs: Vec<PassRun<'_>> = group
                .iter()
                .map(|&index| PassRun {
                    task: &tasks[index],
                    slot: index,
                    chunk: starts[index]..starts[index] + 1,
                })
                .collect();
            dispatches += self.encode_pass(command, program, step, &runs)?;
            for run in &runs {
                self.cache_after(command, run.task, run.chunk.end, &mut pending)?;
            }
        }
        for (index, task) in tasks.iter().enumerate() {
            if batched.contains(&index) {
                continue;
            }
            let mut position = starts[index];
            while position < task.tokens.len() {
                let chunk = self.next_chunk(position, task.tokens.len());
                let end = chunk.end;
                dispatches += self.encode_pass(
                    command,
                    program,
                    step,
                    &[PassRun {
                        task,
                        slot: index,
                        chunk,
                    }],
                )?;
                self.cache_after(command, task, end, &mut pending)?;
                position = end;
            }
        }
        Ok(EncodedBatch {
            starts,
            dispatches,
            pending_cache: pending.entries,
        })
    }

    /// Publishes a prefix snapshot of `task`'s sequence when its first `end` tokens end on a block
    /// boundary and the step's snapshot budget allows.
    fn cache_after(
        &self,
        command: &metal::CommandBufferRef,
        task: &ExecutionTask,
        end: usize,
        pending: &mut PendingCache,
    ) -> Result<()> {
        let s = &self.sequences[&task.state];
        if end.is_multiple_of(self.config.block_size)
            && pending.bytes < self.config.prefix_cache_bytes
            && pending.entries.len() < MAX_PREFIX_ENTRIES
            && let Some(cached) = self.cache_boundary(
                command,
                s,
                &task.tokens.prefix(&s.tokens, end)?,
                self.config.prefix_cache_bytes - pending.bytes,
            )?
        {
            pending.bytes += cached.bytes;
            pending.entries.push(PendingPrefix {
                cached,
                coalesce_pin: task.publish_prefix && end == task.tokens.len(),
                session: s.session,
            });
        }
        Ok(())
    }
}

/// Prefix snapshots one step publishes, within the cache's byte budget.
#[derive(Default)]
struct PendingCache {
    entries: Vec<PendingPrefix>,
    bytes: u64,
}

#[cfg(test)]
mod tests;
