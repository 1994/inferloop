use super::pass::PassRun;
use super::{MetalBackend, PendingPrefix};
use crate::constants::MAX_DECODE_BATCH;
use crate::constants::MAX_PREFIX_ENTRIES;
use infer_core::{Error, Result};
use infer_ir::{BackboneKind, ExecutionProgram, ExecutionTask, StepPlan};

pub(super) struct EncodedBatch {
    pub starts: Vec<usize>,
    pub dispatches: usize,
    pub pending_cache: Vec<PendingPrefix>,
}
impl MetalBackend {
    fn probing_tasks(&self, tasks: &[ExecutionTask]) -> bool {
        tasks.iter().any(|task| {
            self.executor
                .arena
                .sequence(task.state)
                .is_some_and(|sequence| sequence.probes.is_some())
        })
    }

    fn decode_width(&self) -> usize {
        self.executor
            .backend
            .config
            .prefill_chunk_tokens
            .min(MAX_DECODE_BATCH)
    }

    pub(super) fn encode_batch(
        &mut self,
        command: &metal::CommandBufferRef,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<EncodedBatch> {
        let words = self.table_words(tasks)?;
        self.executor
            .backend
            .step_tables
            .reset(&self.executor.device, words)?;
        let mut starts = Vec::with_capacity(tasks.len());
        for task in tasks {
            self.grow_pages(task.state, task.tokens.len(), command)?;
            let s = self
                .executor
                .arena
                .sequence(task.state)
                .ok_or_else(|| Error::invariant("encoding sequence missing"))?;
            self.encode_pending_prefix(command, s)?;
            starts.push(s.record.tokens.len());
        }
        let mut dispatches = 0;
        let mut pending = PendingCache::default();
        // Single-token tasks share batched passes; layer probes copy per-sequence rows mid-pass,
        // so a probing step keeps the per-sequence path.
        let probing = self.probing_tasks(tasks);
        if self.executor.model.backbone == BackboneKind::Encoder {
            let limit = self.executor.backend.config.prefill_chunk_tokens;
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
        let width = self.decode_width();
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
            self.prepare_task_media(task)?;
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
                self.finish_task_media_chunk(task.state, end);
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

    fn prepare_task_media(&mut self, task: &ExecutionTask) -> Result<()> {
        if let Some(plan) = task.media.as_ref()
            && !self.executor.backend.media_states.contains_key(&task.state)
            && !self.executor.backend.media_rotary.contains_key(&task.state)
        {
            let (Some(vision), Some(imported)) = (
                self.executor.backend.vision.as_deref(),
                self.executor.backend.imported.as_deref(),
            ) else {
                return Err(Error::unsupported("model has no bound vision encoder"));
            };
            let want_mrope = self.executor.backend.mrope_axes.is_some();
            let encoded = vision.encode_plan(&self.executor.device, plan, imported, want_mrope)?;
            self.executor
                .backend
                .media_states
                .insert(task.state, encoded);
        }
        Ok(())
    }

    fn finish_task_media_chunk(&mut self, state: infer_core::StateId, end: usize) {
        if let Some(media) = self.executor.backend.media_states.get(&state)
            && end >= media.prompt_len
        {
            let summary = (media.prompt_len, media.next_rotary);
            self.executor.backend.media_states.remove(&state);
            self.executor.backend.media_rotary.insert(state, summary);
        }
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
        let s = self
            .executor
            .arena
            .sequence(task.state)
            .ok_or_else(|| Error::invariant("encoding sequence missing"))?;
        let is_media = self.executor.backend.media_states.contains_key(&task.state)
            || self.executor.backend.media_rotary.contains_key(&task.state);
        if !is_media
            && end.is_multiple_of(self.executor.backend.config.block_size)
            && pending.bytes < self.executor.backend.config.prefix_cache_bytes
            && pending.entries.len() < MAX_PREFIX_ENTRIES
            && let Some(cached) = self.cache_boundary(
                command,
                s,
                &task.tokens.prefix(&s.record.tokens, end)?,
                self.executor.backend.config.prefix_cache_bytes - pending.bytes,
            )?
        {
            pending.bytes += cached.bytes;
            pending.entries.push(PendingPrefix {
                cached,
                coalesce_pin: task.publish_prefix == Some(end),
                session: s.record.session,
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
