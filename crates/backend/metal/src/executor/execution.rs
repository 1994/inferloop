//! Execution responsibilities.
use super::{MetalBackend, MetalTicket};
use infer_core::{Error, Result};
use infer_executor::{Executor, MAX_TICKET_TASKS, StepCommit};
use infer_ir::{ExecutionProgram, ExecutionTask, StepPlan, Topology};
use infer_spi::BackendProvider;
use objc::rc::autoreleasepool;

impl MetalBackend {
    pub(super) fn prepare_submission(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<()> {
        self.validate_program(&self.executor.model, program)?;
        let Self { executor, .. } = self;
        let Executor {
            arena,
            flight,
            model,
            device: gpu,
            ..
        } = executor;
        if flight.is_busy() {
            return Err(Error::new(
                infer_core::ErrorCode::Conflict,
                "execution scratch is in flight",
            ));
        }
        arena.transfers_pending(gpu)?;
        let sparse_budget = model
            .topology
            .as_ref()
            .and_then(Topology::sparse_attention_budget)
            .or_else(|| {
                model.mixers.iter().find_map(|mixer| match mixer {
                    infer_ir::Mixer::Attention {
                        sparse_indexer: Some(indexer),
                        ..
                    } => Some(indexer.budget),
                    _ => None,
                })
            });
        if let Some(budget) = sparse_budget
            && tasks.iter().any(|t| t.tokens.len() > budget)
        {
            return Err(Error::unsupported(format!(
                "sequence length exceeds exact QSA sparse attention budget ({budget}); \
                 sparse KV indexing beyond the budget is not yet implemented"
            )));
        }
        flight.validate_step(gpu, arena, program.id, step, tasks, model.vocab_size)
    }
}

impl MetalBackend {
    pub(super) fn provider_submit_borrowed(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<MetalTicket> {
        if tasks.len() > MAX_TICKET_TASKS {
            return Err(Error::invalid(
                "Metal batch exceeds ticket metadata capacity",
            ));
        }
        if self.executor.backend.mtp.is_some() || self.executor.backend.block_draft.is_some() {
            self.prepare_submission(program, step, tasks)?;
            return self.submit_speculative(program, step, tasks);
        }
        self.prepare_submission(program, step, tasks)?;
        autoreleasepool(|| {
            let command = self.executor.device.queue.new_command_buffer().to_owned();
            let undo = self.executor.arena.begin_encoding(tasks)?;
            self.executor.backend.timer.begin_step(
                &self.executor.device.device,
                step.role,
                tasks.len(),
            );
            let encoded = match self.encode_batch(&command, program, step, tasks) {
                Ok(encoded) => encoded,
                Err(error) => {
                    self.executor
                        .arena
                        .rollback_encoding(&self.executor.device, undo)?;
                    return Err(error);
                }
            };
            let has_lm_head = self.executor.graph.logits.is_some();
            let ticket = self.executor.flight.commit_step(
                &mut self.executor.arena,
                undo,
                StepCommit {
                    step: step.id,
                    tasks,
                    starts: &encoded.starts,
                    has_lm_head,
                    dispatches: encoded.dispatches,
                    pending_cache: encoded.pending_cache,
                },
                |wake| self.executor.device.commit_command(command, wake),
            )?;
            Ok(MetalTicket(ticket))
        })
    }
}
