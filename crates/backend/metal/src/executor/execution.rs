//! Execution responsibilities.
use super::{MetalBackend, MetalTicket, TicketWork};
use crate::device::wake_on_completion;
use infer_core::{Error, ErrorCode, Result};
use infer_executor::MAX_TICKET_TASKS;
use infer_executor::greedy_readout;
use infer_ir::{ExecutionProgram, ExecutionTask, StepPlan, Topology};
use infer_spi::BackendProvider;
use objc::rc::autoreleasepool;
use std::mem::take;
use std::{collections::BTreeSet, sync::Arc, time::Instant};

impl MetalBackend {
    pub(super) fn prepare_submission(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<()> {
        self.validate_program(&self.model, program)?;
        self.arena.transfers_pending(&self.gpu)?;
        if self.busy.is_some() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "Metal scratch is in flight",
            ));
        }
        if step.program != program.id
            || tasks.is_empty()
            || tasks.iter().map(|t| t.state).collect::<BTreeSet<_>>().len() != tasks.len()
            || tasks
                .iter()
                .map(|t| t.request)
                .collect::<BTreeSet<_>>()
                .len()
                != tasks.len()
            || tasks.len() != step.work.len()
            || tasks.iter().zip(&step.work).any(|(t, w)| {
                t.request != w.request
                    || t.state != w.state
                    || w.token_count == 0
                    || w.role == infer_ir::ExecutionRole::Decode && w.token_count != 1
                    || step.role != infer_ir::ExecutionRole::Mixed && step.role != w.role
                    || !self.arena.sequence(t.state).is_some_and(|s| {
                        s.tokens.len().checked_add(w.token_count) == Some(t.tokens.len())
                            && t.tokens.len() <= s.capacity
                            && (t.tokens.readout() != infer_ir::OutputReadout::Full
                                || s.readout == infer_ir::OutputReadout::Full)
                            && t.tokens
                                .validate(&s.tokens, s.capacity, self.model.vocab_size)
                                .is_ok()
                    })
            })
        {
            return Err(Error::invalid("Metal submission/cursor mismatch"));
        }
        let sparse_budget = match &self.model.topology {
            Some(Topology::HyperConnection(hc)) => hc.sparse_attention_budget,
            _ => None,
        }
        .or_else(|| {
            self.model.mixers.iter().find_map(|mixer| match mixer {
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
        let required_pages = if self.arena.has_kv() {
            tasks.iter().try_fold(0usize, |n, t| {
                let growth = self
                    .state_page_growth(t.state)?
                    .ok_or_else(|| Error::invariant("Metal page growth"))?;
                n.checked_add(
                    growth
                        .required_pages(t.tokens.len())
                        .ok_or_else(|| Error::invalid("batch page growth overflow"))?,
                )
                .ok_or_else(|| Error::invalid("batch page growth overflow"))
            })?
        } else {
            0
        };
        self.reclaim(required_pages)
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
        self.prepare_submission(program, step, tasks)?;
        autoreleasepool(|| {
            let command = self.gpu.queue.new_command_buffer().to_owned();
            let undo = self.arena.begin_encoding(tasks)?;
            self.timer
                .begin_step(&self.gpu.device, step.role, tasks.len());
            let encoded = match self.encode_batch(&command, program, step, tasks) {
                Ok(encoded) => encoded,
                Err(error) => {
                    self.arena.rollback_encoding(&self.gpu, undo)?;
                    return Err(error);
                }
            };
            self.arena.finish_encoding(undo)?;
            for (task, start) in tasks.iter().zip(&encoded.starts) {
                self.tokens_executed += (task.tokens.len() - start) as u64;
                let sequence = self
                    .arena
                    .sequence_mut(task.state)
                    .ok_or_else(|| Error::invariant("validated submission sequence missing"))?;
                task.tokens.commit(&mut sequence.tokens)?;
                sequence.pending_prefix = None;
            }
            let mut metadata = take(&mut self.ticket_work);
            metadata.clear();
            let greedy_head = self.graph.logits.is_some();
            for (index, task) in tasks.iter().enumerate() {
                let sequence = self
                    .arena
                    .sequence(task.state)
                    .ok_or_else(|| Error::invariant("validated submission sequence missing"))?;
                metadata.push(TicketWork {
                    request: task.request,
                    state: task.state,
                    readout: task.tokens.readout(),
                    start: encoded.starts[index],
                    greedy: greedy_head && greedy_readout(task, sequence),
                });
            }
            if let Some(wake) = &self.waker {
                wake_on_completion(&command, Arc::clone(wake));
            }
            command.commit();
            self.busy = Some(step.id);
            self.inflight_states = tasks.iter().map(|t| t.state).collect();
            Ok(MetalTicket {
                owner: Arc::clone(&self.owner),
                command,
                step: step.id,
                tasks: metadata,
                submitted: Instant::now(),
                dispatches: encoded.dispatches,
                done: false,
                pending_cache: encoded.pending_cache,
                device_timing: None,
            })
        })
    }
}
