//! Completion lifecycle.
use super::{CommandTrace, MetalBackend, MetalDevice, MetalTicket};
use crate::constants::{GREEDY_WORDS, MAX_TICKET_TASKS};
use crate::device::command_timing;
use infer_core::{Error, ErrorCode, Result};
use std::mem::take;
mod probes;
use infer_ir::{Head, ModelOutput, OutputReadout, TaskOutput};
use metal::Buffer;

/// The flag a greedy readout writes when every logit was finite.
const ALL_FINITE: f32 = 1.0;
use metal::MTLCommandBufferStatus;
use std::sync::Arc;

impl MetalBackend {
    pub(super) fn provider_poll(&mut self, t: &mut MetalTicket) -> Result<Option<Vec<TaskOutput>>> {
        if !Arc::ptr_eq(&self.owner, &t.owner) || t.done || self.busy != Some(t.step) {
            return Err(Error::invariant("Metal ticket ownership mismatch"));
        }
        match t.command.status() {
            MTLCommandBufferStatus::Completed => {}
            MTLCommandBufferStatus::Error => {
                self.release_encoding_pins()?;
                self.busy = None;
                self.inflight_states.clear();
                t.done = true;
                t.tasks.clear();
                self.ticket_work = take(&mut t.tasks);
                return Err(Error::new(ErrorCode::Backend, "Metal GPU command failed"));
            }
            _ => return Ok(None),
        }
        self.release_encoding_pins()?;
        self.busy = None;
        self.inflight_states.clear();
        t.done = true;
        self.transfers.clear();
        self.record_command(t)?;
        let mut outputs = self
            .completion_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(MAX_TICKET_TASKS));
        for (slot, (task, start)) in t.tasks.iter().zip(&t.starts).enumerate() {
            let s = self
                .sequences
                .get_mut(&task.state)
                .ok_or_else(|| Error::invariant("readback sequence missing"))?;
            let hidden_width = self.model.embedding_width();
            let has_lm_head = self.model.heads.contains(&Head::LanguageModel);
            let mut output = s.readback.take().unwrap_or_else(|| ModelOutput {
                next_token: None,
                logits: Vec::with_capacity(if has_lm_head {
                    self.model.vocab_size
                } else {
                    0
                }),
                hidden: match task.readout {
                    OutputReadout::Full => {
                        (0..s.capacity).map(|_| vec![0.0; hidden_width]).collect()
                    }
                    OutputReadout::Pooled(_) => vec![vec![0.0; hidden_width]],
                    OutputReadout::Logits | OutputReadout::None => Vec::new(),
                },

                tokens: Vec::new(),
            });
            let rows = match task.readout {
                OutputReadout::Full => s.tokens.len(),
                OutputReadout::Pooled(_) => 1,
                OutputReadout::Logits | OutputReadout::None => 0,
            };
            while output.hidden.len() > rows {
                if let Some(row) = output.hidden.pop() {
                    s.hidden_spares.push(row);
                }
            }
            while output.hidden.len() < rows {
                let mut row = s
                    .hidden_spares
                    .pop()
                    .unwrap_or_else(|| vec![0.0; hidden_width]);
                row.resize(hidden_width, 0.0);
                output.hidden.push(row);
            }
            for (index, row) in output.hidden.iter_mut().enumerate() {
                MetalDevice::read_into_idle(&s.hidden, index * hidden_width, row)?;
            }
            let logits_len = if !has_lm_head
                || matches!(task.readout, OutputReadout::None | OutputReadout::Pooled(_))
            {
                0
            } else {
                self.model.vocab_size
            };
            let greedy = task.greedy.then_some((&self.greedy, slot));
            read_decision(greedy, &s.logits, logits_len, &mut output)?;
            probes::ProbeCapture {
                config: &self.config,
                model: &self.model,
                layers: &self.layer_outputs,
                samples: &mut self.probes,
                dropped: &mut self.probe_dropped,
            }
            .capture(t, task, s, *start)?;
            outputs.push(TaskOutput {
                request: task.request,
                output,
            });
        }

        self.publish_pending_prefixes(&mut t.pending_cache)?;
        t.tasks.clear();
        self.ticket_work = take(&mut t.tasks);
        Ok(Some(outputs))
    }
    fn publish_pending_prefixes(&mut self, pending: &mut Vec<super::PendingPrefix>) -> Result<()> {
        for entry in pending.drain(..) {
            if entry.coalesce_pin {
                self.kv
                    .publish_pinned_prefix_for_session(entry.cached, entry.session)?;
            } else {
                self.kv
                    .publish_prefix_for_session(entry.cached, entry.session)?;
            }
        }
        Ok(())
    }
    /// Records the completed command's GPU timing, and its timeline when the step was sampled.
    fn record_command(&mut self, t: &mut MetalTicket) -> Result<()> {
        t.device_timing = self
            .timer
            .finish(&self.gpu.device, &t.command, &self.graph)?;
        let (gpu_start_ns, gpu_duration_ns) = command_timing(&t.command);
        if self.commands.len() == self.config.trace_capacity {
            self.commands.pop_front();
        }
        self.commands.push_back(CommandTrace {
            step: t.step,
            requests: t.tasks.iter().map(|task| task.request).collect(),
            gpu_start_ns,
            gpu_duration_ns,
            encoded_dispatches: t.dispatches,
            elapsed_wall_ns: u64::try_from(t.submitted.elapsed().as_nanos()).unwrap_or(u64::MAX),
        });
        Ok(())
    }
}

/// Fills `output`'s decision: the step's device plain-greedy token from slot `greedy` when it
/// found every logit finite, else the first `width` logits (none without a logits readout), so
/// non-finite logits still reach the engine's validation.
fn read_decision(
    greedy: Option<(&Buffer, usize)>,
    logits: &Buffer,
    width: usize,
    output: &mut ModelOutput,
) -> Result<()> {
    output.next_token = None;
    if let Some((buffer, slot)) = greedy {
        let mut words = [0.0f32; GREEDY_WORDS];
        MetalDevice::read_into_idle(buffer, slot * GREEDY_WORDS, &mut words)?;
        if words[1].to_bits() == ALL_FINITE.to_bits() {
            output.next_token = Some(words[0].to_bits());
            output.logits.clear();
            return Ok(());
        }
    }
    output.logits.resize(width, 0.0);
    if width > 0 {
        MetalDevice::read_into_idle(logits, 0, &mut output.logits)?;
    }
    Ok(())
}
