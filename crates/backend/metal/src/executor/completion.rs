//! Completion lifecycle.
use super::{CommandTrace, MetalBackend, MetalTicket};
use crate::device::command_timing;
use infer_core::{Error, ErrorCode, Result};
use infer_ir::TaskOutput;
use std::mem::take;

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
                self.arena.release_encoding_pins()?;
                self.busy = None;
                self.inflight_states.clear();
                t.done = true;
                t.tasks.clear();
                self.ticket_work = take(&mut t.tasks);
                return Err(Error::new(ErrorCode::Backend, "Metal GPU command failed"));
            }
            _ => return Ok(None),
        }
        self.arena.release_encoding_pins()?;
        self.busy = None;
        self.inflight_states.clear();
        t.done = true;
        self.arena.clear_transfers();
        self.record_command(t)?;
        let outputs = self.output_pool_read(t)?;

        self.publish_pending_prefixes(&mut t.pending_cache)?;
        t.tasks.clear();
        self.ticket_work = take(&mut t.tasks);
        Ok(Some(outputs))
    }
    fn output_pool_read(&mut self, t: &MetalTicket) -> Result<Vec<TaskOutput>> {
        self.completion_pool.read_outputs(
            &self.gpu,
            &mut self.arena,
            t.step,
            &t.tasks,
            Some(&self.greedy),
            Some(&mut self.probes),
        )
    }
    fn publish_pending_prefixes(&mut self, pending: &mut Vec<super::PendingPrefix>) -> Result<()> {
        self.arena.publish_pending_prefixes(pending)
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
