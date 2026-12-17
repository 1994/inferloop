//! Completion lifecycle.
use super::{CommandTrace, MetalBackend, MetalStepBackend, MetalTicket};
use crate::device::command_timing;
use infer_core::Result;
use infer_executor::{CompletedStep, Executor, StepPoll};
use infer_ir::TaskOutput;

impl MetalBackend {
    pub(super) fn provider_poll(&mut self, t: &mut MetalTicket) -> Result<Option<Vec<TaskOutput>>> {
        let Self { executor, .. } = self;
        let Executor {
            arena,
            flight,
            completion_pool,
            probes,
            greedy,
            graph,
            device: gpu,
            backend,
            ..
        } = executor;
        let MetalStepBackend {
            timer,
            commands,
            config,
            ..
        } = backend;
        flight.poll(
            StepPoll {
                device: gpu,
                arena,
                pool: completion_pool,
                greedy: Some(greedy),
                probes: Some(probes),
            },
            &mut t.0,
            |fence, completed: CompletedStep<'_>| {
                let timing = timer.finish(&gpu.device, fence.raw(), graph)?;
                let (gpu_start_ns, gpu_duration_ns) = command_timing(fence.raw());
                if commands.len() == config.trace_capacity {
                    commands.pop_front();
                }
                commands.push_back(CommandTrace {
                    step: completed.step,
                    requests: completed.tasks.iter().map(|task| task.request).collect(),
                    gpu_start_ns,
                    gpu_duration_ns,
                    encoded_dispatches: completed.dispatches,
                    elapsed_wall_ns: u64::try_from(completed.submitted.elapsed().as_nanos())
                        .unwrap_or(u64::MAX),
                });
                Ok(timing)
            },
        )
    }
}
