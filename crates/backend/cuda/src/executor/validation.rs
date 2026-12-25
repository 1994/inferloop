use super::CudaExecutor;
use infer_core::{Error, Result};
use infer_executor::validate_step_batch;
use infer_ir::{
    BackendKind, CompiledOp, DataflowGraph, ExecutionProgram, ExecutionTask, ModelIr,
    OutputReadout, PrecisionPlan, Shared, StepPlan,
};
use std::ptr;

impl CudaExecutor {
    /// Hold the parts of a `program` that [`Self::check_tasks`] found equal to the bound one.
    ///
    /// The engine compiles its own program, so the first step compares two graphs. The steps after
    /// it name the parts held here, which compare by identity.
    pub(super) fn adopt_program(&mut self, program: &ExecutionProgram) {
        if !self.dataflow.same(&program.dataflow) {
            self.dataflow = program.dataflow.clone();
        }
        if !self.operations.same(&program.operations) {
            self.operations = program.operations.clone();
        }
    }
    pub(super) fn check_program(&self, model: &ModelIr, p: &ExecutionProgram) -> Result<()> {
        check_program(
            (
                self.model(),
                &self.dataflow,
                &self.operations,
                self.workspace_bytes,
            ),
            model,
            p,
        )
    }

    pub(super) fn check_tasks(
        &self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<()> {
        self.idle()?;
        self.check_program(self.model(), program)?;
        if step.graph.is_some() {
            return Err(Error::invalid(
                "CUDA batch/program/graph descriptor mismatch",
            ));
        }
        validate_step_batch(program.id, step, tasks, self.maximum_states)?;
        if self.loaded.is_encoder() {
            for (task, work) in tasks.iter().zip(&step.work) {
                let state = self
                    .encoder_states
                    .get(&task.state)
                    .ok_or_else(|| Error::invalid("unknown CUDA state"))?;
                let delta = task.tokens.validate(
                    &state.history,
                    state.capacity,
                    self.model().vocab_size,
                )?;
                if work.token_count != delta.len()
                    || task.tokens.readout() == OutputReadout::Full
                        && state.readout != OutputReadout::Full
                {
                    return Err(Error::invalid("CUDA task/state/cursor/readout mismatch"));
                }
            }
            return Ok(());
        }
        for (task, work) in tasks.iter().zip(&step.work) {
            let state = self
                .states
                .get(&task.state)
                .ok_or_else(|| Error::invalid("unknown CUDA state"))?;
            let delta =
                task.tokens
                    .validate(&state.history, state.capacity, self.model().vocab_size)?;
            // A slot-leased sequence decodes through the shared pool graph, so its own
            // program position is frozen at bind time and the lease cursor is authoritative.
            let position = state
                .slot
                .as_ref()
                .map_or_else(|| state.program.position(), |lease| lease.position);
            if state.poisoned
                || position != state.history.len()
                || work.token_count != delta.len()
                || task.tokens.readout() == OutputReadout::Full
                    && state.readout != OutputReadout::Full
            {
                return Err(Error::invalid("CUDA task/state/cursor/readout mismatch"));
            }
        }
        Ok(())
    }
}

pub(super) fn check_program(
    (bound_model, graph, operations, workspace): (
        &ModelIr,
        &Shared<DataflowGraph>,
        &Shared<Vec<CompiledOp>>,
        u64,
    ),
    model: &ModelIr,
    program: &ExecutionProgram,
) -> Result<()> {
    let same_model = ptr::eq(model, bound_model) || model == bound_model;
    if !same_model
        || program.backend != BackendKind::Cuda
        || program.model != model.id
        || program.precision != PrecisionPlan::f32()
        || program.dataflow != *graph
        || program.operations != *operations
        || program.workspace_bytes != workspace
    {
        return Err(Error::invalid("CUDA program/model/kernel mismatch"));
    }
    Ok(())
}
