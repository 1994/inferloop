use super::CudaBackend;
use crate::executor::{CudaTicket, submission::TicketState, validation::check_program};
use crate::features;
use crate::resident::profile::TIMING_VARIANTS;
use infer_core::{Error, ErrorCode, Result, StateId};
use infer_ir::ExecutableEncoding::GroupedInt;
use infer_ir::{
    DeviceCapabilities, ExecutionProgram, ExecutionTask, ExecutionTiming, GroupedIntFormat,
    ModelIr, PageGrowth, PrefillGeometry, StepPlan, TaskOutput, TimingSource,
};
use infer_spi::{BackendProvider, StateReservation};
use std::collections::BTreeSet;
use std::{mem::take, sync::Arc};
impl CudaBackend {
    /// Checkpoint formats and weight encodings this backend executes.
    pub const FORMATS: infer_ir::BackendFormats = infer_ir::BackendFormats {
        checkpoints: &[
            infer_ir::CheckpointFormat::Safetensors,
            infer_ir::CheckpointFormat::Gguf,
        ],
        encodings: &[
            infer_ir::ExecutableEncoding::Dense,
            infer_ir::ExecutableEncoding::Fp8,
            infer_ir::ExecutableEncoding::Nvfp4,
            GroupedInt(GroupedIntFormat::Q4_0),
            GroupedInt(GroupedIntFormat::Q4_1),
            GroupedInt(GroupedIntFormat::Q5_0),
            GroupedInt(GroupedIntFormat::Q5_1),
            GroupedInt(GroupedIntFormat::Q8_0),
            GroupedInt(GroupedIntFormat::Q4K),
            GroupedInt(GroupedIntFormat::Q5K),
            GroupedInt(GroupedIntFormat::Q6K),
            GroupedInt(GroupedIntFormat::Iq4Nl),
            GroupedInt(GroupedIntFormat::Iq4Xs),
        ],
    };
}

impl BackendProvider for CudaBackend {
    type Ticket = CudaTicket;
    fn identity(&self) -> &str {
        &self.view.identity
    }
    fn weight_backed_dataflow(&self) -> bool {
        true
    }
    fn supports_multimodal(&self) -> bool {
        self.view.multimodal
    }
    fn image_preprocessing(&self) -> Option<Arc<dyn infer_spi::ImagePreprocessing>> {
        self.view.image_preprocessing.clone()
    }
    fn capabilities(&self) -> DeviceCapabilities {
        self.view.capabilities.clone()
    }
    fn formats(&self) -> infer_ir::BackendFormats {
        Self::FORMATS
    }
    fn speculation_capability(&self) -> infer_ir::SpeculationCapability {
        self.view.capabilities.speculation
    }
    fn execution_profile(&self) -> Option<infer_ir::ExecutionProfileInspection> {
        Some(self.view.profile.clone())
    }
    fn device_identity(&self) -> Option<infer_ir::DeviceIdentity> {
        Some(self.view.device.clone())
    }
    fn kernel_matrix(&self) -> Option<infer_ir::HardwareKernelMatrix> {
        Some(self.view.kernel_matrix.clone())
    }
    fn control_ready(&self) -> bool {
        !self.busy && self.fatal.is_none()
    }
    fn maintenance(&mut self) -> Result<()> {
        self.fatal
            .as_ref()
            .map_or(Ok(()), |error| Err(error.clone()))
    }
    fn set_waker(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.notification.set_waker(wake);
    }
    fn execution_graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        if model != self.model() {
            return Err(Error::invalid("execution graph model mismatch"));
        }
        Ok(self.view.program.dataflow.clone())
    }
    fn validate_program(&self, model: &ModelIr, program: &ExecutionProgram) -> Result<()> {
        let expected = &self.view.program;
        check_program(
            (
                &self.view.model,
                &expected.dataflow,
                &expected.operations,
                expected.workspace_bytes,
            ),
            model,
            program,
        )
    }
    fn prepare_state_reservation(&mut self, request: StateReservation<'_>) -> Result<()> {
        self.control(|executor| {
            if request.media.is_some() {
                executor
                    .prepare_state_reservation_for_media(request.capacity_tokens, request.readout)
            } else {
                executor.prepare_state_reservation(request.capacity_tokens, request.readout)
            }
        })
    }
    fn state_reservation_bytes(&self, request: StateReservation<'_>) -> Result<Option<u64>> {
        let executor = self.idle()?;
        request.media.map_or_else(
            || executor.state_reservation_bytes_for(request.capacity_tokens, request.readout),
            |media| {
                executor.state_reservation_bytes_for_media(
                    request.capacity_tokens,
                    request.readout,
                    media,
                )
            },
        )
    }
    fn state_recipe(&self) -> Option<&infer_ir::StateRecipe> {
        Some(&self.view.state_recipe)
    }
    fn state_budget_bytes(&self) -> Result<Option<u64>> {
        Ok(Some(self.idle()?.state_budget_bytes()))
    }
    fn state_capacity_bytes(&self) -> Result<Option<u64>> {
        Ok(self.view.capacity)
    }
    fn free_state_bytes(&self) -> Result<Option<u64>> {
        Ok(self.view.free)
    }
    fn kv_cache(&self) -> Option<infer_ir::KvCacheInspection> {
        self.view.kv.clone()
    }
    fn state_page_growth(&self, state: StateId) -> Result<Option<PageGrowth>> {
        Ok(self.view.state(state)?.growth)
    }
    /// Pooled sequences lease KV pages as they grow, so a full pool can only make progress
    /// by resetting a sequence and prefilling it again later; reset returns its pages.
    fn supports_recompute_preemption(&self) -> bool {
        true
    }
    fn snapshots_inside_chunk(&self) -> bool {
        self.view.snapshots_inside_chunk
    }
    fn feature(&self, feature: infer_spi::BackendFeature) -> infer_spi::FeatureSupport {
        features::feature(feature)
    }
    fn state_prefill_geometry(&self, state: StateId) -> Result<Option<PrefillGeometry>> {
        self.prefill_geometry_for(state).map(Some)
    }
    fn reserve_state(&mut self, state: StateId, request: StateReservation<'_>) -> Result<()> {
        self.control(|executor| {
            if let Some(media) = request.media {
                executor.reserve_media(state, request.capacity_tokens, request.readout, media)?;
            } else {
                executor.reserve(state, request.capacity_tokens, request.readout, true)?;
            }
            executor.set_session(state, request.session);
            if let Err(error) = executor.prepare_execution() {
                executor.release(state)?;
                return Err(error);
            }
            Ok(())
        })
    }
    fn reset_state(&mut self, state: StateId) -> Result<()> {
        self.control(|executor| executor.reset(state))
    }
    fn release_state(&mut self, state: StateId) -> Result<()> {
        self.control(|executor| executor.release(state))
    }
    fn finish_state(&mut self, state: StateId, kept: infer_ir::FinishedState) -> Result<()> {
        self.control(|executor| executor.finish(state, kept))
    }
    fn reuse_prefix_shared(
        &mut self,
        state: StateId,
        tokens: infer_ir::TokenBuffer,
        maximum: usize,
    ) -> Result<usize> {
        self.control(|executor| executor.reuse_prefix_shared(state, &tokens, maximum))
    }
    fn validate_state_ownership(&self, states: &[(StateId, usize, usize)]) -> Result<()> {
        if !self.busy
            && let Some(executor) = &self.ready
        {
            return executor.ownership(states);
        }

        if states.len() != self.view.states.len()
            || states
                .iter()
                .map(|entry| entry.0)
                .collect::<BTreeSet<_>>()
                .len()
                != states.len()
            || states.iter().any(|(id, capacity, cursor)| {
                self.view.states.get(id).is_none_or(|state| {
                    state.poisoned || state.capacity != *capacity || state.cursor != *cursor
                })
            })
        {
            return Err(Error::invariant("CUDA state ownership mismatch"));
        }
        Ok(())
    }
    fn submit(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: Vec<ExecutionTask>,
    ) -> Result<CudaTicket> {
        self.start(program, step, tasks)
    }
    fn submit_borrowed(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<CudaTicket> {
        self.idle()?;
        let mut owned = take(&mut self.recycled_tasks);
        owned.extend_from_slice(tasks);
        self.start(program, step, owned)
    }
    fn completion_timing(&self, ticket: &CudaTicket) -> Option<ExecutionTiming> {
        Some(ExecutionTiming {
            elapsed_us: ticket.device_us?,
            source: TimingSource::CudaGpu,
        })
    }
    fn device_timing(&self, ticket: &CudaTicket) -> Option<infer_ir::DeviceTimingSample> {
        ticket.device_timing.clone()
    }
    fn device_timing_variants(&self) -> Vec<String> {
        TIMING_VARIANTS
            .iter()
            .map(|&name| name.to_owned())
            .collect()
    }
    fn poll(&mut self, ticket: &mut CudaTicket) -> Result<Option<Vec<TaskOutput>>> {
        if !Arc::ptr_eq(&self.owner, &ticket.owner)
            || ticket.generation != self.generation
            || matches!(ticket.state, TicketState::Consumed)
            || !self.busy
        {
            return Err(Error::invalid("foreign or consumed CUDA completion"));
        }
        self.progress()?;
        if let Some(error) = &self.fatal {
            ticket.state = TicketState::Consumed;
            return Err(error.clone());
        }
        let Some(result) = self.view.result.take() else {
            return Ok(None);
        };
        ticket.state = TicketState::Consumed;
        ticket.device_us = self.view.device_us.take();
        ticket.device_timing = self.view.device_timing.take();
        self.busy = false;
        let result = if let Some(executor) = self.ready.as_deref() {
            let refresh = self.view.refresh_after_step(executor);
            result.and_then(|outputs| refresh.map(|()| outputs))
        } else {
            Err(Error::invariant("completed CUDA executor missing"))
        };
        if let Err(error) = &result
            && error.code == ErrorCode::Backend
        {
            self.fatal = Some(error.clone());
        }
        result.map(Some)
    }
}
