//! `BackendProvider` adaptation; lifecycle helpers live alongside their owning subsystem.
use super::{MetalBackend, MetalTicket};
use crate::features;
use infer_core::{DeviceId, Error, Result, StateId};
use infer_executor::SpeculationSession;
use infer_ir::GroupedIntFormat;
use infer_ir::{
    DType, DeviceBackend, DeviceCapabilities, ExecutionProgram, ExecutionTask, ExecutionTiming,
    HardwareKernelMatrix, KernelTierCapability, KernelTierStatus, KvCacheInspection,
    MetalCapabilities, ModelIr, PageGrowth, StepPlan, TaskOutput, TimingSource,
};
use infer_spi::{BackendProvider, StateReservation};
use std::sync::Arc;

impl MetalBackend {
    /// Checkpoint formats and weight encodings this backend executes: dense storage, every GGML
    /// grouped-integer family and MLX affine groups (decoded by the projection and embedding
    /// kernels).
    pub const FORMATS: infer_ir::BackendFormats = infer_ir::BackendFormats {
        checkpoints: &[
            infer_ir::CheckpointFormat::Safetensors,
            infer_ir::CheckpointFormat::Gguf,
            infer_ir::CheckpointFormat::Mlx,
        ],
        encodings: &[
            infer_ir::ExecutableEncoding::Dense,
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q4_0),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q4_1),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q5_0),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q5_1),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q8_0),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q4K),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q5K),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q6K),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Iq4Nl),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Iq4Xs),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Iq2Xxs),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Iq2Xs),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Iq2S),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Iq3Xxs),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Iq1S),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Mxfp4),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Nvfp4),
            infer_ir::ExecutableEncoding::GroupedInt(GroupedIntFormat::Q2_0),
            infer_ir::ExecutableEncoding::MlxAffine,
        ],
    };
}

impl BackendProvider for MetalBackend {
    /// The prompt chunk width the scratch was sized for; Metal has no captured graphs, pools,
    /// speculation or funded concurrency to report.
    fn execution_profile(&self) -> Option<infer_ir::ExecutionProfileInspection> {
        Some(infer_ir::ExecutionProfileInspection {
            concurrency: None,
            prefill_width: self.executor.backend.config.prefill_chunk_tokens,
            pooled_prefill_width: None,
            batch_width: 1,
            draft_depth: self.draft_depth(),
            automatic_prefill: !self.executor.backend.config.explicit_prefill_chunk,
            arena_budget_bytes: self.executor.backend.scratch_bytes,
            attention_profile: String::new(),
            precise_prefix_positions: None,
            kernel_dispatches: self.executor.backend.kernel_dispatches.clone(),
            vendor_libraries: Vec::new(),
            compile_report: self.executor.backend.compile_report.clone(),
        })
    }
    type Ticket = MetalTicket;
    fn begin_resource(
        &mut self,
        command: infer_spi::ResourceCommand,
    ) -> Result<infer_spi::ResourceTicket> {
        let (ticket, reply) = self.executor.backend.resources.channel()?;
        let _ = reply.send(infer_spi::execute_resource(self, command));
        Ok(ticket)
    }
    fn weight_backed_dataflow(&self) -> bool {
        true
    }
    fn identity(&self) -> &str {
        self.executor.identity()
    }
    fn supports_control_checkpoint(&self) -> bool {
        true
    }
    fn supports_multimodal(&self) -> bool {
        self.executor.backend.vision.is_some()
    }
    fn formats(&self) -> infer_ir::BackendFormats {
        Self::FORMATS
    }
    fn device_identity(&self) -> Option<infer_ir::DeviceIdentity> {
        // One system device, addressed by no PCI slot; its family is the backend itself.
        Some(infer_ir::DeviceIdentity {
            ordinal: 0,
            name: self.device_name().to_owned(),
            architecture: "metal".into(),
            pci_address: None,
            memory_bytes: self.executor.backend.config.memory_bytes,
        })
    }
    fn kernel_matrix(&self) -> Option<HardwareKernelMatrix> {
        let tier = |name: &str, status: KernelTierStatus| KernelTierCapability {
            tier: name.to_owned(),
            status,
        };
        Some(HardwareKernelMatrix {
            architecture: "metal".into(),
            tiers: vec![
                tier("metal_shaders", KernelTierStatus::Active),
                tier("simdgroup_matrix", KernelTierStatus::Active),
                tier("unified_memory_kv", KernelTierStatus::Active),
                tier("speculation", KernelTierStatus::Active),
                tier(
                    "multimodal",
                    if self.supports_multimodal() {
                        KernelTierStatus::Active
                    } else {
                        KernelTierStatus::Unsupported
                    },
                ),
            ],
        })
    }
    fn capabilities(&self) -> DeviceCapabilities {
        DeviceCapabilities {
            backend: DeviceBackend::Metal(MetalCapabilities {
                simd_width: self.executor.device.simd_width(),
            }),
            device: DeviceId::ONE,
            compute_dtypes: vec![DType::F32],
            memory_bytes: self.executor.backend.config.memory_bytes,
            unified_memory: true,
            profiling: true,
            speculation: self.speculation_capability(),
        }
    }
    fn speculation_capability(&self) -> infer_ir::SpeculationCapability {
        infer_ir::SpeculationCapability {
            draft_depth: self.draft_depth(),
            greedy_only: false,
            media_prefill: false,
        }
    }
    fn state_recipe(&self) -> Option<&infer_ir::StateRecipe> {
        self.executor.state_recipe()
    }
    fn state_reservation_bytes(&self, request: StateReservation<'_>) -> Result<Option<u64>> {
        let base = self
            .executor
            .state_reservation_bytes(request.capacity_tokens, request.readout)?;
        let media = match (request.media, self.executor.backend.vision.as_deref()) {
            (Some(plan), Some(vision)) => vision.footprint(plan)?,
            (Some(_), None) => {
                return Err(Error::unsupported("model has no bound vision encoder"));
            }
            (None, _) => 0,
        };
        let draft_ring = self
            .executor
            .backend
            .block_draft
            .as_deref()
            .map_or(0, super::block_draft::MetalBlockDraft::ring_bytes);
        base.checked_add(media)
            .and_then(|total| total.checked_add(draft_ring))
            .map(Some)
            .ok_or_else(|| Error::invalid("Metal state reservation overflow"))
    }
    fn free_state_bytes(&self) -> Result<Option<u64>> {
        let used = self
            .base_bytes()?
            .checked_add(self.executor.backend.config.probe_bytes)
            .and_then(|n| n.checked_add(self.inspect().reserved_bytes))
            .ok_or_else(|| Error::invalid("Metal state budget overflow"))?;
        Ok(Some(
            self.executor
                .backend
                .config
                .memory_bytes
                .saturating_sub(used),
        ))
    }
    fn kv_cache(&self) -> Option<KvCacheInspection> {
        self.executor.kv_cache()
    }
    fn state_page_growth(&self, state: StateId) -> Result<Option<PageGrowth>> {
        self.executor.state_page_growth(state)
    }
    fn supports_recompute_preemption(&self) -> bool {
        true
    }
    fn feature(&self, feature: infer_spi::BackendFeature) -> infer_spi::FeatureSupport {
        features::feature(feature)
    }
    fn reusable_prefix_for(&self, state: StateId, tokens: &[u32], maximum: usize) -> usize {
        self.executor.reusable_prefix_for(state, tokens, maximum)
    }
    fn reusable_prefix(&self, tokens: &[u32], maximum: usize) -> usize {
        self.executor.reusable_prefix(tokens, maximum)
    }
    fn reuse_prefix(&mut self, id: StateId, tokens: &[u32], maximum: usize) -> Result<usize> {
        self.executor.reuse_prefix(id, tokens, maximum)
    }

    fn set_waker(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.executor.set_waker(wake);
    }

    fn device_timing(&self, ticket: &MetalTicket) -> Option<infer_ir::DeviceTimingSample> {
        self.executor.device_timing(&ticket.0)
    }

    fn completion_timing(&self, ticket: &MetalTicket) -> Option<ExecutionTiming> {
        self.executor
            .completion_timing(&ticket.0, TimingSource::MetalGpu)
    }
    fn execution_graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        self.executor.execution_graph(model)
    }
    fn validate_program(&self, model: &ModelIr, p: &ExecutionProgram) -> Result<()> {
        self.provider_validate_program(model, p)
    }

    fn reserve_state(&mut self, id: StateId, request: StateReservation<'_>) -> Result<()> {
        self.provider_reserve_state_for(id, request.capacity_tokens, request.readout)?;
        let depth = self.draft_depth();
        if let Some(sequence) = self.executor.arena.sequence_mut(id) {
            sequence.session = request.session;
            sequence.speculation = (depth > 0).then(|| SpeculationSession::new(depth));
        }
        if let Some(mtp) = self.executor.backend.mtp.as_mut() {
            mtp.reserve_state(id, request.capacity_tokens)?;
        }
        if let Some(draft) = self.executor.backend.block_draft.as_mut() {
            draft.reserve_state(&self.executor.device, id)?;
        }
        Ok(())
    }

    fn reset_state(&mut self, id: StateId) -> Result<()> {
        self.executor.reset_state(id)?;
        self.executor.backend.media_states.remove(&id);
        self.executor.backend.media_rotary.remove(&id);
        if let Some(mtp) = self.executor.backend.mtp.as_mut() {
            mtp.reset_state(id)?;
        }
        if let Some(draft) = self.executor.backend.block_draft.as_mut() {
            draft.reset_state(id);
        }
        Ok(())
    }

    fn release_state(&mut self, id: StateId) -> Result<()> {
        self.executor.release_state(id)?;
        self.executor.backend.media_states.remove(&id);
        self.executor.backend.media_rotary.remove(&id);
        if let Some(mtp) = self.executor.backend.mtp.as_mut() {
            mtp.release_state(id)?;
        }
        if let Some(draft) = self.executor.backend.block_draft.as_mut() {
            draft.release_state(id);
        }
        Ok(())
    }

    fn submit(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: Vec<ExecutionTask>,
    ) -> Result<MetalTicket> {
        self.submit_borrowed(program, step, &tasks)
    }
    fn submit_borrowed(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<MetalTicket> {
        self.provider_submit_borrowed(program, step, tasks)
    }

    fn recycle_output(&mut self, state: StateId, output: infer_ir::ModelOutput) -> Result<()> {
        self.executor.recycle_output(state, output)
    }
    fn recycle_batch(&mut self, outputs: Vec<TaskOutput>) -> Result<()> {
        self.executor.recycle_batch(outputs)
    }
    fn poll(&mut self, t: &mut MetalTicket) -> Result<Option<Vec<TaskOutput>>> {
        self.provider_poll(t)
    }

    fn capture_execution_state(&mut self) -> Result<Option<Vec<u8>>> {
        self.provider_capture_execution_state()
    }

    fn restore_execution_state(&mut self, data: Option<&[u8]>) -> Result<()> {
        self.provider_restore_execution_state(data)
    }

    fn validate_state_ownership(&self, states: &[(StateId, usize, usize)]) -> Result<()> {
        self.provider_validate_state_ownership(states)
    }
}
