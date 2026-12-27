//! A persistent device-contract double isolates Engine CPU allocations from native driver allocations.
use infer_core::{DeviceId, Error, Result, StateId, map::BoundedMap};
use infer_ir::{
    DeviceCapabilities, ExecutionProgram, ExecutionTask, ModelIr, ModelOutput, OutputReadout,
    StepPlan, TaskOutput,
};
use infer_model_recipes::decoder::lower;
use infer_spi::{
    BackendDescription, BackendFeature, BackendFeatures, BackendProvider, FeatureSupport,
};
use std::sync::Arc;
struct State {
    output: Option<ModelOutput>,
}
pub struct Backend {
    states: BoundedMap<StateId, State>,
    outputs: Vec<ModelOutput>,
    batches: Vec<Vec<TaskOutput>>,
    resources: infer_spi::ResourcePool,
    vocabulary: usize,
    description: BackendDescription,
}
pub struct Ticket(Option<Vec<TaskOutput>>);
impl Backend {
    pub fn new(requests: usize, batch: usize, vocabulary: usize) -> Result<Self> {
        Ok(Self {
            states: BoundedMap::new(requests)?,
            outputs: (0..requests)
                .map(|_| ModelOutput {
                    next_token: None,
                    logits: vec![1.0; vocabulary],
                    hidden: Vec::new(),
                    // The output stage pushes decided tokens into this buffer, so it must
                    // arrive with capacity and never grow on a hot path.
                    tokens: Vec::with_capacity(8),
                    audio_pcm24k: Vec::new(),
                })
                .collect(),
            batches: (0..4).map(|_| Vec::with_capacity(batch)).collect(),
            resources: infer_spi::ResourcePool::new(requests + 4)?,
            vocabulary,
            description: describe(),
        })
    }
}
fn capabilities() -> DeviceCapabilities {
    // A planning sample, not a claim that a device exists: this backend is a device-contract
    // double that runs no model, and the engine only reads the descriptor to plan.
    DeviceCapabilities {
        backend: infer_ir::DeviceBackend::Cuda(infer_ir::NvidiaCapabilities {
            architecture: infer_ir::NvidiaArchitecture {
                compute_major: 12,
                compute_minor: 0,
                multiprocessors: 170,
            },
            tensor_core_generation: Some(5),
            warp_size: 32,
            graphs: true,
            tma: true,
            clusters: true,
            pinned_transfer: true,
            cuda_ipc: true,
            nvlink: false,
            gpu_direct: false,
        }),
        device: DeviceId::ONE,
        // These three match what this backend reported before, so the measured allocation
        // profile stays comparable.
        compute_dtypes: vec![infer_ir::DType::F32],
        memory_bytes: 0,
        unified_memory: true,
        profiling: false,
        speculation: infer_ir::SpeculationCapability::default(),
    }
}
/// The facts of a device-contract double that loads no checkpoint and binds no model.
fn describe() -> BackendDescription {
    BackendDescription {
        identity: "persistent-device-contract-double".to_owned(),
        capabilities: capabilities(),
        formats: infer_ir::BackendFormats::default(),
        features: BackendFeatures::declare(|feature| match feature {
            BackendFeature::RecomputePreemption => FeatureSupport::Implemented,
            _ => FeatureSupport::Unsupported {
                reason: "device-contract double",
            },
        }),
        device: None,
        kernel_matrix: None,
        state_recipe: None,
        state_budget_bytes: None,
        weight_backed_dataflow: false,
        multimodal: false,
        snapshots_inside_chunk: false,
        image_preprocessing: None,
        device_timing_variants: Vec::new(),
    }
}
impl BackendProvider for Backend {
    type Ticket = Ticket;
    fn description(&self) -> &BackendDescription {
        &self.description
    }
    fn execution_graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        lower(model)
    }
    fn validate_program(&self, _: &ModelIr, _: &ExecutionProgram) -> Result<()> {
        Ok(())
    }
    fn begin_resource(
        &mut self,
        command: infer_spi::ResourceCommand,
    ) -> Result<infer_spi::ResourceTicket> {
        let (ticket, reply) = self.resources.channel()?;
        let _ = reply.send(infer_spi::execute_resource(self, command));
        Ok(ticket)
    }
    fn reserve_state(
        &mut self,
        state: StateId,
        _request: infer_spi::StateReservation<'_>,
    ) -> Result<()> {
        let output = self
            .outputs
            .pop()
            .ok_or_else(|| Error::invariant("readback credit missing"))?;
        self.states.insert(
            state,
            State {
                output: Some(output),
            },
        )?;
        Ok(())
    }
    fn release_state(&mut self, state: StateId) -> Result<()> {
        let state = self
            .states
            .remove(&state)
            .ok_or_else(|| Error::invariant("release state missing"))?;
        if let Some(output) = state.output {
            self.outputs.push(output);
        }
        Ok(())
    }
    fn submit(
        &mut self,
        _: &ExecutionProgram,
        _step: &Arc<StepPlan>,
        tasks: &[ExecutionTask],
    ) -> Result<Ticket> {
        let mut batch = self
            .batches
            .pop()
            .ok_or_else(|| Error::invariant("batch credit missing"))?;
        for task in tasks {
            let state = self
                .states
                .get_mut(&task.state)
                .ok_or_else(|| Error::invariant("submit state missing"))?;
            let mut output = state
                .output
                .take()
                .ok_or_else(|| Error::invariant("readback still leased"))?;
            let readout = task.tokens.readout();
            output.logits.resize(
                if readout == OutputReadout::None {
                    0
                } else {
                    self.vocabulary
                },
                1.0,
            );
            batch.push(TaskOutput {
                request: task.request,
                output,
            });
        }
        Ok(Ticket(Some(batch)))
    }
    fn recycle_output(&mut self, state: StateId, output: ModelOutput) -> Result<()> {
        self.states
            .get_mut(&state)
            .ok_or_else(|| Error::invariant("recycle owner missing"))?
            .output = Some(output);
        Ok(())
    }
    fn recycle_batch(&mut self, mut outputs: Vec<TaskOutput>) -> Result<()> {
        outputs.clear();
        self.batches.push(outputs);
        Ok(())
    }
    fn poll(&mut self, ticket: &mut Ticket) -> Result<Option<Vec<TaskOutput>>> {
        Ok(ticket.0.take())
    }
}
