//! Committed host inspection remains available while the executor is suspended.
use super::super::{CudaExecutor, PoolInspection};
use crate::loading::LoadedVision;
use infer_core::{Error, ProgramId, Result, StateId};
use infer_ir::{
    DeviceCapabilities, ExecutionProfileInspection, ExecutionProgram, KvCacheInspection, ModelIr,
    PageGrowth, PrefillGeometry, TaskOutput,
};
use infer_spi::ImagePreprocessing;
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) struct StateView {
    pub capacity: usize,
    pub cursor: usize,
    pub growth: Option<PageGrowth>,
    pub geometry: PrefillGeometry,
    pub program_width: usize,
    pub poisoned: bool,
}
pub(super) struct View {
    pub model: ModelIr,
    pub program: ExecutionProgram,
    pub identity: String,
    pub capabilities: DeviceCapabilities,
    pub device: infer_ir::DeviceIdentity,
    pub profile: ExecutionProfileInspection,
    pub free: Option<u64>,
    pub capacity: Option<u64>,
    pub kv: Option<KvCacheInspection>,
    pub pool: PoolInspection,
    pub prefix: (u64, u64, u64, usize),
    pub multimodal: bool,
    pub image_preprocessing: Option<Arc<dyn ImagePreprocessing>>,
    pub states: BTreeMap<StateId, StateView>,
    pub result: Option<Result<Vec<TaskOutput>>>,
    pub device_us: Option<u64>,
    pub device_timing: Option<infer_ir::DeviceTimingSample>,
}
impl View {
    pub(super) fn new(executor: &CudaExecutor) -> Result<Self> {
        let mut view = Self {
            model: executor.model().clone(),
            program: executor.compile(ProgramId::ONE)?,
            identity: executor.identity.clone(),
            capabilities: executor.capabilities.clone(),
            device: executor.device_identity()?,
            profile: executor.execution_profile(),
            free: None,
            capacity: None,
            kv: None,
            pool: executor.pool_inspection(),
            prefix: executor.prefix_inspection(),
            multimodal: executor.loaded.vision().is_some() || executor.loaded.encoder_has_vision(),
            image_preprocessing: executor
                .loaded
                .vision()
                .and_then(LoadedVision::image_preprocessing),
            states: BTreeMap::new(),
            result: None,
            device_us: None,
            device_timing: None,
        };
        view.refresh(executor)?;
        Ok(view)
    }
    pub(super) fn state(&self, id: StateId) -> Result<&StateView> {
        self.states
            .get(&id)
            .ok_or_else(|| Error::invalid("unknown CUDA state"))
    }
    pub(super) fn refresh(&mut self, executor: &CudaExecutor) -> Result<()> {
        self.free = executor.free_state_bytes()?;
        self.capacity = executor.state_capacity_bytes()?;
        self.kv = if executor.loaded.is_encoder() {
            None
        } else {
            Some(executor.kv_cache())
        };
        self.pool = executor.pool_inspection();
        self.prefix = executor.prefix_inspection();
        self.multimodal =
            executor.loaded.vision().is_some() || executor.loaded.encoder_has_vision();
        self.profile = executor.execution_profile();
        if executor.loaded.is_encoder() {
            self.states
                .retain(|id, _| executor.encoder_states.contains_key(id));
            for (id, state) in &executor.encoder_states {
                self.states.insert(
                    *id,
                    StateView {
                        capacity: state.capacity,
                        cursor: state.history.len(),
                        growth: None,
                        geometry: PrefillGeometry {
                            width: state.capacity,
                            narrow_width: 0,
                        },
                        program_width: state.capacity,
                        poisoned: false,
                    },
                );
            }
            return Ok(());
        }
        self.states.retain(|id, _| executor.states.contains_key(id));
        for (id, state) in &executor.states {
            self.states.insert(
                *id,
                StateView {
                    capacity: state.capacity,
                    cursor: state.history.len(),
                    growth: executor.state_page_growth(*id)?,
                    geometry: executor.prefill_geometry_for(*id)?,
                    program_width: executor.prefill_width_for(*id)?,
                    poisoned: state.poisoned,
                },
            );
        }
        Ok(())
    }
}
