//! Committed host inspection remains available while the executor is suspended.
use super::super::{CudaExecutor, PoolInspection};
use crate::loading::LoadedVision;
use infer_core::{Error, ProgramId, Result, StateId};
use infer_ir::{
    DeviceCapabilities, ExecutionProfileInspection, ExecutionProgram, HardwareKernelMatrix,
    KvCacheInspection, ModelIr, PageGrowth, PrefillGeometry, StateRecipe, TaskOutput,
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
    pub state_recipe: StateRecipe,
    pub identity: String,
    pub capabilities: DeviceCapabilities,
    pub device: infer_ir::DeviceIdentity,
    pub kernel_matrix: HardwareKernelMatrix,
    pub profile: ExecutionProfileInspection,
    pub free: Option<u64>,
    pub capacity: Option<u64>,
    pub active_budget: u64,
    pub kv: Option<KvCacheInspection>,
    pub pool: PoolInspection,
    pub prefix: (u64, u64, u64, usize),
    pub multimodal: bool,
    pub snapshots_inside_chunk: bool,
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
            state_recipe: executor.loaded.state_recipe().clone(),
            identity: executor.identity.clone(),
            capabilities: executor.capabilities.clone(),
            device: executor.device_identity()?,
            kernel_matrix: executor.kernel_matrix(),
            profile: executor.execution_profile(),
            free: None,
            capacity: None,
            active_budget: 0,
            kv: None,
            pool: executor.pool_inspection(),
            prefix: executor.prefix_inspection(),
            multimodal: executor.loaded.encodes_media(),
            snapshots_inside_chunk: executor.snapshots_inside_chunk(),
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
        let (free, capacity) = executor.state_funding()?;
        self.free = Some(free);
        self.capacity = Some(capacity);
        self.active_budget = executor.active_budget()?;
        self.kv = if executor.loaded.is_encoder() {
            None
        } else {
            Some(executor.kv_cache())
        };
        self.pool = executor.pool_inspection();
        self.prefix = executor.prefix_inspection();
        self.multimodal = executor.loaded.encodes_media();
        self.profile = executor.execution_profile();
        self.refresh_states(executor)
    }
    /// Refresh only step-mutable inspection fields after a completed execution step.
    ///
    /// Steady-state decode steps replay already-allocated graphs and do not change device
    /// memory funding or the execution profile; skipping `cuMemGetInfo` and profile string
    /// clones removes ~35 us of host latency per token while re-querying whenever prefix
    /// publication or active state budgets actually change.
    pub(super) fn refresh_after_step(&mut self, executor: &CudaExecutor) -> Result<()> {
        let prefix = executor.prefix_inspection();
        let active_budget = executor.active_budget()?;
        if prefix.2 != self.prefix.2
            || active_budget != self.active_budget
            || self.free.is_none()
            || self.capacity.is_none()
        {
            let (free, capacity) = executor.state_funding()?;
            self.free = Some(free);
            self.capacity = Some(capacity);
            self.active_budget = active_budget;
        }
        self.kv = if executor.loaded.is_encoder() {
            None
        } else {
            Some(executor.kv_cache())
        };
        self.pool = executor.pool_inspection();
        self.prefix = prefix;
        self.refresh_states(executor)
    }
    fn refresh_states(&mut self, executor: &CudaExecutor) -> Result<()> {
        if executor.loaded.is_encoder() {
            self.states
                .retain(|id, _| executor.encoder_states.contains_key(id));
            for (id, state) in &executor.encoder_states {
                if let Some(existing) = self.states.get_mut(id) {
                    existing.capacity = state.capacity;
                    existing.cursor = state.history.len();
                    existing.growth = None;
                    existing.geometry = PrefillGeometry {
                        width: state.capacity,
                        narrow_width: 0,
                    };
                    existing.program_width = state.capacity;
                    existing.poisoned = false;
                } else {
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
            }
            return Ok(());
        }
        self.states.retain(|id, _| executor.states.contains_key(id));
        for (id, state) in &executor.states {
            let growth = executor.state_page_growth(*id)?;
            let geometry = executor.prefill_geometry_for(*id)?;
            let program_width = executor.prefill_width_for(*id)?;
            if let Some(existing) = self.states.get_mut(id) {
                existing.capacity = state.capacity;
                existing.cursor = state.history.len();
                existing.growth = growth;
                existing.geometry = geometry;
                existing.program_width = program_width;
                existing.poisoned = state.poisoned;
            } else {
                self.states.insert(
                    *id,
                    StateView {
                        capacity: state.capacity,
                        cursor: state.history.len(),
                        growth,
                        geometry,
                        program_width,
                        poisoned: state.poisoned,
                    },
                );
            }
        }
        Ok(())
    }
}
