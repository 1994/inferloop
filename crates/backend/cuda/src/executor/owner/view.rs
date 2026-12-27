//! Committed host inspection remains available while the executor is suspended.
use super::super::{CudaExecutor, PoolInspection};
use super::CudaBackend;
use crate::features::feature;
use crate::loading::LoadedVision;
use crate::resident::profile::TIMING_VARIANTS;
use infer_core::{Error, ProgramId, Result, StateId};
use infer_ir::{
    ExecutionProfileInspection, ExecutionProgram, KvCacheInspection, ModelIr, PageGrowth,
    PrefillGeometry,
};
use infer_spi::{BackendDescription, BackendFeatures};
use std::collections::BTreeMap;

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
    pub description: BackendDescription,
    pub profile: ExecutionProfileInspection,
    pub free: Option<u64>,
    pub capacity: Option<u64>,
    pub active_budget: u64,
    pub kv: Option<KvCacheInspection>,
    pub pool: PoolInspection,
    pub prefix: (u64, u64, u64, usize),
    pub starts_without_pool: bool,
    pub states: BTreeMap<StateId, StateView>,
}
/// The facts of `executor` that hold until it is dropped.
fn describe(executor: &CudaExecutor) -> Result<BackendDescription> {
    Ok(BackendDescription {
        identity: executor.identity.clone(),
        capabilities: executor.capabilities.clone(),
        formats: CudaBackend::FORMATS,
        features: BackendFeatures::declare(feature),
        device: Some(executor.device_identity()?),
        kernel_matrix: Some(executor.kernel_matrix()),
        state_recipe: Some(executor.loaded.state_recipe().clone()),
        state_budget_bytes: Some(executor.state_budget_bytes()),
        weight_backed_dataflow: true,
        multimodal: executor.loaded.encodes_media(),
        snapshots_inside_chunk: executor.snapshots_inside_chunk(),
        image_preprocessing: executor
            .loaded
            .vision()
            .and_then(LoadedVision::image_preprocessing),
        device_timing_variants: TIMING_VARIANTS
            .iter()
            .map(|&name| name.to_owned())
            .collect(),
    })
}
impl View {
    pub(super) fn new(executor: &CudaExecutor) -> Result<Self> {
        let mut view = Self {
            model: executor.model().clone(),
            program: executor.compile(ProgramId::ONE)?,
            description: describe(executor)?,
            profile: executor.execution_profile(),
            free: None,
            capacity: None,
            active_budget: 0,
            kv: None,
            pool: executor.pool_inspection(),
            prefix: executor.prefix_inspection(),
            starts_without_pool: executor.starts_without_pool(),
            states: BTreeMap::new(),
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
        executor.refresh_execution_profile(&mut self.profile);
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
                    existing.cursor = state.tokens.len();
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
                            cursor: state.tokens.len(),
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
                existing.capacity = state.record.capacity;
                existing.cursor = state.record.tokens.len();
                existing.growth = growth;
                existing.geometry = geometry;
                existing.program_width = program_width;
                existing.poisoned = state.poisoned;
            } else {
                self.states.insert(
                    *id,
                    StateView {
                        capacity: state.record.capacity,
                        cursor: state.record.tokens.len(),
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
