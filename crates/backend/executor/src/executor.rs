//! Shared owner of a backend's physical runtime state.
use super::arena::StateArena;
use super::flight::{StepFlight, StepTicket};
use super::io::IdleBufferIo;
use super::kv::KvElement;
use super::probes::ProbeRing;
use super::readout::OutputPool;
use infer_core::{Error, ErrorCode, Result, StateId, TensorId};
use infer_gpu_api::Device;
use infer_ir::{
    DataflowGraph, DeviceTimingSample, ExecutionTiming, KvCacheInspection, ModelIr, ModelOutput,
    OutputReadout, PageGrowth, StateRecipe, TaskOutput, TensorSpec, TimingSource,
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Model-facing graph, tensor catalog and device identity shared by an executor.
pub struct ModelBinding {
    pub model: ModelIr,
    pub graph: DataflowGraph,
    pub specs: BTreeMap<TensorId, TensorSpec>,
    pub identity: String,
}

/// Per-executor device and runtime buffers grouped for construction.
pub struct RuntimeState<D: Device> {
    pub device: D,
    pub arena: StateArena<D>,
    pub flight: StepFlight,
    pub completion_pool: OutputPool,
    pub probes: ProbeRing,
    pub greedy: D::Buffer,
}

/// Core state an executor owns between steps: arena, flight, readout buffers, probes and the
/// greedy readout buffer.
pub struct Executor<D: Device, K> {
    pub device: D,
    pub arena: StateArena<D>,
    pub flight: StepFlight,
    pub completion_pool: OutputPool,
    pub probes: ProbeRing,
    pub greedy: D::Buffer,
    pub model: ModelIr,
    pub graph: DataflowGraph,
    pub specs: BTreeMap<TensorId, TensorSpec>,
    pub identity: String,
    pub backend: K,
    kv_element: KvElement,
}

impl<D: Device, K> Executor<D, K> {
    /// # Errors
    /// Rejects an arena whose KV element width disagrees with `kv_element`.
    pub fn new(
        runtime: RuntimeState<D>,
        binding: ModelBinding,
        backend: K,
        kv_element: KvElement,
    ) -> Result<Self> {
        let RuntimeState {
            device,
            arena,
            flight,
            completion_pool,
            probes,
            greedy,
        } = runtime;
        if arena.kv_element_bytes() != kv_element.bytes() {
            return Err(Error::invalid(
                "executor KV element width does not match the arena pool",
            ));
        }
        Ok(Self {
            device,
            arena,
            flight,
            completion_pool,
            probes,
            greedy,
            model: binding.model,
            graph: binding.graph,
            specs: binding.specs,
            identity: binding.identity,
            backend,
            kv_element,
        })
    }

    /// Stored precision of the arena's KV pool.
    #[must_use]
    pub const fn kv_element(&self) -> KvElement {
        self.kv_element
    }
}
impl<D: IdleBufferIo, K> Executor<D, K> {
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// # Errors
    /// Rejects a foreign model.
    pub fn execution_graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        if model != &self.model {
            return Err(Error::invalid("execution graph model mismatch"));
        }
        Ok(self.graph.clone())
    }

    #[must_use]
    pub const fn state_recipe(&self) -> Option<&StateRecipe> {
        Some(self.arena.state_recipe())
    }

    /// # Errors
    /// Rejects an in-flight transition or a failed arena reset.
    pub fn reset_state(&mut self, id: StateId) -> Result<()> {
        if self.flight.is_busy() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "execution scratch is in flight",
            ));
        }
        if self.arena.transfers_pending(&self.device)? {
            return Err(Error::new(
                ErrorCode::Conflict,
                "state transfer still in flight",
            ));
        }
        self.arena.reset(&self.device, id)
    }

    /// # Errors
    /// Rejects a state that still has device work or cannot be released.
    pub fn release_state(&mut self, id: StateId) -> Result<()> {
        if self.flight.has_inflight_state(id) {
            return Err(Error::new(
                ErrorCode::Conflict,
                "completion must precede release",
            ));
        }
        self.arena.release_sequence(id)
    }

    #[must_use]
    pub fn reusable_prefix_for(&self, state: StateId, tokens: &[u32], maximum: usize) -> usize {
        self.arena.reusable_prefix_for(state, tokens, maximum)
    }

    #[must_use]
    pub fn reusable_prefix(&self, tokens: &[u32], maximum: usize) -> usize {
        self.arena.reusable_prefix(tokens, maximum)
    }

    /// # Errors
    /// Rejects a frontier or page transition error from the arena.
    pub fn reuse_prefix(&mut self, id: StateId, tokens: &[u32], maximum: usize) -> Result<usize> {
        if !self.arena.has_kv() {
            return Ok(0);
        }
        self.arena.reuse_prefix(&self.device, id, tokens, maximum)
    }

    #[must_use]
    pub fn kv_cache(&self) -> Option<KvCacheInspection> {
        self.arena.has_kv().then(|| self.arena.kv_inspection())
    }

    /// # Errors
    /// Rejects a page-growth query for an unknown or busy state.
    pub fn state_page_growth(&self, state: StateId) -> Result<Option<PageGrowth>> {
        if !self.arena.has_kv() {
            return Ok(None);
        }
        self.arena.page_growth(state).map(Some)
    }

    /// # Errors
    /// Rejects an impossible state size.
    pub fn state_reservation_bytes(&self, capacity: usize, readout: OutputReadout) -> Result<u64> {
        self.arena.state_bytes(capacity, readout)
    }

    /// # Errors
    /// Rejects recycling output that does not belong to this executor.
    pub fn recycle_output(&mut self, state: StateId, output: ModelOutput) -> Result<()> {
        self.completion_pool
            .recycle_output(&mut self.arena, state, output);
        Ok(())
    }

    /// # Errors
    /// Rejects a mismatched batch recycle.
    pub fn recycle_batch(&mut self, outputs: Vec<TaskOutput>) -> Result<()> {
        self.completion_pool.recycle_batch(outputs);
        Ok(())
    }

    pub fn set_waker(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.flight.set_waker(wake);
    }

    #[must_use]
    pub fn device_timing(&self, ticket: &StepTicket<D>) -> Option<DeviceTimingSample> {
        self.flight.device_timing(ticket)
    }

    #[must_use]
    pub fn completion_timing(
        &self,
        ticket: &StepTicket<D>,
        source: TimingSource,
    ) -> Option<ExecutionTiming> {
        self.flight.completion_timing(&self.device, ticket, source)
    }
}
