//! Shared owner of a backend's physical runtime state.
use super::arena::StateArena;
use super::flight::StepFlight;
use super::kv::KvElement;
use super::probes::ProbeRing;
use super::readout::OutputPool;
use infer_core::TensorId;
use infer_core::{Error, Result};
use infer_gpu_api::Device;
use infer_ir::{DataflowGraph, ModelIr, TensorSpec};
use std::collections::BTreeMap;

/// Model-facing graph, tensor catalog and device identity shared by an executor.
pub struct ModelBinding {
    pub model: ModelIr,
    pub graph: DataflowGraph,
    pub specs: BTreeMap<TensorId, TensorSpec>,
    pub identity: String,
}

/// Core state an executor owns between steps: arena, flight, readout buffers, probes and the
/// greedy readout buffer.
pub struct Executor<D: Device> {
    pub arena: StateArena<D>,
    pub flight: StepFlight,
    pub completion_pool: OutputPool,
    pub probes: ProbeRing,
    pub greedy: D::Buffer,
    pub model: ModelIr,
    pub graph: DataflowGraph,
    pub specs: BTreeMap<TensorId, TensorSpec>,
    pub identity: String,
    kv_element: KvElement,
}

impl<D: Device> Executor<D> {
    /// # Errors
    /// Rejects an arena whose KV element width disagrees with `kv_element`.
    pub fn new(
        arena: StateArena<D>,
        flight: StepFlight,
        completion_pool: OutputPool,
        probes: ProbeRing,
        greedy: D::Buffer,
        binding: ModelBinding,
        kv_element: KvElement,
    ) -> Result<Self> {
        if arena.kv_element_bytes() != kv_element.bytes() {
            return Err(Error::invalid(
                "executor KV element width does not match the arena pool",
            ));
        }
        Ok(Self {
            arena,
            flight,
            completion_pool,
            probes,
            greedy,
            model: binding.model,
            graph: binding.graph,
            specs: binding.specs,
            identity: binding.identity,
            kv_element,
        })
    }

    /// Stored precision of the arena's KV pool.
    #[must_use]
    pub const fn kv_element(&self) -> KvElement {
        self.kv_element
    }
}
