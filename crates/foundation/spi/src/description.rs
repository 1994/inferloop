//! What a loaded backend is: every fact fixed at load, in one value.
use crate::{BackendFeatures, ImagePreprocessing};
use infer_ir::{
    BackendFormats, DeviceCapabilities, DeviceIdentity, HardwareKernelMatrix, StateRecipe,
};
use std::sync::Arc;

/// The facts of a loaded backend that never change while it runs.
///
/// A backend builds this once at load and returns it from
/// [`BackendProvider::description`](crate::BackendProvider::description); a wrapping backend
/// forwards or keeps that one value. Every field is stated by whoever builds it, so a fact the
/// backend lacks is written down as absent, and a new fact fails to compile until each backend
/// answers it. Anything that changes with live state is a method of the provider instead.
#[derive(Clone)]
pub struct BackendDescription {
    /// Fingerprint of the backend, its kernels and its weights; checkpoints restore only into
    /// an equal one.
    pub identity: String,
    /// The execution device and what it can compute, including speculative decode support.
    pub capabilities: DeviceCapabilities,
    /// Checkpoint containers and weight encodings this backend loads and executes.
    pub formats: BackendFormats,
    /// The optional features this backend implements.
    pub features: BackendFeatures,
    /// The physical device, for telling replicas apart; `None` without one.
    pub device: Option<DeviceIdentity>,
    /// Kernel-tier readiness for the active hardware, for diagnostics.
    pub kernel_matrix: Option<HardwareKernelMatrix>,
    /// Compiled physical layout of one sequence's state.
    pub state_recipe: Option<StateRecipe>,
    /// Ceiling on the state bytes one request may reserve, whatever leases are live.
    ///
    /// Admission rejects a request above it outright and lets one below it wait while other
    /// requests still hold resources. `None` keeps every state-byte rejection immediate.
    pub state_budget_bytes: Option<u64>,
    /// Whether loaded weights execute the bound dataflow graph.
    pub weight_backed_dataflow: bool,
    /// Whether the loaded model has a bound multimodal encoder and can prefill media.
    pub multimodal: bool,
    /// Whether a prefix snapshot can be kept at a position inside a prompt chunk.
    ///
    /// When it can, the engine runs a prompt through its prefix boundary in one chunk and names
    /// the boundary in `ExecutionTask::publish_prefix`; otherwise it ends a chunk there, which
    /// ends the step early. State that is a pure function of earlier positions, such as attention
    /// KV, can be cut without extra work; a backend may also split the chunk itself.
    pub snapshots_inside_chunk: bool,
    /// Deferred image processing on the device.
    pub image_preprocessing: Option<Arc<dyn ImagePreprocessing>>,
    /// Names of the implementations [`infer_ir::TimedSegment::variant`] indexes.
    pub device_timing_variants: Vec<String>,
}
