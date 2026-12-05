//! Unified model-family registration contract combining core IR import with optional format
//! adapters.
//!
//! Hugging Face Safetensors packages are handled directly by [`ModelProvider`]. Additional
//! checkpoint containers (GGUF, MLX) are opt-in capabilities on [`ModelFamily`]: returning an
//! adapter requires implementing that container's full contract (`GgufArchitecture`,
//! `GgufProjector`, or `MlxArchitecture`), while hardware execution eligibility stays decoupled
//! in `BackendProvider::formats`.
use crate::storage::gguf::{GgufArchitecture, GgufProjector};
use crate::storage::mlx::MlxArchitecture;
use infer_spi::ModelProvider;

/// Complete registration unit for one model architecture family.
///
/// Registering a `ModelFamily` with [`ModelRegistry::register_family`](crate::ModelRegistry::register_family)
/// installs the provider's HF/IR definition together with every optional checkpoint format adapter
/// it supports, in one place.
pub trait ModelFamily: ModelProvider {
    /// Optional GGUF backbone adapters (`general.architecture`) owned by this family.
    fn gguf_architectures(&self) -> &'static [&'static dyn GgufArchitecture] {
        &[]
    }

    /// Optional GGUF mmproj vision projector adapters (`clip.projector_type`) owned by this family.
    fn gguf_projectors(&self) -> &'static [&'static dyn GgufProjector] {
        &[]
    }

    /// Optional MLX quantized checkpoint adapters (`model_type`) owned by this family.
    ///
    /// Declaring an MLX adapter enables metadata and tensor-layout mapping on all hosts; whether
    /// a device backend executes MLX checkpoints is still governed by `BackendProvider::formats`.
    fn mlx_architectures(&self) -> &'static [&'static dyn MlxArchitecture] {
        &[]
    }
}
