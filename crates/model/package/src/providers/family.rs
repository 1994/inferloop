//! Unified model-family registration contract combining core IR import with its checkpoint
//! format adapters.
//!
//! Hugging Face Safetensors packages are handled directly by [`ModelProvider`]. Every other
//! checkpoint container (GGUF, MLX) is a declaration each family must make: the adapters that
//! implement that container's full contract (`GgufArchitecture`, `GgufProjector`, or an
//! `MlxLayout`), or the reason it has none. A new family that does not take a position on a
//! format does not compile, and the registry's support matrix can tell an intended gap from a
//! forgotten one. Hardware execution eligibility stays decoupled in `BackendProvider::formats`.
use crate::storage::gguf::{GgufArchitecture, GgufProjector};
use crate::storage::mlx::MlxLayout;
use infer_spi::ModelProvider;

/// What a family declares for one checkpoint container: its adapters, or why it has none.
#[derive(Debug)]
pub enum FormatSupport<T: ?Sized + 'static> {
    /// The adapters the family registers for this container; never empty in a builtin family.
    Adapters(&'static [&'static T]),
    /// The container is intentionally unsupported, for the stated reason (for example, no
    /// upstream artifact exists in this format).
    Unsupported(&'static str),
}

impl<T: ?Sized + 'static> FormatSupport<T> {
    /// The adapters to register: none when the container is unsupported.
    #[must_use]
    pub const fn adapters(&self) -> &'static [&'static T] {
        match self {
            Self::Adapters(adapters) => adapters,
            Self::Unsupported(_) => &[],
        }
    }
}

/// Complete registration unit for one model architecture family.
///
/// Registering a `ModelFamily` with [`ModelRegistry::register_family`](crate::ModelRegistry::register_family)
/// installs the provider's HF/IR definition together with every checkpoint format adapter it
/// declares, in one place.
pub trait ModelFamily: ModelProvider {
    /// GGUF backbone adapters (`general.architecture`), or why the family has none.
    fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture>;

    /// GGUF mmproj vision projector adapters (`clip.projector_type`), or why the family has none.
    fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector>;

    /// MLX checkpoint layouts (`model_type`), or why the family has none.
    ///
    /// Declaring an MLX adapter enables metadata and tensor-layout mapping on all hosts; whether
    /// a device backend executes MLX checkpoints is still governed by `BackendProvider::formats`.
    fn mlx_architectures(&self) -> FormatSupport<MlxLayout>;
}
