//! The family × checkpoint-format support matrix a registry can enumerate.
use std::sync::Arc;

/// The checkpoint adapter role a support-matrix entry is about. Safetensors is not listed:
/// every provider reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AdapterKind {
    /// A GGUF text backbone, keyed by `general.architecture`.
    GgufArchitecture,
    /// A GGUF mmproj vision projector, keyed by `clip.projector_type`.
    GgufProjector,
    /// An MLX checkpoint, keyed by the config `model_type`.
    Mlx,
}

impl AdapterKind {
    /// Every adapter role, in matrix order.
    pub const ALL: [Self; 3] = [Self::GgufArchitecture, Self::GgufProjector, Self::Mlx];
}

/// One owner's position on one adapter role: an adapter it registers, or why it has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AdapterSupport {
    /// The registry reads this role under the adapter's key.
    Adapter(&'static str),
    /// The owner declares the role unsupported, for this reason.
    Unsupported(&'static str),
}

/// Who registered a support-matrix entry.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AdapterOwner {
    /// A registered provider, by its metadata name.
    Family(Arc<str>),
    /// An adapter registered on its own, such as a standalone draft format; it always carries
    /// [`AdapterSupport::Adapter`].
    Standalone,
}

/// One cell of [`ModelRegistry::support_matrix`](crate::ModelRegistry::support_matrix).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SupportMatrixEntry {
    /// Who registered the entry.
    pub owner: AdapterOwner,
    /// The adapter role the entry is about.
    pub kind: AdapterKind,
    /// The adapter, or the declared reason for having none.
    pub support: AdapterSupport,
}
