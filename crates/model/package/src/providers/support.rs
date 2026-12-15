//! The family × checkpoint-format support matrix a registry can enumerate.

/// The checkpoint container a support-matrix entry is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Container {
    /// A GGUF text backbone, keyed by `general.architecture`.
    GgufArchitecture,
    /// A GGUF mmproj vision projector, keyed by `clip.projector_type`.
    GgufProjector,
    /// An MLX checkpoint, keyed by the config `model_type`.
    Mlx,
}

/// One family's position on one container: an adapter it registers, or why it has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    /// The registry reads this container under the adapter's key.
    Adapter(&'static str),
    /// The family declares the container unsupported, for this reason.
    Unsupported(&'static str),
}

/// One cell of [`ModelRegistry::support_matrix`](crate::ModelRegistry::support_matrix).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupportEntry {
    /// The registering family's provider name; `None` for an adapter registered on its own,
    /// such as a standalone draft format.
    pub family: Option<String>,
    /// The container the entry is about.
    pub container: Container,
    /// The adapter, or the declared reason for having none.
    pub support: Support,
}
