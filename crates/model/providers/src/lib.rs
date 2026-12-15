//! The model families compiled into this build and the registry that resolves them.
//!
//! Each family imports its architecture into IR, declares its GGUF and MLX adapters, and reads
//! its text, generation and media assets. Opening a package goes through a [`ModelRegistry`];
//! [`default_registry`] holds the built-in families.
//!
//! [`ModelRegistry`]: infer_models::ModelRegistry
mod assets;
mod draft;
mod gemma;
mod generation;
mod inkling;
mod qwen;
mod registry;
mod spec;

pub use assets::{
    generation_defaults_from_source, multimodal_assets_from_source, open_generation_defaults,
    open_generation_defaults_with, open_multimodal_assets, open_text_assets, open_text_assets_with,
    text_assets_from_source,
};
pub use draft::attach_draft;
pub use qwen::omni::QwenOmniProvider;
pub use qwen::{QwenProvider, VisionConfig};
pub use registry::{builtin_registry, default_registry};
pub use spec::{BackboneGeometry, ModelSpec, derive_decoder_state};
