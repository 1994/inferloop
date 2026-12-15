//! The built-in model families and the process-wide registry that holds them.
use crate::gemma::GemmaProvider;
use crate::inkling::InklingProvider;
use crate::qwen::QwenProvider;
use crate::qwen::omni::QwenOmniProvider;
use infer_core::Result;
use infer_models::{ModelFamily, ModelRegistry};
use std::sync::{Arc, OnceLock};

fn builtin_families() -> Vec<Arc<dyn ModelFamily>> {
    vec![
        Arc::new(QwenProvider),
        Arc::new(QwenOmniProvider),
        Arc::new(InklingProvider),
        Arc::new(GemmaProvider),
    ]
}

/// A registry with the built-in families, checked for colliding names.
///
/// # Errors
/// Returns an invalid-input error if two built-in families or adapters claim one name.
pub fn builtin_registry() -> Result<ModelRegistry> {
    ModelRegistry::try_from_families(builtin_families())
}

/// Process-wide registry with the built-in model families, built and checked once.
///
/// Callers that add a model build their own registry from [`builtin_registry`] with
/// `ModelRegistry::register_family` and open packages with it instead.
///
/// # Errors
/// Returns the collision [`builtin_registry`] reports, on every call, if two built-in families or
/// adapters claim one name.
pub fn default_registry() -> Result<&'static ModelRegistry> {
    static REGISTRY: OnceLock<Result<ModelRegistry>> = OnceLock::new();
    REGISTRY
        .get_or_init(builtin_registry)
        .as_ref()
        .map_err(Clone::clone)
}
