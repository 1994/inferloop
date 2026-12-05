//! MLX adapters, keyed by the config `model_type`, so the MLX platform never names a family.
use crate::storage::mlx::MlxArchitecture;
use infer_core::{Error, Result};

/// The MLX checkpoint adapters (`model_type`) one [`ModelRegistry`](crate::ModelRegistry) reads.
#[derive(Default)]
pub struct MlxAdapters {
    architectures: Vec<&'static dyn MlxArchitecture>,
}

impl MlxAdapters {
    /// Whether an adapter for `model_type` is already registered.
    #[must_use]
    pub fn contains(&self, model_type: &str) -> bool {
        self.architectures
            .iter()
            .any(|known| known.model_type() == model_type)
    }

    /// Add an MLX architecture adapter.
    ///
    /// # Errors
    /// Rejects a `model_type` another adapter already reads.
    pub fn register_architecture(&mut self, adapter: &'static dyn MlxArchitecture) -> Result<()> {
        if self.contains(adapter.model_type()) {
            return Err(Error::invalid(format!(
                "MLX architecture {} is already registered",
                adapter.model_type()
            )));
        }
        self.architectures.push(adapter);
        Ok(())
    }

    /// Push an adapter validated ahead of time during atomic family registration.
    pub(crate) fn push_checked(&mut self, adapter: &'static dyn MlxArchitecture) {
        self.architectures.push(adapter);
    }

    /// The adapter for a config `model_type`.
    ///
    /// # Errors
    /// Rejects a model type no adapter reads, naming the ones that exist.
    pub fn architecture(&self, model_type: &str) -> Result<&'static dyn MlxArchitecture> {
        self.architectures
            .iter()
            .copied()
            .find(|adapter| adapter.model_type() == model_type)
            .ok_or_else(|| {
                let known: Vec<_> = self
                    .architectures
                    .iter()
                    .map(|adapter| adapter.model_type())
                    .collect();
                Error::unsupported(format!(
                    "no MLX adapter for model type {model_type} (known: {}); implement \
                     MlxArchitecture and expose it from ModelFamily::mlx_architectures",
                    known.join(", ")
                ))
            })
    }
}
