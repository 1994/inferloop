//! Architecture to provider resolution, so opening a package never names a model family.
use crate::providers::dflash2::ARCHITECTURE as DFLASH2_ARCHITECTURE;
use crate::providers::dflash2::gguf::DFLASH2;
use crate::providers::family::ModelFamily;
use crate::providers::gemma::GemmaProvider;
use crate::providers::gguf::GgufAdapters;
use crate::providers::inkling::InklingProvider;
use crate::providers::mlx::MlxAdapters;
use crate::providers::qwen::QwenProvider;
use crate::providers::qwen::omni::QwenOmniProvider;
use infer_core::{Error, Result};
use infer_spi::{ModelProvider, ProviderMetadata};
use serde::Deserialize;
use serde::de::IgnoredAny;
use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

/// Architecture hints of one Hugging Face configuration, including a nested text backbone. Every
/// hint is optional: exporters emit `null` for fields they do not set.
#[derive(Deserialize)]
struct ArchitectureHints {
    #[serde(default)]
    architectures: Option<Vec<String>>,
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    text_config: Option<Box<Self>>,
    #[serde(default)]
    dflash_config: Option<IgnoredAny>,
}

impl ArchitectureHints {
    /// Most specific first: explicit `architectures`, then `model_type`, then the text backbone.
    fn collect(&self, output: &mut Vec<String>) {
        if let Some(names) = &self.architectures {
            for name in names {
                push_unique(output, name);
            }
        }
        if let Some(name) = &self.model_type {
            push_unique(output, name);
        }
        if let Some(text) = &self.text_config {
            text.collect(output);
        }
    }
}

fn push_unique(output: &mut Vec<String>, name: &str) {
    if !output.iter().any(|existing| existing == name) {
        output.push(name.to_owned());
    }
}

fn reject_standalone_draft(hints: &ArchitectureHints, names: &[String]) -> Result<()> {
    if hints.dflash_config.is_some() || names.iter().any(|name| name == DFLASH2_ARCHITECTURE) {
        return Err(Error::invalid(
            "this package is a DFlash2 speculative draft model (DFlash2DraftModel), not a \
             standalone language model; pass the target model to --package and attach this draft \
             with --draft-model",
        ));
    }
    if let Some(arch) = names.iter().find(|name| name.ends_with("DraftModel")) {
        return Err(Error::invalid(format!(
            "this package is a speculative draft model ({arch}), not a standalone language model; \
             pass the target model to --package and attach this draft with --draft-model"
        )));
    }
    Ok(())
}

/// Model families available to one process, keyed by architecture and container format names.
///
/// A registry is data: the composition root decides which families exist. [`ModelRegistry::builtin`]
/// carries the families compiled into this crate, and [`ModelRegistry::register_family`] adds
/// another family — together with its optional GGUF and MLX adapters — in one atomic step without
/// touching core dispatch.
#[derive(Default)]
pub struct ModelRegistry {
    providers: Vec<Arc<dyn ModelProvider>>,
    gguf: GgufAdapters,
    mlx: MlxAdapters,
}

impl ModelRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry with the model families compiled into this crate.
    ///
    /// Every built-in family owns its own IR import and optional format adapters (GGUF/MLX) via
    /// [`ModelFamily`]. `DFLASH2` is additionally installed as a standalone speculative draft GGUF
    /// adapter.
    #[must_use]
    pub fn builtin() -> Self {
        let mut registry = Self::new();
        for family in builtin_families() {
            registry.push_family_unchecked(family);
        }
        registry.gguf.push_architecture_checked(&DFLASH2);
        registry
    }

    /// Checked constructor mirroring [`Self::builtin`] for verifying zero conflicts among built-ins.
    ///
    /// # Errors
    /// Returns an invalid-input error if any built-in family or format adapter collides.
    pub fn try_builtin() -> Result<Self> {
        let mut registry = Self::new();
        for family in builtin_families() {
            registry.register_family(family)?;
        }
        registry.gguf.register_architecture(&DFLASH2)?;
        Ok(registry)
    }

    /// The GGUF adapters this registry reads files with.
    #[must_use]
    pub const fn gguf(&self) -> &GgufAdapters {
        &self.gguf
    }

    /// Add GGUF adapters directly (for standalone draft architectures outside a full family).
    pub const fn gguf_mut(&mut self) -> &mut GgufAdapters {
        &mut self.gguf
    }

    /// The MLX adapters this registry reads checkpoints with.
    #[must_use]
    pub const fn mlx(&self) -> &MlxAdapters {
        &self.mlx
    }

    /// Add MLX adapters directly.
    pub const fn mlx_mut(&mut self) -> &mut MlxAdapters {
        &mut self.mlx
    }

    /// Register a complete [`ModelFamily`]: its [`ModelProvider`] plus all optional GGUF and MLX
    /// format adapters it declares.
    ///
    /// Validation is staged before mutating the registry so a conflict leaves existing registrations
    /// untouched.
    ///
    /// # Errors
    /// Rejects invalid metadata, an empty architecture list, or any duplicate HF, GGUF, or MLX name.
    pub fn register_family(&mut self, family: Arc<dyn ModelFamily>) -> Result<()> {
        self.validate_provider(family.as_ref())?;
        self.validate_family_adapters(family.as_ref())?;
        self.push_family_unchecked(family);
        Ok(())
    }

    /// Add an HF-only [`ModelProvider`] without GGUF or MLX format adapters.
    ///
    /// Prefer [`Self::register_family`] for families that ship additional checkpoint formats.
    ///
    /// # Errors
    /// Rejects invalid metadata, a provider that claims no architecture, or an architecture that
    /// another registered provider already claims.
    pub fn register(&mut self, provider: Arc<dyn ModelProvider>) -> Result<()> {
        self.validate_provider(provider.as_ref())?;
        self.providers.push(provider);
        Ok(())
    }

    fn validate_provider(&self, provider: &dyn ModelProvider) -> Result<()> {
        provider.metadata().validate()?;
        if provider.architectures().is_empty() {
            return Err(Error::invalid("model provider claims no architecture"));
        }
        let mut seen = BTreeSet::new();
        for &claimed in provider.architectures() {
            if !seen.insert(claimed) {
                return Err(Error::invalid(format!(
                    "model provider {} lists duplicate architecture {claimed}",
                    provider.metadata().name
                )));
            }
            if let Some(existing) = self
                .providers
                .iter()
                .find(|registered| registered.architectures().contains(&claimed))
            {
                return Err(Error::invalid(format!(
                    "model architecture {claimed} is already provided by {}",
                    existing.metadata().name
                )));
            }
        }
        Ok(())
    }

    fn validate_family_adapters(&self, family: &dyn ModelFamily) -> Result<()> {
        let mut seen_gguf = BTreeSet::new();
        for adapter in family.gguf_architectures() {
            let name = adapter.name();
            if !seen_gguf.insert(name) || self.gguf.contains_architecture(name) {
                return Err(Error::invalid(format!(
                    "GGUF architecture {name} is already registered"
                )));
            }
        }
        let mut seen_proj = BTreeSet::new();
        for adapter in family.gguf_projectors() {
            let name = adapter.name();
            if !seen_proj.insert(name) || self.gguf.contains_projector(name) {
                return Err(Error::invalid(format!(
                    "GGUF projector {name} is already registered"
                )));
            }
        }
        let mut seen_mlx = BTreeSet::new();
        for adapter in family.mlx_architectures() {
            let name = adapter.model_type;
            if !seen_mlx.insert(name) || self.mlx.contains(name) {
                return Err(Error::invalid(format!(
                    "MLX architecture {name} is already registered"
                )));
            }
        }
        Ok(())
    }

    fn push_family_unchecked(&mut self, family: Arc<dyn ModelFamily>) {
        for &adapter in family.gguf_architectures() {
            self.gguf.push_architecture_checked(adapter);
        }
        for &adapter in family.gguf_projectors() {
            self.gguf.push_projector_checked(adapter);
        }
        for &adapter in family.mlx_architectures() {
            self.mlx.push_checked(adapter);
        }
        self.providers.push(family);
    }

    /// Provider that claims one of the configuration's architecture hints.
    ///
    /// # Errors
    /// Rejects malformed configuration, and configurations no registered provider claims.
    pub fn resolve(&self, config: &[u8]) -> Result<Arc<dyn ModelProvider>> {
        let hints: ArchitectureHints =
            serde_json::from_slice(config).map_err(|error| Error::invalid(error.to_string()))?;
        let mut names = Vec::new();
        hints.collect(&mut names);
        reject_standalone_draft(&hints, &names)?;
        self.providers
            .iter()
            .find(|provider| {
                names
                    .iter()
                    .any(|name| provider.architectures().contains(&name.as_str()))
            })
            .cloned()
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "no model provider for architecture {names:?}; implement \
                     infer_models::ModelFamily and register it"
                ))
            })
    }

    /// Registered providers, for diagnostics.
    #[must_use]
    pub fn providers(&self) -> Vec<ProviderMetadata> {
        self.providers
            .iter()
            .map(|provider| provider.metadata())
            .collect()
    }
}

fn builtin_families() -> Vec<Arc<dyn ModelFamily>> {
    vec![
        Arc::new(QwenProvider),
        Arc::new(QwenOmniProvider),
        Arc::new(InklingProvider),
        Arc::new(GemmaProvider),
    ]
}

/// Process-wide registry with the built-in model families.
///
/// Callers that add a model build their own [`ModelRegistry`] via [`ModelRegistry::register_family`]
/// and open with `QuantizedPackage::open_with` or `ModelPackage::open_with`.
#[must_use]
pub fn default_registry() -> &'static ModelRegistry {
    static REGISTRY: OnceLock<ModelRegistry> = OnceLock::new();
    REGISTRY.get_or_init(ModelRegistry::builtin)
}

#[cfg(test)]
mod tests;
