//! Architecture to provider resolution, so opening a package never names a model family.
use crate::providers::dflash2::ARCHITECTURE as DFLASH2_ARCHITECTURE;
use crate::providers::dflash2::gguf::DFLASH2;
use crate::providers::family::{FormatSupport, ModelFamily};
use crate::providers::gguf::GgufAdapters;
use crate::providers::mlx::MlxAdapters;
use crate::providers::support::{Container, Support, SupportEntry};
use crate::storage::gguf::{GgufArchitecture, GgufProjector};
use infer_core::{Error, Result};
use infer_spi::{ModelProvider, ProviderMetadata};
use serde::Deserialize;
use serde::de::IgnoredAny;
use std::collections::BTreeSet;
use std::sync::Arc;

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
/// A registry is data: the composition root decides which families exist and builds it with
/// [`ModelRegistry::try_from_families`], and [`ModelRegistry::register_family`] adds
/// another family — together with its optional GGUF and MLX adapters — in one atomic step without
/// touching core dispatch.
#[derive(Default)]
pub struct ModelRegistry {
    providers: Vec<Arc<dyn ModelProvider>>,
    /// The families among `providers`, kept for their format declarations.
    families: Vec<Arc<dyn ModelFamily>>,
    gguf: GgufAdapters,
    mlx: MlxAdapters,
}

impl ModelRegistry {
    /// A registry with no family and no format adapter, not even the draft adapters: the blank
    /// a test or a fully custom root fills by hand. Start from [`Self::try_from_families`] to
    /// read standalone draft packages.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry holding `families`, each registered with [`Self::register_family`], and the
    /// standalone draft adapters whose schema this crate owns.
    ///
    /// # Errors
    /// Returns an invalid-input error if any family or format adapter collides, also with the
    /// draft adapters.
    pub fn try_from_families(
        families: impl IntoIterator<Item = Arc<dyn ModelFamily>>,
    ) -> Result<Self> {
        let mut registry = Self::new();
        registry.gguf.register_architecture(&DFLASH2)?;
        for family in families {
            registry.register_family(family)?;
        }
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
        for adapter in family.gguf_architectures().adapters() {
            let name = adapter.name();
            if !seen_gguf.insert(name) || self.gguf.contains_architecture(name) {
                return Err(Error::invalid(format!(
                    "GGUF architecture {name} is already registered"
                )));
            }
        }
        let mut seen_proj = BTreeSet::new();
        for adapter in family.gguf_projectors().adapters() {
            let name = adapter.name();
            if !seen_proj.insert(name) || self.gguf.contains_projector(name) {
                return Err(Error::invalid(format!(
                    "GGUF projector {name} is already registered"
                )));
            }
        }
        let mut seen_mlx = BTreeSet::new();
        for adapter in family.mlx_architectures().adapters() {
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
        for &adapter in family.gguf_architectures().adapters() {
            self.gguf.push_architecture_checked(adapter);
        }
        for &adapter in family.gguf_projectors().adapters() {
            self.gguf.push_projector_checked(adapter);
        }
        for &adapter in family.mlx_architectures().adapters() {
            self.mlx.push_checked(adapter);
        }
        self.families.push(Arc::clone(&family));
        self.providers.push(family);
    }

    /// Every registered family's position on every checkpoint container, then the adapters
    /// registered on their own.
    ///
    /// A family contributes one [`Support::Adapter`] per adapter it declares for a container, or
    /// one [`Support::Unsupported`] carrying its stated reason; Safetensors is not listed, since
    /// every provider reads it.
    #[must_use]
    pub fn support_matrix(&self) -> Vec<SupportEntry> {
        let mut entries = Vec::new();
        for family in &self.families {
            let name = family.metadata().name;
            push_declared(
                &mut entries,
                &name,
                Container::GgufArchitecture,
                &family.gguf_architectures(),
                GgufArchitecture::name,
            );
            push_declared(
                &mut entries,
                &name,
                Container::GgufProjector,
                &family.gguf_projectors(),
                GgufProjector::name,
            );
            push_declared(
                &mut entries,
                &name,
                Container::Mlx,
                &family.mlx_architectures(),
                |layout| layout.model_type,
            );
        }
        let standalone = [
            (
                Container::GgufArchitecture,
                self.gguf.architecture_names().collect::<Vec<_>>(),
            ),
            (
                Container::GgufProjector,
                self.gguf.projector_names().collect(),
            ),
            (Container::Mlx, self.mlx.names().collect()),
        ];
        for (container, names) in standalone {
            for key in names {
                let claimed = entries.iter().any(|entry| {
                    entry.container == container && entry.support == Support::Adapter(key)
                });
                if !claimed {
                    entries.push(SupportEntry {
                        family: None,
                        container,
                        support: Support::Adapter(key),
                    });
                }
            }
        }
        entries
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

fn push_declared<T: ?Sized + 'static>(
    entries: &mut Vec<SupportEntry>,
    family: &str,
    container: Container,
    declared: &FormatSupport<T>,
    key: impl Fn(&T) -> &'static str,
) {
    let mut entry = |support| {
        entries.push(SupportEntry {
            family: Some(family.to_owned()),
            container,
            support,
        });
    };
    match declared {
        FormatSupport::Adapters(adapters) => {
            for &adapter in *adapters {
                entry(Support::Adapter(key(adapter)));
            }
        }
        FormatSupport::Unsupported(reason) => entry(Support::Unsupported(reason)),
    }
}
