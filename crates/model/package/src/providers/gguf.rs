//! GGUF adapters, keyed by the name a file declares, so the GGUF platform never names a family.
use crate::storage::gguf::{GgufArchitecture, GgufProjector};
use infer_core::{Error, Result};

/// The text architectures (`general.architecture`) and mmproj projectors (`clip.projector_type`)
/// one [`ModelRegistry`](crate::ModelRegistry) reads.
#[derive(Default)]
pub struct GgufAdapters {
    architectures: Vec<&'static dyn GgufArchitecture>,
    projectors: Vec<&'static dyn GgufProjector>,
}

impl GgufAdapters {
    /// The keys of every registered text architecture, in registration order.
    pub(crate) fn architecture_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.architectures.iter().map(|adapter| adapter.name())
    }

    /// The keys of every registered mmproj projector, in registration order.
    pub(crate) fn projector_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.projectors.iter().map(|adapter| adapter.name())
    }

    /// Whether a text architecture adapter for `name` is already registered.
    #[must_use]
    pub fn contains_architecture(&self, name: &str) -> bool {
        self.architectures.iter().any(|known| known.name() == name)
    }

    /// Whether an mmproj projector adapter for `name` is already registered.
    #[must_use]
    pub fn contains_projector(&self, name: &str) -> bool {
        self.projectors.iter().any(|known| known.name() == name)
    }

    /// Add a text architecture.
    /// # Errors
    /// Rejects a name another adapter already reads.
    pub fn register_architecture(&mut self, adapter: &'static dyn GgufArchitecture) -> Result<()> {
        if self.contains_architecture(adapter.name()) {
            return Err(Error::invalid(format!(
                "GGUF architecture {} is already registered",
                adapter.name()
            )));
        }
        self.architectures.push(adapter);
        Ok(())
    }

    /// Add an mmproj projector.
    /// # Errors
    /// Rejects a name another adapter already reads.
    pub fn register_projector(&mut self, adapter: &'static dyn GgufProjector) -> Result<()> {
        if self.contains_projector(adapter.name()) {
            return Err(Error::invalid(format!(
                "GGUF projector {} is already registered",
                adapter.name()
            )));
        }
        self.projectors.push(adapter);
        Ok(())
    }

    /// Push a text architecture validated ahead of time during atomic family registration.
    pub(crate) fn push_architecture_checked(&mut self, adapter: &'static dyn GgufArchitecture) {
        self.architectures.push(adapter);
    }

    /// Push an mmproj projector validated ahead of time during atomic family registration.
    pub(crate) fn push_projector_checked(&mut self, adapter: &'static dyn GgufProjector) {
        self.projectors.push(adapter);
    }

    /// The adapter for a `general.architecture` value.
    /// # Errors
    /// Rejects a name no adapter reads, naming the ones that exist.
    pub fn architecture(&self, name: &str) -> Result<&'static dyn GgufArchitecture> {
        self.architectures
            .iter()
            .copied()
            .find(|adapter| adapter.name() == name)
            .ok_or_else(|| {
                unknown(
                    "architecture",
                    name,
                    self.architectures.iter().map(|a| a.name()),
                )
            })
    }

    /// The adapter for a `clip.projector_type` value.
    /// # Errors
    /// Rejects a name no adapter reads, naming the ones that exist.
    pub fn projector(&self, name: &str) -> Result<&'static dyn GgufProjector> {
        self.projectors
            .iter()
            .copied()
            .find(|adapter| adapter.name() == name)
            .ok_or_else(|| unknown("projector", name, self.projectors.iter().map(|a| a.name())))
    }
}

fn unknown<'a>(kind: &str, name: &str, known: impl Iterator<Item = &'a str>) -> Error {
    let known: Vec<_> = known.collect();
    Error::unsupported(format!(
        "GGUF {kind} {name} has no adapter (known: {}); implement the GGUF adapter trait and \
         expose it from ModelFamily",
        known.join(", ")
    ))
}
