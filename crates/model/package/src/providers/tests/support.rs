//! The support matrix: every provider takes a position on every adapter role, and declarations
//! that would hide a gap are rejected at registration.
use super::super::family::{FormatSupport, ModelFamily};
use super::super::registry::ModelRegistry;
use super::super::support::{AdapterKind, AdapterOwner, AdapterSupport};
use crate::storage::gguf::{GgufArchitecture, GgufProjector};
use crate::storage::mlx::MlxLayout;
use infer_core::{Error, ErrorCode, ModelId, ProviderId, Result};
use infer_spi::{ImportedModel, ModelProvider, ProviderMetadata};
use std::sync::Arc;

static LAYOUT: MlxLayout = MlxLayout {
    model_type: "declared_mlx",
    renames: &[],
    root: "",
    plus_one_norms: &[],
    stacked_experts: None,
};
static STANDALONE: MlxLayout = MlxLayout {
    model_type: "standalone_mlx",
    ..LAYOUT
};

/// A family whose MLX declaration a test chooses.
struct Declaring {
    name: &'static str,
    arch: &'static [&'static str],
    mlx: fn() -> FormatSupport<MlxLayout>,
}

impl ModelProvider for Declaring {
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata {
            id: ProviderId::ONE,
            name: self.name.into(),
            spi_version: infer_spi::SPI_VERSION,
        }
    }
    fn architectures(&self) -> &'static [&'static str] {
        self.arch
    }
    fn import(&self, _id: ModelId, _config: &[u8]) -> Result<ImportedModel> {
        Err(Error::unsupported("test family imports nothing"))
    }
}

impl ModelFamily for Declaring {
    fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
        FormatSupport::Unsupported("test family")
    }
    fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector> {
        FormatSupport::Unsupported("test family")
    }
    fn mlx_architectures(&self) -> FormatSupport<MlxLayout> {
        (self.mlx)()
    }
}

fn family(name: &'static str, mlx: fn() -> FormatSupport<MlxLayout>) -> Arc<Declaring> {
    Arc::new(Declaring {
        name,
        arch: if name == "first" {
            &["first_arch"]
        } else {
            &["second_arch"]
        },
        mlx,
    })
}

#[test]
fn an_empty_adapter_list_or_a_blank_reason_is_rejected_and_changes_nothing() {
    let mut registry = ModelRegistry::new();
    for mlx in [
        (|| FormatSupport::Adapters(&[])) as fn() -> FormatSupport<MlxLayout>,
        || FormatSupport::Unsupported("  "),
    ] {
        let error = registry.register_family(family("first", mlx)).err();
        assert_eq!(error.map(|error| error.code), Some(ErrorCode::InvalidInput));
        assert_eq!(registry.providers().len(), 0);
        assert_eq!(registry.support_matrix().len(), 0);
    }
}

#[test]
fn families_hf_only_providers_and_standalone_adapters_each_appear() -> Result<()> {
    const LAYOUTS: &[&MlxLayout] = &[&LAYOUT];
    let mut registry = ModelRegistry::new();
    registry.register_family(family("first", || FormatSupport::Adapters(LAYOUTS)))?;
    registry.register(family("second", || {
        FormatSupport::Unsupported("never asked")
    }))?;
    registry.mlx_mut().register_architecture(&STANDALONE)?;
    let matrix = registry.support_matrix();
    let of = |owner: &AdapterOwner, kind| {
        matrix
            .iter()
            .filter(|entry| entry.owner == *owner && entry.kind == kind)
            .map(|entry| entry.support)
            .collect::<Vec<_>>()
    };
    let first = AdapterOwner::Family("first".into());
    assert_eq!(
        of(&first, AdapterKind::Mlx),
        [AdapterSupport::Adapter("declared_mlx")]
    );
    assert!(matches!(
        of(&first, AdapterKind::GgufArchitecture)[..],
        [AdapterSupport::Unsupported(_)]
    ));
    // Registered without format declarations, so every role is unsupported.
    let second = AdapterOwner::Family("second".into());
    for kind in AdapterKind::ALL {
        assert!(matches!(
            of(&second, kind)[..],
            [AdapterSupport::Unsupported(_)]
        ));
    }
    assert_eq!(
        of(&AdapterOwner::Standalone, AdapterKind::Mlx),
        [AdapterSupport::Adapter("standalone_mlx")]
    );
    assert_eq!(matrix.len(), 3 + AdapterKind::ALL.len() + 1);
    Ok(())
}
