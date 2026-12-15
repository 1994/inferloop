//! Package-backed loaders that construct `infer-model-input` assets from HF or GGUF containers.
use crate::default_registry;
use crate::generation;
use infer_core::{Error, ModelId, Result};
use infer_ir::Modality;
use infer_model_input::{
    GenerationDefaults, ImageProcessor, LogMel, MultimodalAssets, RawTextAssets, TextAssets,
    VideoProcessor,
};
use infer_models::{ModelRegistry, PackageSource};
use std::path::Path;
use std::sync::Arc;

/// Open text assets for `root` using the default built-in model registry.
///
/// # Errors
/// Returns an I/O or invalid-input error for missing, malformed, unsupported, or oversized assets.
pub fn open_text_assets(root: impl AsRef<Path>, max_tokens: usize) -> Result<TextAssets> {
    open_text_assets_with(default_registry()?, root, max_tokens)
}

/// Open text assets with the registry used to import the model package.
///
/// # Errors
/// Returns an I/O or invalid-input error for missing, malformed, unsupported, or oversized assets.
pub fn open_text_assets_with(
    registry: &ModelRegistry,
    root: impl AsRef<Path>,
    max_tokens: usize,
) -> Result<TextAssets> {
    if max_tokens == 0 {
        return Err(Error::invalid("empty text token budget"));
    }
    let source = PackageSource::open_with(registry, root)?;
    text_assets_from_source(registry, &source, max_tokens)
}

/// Build text assets from a package source that already read the metadata.
///
/// # Errors
/// Returns an I/O or invalid-input error for missing, malformed, unsupported, or oversized assets.
pub fn text_assets_from_source(
    registry: &ModelRegistry,
    source: &PackageSource,
    max_tokens: usize,
) -> Result<TextAssets> {
    if max_tokens == 0 {
        return Err(Error::invalid("empty text token budget"));
    }
    let Some(tokenizer_json) = source.tokenizer_json()? else {
        return Err(source.missing_asset_error("tokenizer.json"));
    };
    let generation = generation_defaults_from_source(registry, source)?;
    TextAssets::from_raw(RawTextAssets {
        tokenizer_json,
        tokenizer_config: source.tokenizer_config()?,
        chat_template_jinja: source.chat_template_jinja()?,
        chat_template: source.chat_template()?,
        generation,
        max_tokens,
    })
}

/// Open multimodal metadata for `root` with the built-in registry, or `None` when the package
/// declares no media.
///
/// # Errors
/// Rejects malformed/oversized config or preprocessor files and unsupported modalities.
pub fn open_multimodal_assets(root: &Path) -> Result<Option<Arc<MultimodalAssets>>> {
    let registry = default_registry()?;
    let source = PackageSource::open_with(registry, root)?;
    multimodal_assets_from_source(registry, &source)
}

/// Open multimodal metadata from an already-read package source, resolving its provider with
/// `registry`.
///
/// # Errors
/// Rejects malformed/oversized config or preprocessor files and unsupported modalities.
pub fn multimodal_assets_from_source(
    registry: &ModelRegistry,
    source: &PackageSource,
) -> Result<Option<Arc<MultimodalAssets>>> {
    let config = source.require_config()?;
    let provider = registry.resolve(config)?;
    let imported = provider.import_components(ModelId::ONE, config, source.component_configs())?;
    if imported.modalities.is_empty() {
        return Ok(None);
    }
    let images = ImageProcessor::from_json(source.preprocessor_config()?)?;
    let video = if imported
        .modalities
        .iter()
        .any(|plan| plan.modality == Modality::Video)
    {
        Some(VideoProcessor::from_json(
            source.video_preprocessor_config()?,
        )?)
    } else {
        None
    };
    let declares_audio = imported
        .modalities
        .iter()
        .any(|plan| plan.modality == Modality::Audio && plan.tower.is_some());
    let assets = MultimodalAssets::new(imported, images, video);
    let assets = if declares_audio {
        assets.with_audio(LogMel::from_json(source.preprocessor_config()?)?)
    } else {
        assets
    };
    Ok(Some(Arc::new(assets)))
}

/// Open generation defaults for `root` using the default built-in model registry.
///
/// # Errors
/// Rejects malformed, oversized, or invalid model sampling configuration.
pub fn open_generation_defaults(root: impl AsRef<Path>) -> Result<GenerationDefaults> {
    open_generation_defaults_with(default_registry()?, root)
}

/// Open generation defaults with the registry used to load the model.
///
/// # Errors
/// Rejects malformed, oversized, or invalid model sampling configuration.
pub fn open_generation_defaults_with(
    registry: &ModelRegistry,
    root: impl AsRef<Path>,
) -> Result<GenerationDefaults> {
    let source = PackageSource::open_with(registry, root)?;
    generation_defaults_from_source(registry, &source)
}

/// Resolve generation defaults from already-read package metadata.
///
/// # Errors
/// Rejects malformed, oversized, or invalid model sampling configuration.
pub fn generation_defaults_from_source(
    registry: &ModelRegistry,
    source: &PackageSource,
) -> Result<GenerationDefaults> {
    generation::load(registry, source)
}
