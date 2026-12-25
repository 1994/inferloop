//! Server commands.
#[cfg(cuda_backend)]
use super::tuning_worker;
use super::{ServeOptions, axum_serve, backend, storage_locations};
use crate::omni::{OmniSessions, detect_package_dirs};
#[cfg(cuda_backend)]
use crate::support::flush_logs;
use crate::support::{configured_engine, read_json};
use infer_core::ErrorCode;
use infer_core::{Error, Result};
use infer_frontdoor::{
    ImageDecoder as FrontdoorImageDecoder, ImageProcessingOptions, MediaIngest, OmniSessionBackend,
    RuntimeHandle,
};
use infer_model_input::TextAssets;
use infer_model_providers::{
    default_registry, multimodal_assets_from_source, text_assets_from_source,
};
use infer_models::PackageSource;
use infer_runtime::Engine;
use infer_service_spi::ResponsesExtensions;
use infer_spi::media::MediaLimits;
use infer_spi::{BackendProvider, ImagePreprocessing};
use infer_storage::{RecordBackends, RecordResponseStore, ResponseRetention, StorageLocation};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::runtime::Runtime;

pub fn serve(options: ServeOptions, backend_choice: backend::Selection) -> Result<()> {
    #[cfg(cuda_backend)]
    let (mut backend_choice, tuning_worker) = tuning_worker::prepare(backend_choice)?;
    #[cfg(not(cuda_backend))]
    let mut backend_choice = backend_choice;
    // The server pays the capture before it listens rather than inside its first concurrent
    // request. A tuning worker captures too: pool geometries are only measured by the process
    // that builds them with autotune on, and the server only reads what the worker cached.
    backend_choice.pool_capture = backend::PoolCapture::AtLoad;
    #[cfg(cuda_backend)]
    let device = backend_choice.device;
    let ServeOptions {
        listen,
        config: config_path,
        package,
        mm_processor_kwargs,
        image_decoder,
        host_memory_mib,
        enable_response_store,
        storage,
    } = options;
    // Checked before the model loads, so a bad location or unknown scheme fails in milliseconds.
    let response_location = storage_locations(storage, enable_response_store)?;
    let backends = record_backends()?;
    if let Some(location) = &response_location {
        backends.check(location)?;
    }
    let image_options = mm_processor_kwargs
        .as_deref()
        .map(ImageProcessingOptions::parse)
        .transpose()?;
    let media_limits = backend_choice.media_limits;
    let engine = configured_engine(
        config_path.as_deref().map(read_json).transpose()?,
        None,
        package.as_deref(),
        host_memory_mib,
        backend_choice,
    )?;
    #[cfg(cuda_backend)]
    if let Some(launch) = tuning_worker {
        tuning_worker::record_prepared(
            device,
            launch,
            engine
                .backend()
                .execution_profile()
                .and_then(|profile| profile.concurrency.as_ref().map(|limit| limit.selected)),
        );
        tracing::info!(target: "infer::tuning", "CUDA tuning preparation complete; releasing preparation resources");
        flush_logs();
        return Ok(());
    }
    let source = package
        .as_deref()
        .map(|root| PackageSource::open_with(default_registry()?, root))
        .transpose()?;
    let assets = text_assets(engine.model().max_sequence, source.as_ref())?;
    // Text only when the loaded model encodes no media: it has no encoder, or every one it has
    // was left unloaded because its modalities are limited to zero.
    let text_only = !engine.backend().supports_multimodal();
    let image_preprocessing = engine.backend().image_preprocessing();
    if !text_only
        && image_decoder == super::ImageDecoder::Auto
        && let Some(capability) = &image_preprocessing
    {
        capability.initialize_encoded()?;
    }
    let media = build_media_ingest(
        text_only,
        source.as_ref(),
        media_limits,
        image_decoder,
        image_options,
        image_preprocessing,
    )?;
    // The text and media assets no longer borrow the source; release its cached metadata before
    // the server starts, so a raw tokenizer does not stay resident beside the parsed one.
    drop(source);
    #[cfg(cuda_backend)]
    let device_index = device;
    #[cfg(not(cuda_backend))]
    let device_index = 0;
    listen_and_serve(
        listen,
        device_index,
        engine,
        backends,
        response_location,
        package,
        assets,
        media,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Explicit server startup resources"
)]
fn listen_and_serve(
    listen: SocketAddr,
    device_index: usize,
    engine: Engine<backend::SelectedBackend>,
    backends: RecordBackends,
    response_location: Option<StorageLocation>,
    package: Option<PathBuf>,
    assets: Option<Arc<TextAssets>>,
    media: Option<Arc<MediaIngest>>,
) -> Result<()> {
    Runtime::new()
        .map_err(|e| Error::new(ErrorCode::Backend, e.to_string()))?
        .block_on(async move {
            let listener = TcpListener::bind(listen)
                .await
                .map_err(|e| Error::new(ErrorCode::Backend, e.to_string()))?;
            let responses = responses_extension(&backends, response_location.as_ref()).await?;
            let handle = RuntimeHandle::start(engine)?;
            let omni_backend = open_omni_backend(
                device_index,
                package.as_deref(),
                assets.as_ref(),
                media.as_ref(),
                &handle,
            )?;
            let shutdown = handle.clone();
            tracing::info!(target: "infer::serve", listen = %listen, "listening for requests");
            axum_serve(
                listener,
                handle,
                shutdown,
                assets,
                media,
                responses,
                omni_backend,
            )
            .await
        })
}

fn open_omni_backend(
    device_index: usize,
    package: Option<&Path>,
    assets: Option<&Arc<TextAssets>>,
    media: Option<&Arc<MediaIngest>>,
    handle: &RuntimeHandle,
) -> Result<Option<Arc<dyn OmniSessionBackend>>> {
    let (Some(pkg), Some(text)) = (package, assets) else {
        return Ok(None);
    };
    let Some((thinker_dir, talker_dir, code2wav_dir)) = detect_package_dirs(pkg) else {
        return Ok(None);
    };
    let sessions = OmniSessions::open(
        device_index,
        handle.clone(),
        Arc::clone(text),
        media.cloned(),
        &thinker_dir,
        &talker_dir,
        &code2wav_dir,
    )?;
    tracing::info!(
        target: "infer::serve",
        talker = %talker_dir.display(),
        code2wav = %code2wav_dir.display(),
        "omni speech pipeline ready on /v1/omni/sessions"
    );
    Ok(Some(Arc::new(sessions)))
}

/// The record backends this binary links: in-process memory, SQLite and PostgreSQL.
fn record_backends() -> Result<RecordBackends> {
    let mut backends = RecordBackends::with_memory();
    infer_storage_sql::register(&mut backends)?;
    Ok(backends)
}

/// Open the Responses store at `location`, if one is configured, and report what it is.
async fn responses_extension(
    backends: &RecordBackends,
    location: Option<&StorageLocation>,
) -> Result<ResponsesExtensions> {
    let Some(location) = location else {
        return Ok(ResponsesExtensions::default());
    };
    let records = backends.open(location).await?;
    let capabilities = records.capabilities();
    tracing::info!(
        target: "infer::serve",
        domain = "responses",
        location = %location,
        durable = capabilities.durable,
        shared = capabilities.shared,
        "storage ready"
    );
    let store = RecordResponseStore::new(records, ResponseRetention::default())?;
    Ok(ResponsesExtensions::new().with_store(Arc::new(store)))
}

fn build_media_ingest(
    text_only: bool,
    source: Option<&PackageSource>,
    media_limits: MediaLimits,
    image_decoder: super::ImageDecoder,
    image_options: Option<ImageProcessingOptions>,
    image_preprocessing: Option<Arc<dyn ImagePreprocessing>>,
) -> Result<Option<Arc<MediaIngest>>> {
    if text_only {
        return Ok(None);
    }
    let Some(source) = source else {
        return Ok(None);
    };
    let Some(assets) = multimodal_assets_from_source(default_registry()?, source)? else {
        return Ok(None);
    };
    let mut media =
        MediaIngest::new(assets, media_limits).with_image_decoder(match image_decoder {
            super::ImageDecoder::Auto => FrontdoorImageDecoder::Auto,
            super::ImageDecoder::Cpu => FrontdoorImageDecoder::Cpu,
        });
    if let Some(options) = image_options {
        media = media.with_image_options(options);
    }
    if let Some(capability) = image_preprocessing {
        media = media.with_image_preprocessing(capability);
    }
    Ok(Some(Arc::new(media)))
}

/// Open the package's text assets only when its detected tokenizer is present.
fn text_assets(
    max_sequence: usize,
    source: Option<&PackageSource>,
) -> Result<Option<Arc<TextAssets>>> {
    source
        .filter(|source| source.has_text_assets())
        .map(|source| text_assets_from_source(default_registry()?, source, max_sequence))
        .transpose()
        .map(|assets| assets.map(Arc::new))
}
