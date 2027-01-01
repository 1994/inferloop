//! Server HTTP adapter and builder.
use super::{
    OmniSessionBackend, RuntimeHandle, logging::log_request, omni, router, text::text_router,
};
use crate::media::MediaIngest;
use axum::{Router, middleware::from_fn, serve::ListenerExt};
use infer_core::{Error, ErrorCode, Result};
use infer_model_input::TextAssets;
use infer_service_spi::ResponsesExtensions;
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing::debug;

/// Builder for the bounded HTTP frontdoor router and server.
pub struct FrontdoorServer {
    handle: RuntimeHandle,
    assets: Option<Arc<TextAssets>>,
    media: Option<Arc<MediaIngest>>,
    responses: ResponsesExtensions,
    omni: Option<Arc<dyn OmniSessionBackend>>,
}

impl FrontdoorServer {
    /// Start configuring a server backed by `handle`.
    #[must_use]
    pub fn new(handle: RuntimeHandle) -> Self {
        Self {
            handle,
            assets: None,
            media: None,
            responses: ResponsesExtensions::default(),
            omni: None,
        }
    }

    /// Mount text and `OpenAI`-compatible routes using `assets`.
    #[must_use]
    pub fn with_text(mut self, assets: Arc<TextAssets>) -> Self {
        self.assets = Some(assets);
        self
    }

    /// Install an optional multimodal media ingest service for text/`OpenAI` routes.
    #[must_use]
    pub fn with_media(mut self, media: Option<Arc<MediaIngest>>) -> Self {
        self.media = media;
        self
    }

    /// Install optional Responses state and tool-execution extensions.
    #[must_use]
    pub fn with_responses(mut self, responses: ResponsesExtensions) -> Self {
        self.responses = responses;
        self
    }

    /// Install an optional full-duplex omni voice backend for `GET /v1/omni/sessions`.
    #[must_use]
    pub fn with_omni(mut self, backend: Arc<dyn OmniSessionBackend>) -> Self {
        self.omni = Some(backend);
        self
    }

    /// Build the Axum router with the configured capabilities.
    pub fn into_router(self) -> Router {
        match self.assets {
            Some(assets) => text_router(self.handle, assets, self.media, self.responses, self.omni),
            None => router(self.handle).merge(omni::routes(self.omni)),
        }
    }

    /// Validate installed extensions and serve requests until `shutdown` resolves.
    ///
    /// # Errors
    /// Returns a configuration error if installed extensions are invalid, or an I/O error if the
    /// HTTP server fails.
    pub async fn serve(
        self,
        listener: TcpListener,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> Result<()> {
        if self.assets.is_some() {
            self.responses.validate()?;
        }
        // Token and audio frames are small writes: coalescing them would hold each one until the
        // client acknowledges the previous one.
        let listener = listener.tap_io(|stream| {
            if let Err(error) = stream.set_nodelay(true) {
                debug!(%error, "could not disable TCP write coalescing");
            }
        });
        axum::serve(listener, self.into_router().layer(from_fn(log_request)))
            .with_graceful_shutdown(shutdown)
            .await
            .map_err(|e| Error::new(ErrorCode::Backend, e.to_string()))
    }
}

/// Serve native routes until `shutdown` resolves.
///
/// # Errors
/// Returns an I/O error if the HTTP server fails.
pub async fn serve(
    listener: TcpListener,
    handle: RuntimeHandle,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    FrontdoorServer::new(handle).serve(listener, shutdown).await
}
