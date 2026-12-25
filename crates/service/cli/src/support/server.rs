//! Server CLI support.
use infer_core::Result;
use infer_frontdoor::{FrontdoorServer, MediaIngest, OmniSessionBackend, RuntimeHandle};
use infer_model_input::TextAssets;
use infer_service_spi::ResponsesExtensions;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::signal::ctrl_c;

pub async fn axum_serve(
    listener: TcpListener,
    handle: RuntimeHandle,
    shutdown: RuntimeHandle,
    assets: Option<Arc<TextAssets>>,
    media: Option<Arc<MediaIngest>>,
    responses: ResponsesExtensions,
    omni: Option<Arc<dyn OmniSessionBackend>>,
) -> Result<()> {
    let stop = async move {
        let _ = ctrl_c().await;
        let _ = shutdown.shutdown().await;
    };
    let mut server = FrontdoorServer::new(handle).with_responses(responses);
    if let Some(assets) = assets {
        server = server.with_text(assets).with_media(media);
    }
    if let Some(omni) = omni {
        server = server.with_omni(omni);
    }
    server.serve(listener, stop).await
}
