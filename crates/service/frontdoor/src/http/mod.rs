//! Native JSON, text and observability HTTP adapters.
//! Native HTTP and SSE adapters backed by a bounded, single-owner engine actor.
#[cfg(test)]
mod tests;
use crate::{RuntimeHandle, cpu};
use error::HttpResult;
use native::trace_parent;
use observability::{
    device_timelines, diagnostics, events, metrics, observability, otlp, timeline,
};

mod error;
mod logging;
mod native;
mod observability;
mod omni;
mod openai;
mod protocol;
mod server;
mod text;

pub use error::HttpError;
pub use native::router;
pub use omni::OmniSessionBackend;
pub use protocol::NativeJsonAdapter;
pub use server::{FrontdoorServer, serve};
pub use text::NativeTextRequest;
