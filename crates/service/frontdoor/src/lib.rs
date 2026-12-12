//! Bounded engine service with asynchronous CPU workers and HTTP adapters.
mod actor;
mod constants;
pub mod cpu;
mod http;
mod ingress;
mod media;
pub use actor::{RuntimeHandle, ServedModel};
pub use http::{
    FrontdoorServer, HttpError, NativeJsonAdapter, NativeTextRequest, OmniSessionBackend, router,
    serve,
};
pub use media::{ImageDecoder, ImageProcessingOptions, MediaIngest, MediaRequest};

#[cfg(test)]
mod tests;
