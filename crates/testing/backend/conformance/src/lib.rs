//! Behavioral conformance suite every [`infer_spi::BackendProvider`] can run.
//!
//! [`lifecycle::suite`] exercises program validation, state reservation/reset/release, prefix
//! query bounds, checkpoint contract consistency, and a bounded prefill+decode submission cycle
//! without coupling to any concrete GPU driver or model format. [`device::suite`] checks the
//! [`infer_gpu_api::Device`] primitives, and [`host_device::HostDevice`] is a host double for them.
pub mod device;
pub mod host_device;
pub mod lifecycle;
