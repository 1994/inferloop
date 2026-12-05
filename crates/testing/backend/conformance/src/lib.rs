//! Behavioral conformance suite every [`infer_spi::BackendProvider`] can run.
//!
//! [`lifecycle::suite`] exercises program validation, state reservation/reset/release, prefix
//! query bounds, checkpoint contract consistency, and a bounded prefill+decode submission cycle
//! without coupling to any concrete GPU driver or model format.
pub mod lifecycle;
