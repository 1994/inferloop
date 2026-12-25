//! Reusable model-owned execution recipes; no device selection or scheduling.
pub mod block_residual;
pub mod decoder;
pub mod encoder;
pub mod encoder_body;
pub mod features;
pub mod hyper_connection;
pub mod talker;
pub mod vocoder;

mod moe;
mod ple;

#[cfg(test)]
mod tests;
