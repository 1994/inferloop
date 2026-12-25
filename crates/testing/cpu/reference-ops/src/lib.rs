//! Scalar reference implementations of the physical operations.
//!
//! A device kernel is compared against a computation that shares nothing with it but the operation
//! and the state layout. This crate is that reference: it executes no model, and the CUDA checks
//! compare against it rather than against a backend.

mod encoder;
mod hyper_connection;
mod kernels;
mod mixing;
mod sparse_attention;
mod vocoder;

pub use encoder::erf;
pub use kernels::{execute as reference_operation, sigmoid};
pub use sparse_attention::{SparseIndexReference, reference_sparse_attention, select_positions};
pub use vocoder::{causal_conv1d_stream, causal_trans_conv1d_stream, snake_beta};

mod moe;

#[cfg(test)]
mod tests;
