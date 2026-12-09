//! The MSL kernel sources, compiled as one library after the generated kernel ABI header.
//!
//! Runtime compilation does not resolve `#include`, so the sources are concatenated in this
//! order: the element math shared with CUDA, then shared helpers and storage decoders, precede
//! the kernels that use them.
use infer_kernel_api::abi::MATH_HEADER;

/// The shared element math and each kernel family's source, in compile order.
pub const SOURCES: [&str; 11] = [
    MATH_HEADER,
    include_str!("kernels/common.metal"),
    include_str!("kernels/storage.metal"),
    include_str!("kernels/linear.metal"),
    include_str!("kernels/moe.metal"),
    include_str!("kernels/norm.metal"),
    include_str!("kernels/attention.metal"),
    include_str!("kernels/recurrent.metal"),
    include_str!("kernels/elementwise.metal"),
    include_str!("kernels/block_residual.metal"),
    include_str!("kernels/hyper_connection.metal"),
];
