//! The MSL kernel sources, compiled as one library after the generated kernel ABI header.
//!
//! Runtime compilation does not resolve `#include`, so the families are concatenated in this
//! order: shared helpers and storage decoders precede the kernels that use them.

/// Each kernel family's source, in compile order.
pub const SOURCES: [&str; 10] = [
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
