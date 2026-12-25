//! The MSL kernel sources, compiled as one library after the generated kernel ABI header.
//!
//! Runtime compilation does not resolve `#include`, so the sources are concatenated in this
//! order: the element math, codebooks and block decoders shared with CUDA, then shared helpers,
//! precede the kernels that use them.
use infer_kernel_api::abi::{CODEBOOK_HEADER, FORMATS_HEADER, MATH_HEADER};

/// The shared element math, codebooks and block decoders, and each kernel family's source, in compile order.
pub const SOURCES: &[&str] = &[
    MATH_HEADER,
    CODEBOOK_HEADER,
    FORMATS_HEADER,
    include_str!("kernels/common.metal"),
    include_str!("kernels/storage.metal"),
    include_str!("kernels/linear.metal"),
    include_str!("kernels/moe.metal"),
    include_str!("kernels/norm.metal"),
    include_str!("kernels/attention.metal"),
    include_str!("kernels/attention_block.metal"),
    include_str!("kernels/recurrent.metal"),
    include_str!("kernels/elementwise.metal"),
    include_str!("kernels/block_residual.metal"),
    include_str!("kernels/stream_residual.metal"),
    include_str!("kernels/block_draft.metal"),
    include_str!("kernels/vocoder.metal"),
    include_str!("kernels/vocoder_attn.metal"),
    include_str!("kernels/talker.metal"),
];
