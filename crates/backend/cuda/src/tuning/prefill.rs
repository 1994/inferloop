//! Default projection policies; kernel modules retain only layout and ABI constraints.
use crate::constants::{MID_PREFILL_LANES, PREFILL_GEMM_TILE_N};
use infer_cuda_kernels::contract::target::Arch;

/// Vendor BF16 projection wins from medium-large dense weights (`2048x1024+`) upwards while
/// keeping small `MoE` routers (`<= 1M` elements) on `records_precise_sparse`.
const MIN_DELEGATED_WEIGHT_ELEMENTS: usize = 2 * 1024 * 1024;
/// Minimum geometry/work for small-`N` non-router dense projections to delegate to Tensor Core cuBLAS.
const MIN_DELEGATED_DENSE_ROWS: usize = 128;
const MIN_DELEGATED_DENSE_OUTPUTS: usize = 16;
const MIN_DELEGATED_DENSE_COLUMNS: usize = 256;
const MIN_DELEGATED_DENSE_OPS: usize = 32 * 1024 * 1024;
const TENSOR_CORE_MULTIPLE: usize = 8;

pub const fn delegate_dense(m: usize, n: usize, k: usize) -> bool {
    m.saturating_mul(k) > 0 && n.saturating_mul(k) >= MIN_DELEGATED_WEIGHT_ELEMENTS
}

/// Extends [`delegate_dense`] to small-`N` dense prefill projections when the program has no `MoE`
/// router banks needing exact F32 router precision.
pub const fn delegate_dense_for(m: usize, n: usize, k: usize, has_experts: bool) -> bool {
    if delegate_dense(m, n, k) {
        return true;
    }
    !has_experts
        && m >= MIN_DELEGATED_DENSE_ROWS
        && n >= MIN_DELEGATED_DENSE_OUTPUTS
        && k >= MIN_DELEGATED_DENSE_COLUMNS
        && n.is_multiple_of(TENSOR_CORE_MULTIPLE)
        && m.saturating_mul(n).saturating_mul(k) >= MIN_DELEGATED_DENSE_OPS
}

/// The fused draft projection has been qualified on this architecture.
pub fn fused_draft(architecture: &str) -> bool {
    Arch::from_sm_name(architecture).is_some_and(Arch::qualifies_fused_draft)
}

pub fn narrow_dense_layout(architecture: &str, shape: (usize, usize, usize)) -> bool {
    let (lanes, rows, columns) = shape;
    Arch::from_sm_name(architecture).is_some_and(Arch::qualifies_narrow_dense)
        && lanes == MID_PREFILL_LANES
        && (1..=PREFILL_GEMM_TILE_N).contains(&rows)
        && columns > 0
}
