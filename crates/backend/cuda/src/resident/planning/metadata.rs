//! Scalar launch arguments update resident metadata without temporary device allocations.
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Allocation;
use infer_core::Result;

pub(in crate::resident) use crate::kernel_source::ops::{update_metadata as update, update_rotary};

/// Identity block table for one sequence's own KV cache: logical block `b` is physical block `b`.
/// One identity table per lane in a single `[lanes, blocks]` tensor.
pub(in crate::resident) fn identity_tables(
    device: &CudaDevice,
    capacity: usize,
    lanes: usize,
) -> Result<Allocation<i32>> {
    let blocks = capacity.div_ceil(KV_BLOCK_TOKENS).max(1);
    let values: Vec<i32> = (0..lanes)
        .flat_map(|_| 0..blocks)
        .map(|block| i32::try_from(block).unwrap_or(i32::MAX))
        .collect();
    device.runtime().upload(values)
}

pub(in crate::resident) fn identity_table(
    device: &CudaDevice,
    capacity: usize,
) -> Result<Allocation<i32>> {
    let blocks = capacity.div_ceil(KV_BLOCK_TOKENS);
    let values: Vec<i32> = (0..blocks)
        .map(|block| i32::try_from(block).unwrap_or(i32::MAX))
        .collect();
    if values.is_empty() {
        return Err(infer_core::Error::invalid("a block table needs capacity"));
    }
    device.runtime().upload(values)
}
