//! Decode launch geometry derived from hardware occupancy and the attention window.

use crate::constants::ATTENTION_SPLIT_THRESHOLD;
pub use infer_cuda_kernels::contract::GROUPED_ROWS;
use infer_cuda_kernels::contract::{MAX_GROUPED_PARTS, SPLIT_MAX_PARTS};
const WAVE_NUMERATOR: usize = 3;
const WAVE_DENOMINATOR: usize = 2;

/// Match the existing F32 reduction tree using hardware/window facts, never KV storage capacity.
pub fn partitions(heads: usize, window: Option<usize>, multiprocessors: usize) -> usize {
    if window.is_some_and(|tokens| tokens < ATTENTION_SPLIT_THRESHOLD) {
        return 1;
    }
    let limit = multiprocessors.div_ceil(heads).clamp(1, SPLIT_MAX_PARTS);
    1 << limit.ilog2()
}

/// Target about 1.5 waves of KV-head CTAs, keeping the scratch bound independent of hardware.
/// On 170 SMs and four KV heads this retains the measured 64-way split.
pub fn grouped_parts(heads: usize, kv_heads: usize, multiprocessors: usize) -> Option<usize> {
    grouped_parts_for(heads, kv_heads, multiprocessors, 1)
}

/// [`grouped_parts`] for a launch covering `slots` sequences: their KV-head CTAs already share
/// the wave target, so each slot splits its context fewer times. Over-splitting short contexts
/// writes and merges more partial rows than the KV it reads.
pub fn grouped_parts_for(
    heads: usize,
    kv_heads: usize,
    multiprocessors: usize,
    slots: usize,
) -> Option<usize> {
    if slots == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || heads / kv_heads > GROUPED_ROWS
    {
        return None;
    }
    let blocks = multiprocessors
        .saturating_mul(WAVE_NUMERATOR)
        .div_ceil(WAVE_DENOMINATOR);
    let limit = blocks
        .div_ceil(kv_heads.saturating_mul(slots))
        .clamp(1, MAX_GROUPED_PARTS);
    Some(limit.next_power_of_two())
}

/// Split groups (`lanes * parts` per KV head) a scratch must hold so that every launch over at
/// most `lanes` lanes can use its own [`grouped_parts_for`] split: the power-of-two rounding
/// makes narrower launches need more groups than the widest one.
pub fn grouped_scratch_groups(
    heads: usize,
    kv_heads: usize,
    multiprocessors: usize,
    lanes: usize,
) -> Option<usize> {
    (1..=lanes)
        .map(|width| {
            grouped_parts_for(heads, kv_heads, multiprocessors, width)
                .and_then(|parts| parts.checked_mul(width))
        })
        .try_fold(0, |most, groups| groups.map(|groups| most.max(groups)))
        .filter(|&groups| groups > 0)
}
