//! Decode launch geometry derived from hardware occupancy and the attention window.

use crate::constants::ATTENTION_SPLIT_THRESHOLD;
pub use infer_cuda_kernels::contract::GROUPED_ROWS;
use infer_cuda_kernels::contract::{MAX_GROUPED_PARTS, MAX_STACKED_PARTS, SPLIT_MAX_PARTS};
const WAVE_NUMERATOR: usize = 3;
const WAVE_DENOMINATOR: usize = 2;
/// Stacked CTAs resident per multiprocessor that the stacked split targets. A stacked CTA has one
/// warp per 16 rows, so a verify step of a small query group is a single warp: one per SM leaves
/// too few loads in flight to stream the KV, and two fit the shared memory of every geometry.
const STACKED_RESIDENT_CTAS: usize = 2;
/// Per-lane split CTAs resident per multiprocessor that a multi-lane launch targets. Such a CTA
/// stages small KV tiles through 8 KiB of shared memory behind block barriers, so one CTA keeps
/// few loads in flight; a dozen fit an SM, and eight hide the staging latency on every geometry.
const LANES_RESIDENT_CTAS: usize = 8;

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

/// Split of a per-lane launch over `lanes` query lanes: a single lane keeps the measured
/// [`grouped_parts_for`] split, while several lanes target about 1.5 waves of
/// [`LANES_RESIDENT_CTAS`] CTAs per multiprocessor across their KV heads.
pub fn lanes_parts_for(
    heads: usize,
    kv_heads: usize,
    multiprocessors: usize,
    lanes: usize,
) -> Option<usize> {
    let single = grouped_parts_for(heads, kv_heads, multiprocessors, lanes)?;
    if lanes == 1 {
        return Some(single);
    }
    let blocks = multiprocessors
        .saturating_mul(LANES_RESIDENT_CTAS)
        .saturating_mul(WAVE_NUMERATOR)
        .div_ceil(WAVE_DENOMINATOR);
    let limit = blocks
        .div_ceil(kv_heads.saturating_mul(lanes))
        .clamp(1, MAX_GROUPED_PARTS);
    Some(limit.next_power_of_two().max(single))
}

/// Split groups (`lanes * parts` per KV head) a scratch must hold so that every per-lane launch
/// over at most `lanes` lanes can use its own [`lanes_parts_for`] split.
pub fn lanes_scratch_groups(
    heads: usize,
    kv_heads: usize,
    multiprocessors: usize,
    lanes: usize,
) -> Option<usize> {
    (1..=lanes)
        .map(|width| {
            lanes_parts_for(heads, kv_heads, multiprocessors, width)
                .and_then(|parts| parts.checked_mul(width))
        })
        .try_fold(0, |most, groups| groups.map(|groups| most.max(groups)))
        .filter(|&groups| groups > 0)
}

/// Split of a stacked launch over `slots` sequences: about 1.5 waves of
/// [`STACKED_RESIDENT_CTAS`] CTAs per multiprocessor across the sequences' KV heads.
pub fn stacked_parts_for(kv_heads: usize, multiprocessors: usize, slots: usize) -> Option<usize> {
    if slots == 0 || kv_heads == 0 {
        return None;
    }
    let blocks = multiprocessors
        .saturating_mul(STACKED_RESIDENT_CTAS)
        .saturating_mul(WAVE_NUMERATOR)
        .div_ceil(WAVE_DENOMINATOR);
    let limit = blocks.div_ceil(kv_heads.saturating_mul(slots)).max(1);
    Some(limit.clamp(1, MAX_STACKED_PARTS).next_power_of_two())
}

/// Split groups (`slots * parts` per KV head) a scratch must hold so that every stacked launch
/// over at most `slots` sequences can use its own [`stacked_parts_for`] split.
pub fn stacked_scratch_groups(
    kv_heads: usize,
    multiprocessors: usize,
    slots: usize,
) -> Option<usize> {
    (1..=slots)
        .map(|width| {
            stacked_parts_for(kv_heads, multiprocessors, width)
                .and_then(|parts| parts.checked_mul(width))
        })
        .try_fold(0, |most, groups| groups.map(|groups| most.max(groups)))
        .filter(|&groups| groups > 0)
}
