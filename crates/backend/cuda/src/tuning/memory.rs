//! Hardware-derived workspace budgets shared by admission and graph allocation.

const MIB: u64 = 1024 * 1024;
/// Scales activation arena budget with VRAM (`<= 2 GiB -> 128 MiB`, `32 GiB -> 2 GiB`,
/// `64+ GiB` / H100 / H200 -> `4 GiB`), unlocking wider prefill batches on large GPUs.
const ARENA_DIVISOR: u64 = 16;
const MIN_ARENA_BUDGET: u64 = 128 * MIB;
const MAX_ARENA_BUDGET: u64 = 4096 * MIB;

pub fn arena_budget(total_memory_bytes: u64) -> u64 {
    (total_memory_bytes / ARENA_DIVISOR).clamp(MIN_ARENA_BUDGET, MAX_ARENA_BUDGET)
}
