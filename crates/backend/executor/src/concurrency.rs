//! Device-independent concurrency roofline, encoder slot sizing, and serving pool budget policy.
use infer_core::{Error, Result};
use infer_ir::OutputReadout;

/// Share of `state_budget` reserved for transient encoder activation and vision workspaces.
const ENCODER_WORKSPACE_BUDGET_DIVISOR: u64 = 2;
/// Representative sequence token length used to convert activation bytes per token into slots.
const ENCODER_REFERENCE_SEQ_TOKENS: usize = 512;
/// Target concurrent encoder sequences per compute unit before rounding up to a power of two.
const ENCODER_SEQS_PER_UNIT: usize = 2;
/// Protocol upper bound matching the frontdoor batch channel capacity.
pub const MAX_ENCODER_CONCURRENT_SEQS: usize = 256;

/// Derived concurrent sequence bounds for a KV-free bidirectional encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderConcurrency {
    /// Final concurrent slot limit clamped by both memory and compute bounds.
    pub selected: usize,
    /// Maximum concurrent sequences funded by the encoder workspace budget.
    pub memory_bound: usize,
    /// Power-of-two concurrency target derived from the device's compute units.
    pub compute_bound: usize,
}

fn extent_u128(elements: usize) -> Result<u128> {
    u64::try_from(elements)
        .map(u128::from)
        .map_err(|_| Error::invalid("concurrency roofline overflow"))
}

fn checked_mul_u128(a: u128, b: u128) -> Result<u128> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("concurrency roofline overflow"))
}

/// Steps per second, at the device's peak rate, that a default pool must still be able to run.
///
/// Past the crossover of compute and weight reads another sequence no longer comes for free, but
/// it still costs the others less than the queue costs it, until steps get long. Kernels run at a
/// third to a half of the peak, so that a full pool still steps about fifty times per second. On
/// RTX 5090 a 2B model crosses over at 7 (4-bit) to 20 (BF16) sequences; 62 serve 32 users
/// with 20-100% more tokens per second and a third of the time to first token.
const PEAK_STEPS_PER_SECOND: u128 = 125;

/// Harmonic mixed-precision concurrency roofline, at least one.
///
/// The larger of the crossover `ceil((memory_bytes * chip_peak) / (bandwidth * normalized_flops *
/// tokens))` and the sequences whose step still runs `PEAK_STEPS_PER_SECOND` times per second.
/// `chip_peak` is in operations and `bandwidth` in bytes per second.
/// The crossover of an equal-precision graph is `(peak / bandwidth) * (bytes / parameters) / (2 *
/// tokens)`.
/// Returns `Ok(None)` when `normalized_flops` is zero (no linear projections to bound).
///
/// # Errors
/// Rejects zero `memory_bytes`, `chip_peak`, `bandwidth`, or `tokens` when `normalized_flops` is
/// positive, and rejects intermediate arithmetic overflow.
pub fn roofline_concurrency_bound(
    memory_bytes: u128,
    normalized_flops: u128,
    chip_peak: u128,
    bandwidth: u128,
    tokens: usize,
) -> Result<Option<usize>> {
    if normalized_flops == 0 {
        return Ok(None);
    }
    if memory_bytes == 0 || chip_peak == 0 || bandwidth == 0 || tokens == 0 {
        return Err(Error::invalid(
            "roofline requires positive device/model facts",
        ));
    }
    let numerator = checked_mul_u128(memory_bytes, chip_peak)?;
    let denominator = checked_mul_u128(
        checked_mul_u128(bandwidth, normalized_flops)?,
        extent_u128(tokens)?,
    )?;
    let short_step = chip_peak / PEAK_STEPS_PER_SECOND / normalized_flops / extent_u128(tokens)?;
    Ok(Some(
        usize::try_from(numerator.div_ceil(denominator).max(short_step))
            .unwrap_or(usize::MAX)
            .max(1),
    ))
}

/// Derive default encoder concurrency from device memory budget, compute-unit count, and model
/// activation footprint per token rather than a hardcoded constant.
///
/// # Errors
/// Rejects a zero `state_budget` or zero `activation_bytes_per_token`, or per-sequence byte
/// arithmetic overflow.
pub fn derive_encoder_concurrency(
    state_budget: u64,
    compute_units: u32,
    activation_bytes_per_token: usize,
) -> Result<EncoderConcurrency> {
    if state_budget == 0 || activation_bytes_per_token == 0 {
        return Err(Error::invalid(
            "encoder concurrency requires positive state budget and activation footprint",
        ));
    }
    let workspace_budget = (state_budget / ENCODER_WORKSPACE_BUDGET_DIVISOR).max(1);
    let bytes_per_seq = u64::try_from(
        activation_bytes_per_token
            .checked_mul(ENCODER_REFERENCE_SEQ_TOKENS)
            .ok_or_else(|| Error::invalid("encoder per-sequence activation bytes overflow"))?,
    )
    .map_err(|_| Error::invalid("encoder per-sequence activation bytes overflow"))?;
    let memory_bound = usize::try_from((workspace_budget / bytes_per_seq).max(1))
        .unwrap_or(MAX_ENCODER_CONCURRENT_SEQS);
    let unit_target = usize::try_from(compute_units)
        .unwrap_or(1)
        .saturating_mul(ENCODER_SEQS_PER_UNIT)
        .max(1);
    let compute_bound = unit_target
        .checked_next_power_of_two()
        .unwrap_or(MAX_ENCODER_CONCURRENT_SEQS)
        .min(MAX_ENCODER_CONCURRENT_SEQS);
    let selected = memory_bound
        .min(compute_bound)
        .clamp(1, MAX_ENCODER_CONCURRENT_SEQS);
    Ok(EncoderConcurrency {
        selected,
        memory_bound,
        compute_bound,
    })
}

/// Choose a power-of-two pool capacity bucket from active requests that fit `limit` positions and
/// request a logits readout, returning `None` until at least two eligible requests exist.
#[must_use]
pub fn candidate_pool_capacity(
    states: impl Iterator<Item = (usize, OutputReadout)>,
    limit: usize,
) -> Option<usize> {
    let (count, capacity) = states
        .filter(|&(capacity, readout)| readout == OutputReadout::Logits && capacity <= limit)
        .fold((0, 1), |(count, maximum), (capacity, _)| {
            (count + 1, maximum.max(capacity))
        });
    (count >= 2).then(|| capacity.next_power_of_two().min(limit))
}

/// Available serving envelope for pool capture.
///
/// Private programs retain their reservation and shared prompt scratch while a lazy pool is built;
/// only an empty backend (`active == 0`) can spend the scratch reservation on the pool's worker,
/// capped above by physically available device memory.
#[must_use]
pub const fn pooled_envelope(physical: u64, budget: u64, active: u64, scratch: u64) -> u64 {
    let credit = if active == 0 { scratch } else { 0 };
    let budgeted = budget.saturating_sub(active).saturating_add(credit);
    if physical < budgeted {
        physical
    } else {
        budgeted
    }
}

/// Next retry quote budget after an over-envelope pool capture.
///
/// `allocated` is measured against the frozen pre-pool baseline, so `unquoted = allocated -
/// quoted` captures all unquoted graph/driver overhead. Subtracting `unquoted` from `envelope`
/// avoids double-subtracting across retries, while subtracting at least `max(overshoot, quantum)`
/// from `funding` guarantees monotonic termination.
#[must_use]
pub const fn pool_retry_budget(
    envelope: u64,
    funding: u64,
    quoted: u64,
    allocated: u64,
    kv_block: u64,
) -> u64 {
    let unquoted = allocated.saturating_sub(quoted);
    let overshoot = allocated.saturating_sub(envelope);
    let quantum = if kv_block > 1 { kv_block } else { 1 };
    let step = if overshoot > quantum {
        overshoot
    } else {
        quantum
    };
    let by_envelope = envelope.saturating_sub(unquoted);
    let by_progress = funding.saturating_sub(step);
    if by_envelope < by_progress {
        by_envelope
    } else {
        by_progress
    }
}

/// Effective serving envelope for an idle pool-replacement decision.
///
/// While a pool is resident, its recorded envelope stays an upper bound so an idle replacement can
/// reclaim that pool's own memory. Without a resident pool, use live free funding directly so a
/// stale higher envelope cannot trigger repeated futile retirements and captures.
#[must_use]
pub const fn effective_pool_envelope(
    has_pool: bool,
    recorded_envelope: u64,
    current_funding: u64,
) -> u64 {
    if has_pool && recorded_envelope > current_funding {
        recorded_envelope
    } else {
        current_funding
    }
}

/// Recovery disposition when a funded request-length pool capture leaves no resident pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolCaptureFallback {
    Fatal,
    RejectCapacity,
    ContinuePrivate,
}

/// Map an unfunded pool-capture outcome to its recovery action without quarantining healthy state.
#[must_use]
pub const fn pool_capture_fallback(has_fatal: bool, requires_pool: bool) -> PoolCaptureFallback {
    if has_fatal {
        PoolCaptureFallback::Fatal
    } else if requires_pool {
        PoolCaptureFallback::RejectCapacity
    } else {
        PoolCaptureFallback::ContinuePrivate
    }
}

/// Whether an unfunded request-length pool capture should immediately rebuild the baseline
/// zero-demand pool before returning from reservation pool resolution.
///
/// When the request cannot run privately (`requires_pool`) or its private state quote exceeds
/// the executor budget, rebuilding immediately restores pooled serving before the caller rejects
/// the request. When the request can fall back to private admission within budget, deferring the
/// rebuild avoids capturing a pool that private reservation preparation would immediately retire.
#[must_use]
pub const fn should_restore_baseline_pool(
    demand: usize,
    requires_pool: bool,
    private_within_budget: bool,
) -> bool {
    demand > 0 && (requires_pool || !private_within_budget)
}

/// Logical KV block ceiling reported before or after a demand-driven pool exists.
///
/// Covers any funded future `(width, capacity)` slot layout when no pool is yet captured, and
/// preserves the isolated private-sequence ceiling (`private_capacity / block_tokens`).
#[must_use]
pub const fn logical_kv_blocks(
    physical: usize,
    pending: Option<(usize, usize)>,
    private_capacity: usize,
    block_tokens: usize,
) -> usize {
    if block_tokens == 0 {
        return physical;
    }
    let pooled = match pending {
        Some((width, capacity)) => width.saturating_mul(capacity).div_ceil(block_tokens),
        None => physical,
    };
    let private_blocks = private_capacity.div_ceil(block_tokens);
    if pooled > private_blocks {
        pooled
    } else {
        private_blocks
    }
}

/// Prefix snapshots a conversation needs device room for: the one it resumes from, the one its
/// prompt publishes, and the copy in flight while the older one is demoted.
const MIN_HOT_PREFIX_SNAPSHOTS: u64 = 3;

/// Bytes of `funding` to keep out of the pool for prefix snapshots.
///
/// Each takes `snapshot` bytes, and together they get at most `target`. `shape` plans a pool from
/// what is left; `long` requests keep a working cache even when it narrows the pool.
#[must_use]
pub fn prefix_reserve(
    (target, snapshot): (u64, u64),
    funding: u64,
    long: bool,
    shape: impl Fn(u64) -> Option<(usize, usize)>,
) -> u64 {
    // Less than one snapshot holds none.
    if target == 0 || target < snapshot || target >= funding {
        return 0;
    }
    let Some(full) = shape(funding) else {
        return 0;
    };
    let working = snapshot
        .saturating_mul(MIN_HOT_PREFIX_SNAPSHOTS)
        .min(target);
    let mut reserve = target;
    loop {
        let planned = shape(funding - reserve);
        if planned == Some(full) || (long && reserve <= working && planned.is_some()) {
            return reserve;
        }
        reserve = if reserve > working {
            (reserve / 2).max(working)
        } else if reserve > snapshot {
            snapshot
        } else {
            return 0;
        };
    }
}

/// The most states, up to `maximum`, whose own reservations leave room for a slot each.
///
/// `slots_beside(states)` is the pool width that fits beside the reservations of `states`
/// sequences: it only shrinks as `states` grows, so the crossing is found by bisection.
///
/// # Errors
/// Returns the first failure of `slots_beside`.
pub fn widest_self_funded(
    maximum: usize,
    slots_beside: impl Fn(usize) -> Result<usize>,
) -> Result<usize> {
    if maximum == 0 || slots_beside(maximum)? >= maximum {
        return Ok(maximum);
    }
    // `served` states fit; `short` states do not.
    let (mut served, mut short) = (0, maximum);
    while short - served > 1 {
        let states = served.midpoint(short);
        if slots_beside(states)? >= states {
            served = states;
        } else {
            short = states;
        }
    }
    Ok(served)
}
