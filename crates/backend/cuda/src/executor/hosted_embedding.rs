//! Trade the token embedding's device memory for serving slots.
//!
//! A step looks up one embedding row per token, so reading the table from host RAM costs a few
//! kilobytes of bus traffic per generated token, while on the device it occupies as much memory as
//! several resident sequences.
use super::drafter::Drafter;
use super::execution::{pooled_envelope, widest_funded};
use super::state::physical_available;
use crate::constants::MAX_POOL_SLOTS;
use crate::loading::LoadedModel;
use infer_core::{ErrorCode, Result};

/// Move `loaded`'s embedding to host RAM if `budget` funds fewer slots than wanted and its memory
/// would fund more. Returns the budget for request state, which then includes the freed memory.
/// # Errors
/// Returns quote and device failures. A host that cannot take the table keeps it on the device.
pub(super) fn fund_slots(
    loaded: &mut LoadedModel,
    budget: u64,
    maximum_states: usize,
    roofline: Option<usize>,
) -> Result<u64> {
    let pooling = Drafter::pooling_of(loaded);
    let table = loaded.movable_embedding_bytes();
    if loaded.is_encoder() || table == 0 || pooling.private(maximum_states, roofline) {
        return Ok(budget);
    }
    let maximum = maximum_states.min(MAX_POOL_SLOTS);
    let wanted = pooling
        .pool_roofline(roofline)
        .map_or(maximum, |bound| bound.min(maximum));
    let physical = physical_available(loaded)?;
    let funded = |extra: u64| {
        let funding = (budget.saturating_add(extra), physical.saturating_add(extra));
        funded_slots(loaded, funding, maximum_states).map(|slots| slots.min(wanted))
    };
    let slots = funded(0)?;
    if slots >= wanted {
        return Ok(budget);
    }
    let widened = funded(table)?;
    if widened <= slots {
        return Ok(budget);
    }
    match loaded.move_embedding_to_host() {
        Ok(freed) => {
            tracing::info!(target: "infer::executor", slots, widened, freed_bytes = freed,
                "token embedding moved to host RAM to fund more slots");
            Ok(budget.saturating_add(freed))
        }
        Err(error) if matches!(error.code, ErrorCode::Capacity | ErrorCode::Unsupported) => {
            tracing::warn!(target: "infer::executor", %error, slots, widened,
                "the host cannot hold the token embedding; serving fewer slots");
            Ok(budget)
        }
        Err(error) => Err(error),
    }
}

/// Slots the pool planner would fund from `budget`, of which `physical` bytes are free, after a
/// draft engine reserved its rings for `maximum_states` sequences.
fn funded_slots(
    loaded: &LoadedModel,
    (budget, physical): (u64, u64),
    maximum_states: usize,
) -> Result<usize> {
    let rings = loaded.draft_ring_bytes(maximum_states)?;
    if budget <= rings {
        return Ok(0);
    }
    let scratch = loaded.shared_scratch_bytes()?;
    let envelope = pooled_envelope(physical.saturating_sub(rings), budget - rings, 0, scratch);
    let slots = (
        loaded.model().max_sequence,
        maximum_states.min(MAX_POOL_SLOTS),
    );
    let plan = widest_funded(loaded, Drafter::pooling_of(loaded), slots, envelope, 0)?;
    Ok(plan.map_or(0, |plan| plan.quote.width))
}
