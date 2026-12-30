//! Trade the token embedding's device memory for serving slots.
//!
//! A step looks up one embedding row per token, so reading the table from host RAM costs a few
//! kilobytes of bus traffic per generated token, while on the device it occupies as much memory as
//! several resident sequences.
use super::drafter::Drafter;
use super::execution::widest_funded;
use super::state::physical_after_release;
use crate::constants::{MAX_POOL_SLOTS, POOL_WIDTH_STEP};
use crate::loading::LoadedModel;
use infer_core::{ErrorCode, Result};
use infer_executor::{pooled_envelope, widest_self_funded};

/// Request-state funding settled before the draft engine reserves its rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StateFunding {
    /// Device bytes for request state, including what a moved embedding freed.
    pub budget: u64,
    /// Sequences worth holding resident.
    pub states: usize,
}

/// Move `loaded`'s embedding to host RAM if `budget` funds fewer slots than wanted and its memory
/// would fund more. Returns the budget for request state, which then includes the freed memory, and
/// the sequences it can serve.
/// # Errors
/// Returns quote and device failures. A host that cannot take the table keeps it on the device.
pub(super) fn fund_slots(
    loaded: &mut LoadedModel,
    budget: u64,
    maximum_states: usize,
    roofline: Option<usize>,
) -> Result<StateFunding> {
    if loaded.is_encoder() {
        return Ok(StateFunding {
            budget,
            states: maximum_states,
        });
    }
    let pooling = Drafter::pooling_of(loaded);
    let table = loaded.movable_embedding_bytes();
    // A draft that needs a slot for every sequence gains nothing from states beyond the slots, and
    // its rings are reserved for each state before any slot is: bound them together.
    let fund = |budget: u64, slots: usize| StateFunding {
        budget,
        states: if pooling.requires_pool() {
            maximum_states.min(slots.max(1))
        } else {
            maximum_states
        },
    };
    let maximum = maximum_states.min(MAX_POOL_SLOTS);
    let wanted = pooling
        .pool_roofline(roofline)
        .map_or(maximum, |bound| bound.min(maximum));
    let funded = |extra: u64| {
        let physical = physical_after_release(loaded, extra)?;
        let funding = (budget.saturating_add(extra), physical);
        funded_slots(loaded, funding, maximum_states).map(|slots| slots.min(wanted))
    };
    let slots = funded(0)?;
    if slots >= wanted || table == 0 {
        return Ok(fund(budget, slots));
    }
    let widened = funded(table)?;
    if widened <= slots {
        return Ok(fund(budget, slots));
    }
    match loaded.move_embedding_to_host() {
        // A program built earlier still holds the device copy: nothing was freed to fund slots.
        Ok(0) => Ok(fund(budget, slots)),
        Ok(freed) => {
            tracing::info!(target: "infer::executor", slots, widened, freed_bytes = freed,
                "token embedding moved to host RAM to fund more slots");
            Ok(fund(budget.saturating_add(freed), widened))
        }
        Err(error) if matches!(error.code, ErrorCode::Capacity | ErrorCode::Unsupported) => {
            tracing::warn!(target: "infer::executor", %error, slots, widened,
                "the host cannot hold the token embedding; serving fewer slots");
            Ok(fund(budget, slots))
        }
        Err(error) => Err(error),
    }
}

/// Slots the pool planner would fund from `budget`, of which `physical` bytes are free, when a
/// draft engine reserves rings for exactly the sequences those slots serve.
fn funded_slots(
    loaded: &LoadedModel,
    (budget, physical): (u64, u64),
    maximum_states: usize,
) -> Result<usize> {
    let scratch = loaded.shared_scratch_bytes()?;
    let pooling = Drafter::pooling_of(loaded);
    let maximum = maximum_states.min(MAX_POOL_SLOTS);
    let slots_beside = |states| {
        let rings = loaded.draft_ring_bytes(states)?;
        if budget <= rings {
            return Ok(0);
        }
        let envelope = pooled_envelope(physical.saturating_sub(rings), budget - rings, 0, scratch);
        let slots = (loaded.slot_capacity(), states);
        let plan = widest_funded(loaded, pooling, slots, envelope, 0)?;
        Ok(plan.map_or(0, |plan| plan.quote.width))
    };
    // States need no slot each unless the draft runs only in the pool.
    if !pooling.requires_pool() {
        return slots_beside(maximum);
    }
    let states = widest_self_funded(maximum, slots_beside)?;
    // The pool's own ladder: free memory differs a little between loads, tuned widths must not.
    let laddered = states < maximum && states > POOL_WIDTH_STEP;
    Ok(if laddered {
        states - states % POOL_WIDTH_STEP
    } else {
        states
    })
}
