//! Pack live decode slots into the lowest indices so a narrower replay rung covers them.

use super::{CudaExecutor, Home};
use crate::device::CudaDevice;
use infer_core::{Error, Result, StateId};
use std::collections::BTreeMap;
use std::mem::replace;

/// What one live sequence occupies in the target pool.
#[derive(Clone, Copy, Debug)]
struct Occupant {
    state: StateId,
    poisoned: bool,
    home: bool,
    draft: bool,
}

/// One planned move of a live sequence from `from` to the free slot `to`.
struct SlotMove {
    state: StateId,
    from: usize,
    to: usize,
    home: bool,
    target_rows: usize,
    draft_rows: usize,
}

/// Pick a free destination below the rung for every high occupant. Homes are packed first
/// because only a matching home program can receive a home sequence.
fn assign_destinations(
    high: &[(usize, Occupant)],
    free: &mut Vec<usize>,
    home_matches: impl Fn(usize, bool) -> bool,
) -> Option<Vec<(usize, Occupant, usize, bool)>> {
    if high.iter().any(|(_, occupant)| occupant.poisoned) {
        return None;
    }
    let mut moves = Vec::with_capacity(high.len());
    for home in [true, false] {
        for &(from, occupant) in high {
            if occupant.home != home {
                continue;
            }
            let index = free
                .iter()
                .position(|&to| !home || home_matches(to, occupant.draft))?;
            let to = free.remove(index);
            moves.push((from, occupant, to, home));
        }
    }
    Some(moves)
}

impl CudaExecutor {
    /// Pack live slots downward when a release made a narrower rung sufficient.
    ///
    /// Only sequences in slots at or above the target rung move, and only into free slots
    /// below it. The move keeps a home sequence's target and draft programs aligned with its
    /// new slot by swapping them with the free home at the destination.
    ///
    /// # Errors
    /// Rejects a slot/lease mismatch, a relocation precondition, and device failures.
    pub(super) fn compact_slots(&mut self) -> Result<()> {
        let result = self.pack_slots();
        if let Err(error) = result {
            // A failure after a move started can leave the pools and sequences out of step;
            // isolate the executor instead of reporting it idle for another request.
            self.fatal = Some(error.clone());
            return Err(error);
        }
        Ok(())
    }

    fn pack_slots(&mut self) -> Result<()> {
        let Some(pool) = self.slots.as_ref() else {
            return Ok(());
        };
        let live = self.live_slots()?;
        let count = live.len();
        let Some(rung) = pool.narrow_rung(count) else {
            return Ok(());
        };
        let highest = live.keys().next_back().map_or(0, |slot| slot + 1);
        if highest <= rung {
            return Ok(());
        }
        if live
            .iter()
            .any(|(&slot, occupant)| occupant.poisoned && slot >= rung)
        {
            return Ok(());
        }
        let moves = self.plan_moves(&live, rung)?;
        if moves.is_empty() {
            return Ok(());
        }
        let device = self.loaded.device().clone();
        let packed = moves.len();
        for step in moves {
            self.apply_slot_move(&step, &device)?;
        }
        tracing::debug!(
            target: "infer::cuda",
            packed,
            live = count,
            rung,
            "packed live decode slots"
        );
        Ok(())
    }

    /// Map each live slot to the sequence that drives it; slot leases must agree exactly.
    fn live_slots(&self) -> Result<BTreeMap<usize, Occupant>> {
        let pool = self
            .slots
            .as_ref()
            .ok_or_else(|| Error::invariant("CUDA slot pool"))?;
        let width = pool.width();
        let mut live = BTreeMap::new();
        for (&id, sequence) in &self.states {
            let slot = match (&sequence.slot, sequence.home) {
                (Some(lease), Some(home)) if lease.slot != home => {
                    return Err(Error::invariant("sequence slot and home disagree"));
                }
                (Some(lease), _) => lease.slot,
                (None, Some(home)) => home,
                (None, None) => continue,
            };
            if slot >= width {
                return Err(Error::invariant("live slot outside pool"));
            }
            let occupant = Occupant {
                state: id,
                poisoned: sequence.poisoned,
                home: sequence.home.is_some(),
                draft: sequence.speculation.is_some() || sequence.parked_draft.is_some(),
            };
            if live.insert(slot, occupant).is_some() {
                return Err(Error::invariant("duplicate live slot"));
            }
        }
        if pool.leased_slots() != live.keys().copied().collect::<Vec<_>>() {
            return Err(Error::invariant("slot leases and live sequences disagree"));
        }
        Ok(live)
    }

    /// Choose the moves that bring every live sequence below `rung`.
    fn plan_moves(&self, live: &BTreeMap<usize, Occupant>, rung: usize) -> Result<Vec<SlotMove>> {
        let pool = self
            .slots
            .as_ref()
            .ok_or_else(|| Error::invariant("CUDA slot pool"))?;
        let high: Vec<(usize, Occupant)> = live
            .range(rung..)
            .map(|(&slot, &occupant)| (slot, occupant))
            .collect();
        if high.is_empty() {
            return Ok(Vec::new());
        }
        let mut free: Vec<usize> = (0..rung)
            .filter(|slot| pool.slot_is_free(*slot) && !live.contains_key(slot))
            .collect();
        let Some(destinations) =
            assign_destinations(&high, &mut free, |to, draft| self.home_matches(to, draft))
        else {
            return Ok(Vec::new());
        };
        let mut moves = Vec::with_capacity(destinations.len());
        for (from, occupant, to, home) in destinations {
            if home && !matches!(self.homes.get(from), Some(None)) {
                return Ok(Vec::new());
            }
            let (target_rows, draft_rows) = self.move_rows(&occupant, from)?;
            self.check_move(from, to, target_rows, draft_rows)?;
            moves.push(SlotMove {
                state: occupant.state,
                from,
                to,
                home,
                target_rows,
                draft_rows,
            });
        }
        Ok(moves)
    }

    /// Rows each pool holds for the sequence being moved.
    fn move_rows(&self, occupant: &Occupant, from: usize) -> Result<(usize, usize)> {
        let state = self
            .states
            .get(&occupant.state)
            .ok_or_else(|| Error::invariant("slot move state"))?;
        let target_rows = if state.slot.is_some() {
            let pool = self
                .slots
                .as_ref()
                .ok_or_else(|| Error::invariant("CUDA slot pool"))?;
            *pool
                .cursors()
                .get(from)
                .ok_or_else(|| Error::invariant("slot move cursor"))?
        } else {
            state.program.position()
        };
        let draft_rows = state
            .speculation
            .as_ref()
            .map_or(0, |speculation| speculation.program.position());
        Ok((target_rows, draft_rows))
    }

    fn check_move(
        &self,
        from: usize,
        to: usize,
        target_rows: usize,
        draft_rows: usize,
    ) -> Result<()> {
        let pool = self
            .slots
            .as_ref()
            .ok_or_else(|| Error::invariant("CUDA slot pool"))?;
        pool.check_relocation(from, to, target_rows)?;
        if let Some(draft) = self.drafter.pool() {
            draft.check_relocation(from, to, draft_rows)?;
        }
        Ok(())
    }

    /// A free home at `slot` that has a draft program exactly when the sequence holds one.
    fn home_matches(&self, slot: usize, draft: bool) -> bool {
        self.homes
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|home| home.draft.is_some() == draft)
    }

    fn apply_slot_move(&mut self, step: &SlotMove, device: &CudaDevice) -> Result<()> {
        let pool = self
            .slots
            .as_mut()
            .ok_or_else(|| Error::invariant("CUDA slot pool"))?;
        pool.move_leased_slot(step.from, step.to, step.target_rows, device)?;
        if let Some(draft) = self.drafter.pool_mut() {
            draft.relocate_slot(step.from, step.to, step.draft_rows, device)?;
        }
        self.rebind_sequence(step)
    }

    /// Update the sequence's slot references and, for a home sequence, swap its programs with
    /// the free destination home while preserving their logical positions.
    fn rebind_sequence(&mut self, step: &SlotMove) -> Result<()> {
        let state = self
            .states
            .get_mut(&step.state)
            .ok_or_else(|| Error::invariant("slot move state"))?;
        if !step.home {
            let lease = state
                .slot
                .as_mut()
                .ok_or_else(|| Error::invariant("slot move lease"))?;
            lease.slot = step.to;
            return Ok(());
        }
        if !matches!(self.homes.get(step.from), Some(None)) {
            return Err(Error::invariant("slot move source home occupied"));
        }
        let home = self
            .homes
            .get_mut(step.to)
            .and_then(Option::take)
            .ok_or_else(|| Error::invariant("slot move destination home"))?;
        let target_position = state.program.position();
        let old_target = replace(&mut state.program, home.program);
        state.program.set_position(target_position);
        let old_draft = match (&mut state.speculation, home.draft) {
            (Some(speculation), Some(program)) => {
                let position = speculation.program.position();
                let old = replace(&mut speculation.program, program);
                speculation.program.set_position(position);
                Some(old)
            }
            (None, program) if program.is_some() == state.parked_draft.is_some() => {
                replace(&mut state.parked_draft, program)
            }
            _ => return Err(Error::invariant("slot move home draft mismatch")),
        };
        let source_home = self
            .homes
            .get_mut(step.from)
            .ok_or_else(|| Error::invariant("slot move source home"))?;
        *source_home = Some(Home {
            program: old_target,
            draft: old_draft,
        });
        state.home = Some(step.to);
        if let Some(lease) = state.slot.as_mut() {
            lease.slot = step.to;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
