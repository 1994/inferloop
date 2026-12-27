use super::super::{Occupant, assign_destinations};
use infer_core::{Error, Result, StateId};
use std::assert_matches;

fn occupant(state: StateId, home: bool, draft: bool, poisoned: bool) -> Occupant {
    Occupant {
        state,
        poisoned,
        home,
        draft,
    }
}

#[test]
fn homes_take_matching_destinations_before_leases() -> Result<()> {
    let lease = occupant(StateId::ONE, false, false, false);
    let home = occupant(StateId::new(2)?, true, true, false);
    let high = vec![(1, lease), (3, home)];
    let mut free = vec![0, 2];
    let moves = assign_destinations(&high, &mut free, |slot, draft| slot == 2 && draft)
        .ok_or_else(|| Error::invariant("expected destinations"))?;
    let assignments: Vec<(usize, usize)> =
        moves.iter().map(|&(from, _, to, _)| (from, to)).collect();
    assert_eq!(assignments, vec![(3, 2), (1, 0)]);
    assert_matches!(free.as_slice(), []);
    Ok(())
}

#[test]
fn a_home_without_a_matching_destination_blocks_packing() {
    let home = occupant(StateId::ONE, true, true, false);
    let mut free = vec![0];
    assert!(assign_destinations(&[(2, home)], &mut free, |_, _| false).is_none());
    assert_eq!(free, vec![0]);
}

#[test]
fn a_poisoned_high_slot_blocks_packing() {
    let poisoned = occupant(StateId::ONE, false, false, true);
    let mut free = vec![0];
    assert!(assign_destinations(&[(1, poisoned)], &mut free, |_, _| true).is_none());
}

#[test]
fn leases_use_lowest_free_slots_and_an_empty_high_set_needs_no_moves() -> Result<()> {
    let lease = occupant(StateId::ONE, false, false, false);
    let mut free = vec![0, 2];
    let moves = assign_destinations(&[(4, lease)], &mut free, |_, _| false)
        .ok_or_else(|| Error::invariant("expected destinations"))?;
    assert_eq!(moves[0].0, 4);
    assert_eq!(moves[0].2, 0);
    assert_eq!(free, vec![2]);
    let mut untouched = vec![0];
    let empty = assign_destinations(&[], &mut untouched, |_, _| true).unwrap_or_default();
    assert_matches!(empty.as_slice(), []);
    assert_eq!(untouched, vec![0]);
    Ok(())
}
