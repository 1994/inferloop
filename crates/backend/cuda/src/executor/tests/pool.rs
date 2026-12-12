use super::super::pool::{Shell, select_shell};
use infer_ir::OutputReadout;

const GIB: u64 = 1 << 30;

fn shell(capacity: usize, budget: u64) -> Shell {
    Shell {
        capacity,
        budget,
        readout: OutputReadout::Logits,
        poisoned: false,
    }
}

#[test]
fn a_wider_shell_serves_a_shorter_request_when_its_charge_is_mostly_graphs() {
    // A 1024-position shell whose charge is dominated by capacity-independent prompt graphs.
    let shells = [shell(1024, 3 * GIB + GIB / 16)];
    assert_eq!(
        select_shell(shells, 181, OutputReadout::Logits, 3 * GIB),
        Some(0)
    );
}

#[test]
fn a_shell_charging_twice_a_fresh_program_is_not_reused() {
    let shells = [shell(32_768, 8 * GIB)];
    assert_eq!(
        select_shell(shells, 1024, OutputReadout::Logits, 4 * GIB),
        None
    );
    let shells = [shell(32_768, 8 * GIB - 1)];
    assert_eq!(
        select_shell(shells, 1024, OutputReadout::Logits, 4 * GIB),
        Some(0)
    );
}

#[test]
fn a_shell_too_short_for_the_request_is_never_reused() {
    let shells = [shell(256, GIB)];
    assert_eq!(select_shell(shells, 257, OutputReadout::Logits, GIB), None);
    assert_eq!(
        select_shell(shells, 256, OutputReadout::Logits, GIB),
        Some(0)
    );
}

#[test]
fn the_cheapest_eligible_shell_wins_and_ties_keep_the_oldest() {
    let shells = [
        shell(1024, 3 * GIB),
        shell(512, 2 * GIB),
        shell(512, 2 * GIB),
        shell(128, GIB),
    ];
    assert_eq!(
        select_shell(shells, 300, OutputReadout::Logits, 2 * GIB),
        Some(1)
    );
}

#[test]
fn poisoned_shells_and_other_readouts_are_skipped() {
    let mut poisoned = shell(512, GIB);
    poisoned.poisoned = true;
    let mut full = shell(512, GIB);
    full.readout = OutputReadout::Full;
    assert_eq!(
        select_shell([poisoned, full], 100, OutputReadout::Logits, GIB),
        None
    );
    assert_eq!(
        select_shell([poisoned, full], 100, OutputReadout::Full, GIB),
        Some(1)
    );
}

#[test]
fn compact_readouts_reuse_each_others_shells_while_full_stays_isolated() {
    let logits = shell(512, GIB);
    let mut none = shell(512, GIB);
    none.readout = OutputReadout::None;
    let mut full = shell(512, GIB);
    full.readout = OutputReadout::Full;
    assert_eq!(
        select_shell([logits], 100, OutputReadout::None, GIB),
        Some(0)
    );
    assert_eq!(
        select_shell([none], 100, OutputReadout::Logits, GIB),
        Some(0)
    );
    assert_eq!(
        select_shell([logits, none], 100, OutputReadout::Full, GIB),
        None
    );
    assert_eq!(select_shell([full], 100, OutputReadout::None, GIB), None);
}
