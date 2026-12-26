use super::super::memory_ledger::{DeviceMemoryLedger, reconcile_static_used};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[test]
fn optional_reservations_respect_both_headroom_and_driver_ceiling() {
    let mut ledger = DeviceMemoryLedger::new(32 * GIB, 2 * GIB, Some(28 * GIB), 20 * GIB);
    assert_eq!(ledger.effective_ceiling_bytes(), 28 * GIB);
    assert_eq!(ledger.available_bytes(), 8 * GIB);
    assert!(ledger.can_reserve_optional(3 * GIB, 5 * GIB));
    assert!(!ledger.can_reserve_optional(3 * GIB + 1, 5 * GIB));

    ledger.set_sequence_bytes(4 * GIB, 2 * GIB);
    ledger.set_hot_prefix_bytes(2 * GIB);
    assert_eq!(ledger.available_bytes(), 0);
    assert!(ledger.within_ceiling());

    ledger.set_hot_prefix_bytes(2 * GIB + 1);
    assert!(!ledger.within_ceiling());

    let no_cap = DeviceMemoryLedger::new(32 * GIB, 2 * GIB, None, 20 * GIB);
    assert_eq!(no_cap.effective_ceiling_bytes(), 30 * GIB);
    assert!(no_cap.within_ceiling());
}

#[test]
fn high_water_floor_reserves_proactive_headroom_ahead_of_demand() {
    let ledger = DeviceMemoryLedger::new(32 * GIB, 2 * GIB, Some(30 * GIB), 10 * GIB);
    // Usable past static is 20 GiB -> 10% proactive reserve is 2 GiB.
    assert_eq!(ledger.high_water_floor(512 * MIB, 128 * MIB), 2560 * MIB);
    // Larger immediate snapshot demand overrides the 10% proactive floor.
    assert_eq!(ledger.high_water_floor(512 * MIB, 3 * GIB), 3584 * MIB);
}

#[test]
fn pending_releases_hold_capacity_until_settled() {
    let mut ledger = DeviceMemoryLedger::new(16 * GIB, GIB, Some(15 * GIB), 10 * GIB);
    assert_eq!(ledger.available_bytes(), 5 * GIB);
    ledger.record_pending_release(GIB);
    assert_eq!(ledger.available_bytes(), 4 * GIB);
    assert_eq!(ledger.dynamic_used_bytes(), GIB);

    ledger.settle_pending_release(512 * MIB);
    assert_eq!(ledger.available_bytes(), 4 * GIB + 512 * MIB);

    ledger.clear_pending_releases();
    assert_eq!(ledger.available_bytes(), 5 * GIB);
}

#[test]
fn reconcile_static_used_absorbs_context_overhead_without_double_counting() {
    // Observed driver usage = 32 - 12 = 20 GiB; 6 GiB are dynamic -> 14 GiB static (incl. context).
    assert_eq!(reconcile_static_used(32 * GIB, 12 * GIB, 6 * GIB), 14 * GIB);
    // Clamps cleanly at zero if dynamic bookkeeping briefly lags an async free.
    assert_eq!(reconcile_static_used(32 * GIB, 30 * GIB, 6 * GIB), 0);
}
