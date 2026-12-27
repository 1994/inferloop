use super::super::workspace::UsedHeaderCapture;
use crate::launch::attention_mma::UsedHeader;

const META_A: u64 = 0x1000_0000;
const META_B: u64 = 0x2000_0000;

#[test]
fn outside_capture_session_always_emits_prepare_used() {
    let mut tracker = UsedHeaderCapture::default();
    assert_eq!(tracker.header_for(META_A, 4096, 2048), UsedHeader::Emit);
    tracker.mark_prepared(META_A, 4096, 2048);
    assert_eq!(tracker.header_for(META_A, 4096, 2048), UsedHeader::Emit);
}

#[test]
fn within_capture_session_reuses_identical_key_and_reemits_on_change() {
    let mut tracker = UsedHeaderCapture::default();
    tracker.begin();
    assert_eq!(tracker.header_for(META_A, 4096, 2048), UsedHeader::Emit);
    tracker.mark_prepared(META_A, 4096, 2048);
    // Subsequent layers sharing metadata, cache capacity, and lanes skip prepare_fi_used.
    assert_eq!(tracker.header_for(META_A, 4096, 2048), UsedHeader::Prepared);
    // Changing any input (cache rows, lanes, or metadata pointer) re-emits prepare_fi_used.
    assert_eq!(tracker.header_for(META_A, 8192, 2048), UsedHeader::Emit);
    assert_eq!(tracker.header_for(META_A, 4096, 512), UsedHeader::Emit);
    assert_eq!(tracker.header_for(META_B, 4096, 2048), UsedHeader::Emit);
    // Invalidation (e.g. an intervening F32 MMA prepare) forces re-emission.
    tracker.invalidate();
    assert_eq!(tracker.header_for(META_A, 4096, 2048), UsedHeader::Emit);
    tracker.mark_prepared(META_A, 4096, 2048);
    assert_eq!(tracker.header_for(META_A, 4096, 2048), UsedHeader::Prepared);
    // Ending the capture clears state so the next graph starts fresh.
    tracker.end();
    assert_eq!(tracker.header_for(META_A, 4096, 2048), UsedHeader::Emit);
}
