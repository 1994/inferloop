//! `ReplaySSM` cursor timeline: rounds never overwrite records they read, commits stay inside
//! the window, and settling folds exactly the selected slots.
use crate::resident::slot_batch::replay::{ReplayCursors, ReplayWindow};
use infer_core::Result;

const FIELDS: usize = 3;

/// Ring positions `[start, start + count)` modulo `capacity`.
fn span(start: usize, count: usize, capacity: usize) -> Vec<usize> {
    (0..count).map(|i| (start + i) % capacity).collect()
}

fn field(upload: &[i32], slot: usize, index: usize) -> usize {
    usize::try_from(upload[slot * FIELDS + index]).expect("cursor field")
}

#[test]
fn rounds_never_write_records_they_replay() -> Result<()> {
    for lanes in [2, 3, 4, 8, 9] {
        let window = ReplayWindow::for_verify(lanes)?;
        let capacity = window.capacity();
        let slots = 3;
        let mut cursors = ReplayCursors::new(window, slots);
        let mut upload = Vec::new();
        let mut folds = 0;
        for round in 0..200 {
            cursors.begin_round(lanes, &mut upload)?;
            assert_eq!(upload.len(), slots * FIELDS);
            for slot in 0..slots {
                let (start, held) = (field(&upload, slot, 0), field(&upload, slot, 1));
                let read = span(start, held, capacity);
                let written = span(start + held, lanes, capacity);
                assert!(read.iter().all(|position| !written.contains(position)));
                folds += field(&upload, slot, 2);
                let accepted = (round * 5 + slot * 3) % (lanes + 1);
                if accepted > 0 {
                    cursors.commit(slot, accepted)?;
                }
            }
        }
        assert!(folds > 0, "{lanes} lanes never folded");
    }
    Ok(())
}

#[test]
fn folded_round_continues_after_its_records() -> Result<()> {
    let window = ReplayWindow::for_verify(4)?;
    let mut cursors = ReplayCursors::new(window, 1);
    let mut upload = Vec::new();
    cursors.begin_round(4, &mut upload)?;
    cursors.commit(0, 4)?;
    cursors.begin_round(4, &mut upload)?;
    cursors.commit(0, 3)?;
    cursors.begin_round(4, &mut upload)?;
    // Seven held records and four more lanes overflow the eight-record window.
    assert_eq!(upload, [0, 7, 1]);
    assert_eq!(cursors.held(0), 0);
    cursors.commit(0, 2)?;
    cursors.begin_round(4, &mut upload)?;
    assert_eq!(upload, [7, 2, 0]);
    Ok(())
}

#[test]
fn commits_past_the_window_are_rejected() -> Result<()> {
    let window = ReplayWindow::for_verify(3)?;
    let mut cursors = ReplayCursors::new(window, 1);
    cursors.commit(0, 3)?;
    cursors.commit(0, 3)?;
    assert!(cursors.commit(0, 1).is_err());
    assert!(cursors.commit(1, 1).is_err());
    let mut upload = Vec::new();
    assert!(cursors.begin_round(4, &mut upload).is_err());
    Ok(())
}

#[test]
fn settle_folds_only_the_selected_slot() -> Result<()> {
    let window = ReplayWindow::for_verify(4)?;
    let mut cursors = ReplayCursors::new(window, 3);
    let mut upload = Vec::new();
    cursors.commit(0, 2)?;
    cursors.commit(2, 3)?;
    cursors.begin_settle(Some(2), &mut upload)?;
    assert_eq!(upload, [0, 2, 0, 0, 0, 0, 0, 3, 1]);
    assert_eq!((cursors.held(0), cursors.held(2)), (2, 0));
    cursors.begin_settle(None, &mut upload)?;
    assert_eq!(upload, [0, 2, 1, 0, 0, 0, 3, 0, 0]);
    assert_eq!(cursors.held(0), 0);
    assert!(cursors.begin_settle(Some(3), &mut upload).is_err());
    Ok(())
}

#[test]
fn rebinding_and_narrow_sync_carry_the_timeline() -> Result<()> {
    let window = ReplayWindow::for_verify(4)?;
    let mut full = ReplayCursors::new(window, 4);
    full.commit(1, 3)?;
    full.commit(3, 2)?;
    let mut narrow = ReplayCursors::new(window, 2);
    narrow.sync_from(&full);
    assert_eq!((narrow.held(0), narrow.held(1)), (0, 3));
    narrow.commit(1, 1)?;
    full.sync_from(&narrow);
    assert_eq!((full.held(1), full.held(3)), (4, 2));
    full.reset(1);
    assert_eq!(full.held(1), 0);
    Ok(())
}
