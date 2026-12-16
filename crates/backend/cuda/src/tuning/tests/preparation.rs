use super::super::preparation::*;
use std::env::temp_dir;
use std::error::Error;
use std::fs::{create_dir_all, remove_dir_all, write};
use std::path::Path;
use std::process::id;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn stamp_needs_its_table_and_identity() -> Result<(), Box<dyn Error>> {
    let unique = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = temp_dir().join(format!("infer-stamp-{}-{unique}", id()));
    create_dir_all(&root)?;
    let table = root.join("tuning.json");
    let stamp = stamp_path(&table, &[b"first".to_vec()]);
    assert_ne!(stamp, stamp_path(&table, &[b"second".to_vec()]));
    let prepared = Prepared {
        width: 17,
        free_bytes: 25 << 30,
    };
    write_stamp(&stamp, prepared)?;
    assert_eq!(read_stamp(&table, &stamp), None);
    write(&table, "{}")?;
    assert_eq!(read_stamp(&table, &stamp), Some(prepared));
    // A stamp without the memory it started from cannot say whether it still applies.
    for unusable in ["17", "0 1024", "17 1024 3", "garbage", "17 -1"] {
        write(&stamp, unusable)?;
        assert_eq!(read_stamp(&table, &stamp), None, "{unusable}");
    }
    remove_dir_all(root)?;
    Ok(())
}

#[test]
fn an_absent_device_has_no_identity_and_reuses_no_preparation() {
    // No host exposes this many devices, so the selected ordinal's identity cannot be named.
    const ABSENT: usize = 4096;
    assert_eq!(device_identity(ABSENT), None);
    assert_eq!(
        prepared_width(Path::new("tuning.json"), &[b"serve".to_vec()], ABSENT),
        None
    );
}

#[test]
fn a_preparation_squeezed_by_foreign_memory_goes_stale_once_that_memory_is_free() {
    const GIB: u64 = 1 << 30;
    // Prepared while another server held most of a 32 GiB device: it captured no pool.
    let squeezed = Prepared {
        width: 1,
        free_bytes: 4 * GIB,
    };
    let headroom = GIB;
    assert!(squeezed.covers(4 * GIB, headroom));
    assert!(
        squeezed.covers(5 * GIB, headroom),
        "context-sized jitter keeps the stamp"
    );
    assert!(!squeezed.covers(5 * GIB + 1, headroom));
    assert!(!squeezed.covers(30 * GIB, headroom));
    // Less free memory than it saw only narrows the server's own plan.
    assert!(squeezed.covers(GIB, headroom));
}
