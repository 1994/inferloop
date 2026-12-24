use super::*;
use std::fs::{remove_file, write};
use std::path::PathBuf;
use std::{env, process};

/// A table of two ranges in one file, separated by bytes that belong to something else.
struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let path = env::temp_dir().join(format!("infer-ple-warm-{name}-{}", process::id()));
        write(&path, vec![7; 3 * WARM_CHUNK_BYTES]).unwrap();
        Self(path)
    }

    fn ranges(&self) -> Vec<PleFileRange> {
        [(1, WARM_CHUNK_BYTES + 5), (2 * WARM_CHUNK_BYTES, 9)]
            .map(|(offset, byte_len)| PleFileRange {
                path: self.0.clone(),
                offset,
                byte_len,
            })
            .to_vec()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        remove_file(&self.0).unwrap();
    }
}

#[test]
fn available_memory_is_read_from_its_own_line() {
    let info = "MemTotal:       65536 kB\nMemFree:            7 kB\nMemAvailable:   1024 kB\n";
    assert_eq!(meminfo_available(info), Some(1024 * 1024));
    assert_eq!(meminfo_available("MemTotal: 65536 kB\n"), None);
    assert_eq!(meminfo_available("MemAvailable: many kB\n"), None);
}

#[test]
fn every_range_is_read_unless_the_read_is_stopped() {
    let fixture = Fixture::new("ranges");
    let ranges = fixture.ranges();
    let read = |stopped| read_through(&ranges, &AtomicBool::new(stopped)).unwrap();
    assert_eq!(read(false), WARM_CHUNK_BYTES + 14);
    assert_eq!(read(true), 0);
}

#[test]
fn a_range_past_the_end_of_its_file_is_an_error() {
    let fixture = Fixture::new("short");
    let mut ranges = fixture.ranges();
    ranges[1].byte_len = 2 * WARM_CHUNK_BYTES;
    assert!(read_through(&ranges, &AtomicBool::new(false)).is_err());
}

#[test]
fn dropping_the_warmer_ends_its_thread() {
    let fixture = Fixture::new("drop");
    let warmer = TableWarmer::start(&fixture.ranges()).unwrap().unwrap();
    let stop = Arc::clone(&warmer.stop);
    drop(warmer);
    // The thread owned the other reference, so it has ended.
    assert_eq!(Arc::strong_count(&stop), 1);
}

#[test]
fn an_in_memory_table_is_left_alone() {
    assert!(TableWarmer::start(&[]).unwrap().is_none());
}
