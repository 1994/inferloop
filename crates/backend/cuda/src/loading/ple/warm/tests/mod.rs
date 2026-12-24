use super::*;

fn table(rows: usize) -> PleHostTable {
    PleHostTable::from_f32(rows, 4, vec![1.0; rows * 4]).unwrap()
}

#[test]
fn available_memory_is_read_from_its_own_line() {
    let info = "MemTotal:       65536 kB\nMemFree:            7 kB\nMemAvailable:   1024 kB\n";
    assert_eq!(available_bytes(info), Some(1024 * 1024));
    assert_eq!(available_bytes("MemTotal: 65536 kB\n"), None);
    assert_eq!(available_bytes("MemAvailable: many kB\n"), None);
}

#[test]
fn a_stopped_read_visits_no_further_chunk() {
    let table = table(64);
    let bytes = table.raw_byte_len();
    assert_eq!(touch(&table, &AtomicBool::new(false)).unwrap(), bytes);
    assert_eq!(touch(&table, &AtomicBool::new(true)).unwrap(), 0);
}

#[test]
fn dropping_the_warmer_ends_its_thread() {
    let table = table(64);
    let warmer = TableWarmer::start(table).unwrap().unwrap();
    let stop = Arc::clone(&warmer.stop);
    drop(warmer);
    // The thread owned the other reference, so it has ended.
    assert_eq!(Arc::strong_count(&stop), 1);
}
