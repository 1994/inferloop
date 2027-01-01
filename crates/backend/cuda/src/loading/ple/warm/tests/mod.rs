use super::*;
use infer_ir::PleNgram;
use infer_models::{PleShardSlice, TensorDtype};
#[cfg(not(windows))]
use std::fs::OpenOptions;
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

    /// One byte per row, so the rows of the two ranges are the bytes they cover.
    fn table(&self) -> PleHostTable {
        let slices =
            [(1, WARM_CHUNK_BYTES + 5), (2 * WARM_CHUNK_BYTES, 9)].map(|(offset, byte_len)| {
                PleShardSlice {
                    path: self.0.clone(),
                    offset,
                    byte_len,
                    rows: byte_len,
                }
            });
        let ngram = PleNgram {
            layer: 0,
            ngram_size: 2,
            heads_per_ngram: 1,
            head_dim: 1,
            conv_kernel: 1,
            eos_token_id: 0,
            image_token_id: 0,
            layer_multipliers: vec![3, 5],
            head_offsets: vec![0],
            head_vocab_sizes: vec![4],
        };
        PleHostTable::from_safetensors_shards(&slices, 1, TensorDtype::F8E4m3, 1.0, &ngram).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        remove_file(&self.0).unwrap();
    }
}

#[test]
fn every_range_is_read_unless_the_read_is_stopped() {
    let fixture = Fixture::new("ranges");
    let table = fixture.table();
    let read = |stopped| read_through(&table, &AtomicBool::new(stopped)).unwrap();
    assert_eq!(read(false), WARM_CHUNK_BYTES + 14);
    assert_eq!(read(true), 0);
}

// Windows refuses to shorten a mapped file.
#[cfg(not(windows))]
#[test]
fn a_file_cut_short_after_it_was_mapped_is_an_error() {
    let fixture = Fixture::new("short");
    let table = fixture.table();
    let file = OpenOptions::new().write(true).open(&fixture.0).unwrap();
    file.set_len(WARM_CHUNK_BYTES as u64).unwrap();
    assert!(read_through(&table, &AtomicBool::new(false)).is_err());
}

#[test]
#[cfg(target_os = "linux")]
fn only_bytes_of_the_table_can_be_mapped_ahead() {
    let fixture = Fixture::new("map");
    let table = fixture.table();
    assert!(table.map_ahead(0, 0, WARM_CHUNK_BYTES + 5));
    assert!(table.map_ahead(1, 3, 6));
    assert!(!table.map_ahead(1, 3, 7));
    assert!(!table.map_ahead(2, 0, 1));
}

#[test]
fn dropping_the_warmer_ends_its_thread() {
    let fixture = Fixture::new("drop");
    let warmer = TableWarmer::start(&fixture.table()).unwrap().unwrap();
    let stop = Arc::clone(&warmer.stop);
    drop(warmer);
    // The thread owned the other reference, so it has ended.
    assert_eq!(Arc::strong_count(&stop), 1);
}

#[test]
fn an_in_memory_table_is_left_alone() {
    let table = PleHostTable::from_f32(1, 2, vec![0.0; 2]).unwrap();
    assert!(TableWarmer::start(&table).unwrap().is_none());
}
