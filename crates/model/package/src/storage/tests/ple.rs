use super::super::ple::*;
use crate::storage::safetensors::TensorDtype;
use infer_core::{Error, Result};
use infer_ir::PleNgram;
use std::env::temp_dir;
use std::fs::File;
use std::fs::{create_dir_all, remove_dir_all};
use std::io::Write;
use std::process::id;

fn sample_ple(rows_per_head: u32, head_dim: usize) -> PleNgram {
    PleNgram {
        layer: 1,
        ngram_size: 2,
        heads_per_ngram: 2,
        head_dim,
        conv_kernel: 4,
        eos_token_id: 1,
        image_token_id: 2,
        layer_multipliers: vec![3, 5],
        head_offsets: vec![0, rows_per_head],
        head_vocab_sizes: vec![rows_per_head, rows_per_head],
    }
}

#[test]
fn fp8_e4m3_decoder_matches_exact_values() {
    assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
    assert_eq!(fp8_e4m3_to_f32(0x80).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
    assert_eq!(fp8_e4m3_to_f32(0xb8), -1.0);
    assert_eq!(fp8_e4m3_to_f32(0x7e), 448.0);
    assert_eq!(fp8_e4m3_to_f32(0xfe), -448.0);
    assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
    assert_eq!(fp8_e4m3_to_f32(0x07), 7.0 / 512.0);
    assert_eq!(fp8_e4m3_to_f32(0x08), 1.0 / 64.0);
    assert!(fp8_e4m3_to_f32(0x7f).is_nan());
    assert!(fp8_e4m3_to_f32(0xff).is_nan());
}

#[test]
fn multi_shard_fp8_table_decodes_rows_and_streams_chunks() -> Result<()> {
    let dir = temp_dir().join(format!("infer-ple-test-{}", id()));
    create_dir_all(&dir).map_err(|e| Error::invalid(e.to_string()))?;
    let path_a = dir.join("shard-a.bin");
    let path_b = dir.join("shard-b.bin");
    // 4 rows x 4 dims across 3 slices (2 in path_a, 1 in path_b).
    let raw_a: Vec<u8> = vec![
        0xaa, 0xbb, // leading header padding
        0x38, 0x40, 0xb8, 0x00, // row 0: [1.0, 2.0, -1.0, 0.0]
        0x30, 0x48, 0x01, 0x7e, // row 1: [0.5, 4.0, 1/512, 448.0]
        0x3c, 0xbc, 0x08, 0x88, // row 2: [1.5, -1.5, 1/64, -1/64]
    ];
    let raw_b: Vec<u8> = vec![
        0x44, 0xc4, 0x07, 0xfe, // row 3: [3.0, -3.0, 7/512, -448.0]
    ];
    File::create(&path_a)
        .and_then(|mut f| f.write_all(&raw_a))
        .map_err(|e| Error::invalid(e.to_string()))?;
    File::create(&path_b)
        .and_then(|mut f| f.write_all(&raw_b))
        .map_err(|e| Error::invalid(e.to_string()))?;
    let ple = sample_ple(2, 4);
    let table = PleHostTable::from_safetensors_shards(
        &[
            PleShardSlice {
                path: path_a.clone(),
                offset: 2,
                byte_len: 8,
                rows: 2,
            },
            PleShardSlice {
                path: path_a,
                offset: 10,
                byte_len: 4,
                rows: 1,
            },
            PleShardSlice {
                path: path_b,
                offset: 0,
                byte_len: 4,
                rows: 1,
            },
        ],
        4,
        TensorDtype::F8E4m3,
        0.5,
        &ple,
    )?;
    assert_eq!(table.rows(), 4);
    assert_eq!(table.raw_format(), Some(PleDeviceFormat::F8E4m3));
    assert_eq!(table.raw_byte_len(), 16);
    let mut row = [0.0f32; 4];
    table.decode_row(0, &mut row)?;
    assert_eq!(row, [0.5, 1.0, -0.5, 0.0]);
    table.decode_row(2, &mut row)?;
    assert_eq!(row, [0.75, -0.75, 1.0 / 128.0, -1.0 / 128.0]);
    table.decode_row(3, &mut row)?;
    assert_eq!(row, [1.5, -1.5, 7.0 / 1024.0, -224.0]);
    let mut streamed = Vec::new();
    table.for_each_raw_chunk(5, |chunk| {
        streamed.extend_from_slice(chunk);
        Ok(())
    })?;
    let mut expected = raw_a[2..].to_vec();
    expected.extend_from_slice(&raw_b);
    assert_eq!(streamed, expected);
    let mut rows = Vec::new();
    table.append_raw_rows([3, 0, 2], &mut rows)?;
    assert_eq!(
        rows,
        [&expected[12..16], &expected[0..4], &expected[8..12]].concat()
    );
    assert!(table.append_raw_rows([1, 4], &mut rows).is_err());
    // Far more rows than one block holds, ending inside a block and at the end of one.
    for count in [0, 256, 600] {
        rows.clear();
        let order = || (0..count).map(|index| (index * 3 + 1) % 4);
        table.append_raw_rows(order(), &mut rows)?;
        let each: Vec<u8> = order()
            .flat_map(|row| expected[row * 4..(row + 1) * 4].iter().copied())
            .collect();
        assert_eq!(rows, each, "{count} rows");
    }
    let _ = remove_dir_all(&dir);
    Ok(())
}
