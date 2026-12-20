use super::super::ragged_batch::{
    INACTIVE_READOUT_ROW, INACTIVE_ROLE_CODE, INACTIVE_SLOT_ID, INACTIVE_STATE_POSITION,
    INACTIVE_TOKEN_ID, PackedRaggedBuffers, RAGGED_BATCH_INFO_STRIDE, RAGGED_BUCKETS,
    RAGGED_HEADER_MAX_KV_LEN, RAGGED_HEADER_NUM_SEGMENTS, RAGGED_HEADER_TOTAL_CTAS,
    RAGGED_HEADER_TOTAL_TOKENS, RAGGED_META_STRIDE, RaggedGeometry, SegmentInput, SegmentRole,
    pack_into, select_bucket,
};

fn base_geometry() -> RaggedGeometry {
    RaggedGeometry {
        max_rows: 16,
        max_readouts: 6,
        page_tokens: 4,
        vocabulary: 1024,
        group_size: 4,
        cta_tile_q: 16,
    }
}

#[test]
fn select_bucket_covers_boundaries() {
    assert_eq!(select_bucket(0), None);
    assert_eq!(select_bucket(1), Some(16));
    assert_eq!(select_bucket(16), Some(16));
    assert_eq!(select_bucket(17), Some(32));
    assert_eq!(select_bucket(1024), Some(*RAGGED_BUCKETS.last().unwrap()));
    assert_eq!(select_bucket(1025), None);
}

#[test]
fn pack_into_packs_mixed_segments_and_pads_tail() {
    let prefill_tokens = [10u32, 11, 12, 13, 14];
    let prefill_pos = [0u32, 1, 2, 3, 4];
    let prefill_pages = [7u32, 3];
    let decode_tokens = [20u32];
    let decode_pos = [8u32];
    let decode_pages = [9u32, 2, 5];
    let verify_tokens = [30u32, 31, 32];
    let verify_pos = [4u32, 5, 6];
    let verify_pages = [4u32, 6];

    let inputs = [
        SegmentInput {
            slot_id: 2,
            role: SegmentRole::Prefill,
            tokens: &prefill_tokens,
            rotary_positions: &prefill_pos,
            readout_count: 1,
            kv_len: 5,
            pages: &prefill_pages,
        },
        SegmentInput {
            slot_id: 0,
            role: SegmentRole::Decode,
            tokens: &decode_tokens,
            rotary_positions: &decode_pos,
            readout_count: 1,
            kv_len: 9,
            pages: &decode_pages,
        },
        SegmentInput {
            slot_id: 5,
            role: SegmentRole::Verify,
            tokens: &verify_tokens,
            rotary_positions: &verify_pos,
            readout_count: 3,
            kv_len: 7,
            pages: &verify_pages,
        },
    ];

    let mut out = PackedRaggedBuffers::default();
    let total = pack_into(&inputs, base_geometry(), &mut out).expect("valid ragged batch");
    assert_eq!(total, 9);
    assert_eq!(out.q_indptr, vec![0, 5, 6, 9]);
    assert_eq!(out.kv_indptr, vec![0, 2, 5, 7]);
    assert_eq!(out.kv_indices, vec![7, 3, 9, 2, 5, 4, 6]);
    assert_eq!(out.kv_last_page_len, vec![1, 1, 3]);
    assert_eq!(out.kv_len_arr, vec![5, 9, 7]);
    assert_eq!(out.readout_rows, vec![4, 5, 6, 7, 8, INACTIVE_READOUT_ROW]);

    // group_size=4, cta_tile_q=16 -> tiles = ceil(5*4/16)=2, ceil(1*4/16)=1, ceil(3*4/16)=1
    assert_eq!(out.request_indices, vec![0, 0, 1, 2]);
    assert_eq!(out.qo_tile_indices, vec![0, 1, 0, 0]);
    assert_eq!(out.kv_tile_indices, vec![0, 0, 0, 0]);
    assert_eq!(out.header[RAGGED_HEADER_TOTAL_CTAS], 4);
    assert_eq!(out.header[RAGGED_HEADER_NUM_SEGMENTS], 3);
    assert_eq!(out.header[RAGGED_HEADER_MAX_KV_LEN], 9);
    assert_eq!(out.header[RAGGED_HEADER_TOTAL_TOKENS], 9);

    assert_eq!(out.row_meta.len(), 16 * RAGGED_META_STRIDE);
    // First token of prefill.
    assert_eq!(
        &out.row_meta[0..4],
        &[10, 2, 0, SegmentRole::Prefill.code()]
    );
    // Single decode token at row 5.
    assert_eq!(
        &out.row_meta[5 * 4..6 * 4],
        &[20, 0, 8, SegmentRole::Decode.code()]
    );
    // First inactive tail row at row 9.
    assert_eq!(
        &out.row_meta[9 * 4..10 * 4],
        &[
            INACTIVE_TOKEN_ID,
            INACTIVE_SLOT_ID,
            INACTIVE_STATE_POSITION,
            INACTIVE_ROLE_CODE,
        ]
    );
    assert_eq!(out.batch_info.len(), 3 * RAGGED_BATCH_INFO_STRIDE);
    assert_eq!(&out.batch_info[0..4], &[0, 5, 5, 2]);
    assert_eq!(&out.batch_info[4..8], &[5, 1, 9, 0]);
    assert_eq!(&out.batch_info[8..12], &[6, 3, 7, 5]);
}

#[test]
fn pack_into_rejects_invalid_inputs_without_clobbering_buffers() {
    let valid_tokens = [1u32, 2];
    let valid_pos = [0u32, 1];
    let valid_pages = [3u32];
    let valid = [SegmentInput {
        slot_id: 1,
        role: SegmentRole::Decode,
        tokens: &valid_tokens,
        rotary_positions: &valid_pos,
        readout_count: 1,
        kv_len: 2,
        pages: &valid_pages,
    }];
    let mut out = PackedRaggedBuffers::default();
    let _ = pack_into(&valid, base_geometry(), &mut out).expect("seed valid buffer");
    let before = out.clone();

    // Duplicate slot ID.
    let dup = [valid[0], valid[0]];
    assert!(pack_into(&dup, base_geometry(), &mut out).is_err());
    assert_eq!(out.header, before.header);
    assert_eq!(out.row_meta, before.row_meta);

    // Empty input.
    assert!(pack_into(&[], base_geometry(), &mut out).is_err());
    // Token out of vocabulary.
    let oob_tok = [1024u32];
    let oob = [SegmentInput {
        tokens: &oob_tok,
        rotary_positions: &[0u32],
        kv_len: 1,
        ..valid[0]
    }];
    assert!(pack_into(&oob, base_geometry(), &mut out).is_err());
    // Short pages.
    let short_pages = [SegmentInput {
        kv_len: 9,
        pages: &[1u32, 2],
        ..valid[0]
    }];
    assert!(pack_into(&short_pages, base_geometry(), &mut out).is_err());
    // Too many readouts.
    let bad_readout = [SegmentInput {
        readout_count: 3,
        ..valid[0]
    }];
    assert!(pack_into(&bad_readout, base_geometry(), &mut out).is_err());
    assert_eq!(out.q_indptr, before.q_indptr);
}

#[test]
fn pack_into_reuses_capacity_across_calls() {
    let mut out = PackedRaggedBuffers::default();
    let seg = SegmentInput {
        slot_id: 0,
        role: SegmentRole::Decode,
        tokens: &[3u32],
        rotary_positions: &[0u32],
        readout_count: 1,
        kv_len: 1,
        pages: &[0u32],
    };
    let _ = pack_into(&[seg], base_geometry(), &mut out).expect("first pack");
    let cap_meta = out.row_meta.capacity();
    let cap_q = out.q_indptr.capacity();
    let cap_readout = out.readout_rows.capacity();
    let _ = pack_into(&[seg], base_geometry(), &mut out).expect("second pack");
    assert_eq!(out.row_meta.capacity(), cap_meta);
    assert_eq!(out.q_indptr.capacity(), cap_q);
    assert_eq!(out.readout_rows.capacity(), cap_readout);
}
