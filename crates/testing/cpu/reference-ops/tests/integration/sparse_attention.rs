//! Independent scalar reference tests for block-pooled sparse causal attention.
use infer_core::Result;
use infer_ir::{SparseAttention, TensorOp};
use infer_reference_ops::{
    SparseIndexReference, reference_operation, reference_sparse_attention, select_positions,
};
use infer_state::physical::{PagedRows, PhysicalTensor};

fn make_kv(kv_heads: usize, dim: usize, capacity: usize) -> Result<PhysicalTensor> {
    Ok(PhysicalTensor::Kv {
        keys: PagedRows::new(kv_heads * dim, 16, capacity)?,
        values: PagedRows::new(kv_heads * dim, 16, capacity)?,
    })
}

#[test]
fn sparse_attention_matches_dense_within_budget_and_selects_top_blocks_past_budget() -> Result<()> {
    let sparse = SparseAttention {
        query_heads: 2,
        kv_heads: 1,
        head_dim: 4,
        compress_ratio: 4,
        budget: 8,
        rotary_dim: 4,
        rope_theta: 10_000.0,
        norm_epsilon: 1e-6,
        norm_offset: 1.0,
    };
    let sparse_op = TensorOp::Attention {
        query_heads: 2,
        kv_heads: 1,
        head_dim: 4,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: Some(sparse),
    };
    let dense_op = TensorOp::Attention {
        query_heads: 2,
        kv_heads: 1,
        head_dim: 4,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    };
    let mut sparse_kv = make_kv(1, 4, 32)?;
    let mut dense_kv = make_kv(1, 4, 32)?;
    let mut index_state = SparseIndexReference::default();
    let k_norm = [0.0_f32; 4];

    // Steps 0..19 (4 complete blocks of 4 + 3 tail tokens = 19 tokens > budget 8).
    // Block 0 (positions 0..4) gets a strong positive key along dim 0; blocks 1..3 get negative
    // keys so ReLU zeroes them out. Block 0 must always be selected over blocks 1..3.
    for pos in 0_u16..19 {
        let pos_f = f32::from(pos);
        let pos_idx = usize::from(pos);
        let q = [0.5_f32, -0.25, 0.1, 0.3, -0.4, 0.2, 0.5, -0.1];
        let k = [0.2 * (pos_f + 1.0), -0.1 * pos_f, 0.05, -0.3];
        let v = [pos_f + 1.0, -pos_f, 0.5, 1.0];
        let q_idx = [1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let k_idx_raw = if pos_idx < 4 {
            // Block 0 at pos=0 has RoPE angle 0 -> aligned with q_idx=[1,0,0,0].
            [2.0_f32, 0.0, 0.0, 0.0]
        } else if (8..12).contains(&pos_idx) {
            // Block 2 gets zero raw keys except dim 2 so its score is moderate.
            [0.0_f32, 0.0, 1.0, 0.0]
        } else {
            [-2.0_f32, 0.0, 0.0, 0.0]
        };

        let sparse_out = reference_sparse_attention(
            &sparse_op,
            &[&q, &k, &v, &q_idx, &k_idx_raw, &k_norm],
            &mut sparse_kv,
            &mut index_state,
            pos_idx,
        )?;
        let dense_out =
            reference_operation(&dense_op, &[&q, &k, &v], Some(&mut dense_kv), 0, pos_idx)?;

        if pos_idx < 11 {
            // Complete blocks <= top_blocks (2): exact dense equivalence up to 2*4 + 3 = 11 tokens!
            for (s, d) in sparse_out[0].iter().zip(&dense_out[0]) {
                assert!(
                    (s - d).abs() < 1e-6,
                    "pos {pos_idx} within budget must match dense exactly: {s} vs {d}"
                );
            }
        }
    }
    // At pos = 18: 4 complete blocks (0..4) > top_blocks (2), plus 3 tail tokens (16, 17, 18).
    let q_idx = [1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let selected = select_positions(&q_idx, &index_state, sparse, 18, None);
    assert_eq!(
        selected.len(),
        8 + 3,
        "must select budget (8) + incomplete tail (3) positions"
    );
    // Block 0 (0..4) must be selected as top-1, and tail (16, 17, 18) must always be included.
    for p in [0, 1, 2, 3, 16, 17, 18] {
        assert!(
            selected.contains(&p),
            "position {p} must be in selected set {selected:?}"
        );
    }
    Ok(())
}
