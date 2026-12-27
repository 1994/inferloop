use super::super::planning::validation::check_kernel_geometry;
use crate::constants::CONV_KERNEL_SIZE;
use infer_core::ErrorCode;
use infer_cuda_kernels::contract::{MAX_EXTENT, MAX_HEAD_DIM, QSA_MAX_HEAD_DIM};
use infer_ir::{RelativeBias, SparseAttention, TensorOp, ValueHeadOrder};

const fn rope(head_dim: usize, rotary_dim: usize) -> TensorOp {
    TensorOp::Rope {
        heads: 4,
        head_dim,
        rotary_dim,
        theta: 10_000.0,
    }
}

const fn attention(query_heads: usize, kv_heads: usize, head_dim: usize) -> TensorOp {
    TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    }
}

const fn delta(key_heads: usize, value_heads: usize, key_dim: usize, value_dim: usize) -> TensorOp {
    TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        value_order: ValueHeadOrder::Grouped,
    }
}

const fn conv(kernel: usize) -> TensorOp {
    TensorOp::Conv {
        channels: 1024,
        kernel,
    }
}

#[test]
fn recordable_geometry_loads() {
    for op in [
        delta(16, 48, 128, 128),
        conv(CONV_KERNEL_SIZE),
        rope(128, 128),
        rope(256, 64),
        attention(4, 2, 64),
        attention(4, 4, 128),
    ] {
        assert!(check_kernel_geometry(&op).is_ok(), "{op:?}");
    }
}

#[test]
fn geometry_without_a_kernel_is_refused_as_unsupported() {
    for op in [
        rope(48, 48),
        rope(100, 100),
        attention(4, 2, 48),
        attention(5, 2, 64),
        attention(4, 0, 64),
        delta(16, 48, 128, 64),
        delta(16, 48, 96, 96),
        delta(16, 40, 128, 128),
        delta(0, 48, 128, 128),
        conv(CONV_KERNEL_SIZE + 1),
    ] {
        let error = check_kernel_geometry(&op).unwrap_err();
        assert_eq!(error.code, ErrorCode::Unsupported, "{op:?}");
    }
}

const fn valid_sparse() -> SparseAttention {
    SparseAttention {
        query_heads: 4,
        kv_heads: 1,
        head_dim: 64,
        compress_ratio: 16,
        budget: 128,
        rotary_dim: 32,
        rope_theta: 10_000.0,
        norm_epsilon: 1e-6,
        norm_offset: 0.0,
    }
}

const fn biased_attention(head_dim: usize, bias: Option<RelativeBias>, sinks: bool) -> TensorOp {
    TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim,
        window: None,
        bias,
        sinks,
        bidirectional: false,
        scale: None,
        sparse: None,
    }
}

const fn sparse_attention(
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    sparse: SparseAttention,
    bias: Option<RelativeBias>,
    sinks: bool,
) -> TensorOp {
    TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window: None,
        bias,
        sinks,
        bidirectional: false,
        scale: None,
        sparse: Some(sparse),
    }
}

#[test]
fn biased_and_sparse_attention_geometries_preserve_support_and_error_codes() {
    let bias = RelativeBias {
        rank: 2,
        extent: 64,
    };
    for ok in [
        biased_attention(64, Some(bias), true),
        // Non-power-of-two warp multiple is accepted for biased+sinks attention.
        biased_attention(
            96,
            Some(RelativeBias {
                rank: 1,
                extent: MAX_EXTENT,
            }),
            true,
        ),
        sparse_attention(8, 2, 128, valid_sparse(), None, false),
        sparse_attention(8, 2, QSA_MAX_HEAD_DIM, valid_sparse(), None, false),
    ] {
        assert!(check_kernel_geometry(&ok).is_ok(), "{ok:?}");
    }

    let mut bad_indexer_kv = valid_sparse();
    bad_indexer_kv.kv_heads = 2;
    let mut bad_compress = valid_sparse();
    bad_compress.compress_ratio = 3;

    for unsupported in [
        biased_attention(64, Some(bias), false),
        biased_attention(64, None, true),
        biased_attention(48, Some(bias), true),
        biased_attention(MAX_HEAD_DIM + 32, Some(bias), true),
        biased_attention(64, Some(RelativeBias { rank: 1, extent: 0 }), true),
        biased_attention(
            64,
            Some(RelativeBias {
                rank: 1,
                extent: MAX_EXTENT + 1,
            }),
            true,
        ),
        sparse_attention(8, 2, 128, valid_sparse(), Some(bias), false),
        sparse_attention(8, 2, 128, valid_sparse(), None, true),
        sparse_attention(8, 2, QSA_MAX_HEAD_DIM * 2, valid_sparse(), None, false),
        sparse_attention(8, 2, 128, bad_indexer_kv, None, false),
        sparse_attention(8, 2, 128, bad_compress, None, false),
    ] {
        let error = check_kernel_geometry(&unsupported).unwrap_err();
        assert_eq!(error.code, ErrorCode::Unsupported, "{unsupported:?}");
    }
}
