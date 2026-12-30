//! Pure host tests verifying load-time catalog cell resolution inside [`LoweredGraph`].
use super::{
    GraphFixture, HIDDEN, KV_HEADS, Q_HEADS, default_model, default_prepared, dense_fact, fp4_fact,
    fp8_block_fact,
};
use crate::launch::attention_mma::catalog::Variant;
use crate::resident::attention_lowering::{LaneAttentionState, Prepared as AttentionPrepared};
use crate::resident::lowered::facts::{
    ModelFacts, PrefillAttentionPrepared, PreparedFacts, ProjectionFact, StateBacking,
};
use crate::resident::lowered::{LoweredGraph, LoweringMode, VerifySection};
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use crate::strategy::LinearTiling;
use crate::tuning::attention::Choice as AttentionChoice;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::VERIFY_LANES;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_LANES, ATTENTION_DECODE_LANES_STACKED, ATTENTION_DECODE_SINGLE_BLOCK,
    ATTENTION_DECODE_SPLIT_KV, ATTENTION_PREFILL_CANONICAL, ATTENTION_PREFILL_FA3_BF16,
    ATTENTION_PREFILL_FA3_FP8, ATTENTION_PREFILL_FLASHINFER_BF16,
    ATTENTION_PREFILL_VECTOR_COMBINED, ATTENTION_VERIFY_GROUPED, ATTENTION_VERIFY_POOLED,
    DRAFT_FUSION_BATCHED, PROJECTION_BF16_CUBLAS, PROJECTION_BF16_GEMV, PROJECTION_BF16_NARROW,
    PROJECTION_BF16_SKINNY, PROJECTION_FP8_BLOCK_CUBLASLT, PROJECTION_FP8_BLOCK_DEEPGEMM,
    PROJECTION_FP8_BLOCK_NATIVE, PROJECTION_FP8_GEMV_NATIVE, PROJECTION_GROUPED_INT_GEMV,
    PROJECTION_GROUPED_INT_ROWS, PROJECTION_NVFP4_GEMV, PROJECTION_NVFP4_MMA,
    SPARSE_ATTENTION_FLASHINFER_QSA, SPARSE_ATTENTION_PAGED,
};
use infer_ir::kernel_catalog::{CellSource, CellTarget};
use infer_ir::{
    ComputeCapability, DataflowGraph, GroupedIntFormat, KvCacheEncoding, SparseAttention, TensorOp,
};

const SM90: ComputeCapability = ComputeCapability::new(9, 0);
const SM120: ComputeCapability = ComputeCapability::new(12, 0);
const STACKED_DIM: usize = 128;
const SIMT_Q_HEADS: usize = 24;
const SIMT_KV_HEADS: usize = 4;
const SIMT_DIM: usize = 256;
const SIMT_LANES: usize = 256;
const PROMPT_LANES: usize = 64;
const WIDE_PROMPT_LANES: usize = 128;
const POOL_SLOTS: usize = 4;
const WIDE_OUTPUTS: usize = 512;
const NARROW_OUTPUTS: usize = 16;
const SKINNY_OUTPUTS: usize = 8;
const FUSION_ROWS: usize = 1024;
const FUSION_COLS: usize = 2048;
const FUSION_TILE_M: usize = 4;
const FUSION_TILE_N: usize = 128;

fn dense_attn(query_heads: usize, kv_heads: usize, head_dim: usize) -> TensorOp {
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

fn single_attention_graph(
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<(DataflowGraph, TensorId, TensorId)> {
    let mut fixture = GraphFixture::new();
    let [q, k, v] = fixture.seed_split([
        query_heads * head_dim,
        kv_heads * head_dim,
        kv_heads * head_dim,
    ])?;
    let state = fixture.state(&[kv_heads, head_dim])?;
    let out = fixture.activation(query_heads * head_dim)?;
    fixture.node(
        dense_attn(query_heads, kv_heads, head_dim),
        &[q, k, v],
        &[out],
        &[state],
    )?;
    Ok((fixture.finish(Some(out), None), state, out))
}

fn lanes_prepared(state: TensorId) -> PreparedFacts {
    let mut prep = default_prepared();
    prep.attention_prepared.insert(
        (Q_HEADS, STACKED_DIM),
        AttentionPrepared {
            split: true,
            grouped_verify: true,
        },
    );
    prep.has_table_root = true;
    prep.lanes_attention_geometries
        .insert((Q_HEADS, KV_HEADS, STACKED_DIM));
    prep.states.insert(
        state,
        StateBacking {
            lane_attention: LaneAttentionState {
                scaled: true,
                shared_paged: Some(KvCacheEncoding::Fp8E4m3),
                all_pooled: true,
                pooled_root: false,
            },
            has_fp8_state: true,
            ..StateBacking::default()
        },
    );
    prep
}

#[test]
fn decode_and_verify_cell_resolution_covers_split_single_block_lanes_and_pooled_verify()
-> Result<()> {
    let (graph, state, _) = single_attention_graph(Q_HEADS, KV_HEADS, STACKED_DIM)?;
    let mut model = default_model();
    model.cell_target = Some(CellTarget::cuda_architecture(SM120));
    model.kv_encoding = KvCacheEncoding::Fp8E4m3;
    model.kv_scales.insert(state, [1.0, 1.0]);

    let flat = LoweringMode::Flat { skip_logits: false };
    let single = LoweredGraph::lower(&graph, &model, &default_prepared(), &flat)?;
    let single_cell = single
        .cell(1)
        .ok_or_else(|| Error::invariant("missing single-block decode cell"))?;
    assert_eq!(single_cell.cell.id(), ATTENTION_DECODE_SINGLE_BLOCK.id());
    assert_eq!(single_cell.source, CellSource::Selected);

    let lanes_prep = lanes_prepared(state);
    let split = LoweredGraph::lower(&graph, &model, &lanes_prep, &flat)?;
    let split_cell = split
        .cell(1)
        .ok_or_else(|| Error::invariant("missing split-KV decode cell"))?;
    assert_eq!(split_cell.cell.id(), ATTENTION_DECODE_SPLIT_KV.id());
    assert_eq!(split_cell.source, CellSource::Baseline);

    let slots_mode = LoweringMode::Slots {
        lanes: POOL_SLOTS,
        read_logits: false,
        profiled: false,
        has_external_rows: false,
    };
    let stacked = LoweredGraph::lower(&graph, &model, &lanes_prep, &slots_mode)?;
    assert_eq!(
        stacked.cell(1).map(|p| p.cell.id()),
        Some(ATTENTION_DECODE_LANES_STACKED.id())
    );

    let mut unstacked_model = model.clone();
    unstacked_model.kernels.stacks_lanes = false;
    let unstacked = LoweredGraph::lower(&graph, &unstacked_model, &lanes_prep, &slots_mode)?;
    assert_eq!(
        unstacked.cell(1).map(|p| p.cell.id()),
        Some(ATTENTION_DECODE_LANES.id())
    );

    let grouped = LoweredGraph::lower(
        &graph,
        &model,
        &lanes_prep,
        &LoweringMode::VerifyPair {
            lanes: VERIFY_LANES,
            prefill: None,
            shared_arena: false,
        },
    )?;
    let grouped_cell = grouped
        .cell(1)
        .ok_or_else(|| Error::invariant("missing grouped verify cell"))?;
    assert_eq!(grouped_cell.cell.id(), ATTENTION_VERIFY_GROUPED.id());
    assert_eq!(grouped_cell.source, CellSource::Baseline);

    let pooled = LoweredGraph::lower(
        &graph,
        &unstacked_model,
        &lanes_prep,
        &LoweringMode::SlotVerify {
            slots: POOL_SLOTS,
            verify: VERIFY_LANES,
            full_pool_slots: POOL_SLOTS,
            include_logits: false,
            section: VerifySection::all(graph.nodes.len()),
            fused_recurrent: false,
        },
    )?;
    let pooled_cell = pooled
        .cell(1)
        .ok_or_else(|| Error::invariant("missing pooled verify cell"))?;
    assert_eq!(pooled_cell.cell.id(), ATTENTION_VERIFY_POOLED.id());
    assert_eq!(pooled_cell.source, CellSource::Baseline);
    Ok(())
}

#[test]
fn prefill_attention_cells_reflect_tuned_fa3_fp8_simt_and_canonical_choices() -> Result<()> {
    let (graph, state, out) = single_attention_graph(SIMT_Q_HEADS, SIMT_KV_HEADS, SIMT_DIM)?;
    let prompt_mode = LoweringMode::Prompt {
        lanes: SIMT_LANES,
        include_logits: false,
        profiled: false,
        single_row_logits: false,
        has_external_rows: false,
        external_rows_len: 0,
        has_media_features: false,
        retained: None,
    };

    let mut hopper_fp8 = default_model();
    hopper_fp8.cell_target = Some(CellTarget::cuda_architecture(SM90));
    hopper_fp8.kv_encoding = KvCacheEncoding::Fp8E4m3;
    hopper_fp8.kv_scales.insert(state, [1.0, 1.0]);
    let mut fa3_prep = default_prepared();
    fa3_prep.prefill_attention.insert(
        (out, SIMT_LANES),
        PrefillAttentionPrepared {
            selected: Some(AttentionChoice::Mma {
                variant: Variant::FlashInferFa3,
            }),
            quantized: true,
            fits_f32: true,
            fits_bf16_mma: true,
        },
    );
    let fa3_fp8_lowered = LoweredGraph::lower(&graph, &hopper_fp8, &fa3_prep, &prompt_mode)?;
    assert_eq!(
        fa3_fp8_lowered.cell(1).map(|p| p.cell.id()),
        Some(ATTENTION_PREFILL_FA3_FP8.id())
    );

    let mut hopper_dense_kv = hopper_fp8.clone();
    hopper_dense_kv.kv_scales.clear();
    let fa3_bf16_lowered = LoweredGraph::lower(&graph, &hopper_dense_kv, &fa3_prep, &prompt_mode)?;
    assert_eq!(
        fa3_bf16_lowered.cell(1).map(|p| p.cell.id()),
        Some(ATTENTION_PREFILL_FA3_BF16.id())
    );

    let mut blackwell_fp8 = hopper_fp8.clone();
    blackwell_fp8.cell_target = Some(CellTarget::cuda_architecture(SM120));
    let fi_lowered = LoweredGraph::lower(&graph, &blackwell_fp8, &fa3_prep, &prompt_mode)?;
    assert_eq!(
        fi_lowered.cell(1).map(|p| p.cell.id()),
        Some(ATTENTION_PREFILL_FLASHINFER_BF16.id())
    );

    let mut simt_prep = default_prepared();
    simt_prep.prefill_attention.insert(
        (out, SIMT_LANES),
        PrefillAttentionPrepared {
            selected: Some(AttentionChoice::VectorSharedKvCombined),
            quantized: true,
            fits_f32: true,
            fits_bf16_mma: false,
        },
    );
    let simt_lowered = LoweredGraph::lower(&graph, &blackwell_fp8, &simt_prep, &prompt_mode)?;
    let simt_cell = simt_lowered
        .cell(1)
        .ok_or_else(|| Error::invariant("missing vector combined cell"))?;
    assert_eq!(simt_cell.cell.id(), ATTENTION_PREFILL_VECTOR_COMBINED.id());
    assert_eq!(simt_cell.source, CellSource::Selected);

    let canon = LoweredGraph::lower(&graph, &blackwell_fp8, &default_prepared(), &prompt_mode)?;
    assert_eq!(
        canon.cell(1).map(|p| p.cell.id()),
        Some(ATTENTION_PREFILL_CANONICAL.id())
    );
    Ok(())
}

fn projection_fixture() -> Result<(DataflowGraph, ModelFacts)> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(HIDDEN)?;
    let w_cublas = fixture.constant(&[WIDE_OUTPUTS, HIDDEN])?;
    let w_narrow = fixture.constant(&[NARROW_OUTPUTS, HIDDEN])?;
    let w_skinny = fixture.constant(&[SKINNY_OUTPUTS, HIDDEN])?;
    let w_fp8 = fixture.constant(&[HIDDEN, HIDDEN])?;
    let w_fp4 = fixture.constant(&[HIDDEN, HIDDEN / 2])?;
    let w_gi = fixture.constant(&[HIDDEN, HIDDEN])?;
    let w_emb = fixture.constant(&[FUSION_ROWS, FUSION_ROWS])?;
    let w_logits = fixture.constant(&[FUSION_ROWS, HIDDEN])?;

    let o_cublas = fixture.activation(WIDE_OUTPUTS)?;
    let o_narrow = fixture.activation(NARROW_OUTPUTS)?;
    let o_skinny = fixture.activation(SKINNY_OUTPUTS)?;
    let o_fp8 = fixture.activation(HIDDEN)?;
    let o_fp4 = fixture.activation(HIDDEN)?;
    let o_gi = fixture.activation(HIDDEN)?;
    let o_emb = fixture.activation(FUSION_ROWS)?;
    let o_logits = fixture.activation(FUSION_ROWS)?;

    fixture.node(TensorOp::Linear, &[input, w_cublas], &[o_cublas], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_narrow], &[o_narrow], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_skinny], &[o_skinny], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_fp8], &[o_fp8], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_fp4], &[o_fp4], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_gi], &[o_gi], &[])?;
    fixture.node(TensorOp::Embedding, &[w_emb], &[o_emb], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_logits], &[o_logits], &[])?;
    let graph = fixture.finish(Some(input), Some(o_logits));

    let mut model = default_model();
    model.architecture = "sm_120".to_owned();
    model.cell_target = Some(CellTarget::cuda_architecture(SM120));
    model.block_fp8_lt = true;
    model.has_fusion = true;
    model.fusion_shape = Some([FUSION_ROWS, FUSION_COLS]);
    model.fusion_tiling = Some(LinearTiling::new(FUSION_TILE_M, FUSION_TILE_N)?);
    model.embeddings.insert(w_emb);
    for id in [w_cublas, w_narrow, w_skinny, w_fp8, w_fp4, w_gi, w_logits] {
        model.constants.insert(id);
    }
    model
        .projections
        .insert(w_cublas, dense_fact(WIDE_OUTPUTS, HIDDEN));
    model
        .projections
        .insert(w_narrow, dense_fact(NARROW_OUTPUTS, HIDDEN));
    model
        .projections
        .insert(w_skinny, dense_fact(SKINNY_OUTPUTS, HIDDEN));
    model
        .projections
        .insert(w_fp8, fp8_block_fact(HIDDEN, HIDDEN));
    model
        .projections
        .insert(w_fp4, fp4_fact(HIDDEN, HIDDEN / 2));
    model.projections.insert(
        w_gi,
        ProjectionFact {
            format: Format::GroupedInt,
            shape: [HIDDEN, HIDDEN],
            activation: None,
            fp8_input: false,
            has_compact_fp8_scale: false,
            grouped_int_format: Some(GroupedIntFormat::Q4K),
            grouped_int_has_biases: false,
        },
    );
    model
        .projections
        .insert(w_logits, dense_fact(FUSION_ROWS, HIDDEN));
    Ok((graph, model))
}

#[test]
fn a_tile_kernel_is_reported_only_for_the_product_it_computes() -> Result<()> {
    let (graph, mut model) = projection_fixture()?;
    model.cell_target = Some(CellTarget::cuda_architecture(SM90));
    let weight = graph.nodes[3].inputs[1];
    let mut prep = default_prepared();
    prep.fp8_block_tiles.insert((weight, PROMPT_LANES));
    let tile = PROJECTION_FP8_BLOCK_DEEPGEMM.id();
    let library = PROJECTION_FP8_BLOCK_CUBLASLT.id();
    for (dtype, lanes, expected) in [
        (ActivationDtype::Bf16, PROMPT_LANES, tile),
        (ActivationDtype::Bf16, WIDE_PROMPT_LANES, library),
        // An F32 arena records the F32 product, which no tile computes.
        (ActivationDtype::F32, PROMPT_LANES, library),
    ] {
        model.activation_dtype = dtype;
        let prompt = LoweredGraph::lower(
            &graph,
            &model,
            &prep,
            &LoweringMode::Prompt {
                lanes,
                include_logits: false,
                profiled: false,
                single_row_logits: false,
                has_external_rows: false,
                external_rows_len: 0,
                has_media_features: false,
                retained: None,
            },
        )?;
        let cell = prompt
            .cell(3)
            .ok_or_else(|| Error::invariant("missing block FP8 cell"))?;
        assert_eq!(cell.cell.id(), expected);
        assert_ne!(cell.source, CellSource::Ineligible);
    }
    Ok(())
}

#[test]
fn projection_and_draft_fusion_cells_resolve_row_rungs_and_formats() -> Result<()> {
    let (graph, model) = projection_fixture()?;
    let mut prep = default_prepared();
    prep.has_draft_fusion_workspace = true;
    prep.draft_fusion_vendor_enabled = true;

    let prompt = LoweredGraph::lower(
        &graph,
        &model,
        &prep,
        &LoweringMode::Prompt {
            lanes: PROMPT_LANES,
            include_logits: true,
            profiled: false,
            single_row_logits: true,
            has_external_rows: true,
            external_rows_len: PROMPT_LANES * FUSION_ROWS,
            has_media_features: false,
            retained: None,
        },
    )?;
    assert_eq!(prompt.cells().len(), graph.nodes.len());
    let expected_prompt = [
        PROJECTION_BF16_CUBLAS.id(),
        PROJECTION_BF16_NARROW.id(),
        PROJECTION_BF16_NARROW.id(),
        PROJECTION_FP8_BLOCK_CUBLASLT.id(),
        PROJECTION_NVFP4_MMA.id(),
        PROJECTION_GROUPED_INT_ROWS.id(),
        DRAFT_FUSION_BATCHED.id(),
        PROJECTION_BF16_GEMV.id(),
    ];
    for (index, expected) in expected_prompt.into_iter().enumerate() {
        assert_eq!(prompt.cell(index).map(|p| p.cell.id()), Some(expected));
    }

    let mut model_no_lt = model.clone();
    model_no_lt.block_fp8_lt = false;
    let wide_prompt = LoweredGraph::lower(
        &graph,
        &model_no_lt,
        &prep,
        &LoweringMode::Prompt {
            lanes: WIDE_PROMPT_LANES,
            include_logits: false,
            profiled: false,
            single_row_logits: false,
            has_external_rows: false,
            external_rows_len: 0,
            has_media_features: false,
            retained: None,
        },
    )?;
    assert_eq!(
        wide_prompt.cell(2).map(|p| p.cell.id()),
        Some(PROJECTION_BF16_SKINNY.id())
    );
    assert_eq!(
        wide_prompt.cell(3).map(|p| p.cell.id()),
        Some(PROJECTION_FP8_BLOCK_NATIVE.id())
    );
    assert_eq!(wide_prompt.cell(7), None);

    let decode = LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::Flat { skip_logits: false },
    )?;
    for (index, expected) in [
        (0, PROJECTION_BF16_GEMV.id()),
        (3, PROJECTION_FP8_GEMV_NATIVE.id()),
        (4, PROJECTION_NVFP4_GEMV.id()),
        (5, PROJECTION_GROUPED_INT_GEMV.id()),
    ] {
        assert_eq!(decode.cell(index).map(|p| p.cell.id()), Some(expected));
    }
    Ok(())
}

#[test]
fn sparse_attention_cells_resolve_qsa_for_fp8_kv_and_paged_for_dense_kv() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [q, k, v] =
        fixture.seed_split([Q_HEADS * SIMT_DIM, KV_HEADS * SIMT_DIM, KV_HEADS * SIMT_DIM])?;
    let kv_state = fixture.state(&[KV_HEADS, SIMT_DIM])?;
    let idx_state = fixture.state(&[KV_HEADS, SIMT_DIM])?;
    let out = fixture.activation(Q_HEADS * SIMT_DIM)?;
    let sparse = TensorOp::Attention {
        query_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: SIMT_DIM,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: Some(SparseAttention {
            query_heads: Q_HEADS,
            kv_heads: 1,
            head_dim: STACKED_DIM,
            compress_ratio: 16,
            budget: 256,
            rotary_dim: STACKED_DIM,
            rope_theta: 10_000.0,
            norm_epsilon: 1e-6,
            norm_offset: 0.0,
        }),
    };
    fixture.node(sparse, &[q, k, v], &[out], &[kv_state, idx_state])?;
    let graph = fixture.finish(Some(out), None);

    let mode = LoweringMode::Flat { skip_logits: false };
    let mut dense_kv = default_model();
    dense_kv.cell_target = Some(CellTarget::cuda_architecture(SM120));
    let paged = LoweredGraph::lower(&graph, &dense_kv, &default_prepared(), &mode)?;
    assert_eq!(
        paged.cell(1).map(|p| p.cell.id()),
        Some(SPARSE_ATTENTION_PAGED.id())
    );

    let mut fp8_kv = dense_kv;
    fp8_kv.kv_encoding = KvCacheEncoding::Fp8E4m3;
    fp8_kv.kv_scales.insert(kv_state, [1.0, 1.0]);
    let qsa = LoweredGraph::lower(&graph, &fp8_kv, &default_prepared(), &mode)?;
    assert_eq!(
        qsa.cell(1).map(|p| p.cell.id()),
        Some(SPARSE_ATTENTION_FLASHINFER_QSA.id())
    );
    Ok(())
}
