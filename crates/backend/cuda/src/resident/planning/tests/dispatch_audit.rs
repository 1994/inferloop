//! Host and real-model tests verifying that `dispatch_audit` reads [`LoweredGraph`] directly
//! across linear, attention, recurrent delta, and routed expert operations.
use super::super::dispatch_audit::{AuditFacts, CellContext, Libraries, summarize_lowered};
use crate::AttentionProfile;
use crate::device::CudaDevice;
use crate::launch::attention_mma::catalog::Variant;
use crate::loading::{LoadOptions, LoadedModel};
use crate::resident::lowered::facts::{
    ExpertAuditStorage, ExpertBankFact, ExpertBankKind, KernelSupport, ModelFacts,
    PrefillAttentionPrepared, PreparedFacts, ProjectionFact, RecurrentPrefillPrepared,
};
use crate::resident::lowered::{LoweredGraph, LoweringMode};
use crate::resident::recurrent_lowering::ORDERED_BLOCK;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use crate::tuning::attention::Choice as AttentionChoice;
use infer_core::{Error, ModelId, OpId, Result, TensorId};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_SINGLE_BLOCK, ATTENTION_DECODE_SPLIT_KV, ATTENTION_PREFILL_CANONICAL,
    ATTENTION_PREFILL_FA3_FP8, ATTENTION_PREFILL_FLASHINFER_BF16,
    ATTENTION_PREFILL_VECTOR_COMBINED, PROJECTION_BF16_CUBLAS, PROJECTION_BF16_GEMV,
    PROJECTION_BF16_NARROW, PROJECTION_FP8_BLOCK_CUBLASLT, PROJECTION_FP8_BLOCK_NATIVE,
    PROJECTION_FP8_CHANNEL_CUBLASLT, PROJECTION_FP8_GEMV_NATIVE, PROJECTION_GROUPED_INT_GEMV,
    PROJECTION_GROUPED_INT_ROWS, PROJECTION_NVFP4_GEMV, PROJECTION_NVFP4_MMA,
    SPARSE_ATTENTION_FLASHINFER_QSA, SPARSE_ATTENTION_PAGED, catalog,
};
use infer_ir::kernel_catalog::{CellSource, CellTarget};
use infer_ir::{
    ComputeCapability, DType, DataflowGraph, GroupedIntFormat, KernelDispatchEntry,
    KvCacheEncoding, RouteScoring, SparseAttention, StateKind, TensorNode, TensorOp, TensorSpec,
    TensorStorage, ValueHeadOrder,
};
use infer_model_providers::default_registry;
use std::collections::{BTreeMap, BTreeSet};
use std::env::var;

const PREFILL_WIDTH: usize = 64;
const HIDDEN: usize = 256;

fn tid(raw: u64) -> Result<TensorId> {
    TensorId::new(raw)
}

fn oid(raw: u64) -> Result<OpId> {
    OpId::new(raw)
}

fn act(id: TensorId, shape: Vec<usize>) -> TensorSpec {
    TensorSpec {
        id,
        shape,
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    }
}

fn weight_spec(id: TensorId, shape: Vec<usize>, slot: &str) -> TensorSpec {
    TensorSpec {
        id,
        shape,
        dtype: DType::F32,
        storage: TensorStorage::Weight {
            slot: slot.to_owned(),
        },
    }
}

fn state_spec(id: TensorId, shape: Vec<usize>, layer: usize, kind: StateKind) -> TensorSpec {
    TensorSpec {
        id,
        shape,
        dtype: DType::F32,
        storage: TensorStorage::State { layer, kind },
    }
}

fn node(
    id: OpId,
    layer: usize,
    op: TensorOp,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    states: Vec<TensorId>,
) -> TensorNode {
    TensorNode {
        id,
        layer: Some(layer),
        op,
        inputs,
        outputs,
        states,
    }
}

fn sm120_target() -> CellTarget {
    CellTarget::cuda_architecture(ComputeCapability::new(12, 0))
}

fn all_libs() -> Libraries {
    Libraries {
        cublas: true,
        cublaslt: true,
        block_fp8_lt: true,
    }
}

fn base_model() -> ModelFacts {
    ModelFacts {
        constants: BTreeSet::new(),
        projections: BTreeMap::new(),
        embeddings: BTreeSet::new(),
        expert_banks: BTreeMap::new(),
        rope_frequencies: BTreeSet::new(),
        kv_scales: BTreeMap::new(),
        activation_dtype: ActivationDtype::F32,
        attention_profile: AttentionProfile::Bf16,
        bf16_attention_profile: true,
        kv_encoding: KvCacheEncoding::F32,
        has_fusion: false,
        fusion_shape: None,
        fusion_tiling: None,
        architecture: "sm_120a".to_owned(),
        cell_target: Some(sm120_target()),
        block_fp8_lt: false,
        kernels: KernelSupport::default(),
    }
}

fn proj_fact(
    format: Format,
    shape: [usize; 2],
    activation: Option<ActivationQuantization>,
    has_compact_fp8_scale: bool,
    grouped_int_format: Option<GroupedIntFormat>,
) -> ProjectionFact {
    ProjectionFact {
        format,
        shape,
        activation,
        fp8_input: false,
        has_compact_fp8_scale,
        grouped_int_format,
        grouped_int_has_biases: false,
    }
}

fn find_entry<'a>(
    entries: &'a [KernelDispatchEntry],
    graph: &str,
    op: &str,
    variant: &str,
) -> Option<&'a KernelDispatchEntry> {
    entries
        .iter()
        .find(|e| e.graph == graph && e.op == op && e.variant == variant)
}

fn linear_fixture_graph(
    specs: &[(usize, usize)],
    single_logits: bool,
) -> Result<(DataflowGraph, Vec<TensorId>)> {
    let mut graph = DataflowGraph::default();
    let input = tid(1)?;
    graph.tensors.push(act(input, vec![HIDDEN]));
    graph.input = Some(input);
    let mut next_tensor = 2u64;
    let mut weight_ids = Vec::with_capacity(specs.len());
    let mut last_out = input;
    for (idx, &(outputs, columns)) in specs.iter().enumerate() {
        let src = if columns == HIDDEN {
            input
        } else {
            let sliced = tid(next_tensor)?;
            next_tensor += 1;
            let rest = tid(next_tensor)?;
            next_tensor += 1;
            graph.tensors.push(act(sliced, vec![columns]));
            graph.tensors.push(act(rest, vec![HIDDEN - columns]));
            let split = TensorOp::Split {
                widths: vec![columns, HIDDEN - columns],
                heads: 1,
            };
            graph.nodes.push(node(
                oid((idx * 2 + 1) as u64)?,
                0,
                split,
                vec![input],
                vec![sliced, rest],
                Vec::new(),
            ));
            sliced
        };
        let weight = tid(next_tensor)?;
        next_tensor += 1;
        let output = tid(next_tensor)?;
        next_tensor += 1;
        graph.tensors.push(weight_spec(
            weight,
            vec![outputs, columns],
            &format!("w{idx}"),
        ));
        graph.tensors.push(act(output, vec![outputs]));
        graph.nodes.push(node(
            oid((idx * 2 + 2) as u64)?,
            0,
            TensorOp::Linear,
            vec![src, weight],
            vec![output],
            Vec::new(),
        ));
        weight_ids.push(weight);
        last_out = output;
    }
    graph.hidden = Some(input);
    graph.logits = single_logits.then_some(last_out);
    graph.plan_lifetimes()?;
    Ok((graph, weight_ids))
}

fn run_audit(
    graph: &DataflowGraph,
    model: &ModelFacts,
    (prefill_prep, decode_prep): (&PreparedFacts, &PreparedFacts),
    facts: AuditFacts,
    width: usize,
    single_row_logits: bool,
    cells: Option<CellContext<'_>>,
) -> Result<Vec<KernelDispatchEntry>> {
    let mut audit_model = model.clone();
    audit_model.attention_profile = facts.attention_profile;
    audit_model.bf16_attention_profile = facts.attention_profile.is_bf16();
    audit_model.kv_encoding = facts.kv_encoding;
    audit_model.block_fp8_lt = facts.libraries.block_fp8_lt;
    audit_model.cell_target = cells.map(|context| context.target.clone());
    let catalog = cells.map(|context| context.catalog);
    let target = cells.map(|context| context.target);
    let prefill = LoweredGraph::lower_with_catalog(
        graph,
        &audit_model,
        prefill_prep,
        &LoweringMode::Prompt {
            lanes: width,
            include_logits: true,
            profiled: false,
            single_row_logits,
            has_external_rows: false,
            external_rows_len: 0,
            has_media_features: false,
            retained: None,
        },
        catalog,
        target,
    )?;
    let decode = LoweredGraph::lower_with_catalog(
        graph,
        &audit_model,
        decode_prep,
        &LoweringMode::Flat { skip_logits: false },
        catalog,
        target,
    )?;
    Ok(summarize_lowered(
        "target",
        graph,
        &audit_model,
        facts,
        (&prefill, &decode),
    ))
}

fn build_linear_suite() -> Result<(DataflowGraph, ModelFacts)> {
    let specs = [
        (512, 256),
        (16, 16),
        (256, 256),
        (256, 64),
        (256, 256),
        (256, 12),
        (256, 256),
        (256, 256),
        (256, 256),
        (256, 256),
        (512, 256),
    ];
    let (graph, weights) = linear_fixture_graph(&specs, true)?;
    let mut model = base_model();
    let entries = [
        (Format::Dense, [512, 256], None, false, None),
        (Format::Dense, [16, 16], None, false, None),
        (
            Format::Fp8Block,
            [256, 256],
            Some(ActivationQuantization::Fp8Token),
            true,
            None,
        ),
        (
            Format::Fp8Block,
            [256, 64],
            Some(ActivationQuantization::Fp8Token),
            false,
            None,
        ),
        (
            Format::Fp8,
            [256, 256],
            Some(ActivationQuantization::Fp8Token),
            false,
            None,
        ),
        (
            Format::Fp8,
            [256, 12],
            Some(ActivationQuantization::Fp8Token),
            false,
            None,
        ),
        (Format::Fp8, [256, 256], None, false, None),
        (
            Format::Fp4,
            [256, 128],
            Some(ActivationQuantization::Fp4(1.0)),
            false,
            None,
        ),
        (Format::Fp4, [256, 128], None, false, None),
        (
            Format::GroupedInt,
            [256, 256],
            None,
            false,
            Some(GroupedIntFormat::Q4K),
        ),
        (Format::Dense, [512, 256], None, false, None),
    ];
    for (id, (fmt, shape, act_q, compact, gi)) in weights.into_iter().zip(entries) {
        model.constants.insert(id);
        model
            .projections
            .insert(id, proj_fact(fmt, shape, act_q, compact, gi));
    }
    Ok((graph, model))
}

fn assert_linear_cell_table(report: &[KernelDispatchEntry]) -> Result<()> {
    let expected = [
        (
            "target:prefill",
            "linear:prompt_dense_tile",
            1,
            PROJECTION_BF16_NARROW.id().as_str(),
        ),
        (
            "target:prefill",
            "linear:fp8_block_cublaslt",
            1,
            PROJECTION_FP8_BLOCK_CUBLASLT.id().as_str(),
        ),
        (
            "target:prefill",
            "linear:fp8_block_gemm",
            1,
            PROJECTION_FP8_BLOCK_NATIVE.id().as_str(),
        ),
        (
            "target:prefill",
            "linear:fp8_channel_lt_or_mma",
            2,
            PROJECTION_FP8_CHANNEL_CUBLASLT.id().as_str(),
        ),
        (
            "target:prefill",
            "linear:nvfp4_mma",
            1,
            PROJECTION_NVFP4_MMA.id().as_str(),
        ),
        (
            "target:prefill",
            "linear:grouped_int_rows",
            1,
            PROJECTION_GROUPED_INT_ROWS.id().as_str(),
        ),
        (
            "target:decode",
            "linear:fp8_block_gemv",
            1,
            PROJECTION_FP8_GEMV_NATIVE.id().as_str(),
        ),
        (
            "target:decode",
            "linear:fp8_block_gemm",
            1,
            PROJECTION_FP8_BLOCK_NATIVE.id().as_str(),
        ),
        (
            "target:decode",
            "linear:fp8_channel_gemv",
            2,
            PROJECTION_FP8_GEMV_NATIVE.id().as_str(),
        ),
        (
            "target:decode",
            "linear:fp8_channel_lt",
            1,
            PROJECTION_FP8_CHANNEL_CUBLASLT.id().as_str(),
        ),
        (
            "target:decode",
            "linear:nvfp4_gemv",
            1,
            PROJECTION_NVFP4_GEMV.id().as_str(),
        ),
    ];
    for (phase, variant, expected_count, expected_cell) in expected {
        let entry = find_entry(report, phase, "linear", variant)
            .ok_or_else(|| Error::invariant(format!("missing {phase}/{variant}")))?;
        assert_eq!(
            (entry.count, entry.cell.as_deref()),
            (expected_count, Some(expected_cell)),
            "unexpected audit entry for {phase}/{variant}"
        );
        assert_ne!(
            entry.source,
            Some(CellSource::Ineligible),
            "{phase}/{variant} must not report Ineligible"
        );
    }
    Ok(())
}

#[test]
fn dispatch_audit_linear_prefill_and_decode_follow_lowered_graph() -> Result<()> {
    let (graph, model) = build_linear_suite()?;
    let cat = catalog()?;
    let target = sm120_target();
    let ctx = Some(CellContext {
        catalog: &cat,
        target: &target,
    });
    let prep = PreparedFacts::default();
    let facts = AuditFacts {
        attention_profile: AttentionProfile::Bf16,
        kv_encoding: KvCacheEncoding::F32,
        libraries: all_libs(),
    };
    let report = run_audit(
        &graph,
        &model,
        (&prep, &prep),
        facts,
        PREFILL_WIDTH,
        true,
        ctx,
    )?;

    let cublas = find_entry(&report, "target:prefill", "linear", "linear:cublas_dense")
        .ok_or_else(|| Error::invariant("missing cublas_dense"))?;
    assert_eq!(cublas.count, 1);
    assert!(!cublas.fallback);
    assert_eq!(
        cublas.cell.as_deref(),
        Some(PROJECTION_BF16_CUBLAS.id().as_str())
    );

    let logits_gemv = find_entry(&report, "target:prefill", "linear", "linear:dense_gemv")
        .ok_or_else(|| Error::invariant("missing single-row logits dense_gemv"))?;
    assert_eq!(logits_gemv.count, 1);
    assert_eq!(
        logits_gemv.cell.as_deref(),
        Some(PROJECTION_BF16_GEMV.id().as_str())
    );
    assert_linear_cell_table(&report)?;

    let gi_decode = report
        .iter()
        .find(|e| {
            e.graph == "target:decode"
                && e.op == "linear"
                && e.format == "q4_k"
                && e.variant == "linear:dense_gemv"
        })
        .ok_or_else(|| Error::invariant("missing q4_k decode gemv"))?;
    assert_eq!(
        gi_decode.cell.as_deref(),
        Some(PROJECTION_GROUPED_INT_GEMV.id().as_str())
    );
    let fp8_unq = find_entry(
        &report,
        "target:prefill",
        "linear",
        "linear:prompt_fp8_unquantized",
    )
    .ok_or_else(|| Error::invariant("missing prompt_fp8_unquantized"))?;
    assert!(fp8_unq.fallback);
    assert_eq!(
        fp8_unq.reason.as_deref(),
        Some("missing_fp8_activation_quant")
    );

    let fp4_leg = find_entry(
        &report,
        "target:prefill",
        "linear",
        "linear:prompt_fp4_legacy",
    )
    .ok_or_else(|| Error::invariant("missing prompt_fp4_legacy"))?;
    assert!(fp4_leg.fallback);
    assert_eq!(
        fp4_leg.reason.as_deref(),
        Some("missing_fp4_activation_scale")
    );
    Ok(())
}

#[test]
fn dispatch_audit_linear_reports_vendor_library_fallbacks() -> Result<()> {
    let (graph, model) = build_linear_suite()?;
    let prep = PreparedFacts::default();
    let no_libs = AuditFacts {
        attention_profile: AttentionProfile::Bf16,
        kv_encoding: KvCacheEncoding::F32,
        libraries: Libraries {
            cublas: false,
            cublaslt: false,
            block_fp8_lt: false,
        },
    };
    let report = run_audit(
        &graph,
        &model,
        (&prep, &prep),
        no_libs,
        PREFILL_WIDTH,
        true,
        None,
    )?;
    let dense_fb = find_entry(
        &report,
        "target:prefill",
        "linear",
        "linear:prompt_dense_fallback",
    )
    .ok_or_else(|| Error::invariant("missing prompt_dense_fallback"))?;
    assert!(dense_fb.fallback);
    assert_eq!(dense_fb.reason.as_deref(), Some("cublas_unavailable"));

    let fp8_fb = find_entry(
        &report,
        "target:prefill",
        "linear",
        "linear:fp8_channel_no_lt",
    )
    .ok_or_else(|| Error::invariant("missing fp8_channel_no_lt"))?;
    assert!(fp8_fb.fallback);
    assert_eq!(fp8_fb.reason.as_deref(), Some("cublaslt_unavailable"));
    assert_eq!(
        find_entry(
            &report,
            "target:decode",
            "linear",
            "linear:fp8_channel_gemm"
        )
        .map(|e| e.count),
        Some(1)
    );
    Ok(())
}

fn dense_attn_op(
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
) -> TensorOp {
    TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    }
}

fn attention_fixture_tensors(ids: [TensorId; 13]) -> Vec<TensorSpec> {
    const Q: usize = 8;
    const KV: usize = 2;
    const D: usize = 128;
    const SD: usize = 256;
    let [
        q_d,
        kv_d,
        dense_tail,
        st_f,
        out_f,
        st_w,
        out_w,
        q_s,
        kv_s,
        sparse_tail,
        st_skv,
        st_sidx,
        out_s,
    ] = ids;
    vec![
        act(q_d, vec![Q * D]),
        act(kv_d, vec![KV * D]),
        act(dense_tail, vec![(Q - KV) * D]),
        state_spec(st_f, vec![KV, 64, D], 0, StateKind::AttentionKv),
        act(out_f, vec![Q * D]),
        state_spec(st_w, vec![KV, 64, D], 1, StateKind::AttentionKv),
        act(out_w, vec![Q * D]),
        act(q_s, vec![Q * SD]),
        act(kv_s, vec![KV * SD]),
        act(sparse_tail, vec![(Q - KV) * SD]),
        state_spec(st_skv, vec![KV, 64, SD], 2, StateKind::AttentionKv),
        state_spec(st_sidx, vec![KV, 64, SD], 2, StateKind::SparseIndex),
        act(out_s, vec![Q * SD]),
    ]
}

fn sparse_attn_op(query_heads: usize, kv_heads: usize, head_dim: usize) -> TensorOp {
    TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: Some(SparseAttention {
            query_heads,
            kv_heads: 1,
            head_dim: 128,
            compress_ratio: 16,
            budget: 256,
            rotary_dim: 128,
            rope_theta: 10_000.0,
            norm_epsilon: 1e-6,
            norm_offset: 0.0,
        }),
    }
}

fn attention_fixture_graph() -> Result<(DataflowGraph, TensorId, TensorId, TensorId)> {
    const Q: usize = 8;
    const KV: usize = 2;
    const D: usize = 128;
    const SD: usize = 256;
    let ids: [TensorId; 13] = (1..=13)
        .map(tid)
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| Error::invariant("attention ids"))?;
    let [
        q_d,
        kv_d,
        dense_tail,
        st_f,
        out_f,
        st_w,
        out_w,
        q_s,
        kv_s,
        sparse_tail,
        st_skv,
        st_sidx,
        out_s,
    ] = ids;
    let split = |w| TensorOp::Split {
        widths: w,
        heads: 1,
    };
    let mut graph = DataflowGraph {
        input: Some(q_d),
        hidden: Some(out_f),
        tensors: attention_fixture_tensors(ids),
        nodes: vec![
            node(
                oid(1)?,
                0,
                split(vec![KV * D, (Q - KV) * D]),
                vec![q_d],
                vec![kv_d, dense_tail],
                Vec::new(),
            ),
            node(
                oid(2)?,
                0,
                dense_attn_op(Q, KV, D, None),
                vec![q_d, kv_d, kv_d],
                vec![out_f],
                vec![st_f],
            ),
            node(
                oid(3)?,
                1,
                dense_attn_op(Q, KV, D, Some(64)),
                vec![out_f, kv_d, kv_d],
                vec![out_w],
                vec![st_w],
            ),
            node(
                oid(4)?,
                2,
                TensorOp::Concat,
                vec![out_f, out_w],
                vec![q_s],
                Vec::new(),
            ),
            node(
                oid(5)?,
                2,
                split(vec![KV * SD, (Q - KV) * SD]),
                vec![q_s],
                vec![kv_s, sparse_tail],
                Vec::new(),
            ),
            node(
                oid(6)?,
                2,
                sparse_attn_op(Q, KV, SD),
                vec![q_s, kv_s, kv_s],
                vec![out_s],
                vec![st_skv, st_sidx],
            ),
        ],
        ..DataflowGraph::default()
    };
    graph.plan_lifetimes()?;
    Ok((graph, out_f, st_f, st_skv))
}

fn mma_prefill_prep(out_full: TensorId) -> PreparedFacts {
    let mut prep = PreparedFacts::default();
    prep.prefill_attention.insert(
        (out_full, PREFILL_WIDTH),
        PrefillAttentionPrepared {
            selected: Some(AttentionChoice::Mma {
                variant: Variant::FlashInfer,
            }),
            quantized: false,
            fits_f32: true,
            fits_bf16_mma: true,
        },
    );
    prep
}

#[test]
fn dispatch_audit_attention_reads_lowered_prefill_decode_and_sparse_plans() -> Result<()> {
    let (graph, out_full, _, _) = attention_fixture_graph()?;
    let model = base_model();
    let cat = catalog()?;
    let target = sm120_target();
    let ctx = Some(CellContext {
        catalog: &cat,
        target: &target,
    });
    let prefill_prep = mma_prefill_prep(out_full);
    let decode_prep = PreparedFacts::for_audit_decode(&graph, 128);
    let facts = AuditFacts {
        attention_profile: AttentionProfile::Bf16,
        kv_encoding: KvCacheEncoding::F32,
        libraries: all_libs(),
    };
    let report = run_audit(
        &graph,
        &model,
        (&prefill_prep, &decode_prep),
        facts,
        PREFILL_WIDTH,
        false,
        ctx,
    )?;

    let fi = find_entry(
        &report,
        "target:prefill",
        "attention",
        "attn:flashinfer_bf16",
    )
    .ok_or_else(|| Error::invariant("missing flashinfer_bf16"))?;
    assert_eq!(
        (fi.count, fi.fallback, fi.format.as_str()),
        (1, false, "dense-kv")
    );
    assert_eq!(
        fi.cell.as_deref(),
        Some(ATTENTION_PREFILL_FLASHINFER_BF16.id().as_str())
    );

    let canon = find_entry(&report, "target:prefill", "attention", "attn:canonical")
        .ok_or_else(|| Error::invariant("missing canonical fallback"))?;
    assert_eq!((canon.count, canon.fallback), (1, true));
    assert_eq!(
        canon.reason.as_deref(),
        Some("attention_geometry_or_arch_unsupported")
    );
    assert_eq!(
        canon.cell.as_deref(),
        Some(ATTENTION_PREFILL_CANONICAL.id().as_str())
    );

    let sparse_pre = find_entry(&report, "target:prefill", "attention", "attn:sparse_qsa")
        .ok_or_else(|| Error::invariant("missing prefill sparse_qsa"))?;
    assert_eq!(
        sparse_pre.cell.as_deref(),
        Some(SPARSE_ATTENTION_PAGED.id().as_str())
    );

    let split_dec = find_entry(
        &report,
        "target:decode",
        "attention",
        "attn:split_gqa_decode",
    )
    .ok_or_else(|| Error::invariant("missing split_gqa_decode"))?;
    assert_eq!(
        split_dec.cell.as_deref(),
        Some(ATTENTION_DECODE_SPLIT_KV.id().as_str())
    );
    let single_dec = find_entry(
        &report,
        "target:decode",
        "attention",
        "attn:single_pass_decode",
    )
    .ok_or_else(|| Error::invariant("missing single_pass_decode"))?;
    assert_eq!(single_dec.count, 1);
    assert_eq!(
        single_dec.cell.as_deref(),
        Some(ATTENTION_DECODE_SINGLE_BLOCK.id().as_str())
    );
    assert_eq!(single_dec.source, Some(CellSource::Selected));
    assert_eq!(
        find_entry(&report, "target:decode", "attention", "attn:sparse_qsa").map(|e| e.count),
        Some(1)
    );
    Ok(())
}

#[test]
fn dispatch_audit_attention_profiles_and_paged_kv_provenance() -> Result<()> {
    let (graph, out_full, state_full, state_sparse) = attention_fixture_graph()?;
    let model = base_model();
    let cat = catalog()?;
    let target = sm120_target();
    let ctx = Some(CellContext {
        catalog: &cat,
        target: &target,
    });
    let prefill_prep = mma_prefill_prep(out_full);
    let decode_prep = PreparedFacts::for_audit_decode(&graph, 128);
    let base_facts = AuditFacts {
        attention_profile: AttentionProfile::Bf16,
        kv_encoding: KvCacheEncoding::F32,
        libraries: all_libs(),
    };
    let get = |report: &[KernelDispatchEntry], variant: &str| {
        find_entry(report, "target:prefill", "attention", variant)
            .cloned()
            .ok_or_else(|| Error::invariant(variant))
    };

    // On unpaged F32 KV, the FP16 FlashInfer cell rejects F32 KV and demotes to canonical.
    let fp16_facts = AuditFacts {
        attention_profile: AttentionProfile::Fp16,
        ..base_facts
    };
    let fp16_report = run_audit(
        &graph,
        &model,
        (&prefill_prep, &decode_prep),
        fp16_facts,
        PREFILL_WIDTH,
        false,
        ctx,
    )?;
    assert_eq!(
        get(&fp16_report, "attn:flashinfer_fp16")?.cell.as_deref(),
        Some(ATTENTION_PREFILL_CANONICAL.id().as_str())
    );

    let mut fp8_model = model.clone();
    fp8_model.kv_scales.insert(state_full, [1.0, 1.0]);
    fp8_model.kv_scales.insert(state_sparse, [1.0, 1.0]);
    let fp8_facts = AuditFacts {
        kv_encoding: KvCacheEncoding::Fp8E4m3,
        ..base_facts
    };
    let fp8_report = run_audit(
        &graph,
        &fp8_model,
        (&prefill_prep, &decode_prep),
        fp8_facts,
        PREFILL_WIDTH,
        false,
        ctx,
    )?;
    let fi_fp8 = get(&fp8_report, "attn:flashinfer_bf16")?;
    assert_eq!(
        (fi_fp8.format.as_str(), fi_fp8.cell.as_deref()),
        (
            "fp8-kv",
            Some(ATTENTION_PREFILL_FLASHINFER_BF16.id().as_str())
        )
    );
    assert_eq!(
        get(&fp8_report, "attn:sparse_qsa")?.cell.as_deref(),
        Some(SPARSE_ATTENTION_FLASHINFER_QSA.id().as_str())
    );

    let canon_facts = AuditFacts {
        attention_profile: AttentionProfile::Canonical,
        ..base_facts
    };
    let empty_prep = PreparedFacts::default();
    let canon_report = run_audit(
        &graph,
        &model,
        (&empty_prep, &decode_prep),
        canon_facts,
        PREFILL_WIDTH,
        false,
        ctx,
    )?;
    let canon_all = get(&canon_report, "attn:canonical")?;
    assert_eq!(
        (canon_all.count, canon_all.reason.as_deref()),
        (2, Some("canonical_attention_profile"))
    );
    Ok(())
}

fn simt_attention_fixture_graph() -> Result<(DataflowGraph, TensorId, TensorId)> {
    const Q: usize = 24;
    const KV: usize = 4;
    const D: usize = 256;
    const W: usize = 256;
    let [q, kv_in, tail, state, out] = [tid(1)?, tid(2)?, tid(3)?, tid(4)?, tid(5)?];
    let mut graph = DataflowGraph {
        input: Some(q),
        hidden: Some(out),
        tensors: vec![
            act(q, vec![Q * D]),
            act(kv_in, vec![KV * D]),
            act(tail, vec![(Q - KV) * D]),
            state_spec(state, vec![KV, W, D], 0, StateKind::AttentionKv),
            act(out, vec![Q * D]),
        ],
        nodes: vec![
            node(
                oid(1)?,
                0,
                TensorOp::Split {
                    widths: vec![KV * D, (Q - KV) * D],
                    heads: 1,
                },
                vec![q],
                vec![kv_in, tail],
                Vec::new(),
            ),
            node(
                oid(2)?,
                0,
                dense_attn_op(Q, KV, D, None),
                vec![q, kv_in, kv_in],
                vec![out],
                vec![state],
            ),
        ],
        ..DataflowGraph::default()
    };
    graph.plan_lifetimes()?;
    Ok((graph, state, out))
}

#[test]
fn dispatch_audit_attention_reports_tuned_fa3_and_simt_cells() -> Result<()> {
    const SIMT_WIDTH: usize = 256;
    let (graph, out_full, state_full, state_sparse) = attention_fixture_graph()?;
    let mut fp8_model = base_model();
    fp8_model.kv_scales.insert(state_full, [1.0, 1.0]);
    fp8_model.kv_scales.insert(state_sparse, [1.0, 1.0]);
    let cat = catalog()?;
    let hopper_target = CellTarget::cuda_architecture(ComputeCapability::new(9, 0));
    let hopper_ctx = Some(CellContext {
        catalog: &cat,
        target: &hopper_target,
    });
    let decode_prep = PreparedFacts::for_audit_decode(&graph, 128);
    let fp8_facts = AuditFacts {
        attention_profile: AttentionProfile::Bf16,
        kv_encoding: KvCacheEncoding::Fp8E4m3,
        libraries: all_libs(),
    };

    let mut fa3_prep = PreparedFacts::default();
    fa3_prep.prefill_attention.insert(
        (out_full, PREFILL_WIDTH),
        PrefillAttentionPrepared {
            selected: Some(AttentionChoice::Mma {
                variant: Variant::FlashInferFa3,
            }),
            quantized: true,
            fits_f32: true,
            fits_bf16_mma: true,
        },
    );
    let fa3_report = run_audit(
        &graph,
        &fp8_model,
        (&fa3_prep, &decode_prep),
        fp8_facts,
        PREFILL_WIDTH,
        false,
        hopper_ctx,
    )?;
    let fa3_entry = find_entry(
        &fa3_report,
        "target:prefill",
        "attention",
        "attn:flashinfer_bf16",
    )
    .ok_or_else(|| Error::invariant("missing tuned fa3 entry"))?;
    assert_eq!(
        fa3_entry.cell.as_deref(),
        Some(ATTENTION_PREFILL_FA3_FP8.id().as_str())
    );

    let (simt_graph, state, out) = simt_attention_fixture_graph()?;
    let mut simt_model = base_model();
    simt_model.kv_scales.insert(state, [1.0, 1.0]);
    let mut simt_prep = PreparedFacts::default();
    simt_prep.prefill_attention.insert(
        (out, SIMT_WIDTH),
        PrefillAttentionPrepared {
            selected: Some(AttentionChoice::VectorSharedKvCombined),
            quantized: true,
            fits_f32: true,
            fits_bf16_mma: false,
        },
    );
    let target = sm120_target();
    let simt_report = run_audit(
        &simt_graph,
        &simt_model,
        (&simt_prep, &PreparedFacts::default()),
        fp8_facts,
        SIMT_WIDTH,
        false,
        Some(CellContext {
            catalog: &cat,
            target: &target,
        }),
    )?;
    let simt_entry = find_entry(&simt_report, "target:prefill", "attention", "attn:simt")
        .ok_or_else(|| Error::invariant("missing tuned attn:simt entry"))?;
    assert!(!simt_entry.fallback);
    assert_eq!(
        simt_entry.cell.as_deref(),
        Some(ATTENTION_PREFILL_VECTOR_COMBINED.id().as_str())
    );
    assert_eq!(simt_entry.source, Some(CellSource::Selected));
    Ok(())
}

fn delta_expert_tensors(ids: [TensorId; 13]) -> Vec<TensorSpec> {
    const KH: usize = 2;
    const VH: usize = 2;
    const D: usize = 128;
    const EXPERTS: usize = 4;
    const ACTIVE: usize = 2;
    let [
        input,
        qkv,
        beta,
        beta_rest,
        d_st,
        d_out,
        scores,
        scores_rest,
        routes,
        b_bat,
        b_unb,
        e_a,
        e_b,
    ] = ids;
    vec![
        act(input, vec![KH * D]),
        act(qkv, vec![KH * D]),
        act(beta, vec![VH]),
        act(beta_rest, vec![KH * D - VH]),
        state_spec(d_st, vec![VH, D, D], 0, StateKind::LinearAttention),
        act(d_out, vec![VH * D]),
        act(scores, vec![EXPERTS]),
        act(scores_rest, vec![VH * D - EXPERTS]),
        act(routes, vec![ACTIVE * 2]),
        weight_spec(b_bat, vec![EXPERTS, D, KH * D], "bank_batched"),
        weight_spec(b_unb, vec![EXPERTS, D, KH * D], "bank_unbatched"),
        act(e_a, vec![ACTIVE * D]),
        act(e_b, vec![ACTIVE * D]),
    ]
}

fn delta_expert_nodes(ids: [TensorId; 13]) -> Result<Vec<TensorNode>> {
    const KH: usize = 2;
    const VH: usize = 2;
    const D: usize = 128;
    const EXPERTS: usize = 4;
    const ACTIVE: usize = 2;
    let [
        input,
        qkv,
        beta,
        beta_rest,
        d_st,
        d_out,
        scores,
        scores_rest,
        routes,
        b_bat,
        b_unb,
        e_a,
        e_b,
    ] = ids;
    let expert_op = TensorOp::ExpertLinear {
        experts: EXPERTS,
        active: ACTIVE,
        input: KH * D,
        output: D,
        routed_input: false,
    };
    let split = |w| TensorOp::Split {
        widths: w,
        heads: 1,
    };
    let delta = TensorOp::Delta {
        key_heads: KH,
        value_heads: VH,
        key_dim: D,
        value_dim: D,
        value_order: ValueHeadOrder::Grouped,
    };
    let route = TensorOp::MoeRoute {
        experts: EXPERTS,
        active: ACTIVE,
        normalize: true,
        scoring: RouteScoring::Softmax,
    };
    Ok(vec![
        node(
            oid(1)?,
            0,
            TensorOp::Add,
            vec![input, input],
            vec![qkv],
            Vec::new(),
        ),
        node(
            oid(2)?,
            0,
            split(vec![VH, KH * D - VH]),
            vec![input],
            vec![beta, beta_rest],
            Vec::new(),
        ),
        node(
            oid(3)?,
            0,
            delta,
            vec![qkv, qkv, qkv, beta, beta],
            vec![d_out],
            vec![d_st],
        ),
        node(
            oid(4)?,
            0,
            split(vec![EXPERTS, VH * D - EXPERTS]),
            vec![d_out],
            vec![scores, scores_rest],
            Vec::new(),
        ),
        node(oid(5)?, 0, route, vec![scores], vec![routes], Vec::new()),
        node(
            oid(6)?,
            0,
            expert_op.clone(),
            vec![d_out, routes, b_bat],
            vec![e_a],
            Vec::new(),
        ),
        node(
            oid(7)?,
            0,
            expert_op,
            vec![d_out, routes, b_unb],
            vec![e_b],
            Vec::new(),
        ),
    ])
}

fn delta_and_expert_graph() -> Result<(DataflowGraph, TensorId, TensorId, TensorId)> {
    let ids: [TensorId; 13] = (1..=13)
        .map(tid)
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| Error::invariant("delta expert ids"))?;
    let [input, _, _, _, _, d_out, _, _, _, b_bat, b_unb, _, _] = ids;
    let mut graph = DataflowGraph {
        input: Some(input),
        hidden: Some(d_out),
        tensors: delta_expert_tensors(ids),
        nodes: delta_expert_nodes(ids)?,
        ..DataflowGraph::default()
    };
    graph.plan_lifetimes()?;
    Ok((graph, d_out, b_bat, b_unb))
}

fn delta_expert_model(bank_batched: TensorId, bank_unbatched: TensorId) -> ModelFacts {
    let mut model = base_model();
    model.constants.insert(bank_batched);
    model.constants.insert(bank_unbatched);
    model.expert_banks.insert(
        bank_batched,
        ExpertBankFact {
            kind: ExpertBankKind::Nvfp4,
            audit_storage: ExpertAuditStorage::Nvfp4,
            experts: 4,
            quantized_inputs: true,
            batched_dispatch: true,
        },
    );
    model.expert_banks.insert(
        bank_unbatched,
        ExpertBankFact {
            kind: ExpertBankKind::Other,
            audit_storage: ExpertAuditStorage::Fp8Block,
            experts: 4,
            quantized_inputs: false,
            batched_dispatch: false,
        },
    );
    model
}

#[test]
fn dispatch_audit_delta_and_experts_read_lowered_graph_decisions() -> Result<()> {
    let (graph, delta_out, bank_batched, bank_unbatched) = delta_and_expert_graph()?;
    let model = delta_expert_model(bank_batched, bank_unbatched);
    let chunked_prep = PreparedFacts {
        recurrent_prefill: RecurrentPrefillPrepared {
            lanes: PREFILL_WIDTH,
            has_scratch: true,
            prefers_wy: true,
            wy_blocks: BTreeMap::from([(delta_out, ORDERED_BLOCK)]),
        },
        ..PreparedFacts::default()
    };
    let empty_prep = PreparedFacts::default();
    let facts = AuditFacts {
        attention_profile: AttentionProfile::Bf16,
        kv_encoding: KvCacheEncoding::F32,
        libraries: all_libs(),
    };
    let report = run_audit(
        &graph,
        &model,
        (&chunked_prep, &empty_prep),
        facts,
        PREFILL_WIDTH,
        false,
        None,
    )?;
    assert_eq!(
        find_entry(&report, "target:prefill", "delta", "delta:chunked_wy").map(|e| e.count),
        Some(1)
    );
    assert_eq!(
        find_entry(&report, "target:decode", "delta", "delta:step").map(|e| e.count),
        Some(1)
    );
    let exp_batched = find_entry(
        &report,
        "target:prefill",
        "expert_linear",
        "expert:major_nvfp4",
    )
    .ok_or_else(|| Error::invariant("missing expert:major_nvfp4"))?;
    assert_eq!((exp_batched.count, exp_batched.fallback), (1, false));
    let exp_fb = find_entry(
        &report,
        "target:prefill",
        "expert_linear",
        "expert:row_fallback",
    )
    .ok_or_else(|| Error::invariant("missing expert:row_fallback"))?;
    assert_eq!((exp_fb.count, exp_fb.fallback), (1, true));
    assert_eq!(exp_fb.reason.as_deref(), Some("unbatched_fp8_expert"));
    assert_eq!(
        find_entry(
            &report,
            "target:decode",
            "expert_linear",
            "expert:grouped_nvfp4"
        )
        .map(|e| e.count),
        Some(1)
    );
    assert_eq!(
        find_entry(
            &report,
            "target:decode",
            "expert_linear",
            "expert:warp_fp8_block"
        )
        .map(|e| e.count),
        Some(1)
    );
    Ok(())
}

#[test]
fn dispatch_audit_delta_fallback_distinguishes_moe_and_dense_models() -> Result<()> {
    let (graph, _, bank_batched, bank_unbatched) = delta_and_expert_graph()?;
    let moe_model = delta_expert_model(bank_batched, bank_unbatched);
    let empty_prep = PreparedFacts::default();
    let facts = AuditFacts {
        attention_profile: AttentionProfile::Bf16,
        kv_encoding: KvCacheEncoding::F32,
        libraries: all_libs(),
    };
    let disabled = run_audit(
        &graph,
        &moe_model,
        (&empty_prep, &empty_prep),
        facts,
        PREFILL_WIDTH,
        false,
        None,
    )?;
    let moe_fb = find_entry(&disabled, "target:prefill", "delta", "delta:per_row")
        .ok_or_else(|| Error::invariant("missing moe delta:per_row"))?;
    assert!(moe_fb.fallback);
    assert_eq!(
        moe_fb.reason.as_deref(),
        Some("moe_chunked_recurrent_disabled")
    );

    let mut dense_model = moe_model;
    dense_model.expert_banks.clear();
    let dense_disabled = run_audit(
        &graph,
        &dense_model,
        (&empty_prep, &empty_prep),
        facts,
        PREFILL_WIDTH,
        false,
        None,
    )?;
    let dense_fb = find_entry(&dense_disabled, "target:prefill", "delta", "delta:per_row")
        .ok_or_else(|| Error::invariant("missing dense delta:per_row"))?;
    assert!(dense_fb.fallback);
    assert_eq!(
        dense_fb.reason.as_deref(),
        Some("chunked_recurrent_disabled")
    );
    Ok(())
}

fn check_graph_audit_counts(
    graph_name: &str,
    graph: &DataflowGraph,
    entries: &[KernelDispatchEntry],
) {
    let expected = |op: &str| -> usize {
        graph
            .nodes
            .iter()
            .filter(|node| match op {
                "linear" => matches!(node.op, TensorOp::Linear),
                "expert_linear" => matches!(node.op, TensorOp::ExpertLinear { .. }),
                "attention" => matches!(node.op, TensorOp::Attention { .. }),
                "delta" => matches!(node.op, TensorOp::Delta { .. }),
                _ => false,
            })
            .count()
    };
    for phase in ["prefill", "decode"] {
        let label = format!("{graph_name}:{phase}");
        for op in ["linear", "expert_linear", "attention", "delta"] {
            let actual: usize = entries
                .iter()
                .filter(|e| e.graph == label && e.op == op)
                .map(|e| e.count)
                .sum();
            assert_eq!(
                actual,
                expected(op),
                "{label} audited {op} count mismatch against graph"
            );
        }
    }
}

#[test]
#[ignore = "cuda-model: requires CUDA and INFER_TEST_MODEL; run release inside safe-run"]
fn model_execution_profile_dispatch_audit_covers_every_audited_node() -> Result<()> {
    let path = var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        path,
        ModelId::ONE,
        LoadOptions::with_machine_table(),
    )?;
    let profile = loaded.execution_profile();
    assert!(
        !profile.kernel_dispatches.is_empty(),
        "execution_profile must report kernel dispatches"
    );
    check_graph_audit_counts("target", loaded.graph(), &profile.kernel_dispatches);
    if let Some(draft) = loaded.draft_graph() {
        check_graph_audit_counts("draft", draft, &profile.kernel_dispatches);
    }
    for entry in &profile.kernel_dispatches {
        assert_ne!(
            entry.variant, "linear:fallback",
            "unexpected linear fallback: {entry:?}"
        );
        assert_ne!(
            entry.variant, "linear:decode_fallback",
            "unexpected decode fallback: {entry:?}"
        );
        assert_ne!(
            entry.source,
            Some(CellSource::Ineligible),
            "unexpected ineligible catalog cell: {entry:?}"
        );
    }
    Ok(())
}
