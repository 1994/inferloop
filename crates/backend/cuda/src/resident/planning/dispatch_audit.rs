//! Load-time summary of kernel dispatch choices and optional vendor library availability.
//!
//! Reads the pure [`LoweredGraph`] decisions computed for prefill ([`LoweringMode::Prompt`]) and
//! decode ([`LoweringMode::Flat`]) instead of re-deriving kernel choices independently, then
//! resolves catalog provenance for each reported bucket.
use crate::AttentionProfile;
use crate::constants::PREFILL_LANES;
use crate::device::{cublaslt, vendor_fp8};
use crate::resident::dense_attention::{AttentionKind, AttentionNode};
use crate::resident::lowered::facts::{
    ExpertAuditStorage, ModelFacts, PreparedFacts, ProjectionFact,
};
use crate::resident::lowered::{
    AttentionPlan, LinearLowering, LoweredGraph, LoweringMode, NodePlan, PrefillAttentionKind,
    RecurrentPlan,
};
use crate::resident::readout::prompt_logits;
use crate::resident::weights::ProgramWeights;
use crate::resident::weights::format::Format;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_SPLIT_KV, ATTENTION_PREFILL_CANONICAL, ATTENTION_PREFILL_FLASHINFER_BF16,
    ATTENTION_PREFILL_FLASHINFER_F16, KV_PAGE_TOKENS, PROJECTION_BF16_CUBLAS, PROJECTION_BF16_GEMV,
    SPARSE_ATTENTION_FLASHINFER_QSA, SPARSE_ATTENTION_PAGED,
};
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellScenario, CellSource, CellTarget, KernelCatalog, KernelCell,
    NumericProfile, Phase,
};
use infer_ir::{
    DataflowGraph, KernelDispatchEntry, KvCacheEncoding, TensorNode, TensorOp, VendorLibraryStatus,
};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

/// Graph input slot holding the expert weight bank in `TensorOp::ExpertLinear`.
const EXPERT_BANK_INPUT: usize = 2;
/// Minimum block alignment for vectorized decode FP8 block GEMV.
const DECODE_GEMV_FP8_BLOCK_ALIGN: usize = 128;
/// Minimum column alignment for vectorized decode FP8 channel GEMV.
const DECODE_GEMV_FP8_CHANNEL_ALIGN: usize = 16;

/// Rows one decode step records per sequence.
const DECODE_LANES: usize = 1;
/// Column multiple the dense matrix-vector kernel loads; other widths run the dense rows kernel.
const DENSE_GEMV_COLUMNS: usize = 8;

/// Which optional vendor paths resolved on this host.
#[derive(Debug, Clone, Copy)]
pub struct Libraries {
    pub cublas: bool,
    pub cublaslt: bool,
    /// Whether `cublasLt` block-scaled FP8 passed self-verification.
    pub block_fp8_lt: bool,
}

/// The device facts the lowering reads when it chooses between kernels.
#[derive(Debug, Clone, Copy)]
pub struct AuditDevice<'a> {
    pub architecture: &'a str,
    pub multiprocessors: usize,
}

/// The catalog and device a dispatch's cells are resolved against.
#[derive(Debug, Clone, Copy)]
pub struct CellContext<'a> {
    pub catalog: &'a KernelCatalog,
    pub target: &'a CellTarget,
}

/// Pure metadata used to format lowered node decisions into [`KernelDispatchEntry`] rows.
#[derive(Debug, Clone, Copy)]
pub(super) struct AuditFacts {
    pub attention_profile: AttentionProfile,
    pub kv_encoding: KvCacheEncoding,
    pub libraries: Libraries,
    pub width: usize,
}

/// The cells a dispatch variant runs, which it chooses among by device facts alone, and the
/// scenario the step presents. Variants whose cell a measurement chooses name none, so the
/// audit never names a cell that may not run.
#[derive(Debug, Clone, Copy)]
struct Cells {
    candidates: &'static [&'static KernelCell],
    scenario: CellScenario,
}

/// One classified node of one step.
#[derive(Debug, Clone)]
struct OpAudit {
    op: &'static str,
    format: String,
    variant: String,
    fallback: bool,
    reason: Option<&'static str>,
    cells: Option<Cells>,
}

impl OpAudit {
    fn new(op: &'static str, format: impl Into<String>, variant: impl Into<String>) -> Self {
        Self {
            op,
            format: format.into(),
            variant: variant.into(),
            fallback: false,
            reason: None,
            cells: None,
        }
    }

    const fn fallback(mut self, fallback: bool, reason: Option<&'static str>) -> Self {
        self.fallback = fallback;
        self.reason = reason;
        self
    }

    const fn runs(mut self, cells: Option<Cells>) -> Self {
        self.cells = cells;
        self
    }
}

/// One reported bucket: a step's op, format and variant, and the cell it runs.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AuditKey {
    graph: String,
    op: &'static str,
    format: String,
    variant: String,
    fallback: bool,
    reason: Option<&'static str>,
    cell: Option<(&'static str, &'static str, CellSource)>,
}

/// Reports whether runtime-loaded CUDA vendor GEMM libraries resolved on this host.
pub fn vendor_libraries() -> Vec<VendorLibraryStatus> {
    let cublas = cublaslt::probe_status();
    let cublas_lt = vendor_fp8::probe_status();
    vec![
        VendorLibraryStatus {
            name: cublas.name.to_owned(),
            available: cublas.available,
            detail: cublas.resolved_path.or(cublas.error),
        },
        VendorLibraryStatus {
            name: cublas_lt.name.to_owned(),
            available: cublas_lt.available,
            detail: cublas_lt.resolved_path.or(cublas_lt.error),
        },
    ]
}

/// Summarizes which kernel family each graph node resolves to under `weights`, and the catalog
/// cell each bucket runs when `cells` is given.
pub fn summarize(
    (graph_name, device): (&str, AuditDevice<'_>),
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    libraries: Libraries,
    cells: Option<CellContext<'_>>,
) -> Vec<KernelDispatchEntry> {
    let width = weights.widest_prompt_width().max(PREFILL_LANES);
    let model = ModelFacts::from_weights_and_arch(weights, device.architecture);
    let prefill_prepared =
        PreparedFacts::for_audit_prompt(graph, weights, device.architecture, width);
    let decode_prepared = PreparedFacts::for_audit_decode(graph, device.multiprocessors);
    let one_logits_row = prompt_logits::supported(graph, weights);
    let Ok(prefill) = LoweredGraph::lower(
        graph,
        &model,
        &prefill_prepared,
        &LoweringMode::Prompt {
            lanes: width,
            include_logits: true,
            profiled: false,
            single_row_logits: one_logits_row,
            has_external_rows: false,
            external_rows_len: 0,
            has_media_features: false,
            retained: None,
        },
    ) else {
        return Vec::new();
    };
    let Ok(decode) = LoweredGraph::lower(
        graph,
        &model,
        &decode_prepared,
        &LoweringMode::Flat { skip_logits: false },
    ) else {
        return Vec::new();
    };
    let facts = AuditFacts {
        attention_profile: weights.attention_profile,
        kv_encoding: weights.kv_element.encoding(),
        libraries,
        width,
    };
    summarize_lowered(graph_name, graph, &model, facts, (&prefill, &decode), cells)
}

/// Pure audit summary driven directly by lowered prefill and decode graphs.
pub(super) fn summarize_lowered(
    graph_name: &str,
    graph: &DataflowGraph,
    model: &ModelFacts,
    facts: AuditFacts,
    (prefill, decode): (&LoweredGraph, &LoweredGraph),
    cells: Option<CellContext<'_>>,
) -> Vec<KernelDispatchEntry> {
    let prefill_graph = format!("{graph_name}:prefill");
    let decode_graph = format!("{graph_name}:decode");
    let mut counts: BTreeMap<AuditKey, usize> = BTreeMap::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if let Some(audit) = audit_prefill_node((index, node), (graph, model), prefill, facts) {
            *counts.entry(key(&prefill_graph, audit, cells)).or_default() += 1;
        }
        if let Some(audit) = audit_decode_node((index, node), (graph, model), decode, facts) {
            *counts.entry(key(&decode_graph, audit, cells)).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .map(|(key, count)| KernelDispatchEntry {
            graph: key.graph,
            op: key.op.to_owned(),
            format: key.format,
            variant: key.variant,
            count,
            fallback: key.fallback,
            reason: key.reason.map(str::to_owned),
            cell: key.cell.map(|(cell, _, _)| cell.to_owned()),
            framework: key.cell.map(|(_, framework, _)| framework.to_owned()),
            source: key.cell.map(|(_, _, source)| source),
        })
        .collect()
}

fn audit_prefill_node(
    (index, node): (usize, &TensorNode),
    (graph, model): (&DataflowGraph, &ModelFacts),
    lowered: &LoweredGraph,
    facts: AuditFacts,
) -> Option<OpAudit> {
    let plan = lowered.node(index)?;
    if let Some(lowering) = lowered.linear_lowering(index, graph, model) {
        let &proj = node
            .inputs
            .get(1)
            .and_then(|id| model.projections.get(id))?;
        return Some(audit_prefill_linear(proj, lowering, model, facts.libraries));
    }
    match plan {
        NodePlan::Attention(attn) => Some(audit_prefill_attention(node, attn, model, facts)),
        NodePlan::Recurrent(RecurrentPlan::DeltaChunked { .. }) => {
            Some(OpAudit::new("delta", "", "delta:chunked_wy"))
        }
        _ => match &node.op {
            TensorOp::ExpertLinear { .. } => {
                let batched = !matches!(plan, NodePlan::PerLane);
                audit_prefill_expert(node, model, batched)
            }
            TensorOp::Delta { .. } => Some(audit_prefill_delta_fallback(model)),
            _ => None,
        },
    }
}

fn audit_decode_node(
    (index, node): (usize, &TensorNode),
    (graph, model): (&DataflowGraph, &ModelFacts),
    lowered: &LoweredGraph,
    facts: AuditFacts,
) -> Option<OpAudit> {
    let plan = lowered.node(index)?;
    if let Some(lowering) = lowered.linear_lowering(index, graph, model) {
        let &proj = node
            .inputs
            .get(1)
            .and_then(|id| model.projections.get(id))?;
        return Some(audit_decode_linear(
            proj,
            lowering,
            facts.libraries.cublaslt,
        ));
    }
    match plan {
        NodePlan::Attention(attn) => Some(audit_decode_attention(node, attn, model, facts)),
        NodePlan::Recurrent(RecurrentPlan::DeltaStep) => {
            Some(OpAudit::new("delta", "", "delta:step"))
        }
        _ => match &node.op {
            TensorOp::ExpertLinear { .. } => audit_decode_expert(node, model),
            TensorOp::Delta { .. } => Some(OpAudit::new("delta", "", "delta:step")),
            _ => None,
        },
    }
}

/// The bucket `audit` counts toward in `graph`, with the cell it runs resolved against `cells`.
fn key(graph: &str, audit: OpAudit, cells: Option<CellContext<'_>>) -> AuditKey {
    let cell = cells.zip(audit.cells).and_then(|(context, run)| {
        let provenance =
            context
                .catalog
                .provenance(run.candidates, &run.scenario, context.target)?;
        Some((
            provenance.cell.id().as_str(),
            provenance.cell.framework().label(),
            provenance.source,
        ))
    });
    AuditKey {
        graph: graph.to_owned(),
        op: audit.op,
        format: audit.format,
        variant: audit.variant,
        fallback: audit.fallback,
        reason: audit.reason,
        cell,
    }
}

/// `candidates` serving the projection `fact` in `phase`.
fn projection_cells(
    fact: ProjectionFact,
    phase: Phase,
    candidates: &'static [&'static KernelCell],
) -> Option<Cells> {
    let profile = fact.numeric_profile()?;
    Some(Cells {
        candidates,
        scenario: CellScenario {
            family: CellFamily::PROJECTION,
            phase,
            profile,
            kv: None,
            attention: None,
        },
    })
}

/// The KV encoding the attention state of `node` stores.
fn kv_encoding(
    node: &TensorNode,
    model: &ModelFacts,
    facts: AuditFacts,
) -> Option<KvCacheEncoding> {
    let state = node.states.first()?;
    if !model.kv_scales.contains_key(state) {
        return Some(KvCacheEncoding::F32);
    }
    Some(facts.kv_encoding)
}

/// Audit label for the KV cache format of `node`.
fn kv_format_label(node: &TensorNode, model: &ModelFacts, facts: AuditFacts) -> &'static str {
    match kv_encoding(node, model, facts) {
        Some(KvCacheEncoding::Fp8E4m3) => "fp8-kv",
        Some(KvCacheEncoding::NvFp4) => "nvfp4-kv",
        _ => "dense-kv",
    }
}

/// The activation profile attention steps present. The canonical profile computes in F32 over
/// BF16 activations, which the BF16 cells declare, and a draft always runs the BF16 profile.
const fn attention_profile(model: &ModelFacts, facts: AuditFacts) -> NumericProfile {
    match facts.attention_profile {
        AttentionProfile::Fp16 if !model.has_fusion => NumericProfile::FP16,
        _ => NumericProfile::BF16,
    }
}

/// `candidates` serving dense causal attention `node` in `phase` at `lanes` rows per launch.
/// Relative-bias and sink attention run kernels no cell declares yet.
fn attention_cells(
    node: &TensorNode,
    model: &ModelFacts,
    facts: AuditFacts,
    (phase, lanes): (Phase, usize),
    candidates: &'static [&'static KernelCell],
) -> Option<Cells> {
    let Some(AttentionNode {
        kind: AttentionKind::Dense(dense),
        bidirectional: false,
        ..
    }) = AttentionNode::of(node)
    else {
        return None;
    };
    Some(Cells {
        candidates,
        scenario: CellScenario {
            family: CellFamily::ATTENTION,
            phase,
            profile: attention_profile(model, facts),
            kv: kv_encoding(node, model, facts),
            attention: Some(AttentionGeometry {
                query_heads: dense.query_heads,
                kv_heads: dense.kv_heads,
                head_dim: dense.head_dim,
                lanes: Some(lanes),
                page_tokens: Some(KV_PAGE_TOKENS),
                window: dense.window.and_then(NonZeroUsize::new),
            }),
        },
    })
}

/// Sparse attention runs `FlashInfer` QSA where its artifact loads and the cell accepts the
/// cache and heads, else the paged kernel.
fn sparse_cells(
    node: &TensorNode,
    model: &ModelFacts,
    facts: AuditFacts,
    phase: Phase,
) -> Option<Cells> {
    let Some(AttentionKind::Sparse(sparse)) = AttentionNode::of(node).map(|attn| attn.kind) else {
        return None;
    };
    Some(Cells {
        candidates: &[&SPARSE_ATTENTION_FLASHINFER_QSA, &SPARSE_ATTENTION_PAGED],
        scenario: CellScenario {
            family: CellFamily::SPARSE_ATTENTION,
            phase,
            profile: NumericProfile::BF16,
            kv: kv_encoding(node, model, facts),
            attention: Some(AttentionGeometry {
                query_heads: sparse.query_heads,
                kv_heads: sparse.kv_heads,
                head_dim: sparse.head_dim,
                lanes: None,
                page_tokens: None,
                window: sparse.window.and_then(NonZeroUsize::new),
            }),
        },
    })
}

/// Whether load-time measurement chooses the prefill of `node`: FP8 and NVFP4 caches are
/// measured against their SIMT ladder or the canonical prefill, which may reject `FlashInfer`.
fn measured_prefill(node: &TensorNode, model: &ModelFacts, facts: AuditFacts) -> bool {
    matches!(
        kv_encoding(node, model, facts),
        Some(KvCacheEncoding::Fp8E4m3 | KvCacheEncoding::NvFp4)
    )
}

/// The dense matrix-vector cell, when `fact` is dense and wide enough for its vector loads.
fn dense_gemv(fact: ProjectionFact, phase: Phase) -> Option<Cells> {
    (fact.format == Format::Dense && fact.logical_columns().is_multiple_of(DENSE_GEMV_COLUMNS))
        .then(|| projection_cells(fact, phase, &[&PROJECTION_BF16_GEMV]))
        .flatten()
}

fn audit_prefill_linear(
    fact: ProjectionFact,
    lowering: LinearLowering,
    model: &ModelFacts,
    libraries: Libraries,
) -> OpAudit {
    let fmt = fact.format_label();
    let linear = |variant: &'static str| OpAudit::new("linear", fmt, variant);
    match lowering {
        LinearLowering::Matvec => {
            linear("linear:dense_gemv").runs(dense_gemv(fact, Phase::Prefill))
        }
        LinearLowering::PromptDense { delegated } => {
            audit_dense_prompt(fact, delegated, model.has_experts(), libraries.cublas)
        }
        LinearLowering::Fp8Token { logits_row: true } => linear("linear:fp8_logits_row"),
        LinearLowering::Fp8Token { logits_row: false } => {
            audit_fp8_prompt(fact, libraries.cublaslt, libraries.block_fp8_lt)
        }
        LinearLowering::Fp4 => linear("linear:nvfp4_mma"),
        LinearLowering::PromptFp8 => linear("linear:prompt_fp8_unquantized")
            .fallback(true, Some("missing_fp8_activation_quant")),
        LinearLowering::PromptFp4 => {
            linear("linear:prompt_fp4_legacy").fallback(true, Some("missing_fp4_activation_scale"))
        }
        LinearLowering::PromptGrouped => linear("linear:grouped_int_rows"),
        LinearLowering::PoolDense | LinearLowering::Rows | LinearLowering::Fallback => {
            linear("linear:fallback").fallback(true, Some("lowering_fallback"))
        }
    }
}

fn audit_dense_prompt(
    fact: ProjectionFact,
    delegated: bool,
    has_experts: bool,
    cublas: bool,
) -> OpAudit {
    let linear = |variant: &'static str| OpAudit::new("linear", fact.format_label(), variant);
    if delegated && cublas {
        linear("linear:cublas_dense").runs(projection_cells(
            fact,
            Phase::Prefill,
            &[&PROJECTION_BF16_CUBLAS],
        ))
    } else if delegated {
        linear("linear:prompt_dense_fallback").fallback(true, Some("cublas_unavailable"))
    } else if has_experts {
        linear("linear:precise_sparse")
    } else {
        linear("linear:prompt_dense_tile")
    }
}

fn audit_fp8_prompt(fact: ProjectionFact, cublaslt: bool, block_fp8_lt: bool) -> OpAudit {
    let linear = |variant: &'static str| OpAudit::new("linear", fact.format_label(), variant);
    match fact.format {
        Format::Fp8Block if fact.has_compact_fp8_scale && block_fp8_lt => {
            linear("linear:fp8_block_cublaslt")
        }
        Format::Fp8Block => linear("linear:fp8_block_gemm"),
        Format::Fp8 if cublaslt => linear("linear:fp8_channel_lt_or_mma"),
        Format::Fp8 => {
            linear("linear:fp8_channel_no_lt").fallback(true, Some("cublaslt_unavailable"))
        }
        _ => linear("linear:fp8_fallback").fallback(true, Some("unexpected_fp8_weight")),
    }
}

fn audit_decode_linear(fact: ProjectionFact, lowering: LinearLowering, cublaslt: bool) -> OpAudit {
    let columns = fact.logical_columns();
    let linear = |variant: &'static str| OpAudit::new("linear", fact.format_label(), variant);
    // Single-row FP8 decode runs the flat W8A32 vector kernel or, in pooled lanes, the W8A8
    // one; unaligned rows run the plain tiled kernel. The audit cannot tell the first two apart
    // and no cell declares the others, so FP8 decode names no cell.
    match (fact.format, lowering) {
        (Format::Fp8Block, other) if other != LinearLowering::Fallback => {
            if columns.is_multiple_of(DECODE_GEMV_FP8_BLOCK_ALIGN) {
                linear("linear:fp8_block_gemv")
            } else {
                linear("linear:fp8_block_gemm")
            }
        }
        (Format::Fp8, other) if other != LinearLowering::Fallback => {
            if columns.is_multiple_of(DECODE_GEMV_FP8_CHANNEL_ALIGN) {
                linear("linear:fp8_channel_gemv")
            } else if cublaslt {
                linear("linear:fp8_channel_lt")
            } else {
                linear("linear:fp8_channel_gemm")
            }
        }
        (Format::Fp4, LinearLowering::Fp4) => linear("linear:nvfp4_gemv"),
        (_, LinearLowering::Matvec | LinearLowering::PoolDense | LinearLowering::Rows) => {
            linear("linear:dense_gemv").runs(dense_gemv(fact, Phase::Decode))
        }
        _ => linear("linear:decode_fallback").fallback(true, Some("lowering_fallback")),
    }
}

fn audit_decode_expert(node: &TensorNode, model: &ModelFacts) -> Option<OpAudit> {
    let bank_id = *node.inputs.get(EXPERT_BANK_INPUT)?;
    let bank = model.expert_banks.get(&bank_id)?;
    let (format, variant) = match bank.audit_storage {
        ExpertAuditStorage::Dense => ("bf16", "expert:warp_bf16"),
        ExpertAuditStorage::Fp8Channel => ("fp8-channel", "expert:warp_fp8_channel"),
        ExpertAuditStorage::Fp8Block => ("fp8-block", "expert:warp_fp8_block"),
        ExpertAuditStorage::OtherProjection(fmt) => (fmt, "expert:warp"),
        ExpertAuditStorage::Nvfp4 => ("nvfp4", "expert:grouped_nvfp4"),
        ExpertAuditStorage::Mxfp8 => ("mxfp8", "expert:warp_mxfp8"),
        ExpertAuditStorage::Q8_0 => ("q8_0", "expert:warp_q8_0"),
        ExpertAuditStorage::GroupedInt => ("grouped-int", "expert:warp_grouped_int"),
    };
    Some(OpAudit::new("expert_linear", format, variant))
}

fn audit_prefill_expert(node: &TensorNode, model: &ModelFacts, batched: bool) -> Option<OpAudit> {
    let bank_id = *node.inputs.get(EXPERT_BANK_INPUT)?;
    let bank = model.expert_banks.get(&bank_id)?;
    let (format, variant, unbatched_reason) = match bank.audit_storage {
        ExpertAuditStorage::Dense => ("bf16", "expert:major_bf16", "unbatched_expert_row"),
        ExpertAuditStorage::Fp8Channel => (
            "fp8-channel",
            "expert:major_fp8_channel",
            "unbatched_fp8_expert",
        ),
        ExpertAuditStorage::Fp8Block => (
            "fp8-block",
            "expert:major_fp8_block",
            "unbatched_fp8_expert",
        ),
        ExpertAuditStorage::OtherProjection(fmt) => (fmt, "expert:batched", "unbatched_expert_row"),
        ExpertAuditStorage::Nvfp4 => ("nvfp4", "expert:major_nvfp4", "unbatched_expert_row"),
        ExpertAuditStorage::Mxfp8 => ("mxfp8", "expert:major_mxfp8", "unbatched_expert_row"),
        ExpertAuditStorage::Q8_0 => ("q8_0", "expert:major_q8_0", "unbatched_expert_row"),
        ExpertAuditStorage::GroupedInt => (
            "grouped-int",
            "expert:major_grouped_int",
            "unbatched_expert_row",
        ),
    };
    if batched {
        Some(OpAudit::new("expert_linear", format, variant))
    } else {
        Some(
            OpAudit::new("expert_linear", format, "expert:row_fallback")
                .fallback(true, Some(unbatched_reason)),
        )
    }
}

fn audit_decode_attention(
    node: &TensorNode,
    plan: AttentionPlan,
    model: &ModelFacts,
    facts: AuditFacts,
) -> OpAudit {
    if matches!(plan, AttentionPlan::Sparse { .. }) {
        return OpAudit::new("attention", "kv", "attn:sparse_qsa").runs(sparse_cells(
            node,
            model,
            facts,
            Phase::Decode,
        ));
    }
    let kv_format = kv_format_label(node, model, facts);
    if matches!(plan, AttentionPlan::Split) {
        return OpAudit::new("attention", kv_format, "attn:split_gqa_decode").runs(
            attention_cells(
                node,
                model,
                facts,
                (Phase::Decode, DECODE_LANES),
                &[&ATTENTION_DECODE_SPLIT_KV],
            ),
        );
    }
    OpAudit::new("attention", kv_format, "attn:single_pass_decode")
}

fn audit_prefill_attention(
    node: &TensorNode,
    plan: AttentionPlan,
    model: &ModelFacts,
    facts: AuditFacts,
) -> OpAudit {
    if matches!(plan, AttentionPlan::Sparse { .. }) {
        return OpAudit::new("attention", "kv", "attn:sparse_qsa").runs(sparse_cells(
            node,
            model,
            facts,
            Phase::Prefill,
        ));
    }
    let kv_format = kv_format_label(node, model, facts);
    // Where measurement chooses among the SIMT ladder the audit names no cell.
    let cells = |candidates| {
        (!measured_prefill(node, model, facts))
            .then(|| {
                attention_cells(
                    node,
                    model,
                    facts,
                    (Phase::Prefill, facts.width),
                    candidates,
                )
            })
            .flatten()
    };
    if matches!(
        plan,
        AttentionPlan::Prefill(PrefillAttentionKind::Mma | PrefillAttentionKind::Bf16Mma)
    ) {
        // A `FlashInfer` prefill the cache or a missing artifact rules out demotes to the
        // canonical prefill.
        let ladder: &'static [&'static KernelCell] =
            if attention_profile(model, facts) == NumericProfile::FP16 {
                &[
                    &ATTENTION_PREFILL_FLASHINFER_F16,
                    &ATTENTION_PREFILL_CANONICAL,
                ]
            } else {
                &[
                    &ATTENTION_PREFILL_FLASHINFER_BF16,
                    &ATTENTION_PREFILL_CANONICAL,
                ]
            };
        return OpAudit::new(
            "attention",
            kv_format,
            format!("attn:flashinfer_{}", facts.attention_profile.name()),
        )
        .runs(cells(ladder));
    }
    let reason = if !facts.attention_profile.is_target_mma() {
        "canonical_attention_profile"
    } else if node.states.is_empty() {
        "attention_node_missing_states"
    } else {
        "attention_geometry_or_arch_unsupported"
    };
    OpAudit::new("attention", kv_format, "attn:canonical")
        .fallback(true, Some(reason))
        .runs(cells(&[&ATTENTION_PREFILL_CANONICAL]))
}

fn audit_prefill_delta_fallback(model: &ModelFacts) -> OpAudit {
    let reason = if model.has_experts() {
        "moe_chunked_recurrent_disabled"
    } else {
        "chunked_recurrent_disabled"
    };
    OpAudit::new("delta", "", "delta:per_row").fallback(true, Some(reason))
}
