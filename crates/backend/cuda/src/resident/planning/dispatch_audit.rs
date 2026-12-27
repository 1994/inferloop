//! Load-time summary of kernel dispatch choices and optional vendor library availability.
//!
//! Reads the pure [`LoweredGraph`] decisions and resolved catalog cells computed for prefill
//! ([`LoweringMode::Prompt`]) and decode ([`LoweringMode::Flat`]) instead of re-deriving kernel
//! choices or catalog provenance independently.
use crate::AttentionProfile;
use crate::constants::PREFILL_LANES;
use crate::device::{CudaDevice, cublaslt, vendor_fp8};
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
use infer_cuda_kernels::contract::catalog::{FP8_BLOCK_GEMV_ALIGN, FP8_CHANNEL_GEMV_ALIGN};
use infer_ir::kernel_catalog::{CellProvenance, CellSource, CellTarget, KernelCatalog};
use infer_ir::{
    DataflowGraph, KernelDispatchEntry, KvCacheEncoding, TensorNode, TensorOp, VendorLibraryStatus,
};
use std::collections::BTreeMap;
use std::fmt;

/// Graph input slot holding the expert weight bank in `TensorOp::ExpertLinear`.
const EXPERT_BANK_INPUT: usize = 2;

/// Which optional vendor paths resolved on this host.
#[derive(Debug, Clone, Copy)]
pub struct Libraries {
    pub cublas: bool,
    pub cublaslt: bool,
    /// Whether `cublasLt` block-scaled FP8 passed self-verification.
    pub block_fp8_lt: bool,
}

/// The device facts the lowering reads when it chooses between kernels.
#[derive(Clone, Copy)]
pub struct AuditDevice<'a> {
    pub architecture: &'a str,
    pub multiprocessors: usize,
    /// Live CUDA device for reading cached/tuned attention choices without running new searches.
    pub device: Option<&'a CudaDevice>,
}

impl fmt::Debug for AuditDevice<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuditDevice")
            .field("architecture", &self.architecture)
            .field("multiprocessors", &self.multiprocessors)
            .field("has_device", &self.device.is_some())
            .finish()
    }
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
}

/// One classified node of one step, carrying the catalog cell resolved by [`LoweredGraph`].
#[derive(Debug, Clone)]
struct OpAudit {
    op: &'static str,
    format: String,
    variant: String,
    fallback: bool,
    reason: Option<&'static str>,
    cell: Option<CellProvenance>,
}

impl OpAudit {
    fn new(op: &'static str, format: impl Into<String>, variant: impl Into<String>) -> Self {
        Self {
            op,
            format: format.into(),
            variant: variant.into(),
            fallback: false,
            reason: None,
            cell: None,
        }
    }

    const fn fallback(mut self, fallback: bool, reason: Option<&'static str>) -> Self {
        self.fallback = fallback;
        self.reason = reason;
        self
    }

    const fn with_cell(mut self, cell: Option<CellProvenance>) -> Self {
        self.cell = cell;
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

/// Summarizes which kernel family each graph node resolves to under `weights`, reading the
/// catalog cell resolved by [`LoweredGraph`] when `cells` is given.
pub fn summarize(
    (graph_name, device): (&str, AuditDevice<'_>),
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    libraries: Libraries,
    cells: Option<CellContext<'_>>,
) -> Vec<KernelDispatchEntry> {
    let width = weights.widest_prompt_width().max(PREFILL_LANES);
    let mut model = ModelFacts::from_weights_and_arch(weights, device.architecture);
    model.block_fp8_lt = libraries.block_fp8_lt;
    model.cell_target = cells.map(|context| context.target.clone());
    let prefill_prepared = PreparedFacts::for_audit_prompt(
        graph,
        weights,
        device.architecture,
        width,
        device.device,
        cells.map(|context| context.target),
    );
    let decode_prepared = PreparedFacts::for_audit_decode(graph, device.multiprocessors);
    let one_logits_row = prompt_logits::supported(graph, weights);
    let catalog = cells.map(|context| context.catalog);
    let target = cells.map(|context| context.target);
    let Ok(prefill) = LoweredGraph::lower_with_catalog(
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
        catalog,
        target,
    ) else {
        return Vec::new();
    };
    let Ok(decode) = LoweredGraph::lower_with_catalog(
        graph,
        &model,
        &decode_prepared,
        &LoweringMode::Flat { skip_logits: false },
        catalog,
        target,
    ) else {
        return Vec::new();
    };
    let facts = AuditFacts {
        attention_profile: weights.attention_profile,
        kv_encoding: weights.kv_element.encoding(),
        libraries,
    };
    summarize_lowered(graph_name, graph, &model, facts, (&prefill, &decode))
}

/// Pure audit summary driven directly by lowered prefill and decode graphs and their resolved cells.
pub(super) fn summarize_lowered(
    graph_name: &str,
    graph: &DataflowGraph,
    model: &ModelFacts,
    facts: AuditFacts,
    (prefill, decode): (&LoweredGraph, &LoweredGraph),
) -> Vec<KernelDispatchEntry> {
    let prefill_graph = format!("{graph_name}:prefill");
    let decode_graph = format!("{graph_name}:decode");
    let mut counts: BTreeMap<AuditKey, usize> = BTreeMap::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if let Some(audit) = audit_prefill_node((index, node), (graph, model), prefill, facts) {
            *counts.entry(key(&prefill_graph, audit)).or_default() += 1;
        }
        if let Some(audit) = audit_decode_node((index, node), (graph, model), decode, facts) {
            *counts.entry(key(&decode_graph, audit)).or_default() += 1;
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
    let cell = lowered.cell(index);
    if let Some(lowering) = lowered.linear_lowering(index, graph, model) {
        let &proj = node
            .inputs
            .get(1)
            .and_then(|id| model.projections.get(id))?;
        return Some(audit_prefill_linear(proj, lowering, model, facts.libraries).with_cell(cell));
    }
    match plan {
        NodePlan::Attention(attn) => {
            Some(audit_prefill_attention(node, attn, model, facts).with_cell(cell))
        }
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
    let cell = lowered.cell(index);
    if let Some(lowering) = lowered.linear_lowering(index, graph, model) {
        let &proj = node
            .inputs
            .get(1)
            .and_then(|id| model.projections.get(id))?;
        return Some(audit_decode_linear(proj, lowering, facts.libraries.cublaslt).with_cell(cell));
    }
    match plan {
        NodePlan::Attention(attn) => {
            Some(audit_decode_attention(node, attn, model, facts).with_cell(cell))
        }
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

/// The bucket `audit` counts toward in `graph`, using the cell already resolved by [`LoweredGraph`].
fn key(graph: &str, audit: OpAudit) -> AuditKey {
    let cell = audit.cell.map(|provenance| {
        (
            provenance.cell.id().as_str(),
            provenance.cell.framework().label(),
            provenance.source,
        )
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

/// Audit label for the KV cache format of `node`.
fn kv_format_label(node: &TensorNode, model: &ModelFacts, facts: AuditFacts) -> &'static str {
    let encoding = node.states.first().map(|state| {
        if model.kv_scales.contains_key(state) {
            facts.kv_encoding
        } else {
            KvCacheEncoding::F32
        }
    });
    match encoding {
        Some(KvCacheEncoding::Fp8E4m3) => "fp8-kv",
        Some(KvCacheEncoding::NvFp4) => "nvfp4-kv",
        _ => "dense-kv",
    }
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
        LinearLowering::Matvec => linear("linear:dense_gemv"),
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
        linear("linear:cublas_dense")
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
    match (fact.format, lowering) {
        (Format::Fp8Block, other) if other != LinearLowering::Fallback => {
            if columns.is_multiple_of(FP8_BLOCK_GEMV_ALIGN) {
                linear("linear:fp8_block_gemv")
            } else {
                linear("linear:fp8_block_gemm")
            }
        }
        (Format::Fp8, other) if other != LinearLowering::Fallback => {
            if columns.is_multiple_of(FP8_CHANNEL_GEMV_ALIGN) {
                linear("linear:fp8_channel_gemv")
            } else if cublaslt {
                linear("linear:fp8_channel_lt")
            } else {
                linear("linear:fp8_channel_gemm")
            }
        }
        (Format::Fp4, LinearLowering::Fp4) => linear("linear:nvfp4_gemv"),
        (_, LinearLowering::Matvec | LinearLowering::PoolDense | LinearLowering::Rows) => {
            linear("linear:dense_gemv")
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
        return OpAudit::new("attention", "kv", "attn:sparse_qsa");
    }
    let kv_format = kv_format_label(node, model, facts);
    if matches!(plan, AttentionPlan::Split) {
        return OpAudit::new("attention", kv_format, "attn:split_gqa_decode");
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
        return OpAudit::new("attention", "kv", "attn:sparse_qsa");
    }
    let kv_format = kv_format_label(node, model, facts);
    match plan {
        AttentionPlan::Prefill(PrefillAttentionKind::Mma | PrefillAttentionKind::Bf16Mma) => {
            OpAudit::new(
                "attention",
                kv_format,
                format!("attn:flashinfer_{}", facts.attention_profile.name()),
            )
        }
        AttentionPlan::Prefill(PrefillAttentionKind::Simt) => {
            OpAudit::new("attention", kv_format, "attn:simt")
        }
        _ => {
            let reason = if !facts.attention_profile.is_target_mma() {
                "canonical_attention_profile"
            } else if node.states.is_empty() {
                "attention_node_missing_states"
            } else {
                "attention_geometry_or_arch_unsupported"
            };
            OpAudit::new("attention", kv_format, "attn:canonical").fallback(true, Some(reason))
        }
    }
}

fn audit_prefill_delta_fallback(model: &ModelFacts) -> OpAudit {
    let reason = if model.has_experts() {
        "moe_chunked_recurrent_disabled"
    } else {
        "chunked_recurrent_disabled"
    };
    OpAudit::new("delta", "", "delta:per_row").fallback(true, Some(reason))
}
