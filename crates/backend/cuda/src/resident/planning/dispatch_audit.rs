//! Load-time summary of kernel dispatch choices and optional vendor library availability.
use crate::AttentionProfile;
use crate::constants::PREFILL_LANES;
use crate::device::{cublaslt, vendor_fp8};
use crate::mlp::ProjectionWeight;
use crate::resident::dispatch::{Dispatch32, dispatch32};
use crate::resident::launch_eligibility::node_eligible;
use crate::resident::projection_lowering::Lowering;
use crate::resident::projection_lowering::Mode;
use crate::resident::projection_lowering::Quantized;
use crate::resident::projection_lowering::lower;
use crate::resident::readout::prompt_logits;
use crate::resident::recurrent_prefill::{delta_chunk_enabled, delta_chunk_ordered};
use crate::resident::weights::ProgramWeights;
use crate::resident::weights::experts::ExpertStorage;
use crate::resident::weights::format::Format;
use crate::strategy::projection::vendor_dense;
use crate::tuning::attention::decode::partitions;
use infer_cuda_kernels::contract::NARROW_GRANULE;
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

/// Graph input slot holding the projection matrix in `TensorOp::Linear`.
const LINEAR_WEIGHT_INPUT: usize = 1;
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
    let prefill_graph = format!("{graph_name}:prefill");
    let decode_graph = format!("{graph_name}:decode");
    let mut counts: BTreeMap<AuditKey, usize> = BTreeMap::new();
    let prompt_logits_id = prompt_logits::supported(graph, weights)
        .then_some(graph.logits)
        .flatten();
    for node in &graph.nodes {
        let prefill = match &node.op {
            TensorOp::Linear => classify_linear(
                node,
                weights,
                (
                    width,
                    prompt_logits_id.is_some() && node.outputs.first().copied() == prompt_logits_id,
                ),
                libraries,
            ),
            TensorOp::ExpertLinear { .. } => classify_expert(node, weights),
            TensorOp::Attention { .. } => Some(classify_attention(
                device.architecture,
                node,
                weights,
                width,
            )),
            TensorOp::Delta { .. } => Some(classify_delta(node, weights, width)),
            _ => None,
        };
        if let Some(audit) = prefill {
            *counts.entry(key(&prefill_graph, audit, cells)).or_default() += 1;
        }
        let decode = match &node.op {
            TensorOp::Linear => classify_linear_decode(node, weights, libraries.cublaslt),
            TensorOp::ExpertLinear { .. } => classify_expert_decode(node, weights),
            TensorOp::Attention { .. } => Some(classify_attention_decode(node, weights, device)),
            TensorOp::Delta { .. } => Some(OpAudit::new("delta", "", "delta:step")),
            _ => None,
        };
        if let Some(audit) = decode {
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

/// The numeric profile the projection kernels of `weight` serve, when a cell declares it.
const fn projection_profile(weight: &ProjectionWeight) -> Option<NumericProfile> {
    match weight {
        ProjectionWeight::Dense(_) => Some(NumericProfile::BF16),
        ProjectionWeight::Fp8Block(..) => Some(NumericProfile::FP8_BLOCK_128),
        ProjectionWeight::Fp8(..) => Some(NumericProfile::FP8_CHANNEL),
        ProjectionWeight::Fp4(..) => Some(NumericProfile::NVFP4),
        ProjectionWeight::GroupedInt { .. } => None,
    }
}

/// `candidates` serving the projection of `weight` in `phase`.
fn projection_cells(
    weight: &ProjectionWeight,
    phase: Phase,
    candidates: &'static [&'static KernelCell],
) -> Option<Cells> {
    let profile = projection_profile(weight)?;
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
fn kv_encoding(node: &TensorNode, weights: &ProgramWeights) -> Option<KvCacheEncoding> {
    let state = node.states.first()?;
    if !weights.kv_scales.contains_key(state) {
        return Some(KvCacheEncoding::F32);
    }
    Some(weights.kv_element.encoding())
}

/// Audit label for the KV cache format of `node`.
fn kv_format_label(node: &TensorNode, weights: &ProgramWeights) -> &'static str {
    match kv_encoding(node, weights) {
        Some(KvCacheEncoding::Fp8E4m3) => "fp8-kv",
        Some(KvCacheEncoding::NvFp4) => "nvfp4-kv",
        _ => "dense-kv",
    }
}

/// The activation profile attention steps of `weights` present. The canonical profile computes
/// in F32 over BF16 activations, which the BF16 cells declare, and a draft always runs the BF16
/// profile whatever the target chose.
const fn attention_profile(weights: &ProgramWeights) -> NumericProfile {
    match weights.attention_profile {
        AttentionProfile::Fp16 if weights.fusion.is_none() => NumericProfile::FP16,
        _ => NumericProfile::BF16,
    }
}

/// `candidates` serving dense causal attention `node` in `phase` at `lanes` rows per launch.
/// Relative-bias and sink attention run kernels no cell declares yet.
fn attention_cells(
    node: &TensorNode,
    weights: &ProgramWeights,
    (phase, lanes): (Phase, usize),
    candidates: &'static [&'static KernelCell],
) -> Option<Cells> {
    let TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window,
        bias: None,
        sinks: false,
        bidirectional: false,
        sparse: None,
        ..
    } = node.op
    else {
        return None;
    };
    Some(Cells {
        candidates,
        scenario: CellScenario {
            family: CellFamily::ATTENTION,
            phase,
            profile: attention_profile(weights),
            kv: kv_encoding(node, weights),
            attention: Some(AttentionGeometry {
                query_heads,
                kv_heads,
                head_dim,
                lanes: Some(lanes),
                page_tokens: Some(KV_PAGE_TOKENS),
                window: window.and_then(NonZeroUsize::new),
            }),
        },
    })
}

/// Sparse attention runs `FlashInfer` QSA where its artifact loads and the cell accepts the
/// cache and heads, else the paged kernel.
fn sparse_cells(node: &TensorNode, weights: &ProgramWeights, phase: Phase) -> Option<Cells> {
    let TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window,
        sparse: Some(_),
        ..
    } = node.op
    else {
        return None;
    };
    Some(Cells {
        candidates: &[&SPARSE_ATTENTION_FLASHINFER_QSA, &SPARSE_ATTENTION_PAGED],
        scenario: CellScenario {
            family: CellFamily::SPARSE_ATTENTION,
            phase,
            profile: NumericProfile::BF16,
            kv: kv_encoding(node, weights),
            attention: Some(AttentionGeometry {
                query_heads,
                kv_heads,
                head_dim,
                lanes: None,
                page_tokens: None,
                window: window.and_then(NonZeroUsize::new),
            }),
        },
    })
}

/// Whether load-time measurement chooses the prefill of `node`: FP8 and NVFP4 caches are
/// measured against their SIMT ladder or the canonical prefill, which may reject `FlashInfer`.
fn measured_prefill(node: &TensorNode, weights: &ProgramWeights) -> bool {
    node.states.first().is_some_and(|id| weights.paged_kv(id))
}

/// The dense matrix-vector cell, when `weight` is dense and wide enough for its vector loads.
fn dense_gemv(weight: &ProjectionWeight, columns: usize, phase: Phase) -> Option<Cells> {
    (matches!(weight, ProjectionWeight::Dense(_)) && columns.is_multiple_of(DENSE_GEMV_COLUMNS))
        .then(|| projection_cells(weight, phase, &[&PROJECTION_BF16_GEMV]))
        .flatten()
}

fn classify_linear(
    node: &TensorNode,
    weights: &ProgramWeights,
    (width, prompt_logits_node): (usize, bool),
    libraries: Libraries,
) -> Option<OpAudit> {
    let weight_id = *node.inputs.get(LINEAR_WEIGHT_INPUT)?;
    let weight = weights.projections.get(&weight_id)?;
    let (fmt, col_mult) = weight.tuning_format();
    let [outputs, stored_cols] = weight.shape();
    let columns = stored_cols.saturating_mul(col_mult);
    let (mode, rows) = if prompt_logits_node {
        (Mode::Logits, 1)
    } else {
        (Mode::Prompt, width)
    };
    let lowered = lower(
        Format::of(weight),
        weights.activation_quantization(weight_id),
        mode,
        [rows, outputs, columns],
    );
    let linear = |variant: &'static str| OpAudit::new("linear", fmt, variant);
    let audit = match lowered {
        Ok(Lowering::Matvec) => {
            linear("linear:dense_gemv").runs(dense_gemv(weight, columns, Phase::Prefill))
        }
        Ok(Lowering::PromptDense) => {
            classify_dense_prompt(weights, (width, outputs, columns), libraries.cublas)
                .runs_for(weight)
        }
        // The single logits row takes the FP8 vector kernel or a tuned GEMM, not a prompt tile.
        Ok(Lowering::Quantized(Quantized::Fp8Token)) if prompt_logits_node => {
            linear("linear:fp8_logits_row")
        }
        Ok(Lowering::Quantized(Quantized::Fp8Token)) => {
            classify_fp8_prompt(weight, libraries.cublaslt, libraries.block_fp8_lt)
        }
        Ok(Lowering::Quantized(Quantized::Fp4(_))) => linear("linear:nvfp4_mma"),
        Ok(Lowering::PromptFp8) => linear("linear:prompt_fp8_unquantized")
            .fallback(true, Some("missing_fp8_activation_quant")),
        Ok(Lowering::PromptFp4) => {
            linear("linear:prompt_fp4_legacy").fallback(true, Some("missing_fp4_activation_scale"))
        }
        Ok(Lowering::PromptGrouped) => linear("linear:grouped_int_rows"),
        _ => linear("linear:fallback").fallback(true, Some("lowering_fallback")),
    };
    Some(audit)
}

/// A dense prompt variant, and the cell it runs when no measurement chooses it.
struct DensePrompt {
    variant: &'static str,
    fallback: Option<&'static str>,
    cell: Option<&'static [&'static KernelCell]>,
}

impl DensePrompt {
    fn runs_for(self, weight: &ProjectionWeight) -> OpAudit {
        let format = weight.tuning_format().0;
        OpAudit::new("linear", format, self.variant)
            .fallback(self.fallback.is_some(), self.fallback)
            .runs(
                self.cell
                    .and_then(|cell| projection_cells(weight, Phase::Prefill, cell)),
            )
    }
}

const fn classify_dense_prompt(
    weights: &ProgramWeights,
    (width, outputs, columns): (usize, usize, usize),
    cublas: bool,
) -> DensePrompt {
    // cuBLAS takes a delegated shape only when the activations fill whole narrow granules; the
    // measured prompt choice runs every other dense prompt, so those name no cell.
    let delegated = vendor_dense(width, outputs, columns)
        && width.saturating_mul(columns).is_multiple_of(NARROW_GRANULE);
    if delegated && cublas {
        DensePrompt {
            variant: "linear:cublas_dense",
            fallback: None,
            cell: Some(&[&PROJECTION_BF16_CUBLAS]),
        }
    } else if delegated {
        DensePrompt {
            variant: "linear:prompt_dense_fallback",
            fallback: Some("cublas_unavailable"),
            cell: None,
        }
    } else if !weights.expert_banks.is_empty() {
        DensePrompt {
            variant: "linear:precise_sparse",
            fallback: None,
            cell: None,
        }
    } else {
        DensePrompt {
            variant: "linear:prompt_dense_tile",
            fallback: None,
            cell: None,
        }
    }
}

fn classify_fp8_prompt(weight: &ProjectionWeight, cublaslt: bool, block_fp8_lt: bool) -> OpAudit {
    let linear = |variant: &'static str| OpAudit::new("linear", weight.tuning_format().0, variant);
    match weight {
        ProjectionWeight::Fp8Block(_, _, Some(_)) if block_fp8_lt => {
            linear("linear:fp8_block_cublaslt")
        }
        ProjectionWeight::Fp8Block(..) => linear("linear:fp8_block_gemm"),
        ProjectionWeight::Fp8(..) if cublaslt => linear("linear:fp8_channel_lt_or_mma"),
        ProjectionWeight::Fp8(..) => {
            linear("linear:fp8_channel_no_lt").fallback(true, Some("cublaslt_unavailable"))
        }
        _ => linear("linear:fp8_fallback").fallback(true, Some("unexpected_fp8_weight")),
    }
}

fn classify_linear_decode(
    node: &TensorNode,
    weights: &ProgramWeights,
    cublaslt: bool,
) -> Option<OpAudit> {
    let weight_id = *node.inputs.get(LINEAR_WEIGHT_INPUT)?;
    let weight = weights.projections.get(&weight_id)?;
    let (fmt, col_mult) = weight.tuning_format();
    let [outputs, stored_cols] = weight.shape();
    let columns = stored_cols.saturating_mul(col_mult);
    let lowered = lower(
        Format::of(weight),
        weights.activation_quantization(weight_id),
        Mode::Single,
        [1, outputs, columns],
    );
    let linear = |variant: &'static str| OpAudit::new("linear", fmt, variant);
    // Single-row FP8 decode runs the flat W8A32 vector kernel or, in pooled lanes, the W8A8
    // one; unaligned rows run the plain tiled kernel. The audit cannot tell the first two apart
    // and no cell declares the others, so FP8 decode names no cell.
    let audit = match (weight, lowered) {
        (ProjectionWeight::Fp8Block(..), Ok(_)) => {
            if columns.is_multiple_of(DECODE_GEMV_FP8_BLOCK_ALIGN) {
                linear("linear:fp8_block_gemv")
            } else {
                linear("linear:fp8_block_gemm")
            }
        }
        (ProjectionWeight::Fp8(..), Ok(_)) => {
            if columns.is_multiple_of(DECODE_GEMV_FP8_CHANNEL_ALIGN) {
                linear("linear:fp8_channel_gemv")
            } else if cublaslt {
                linear("linear:fp8_channel_lt")
            } else {
                linear("linear:fp8_channel_gemm")
            }
        }
        (ProjectionWeight::Fp4(..), Ok(Lowering::Quantized(Quantized::Fp4(_)))) => {
            linear("linear:nvfp4_gemv")
        }
        (_, Ok(Lowering::Matvec | Lowering::PoolDense(_) | Lowering::Rows(_))) => {
            linear("linear:dense_gemv").runs(dense_gemv(weight, columns, Phase::Decode))
        }
        _ => linear("linear:decode_fallback").fallback(true, Some("lowering_fallback")),
    };
    Some(audit)
}

fn classify_expert_decode(node: &TensorNode, weights: &ProgramWeights) -> Option<OpAudit> {
    let bank_id = *node.inputs.get(EXPERT_BANK_INPUT)?;
    let bank = weights.expert_banks.get(&bank_id)?;
    let (format, variant) = match &bank.projection {
        ExpertStorage::Projection(projection) => {
            let fmt = projection.tuning_format().0;
            let variant = match projection {
                ProjectionWeight::Dense(_) => "expert:warp_bf16",
                ProjectionWeight::Fp8(..) => "expert:warp_fp8_channel",
                ProjectionWeight::Fp8Block(..) => "expert:warp_fp8_block",
                _ => "expert:warp",
            };
            (fmt, variant)
        }
        ExpertStorage::Nvfp4 { .. } => ("nvfp4", "expert:grouped_nvfp4"),
        ExpertStorage::Mxfp8 { .. } => ("mxfp8", "expert:warp_mxfp8"),
        ExpertStorage::Q8_0 { .. } => ("q8_0", "expert:warp_q8_0"),
        ExpertStorage::GroupedInt { .. } => ("grouped-int", "expert:warp_grouped_int"),
    };
    Some(OpAudit::new("expert_linear", format, variant))
}

fn classify_attention_decode(
    node: &TensorNode,
    weights: &ProgramWeights,
    device: AuditDevice<'_>,
) -> OpAudit {
    if matches!(
        node.op,
        TensorOp::Attention {
            sparse: Some(_),
            ..
        }
    ) {
        return OpAudit::new("attention", "kv", "attn:sparse_qsa").runs(sparse_cells(
            node,
            weights,
            Phase::Decode,
        ));
    }
    let kv_format = kv_format_label(node, weights);
    // One partition (a short window, or as many heads as multiprocessors) does not pay for
    // split partials: one pass, which no cell declares yet.
    if let TensorOp::Attention {
        query_heads,
        window,
        ..
    } = node.op
        && partitions(query_heads, window, device.multiprocessors) == 1
    {
        return OpAudit::new("attention", kv_format, "attn:single_pass_decode");
    }
    OpAudit::new("attention", kv_format, "attn:split_gqa_decode").runs(attention_cells(
        node,
        weights,
        (Phase::Decode, DECODE_LANES),
        &[&ATTENTION_DECODE_SPLIT_KV],
    ))
}

fn classify_expert(node: &TensorNode, weights: &ProgramWeights) -> Option<OpAudit> {
    let bank_id = *node.inputs.get(EXPERT_BANK_INPUT)?;
    let bank = weights.expert_banks.get(&bank_id)?;
    let batched = matches!(dispatch32(node, weights), Dispatch32::Batched);
    let (format, variant, fallback, reason) = match &bank.projection {
        ExpertStorage::Projection(projection) => {
            let fmt = projection.tuning_format().0;
            if batched {
                let variant = match projection {
                    ProjectionWeight::Dense(_) => "expert:major_bf16",
                    ProjectionWeight::Fp8(..) => "expert:major_fp8_channel",
                    ProjectionWeight::Fp8Block(..) => "expert:major_fp8_block",
                    _ => "expert:batched",
                };
                (fmt, variant, false, None)
            } else {
                let reason = if matches!(
                    projection,
                    ProjectionWeight::Fp8(..) | ProjectionWeight::Fp8Block(..)
                ) {
                    "unbatched_fp8_expert"
                } else {
                    "unbatched_expert_row"
                };
                (fmt, "expert:row_fallback", true, Some(reason))
            }
        }
        ExpertStorage::Nvfp4 { .. } => ("nvfp4", "expert:major_nvfp4", !batched, None),
        ExpertStorage::Mxfp8 { .. } => ("mxfp8", "expert:major_mxfp8", !batched, None),
        ExpertStorage::Q8_0 { .. } => ("q8_0", "expert:major_q8_0", !batched, None),
        ExpertStorage::GroupedInt { .. } => {
            ("grouped-int", "expert:major_grouped_int", !batched, None)
        }
    };
    let (variant, reason) = if batched {
        (variant, reason)
    } else {
        (
            "expert:row_fallback",
            reason.or(Some("unbatched_expert_row")),
        )
    };
    Some(OpAudit::new("expert_linear", format, variant).fallback(fallback, reason))
}

fn classify_attention(
    architecture: &str,
    node: &TensorNode,
    weights: &ProgramWeights,
    width: usize,
) -> OpAudit {
    if matches!(
        node.op,
        TensorOp::Attention {
            sparse: Some(_),
            ..
        }
    ) {
        return OpAudit::new("attention", "kv", "attn:sparse_qsa").runs(sparse_cells(
            node,
            weights,
            Phase::Prefill,
        ));
    }
    let kv_format = kv_format_label(node, weights);
    // Where measurement chooses among the SIMT ladder the audit names no cell.
    let cells = |candidates| {
        (!measured_prefill(node, weights))
            .then(|| attention_cells(node, weights, (Phase::Prefill, width), candidates))
            .flatten()
    };
    if node_eligible(architecture, node, weights, weights.fusion.is_some(), width) {
        // A `FlashInfer` prefill the cache or a missing artifact rules out demotes to the
        // canonical prefill.
        let ladder: &'static [&'static KernelCell] =
            if attention_profile(weights) == NumericProfile::FP16 {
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
            format!("attn:flashinfer_{}", weights.attention_profile.name()),
        )
        .runs(cells(ladder));
    }
    let reason = if !weights.attention_profile.is_target_mma() {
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

fn classify_delta(node: &TensorNode, weights: &ProgramWeights, width: usize) -> OpAudit {
    if delta_chunk_enabled(weights, weights.chunked_recurrent)
        || delta_chunk_ordered(node, weights, width)
    {
        OpAudit::new("delta", "", "delta:chunked_wy")
    } else if !weights.expert_banks.is_empty() {
        OpAudit::new("delta", "", "delta:per_row")
            .fallback(true, Some("moe_chunked_recurrent_disabled"))
    } else {
        OpAudit::new("delta", "", "delta:per_row")
            .fallback(true, Some("chunked_recurrent_disabled"))
    }
}
