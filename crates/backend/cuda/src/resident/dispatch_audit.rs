//! Load-time summary of kernel dispatch choices and optional vendor library availability.
use super::attention_mma::node_eligible;
use super::batch::{Dispatch32, dispatch32};
use super::moe::ExpertStorage;
use super::program::ProgramWeights;
use super::projection_lowering::{Format, Lowering, Mode, Quantized, lower};
use super::prompt_logits;
use super::recurrent_prefill::{delta_chunk_enabled, delta_chunk_ordered};
use crate::constants::PREFILL_LANES;
use crate::device::{cublaslt, vendor_fp8};
use crate::mlp::ProjectionWeight;
use crate::tuning::prefill::delegate_dense_for;
use infer_ir::{DataflowGraph, KernelDispatchEntry, TensorNode, TensorOp, VendorLibraryStatus};
use std::collections::BTreeMap;

/// Graph input slot holding the projection matrix in `TensorOp::Linear`.
const LINEAR_WEIGHT_INPUT: usize = 1;
/// Graph input slot holding the expert weight bank in `TensorOp::ExpertLinear`.
const EXPERT_BANK_INPUT: usize = 2;
/// Minimum block alignment for vectorized decode FP8 block GEMV.
const DECODE_GEMV_FP8_BLOCK_ALIGN: usize = 128;
/// Minimum column alignment for vectorized decode FP8 channel GEMV.
const DECODE_GEMV_FP8_CHANNEL_ALIGN: usize = 16;

type AuditKey = (
    String,
    &'static str,
    String,
    String,
    bool,
    Option<&'static str>,
);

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

/// Summarizes which kernel family each graph node resolves to under `weights`.
pub fn summarize(
    graph_name: &str,
    architecture: &str,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    cublas: bool,
    cublaslt: bool,
    block_fp8_lt: bool,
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
                cublas,
                cublaslt,
                block_fp8_lt,
            ),
            TensorOp::ExpertLinear { .. } => classify_expert(node, weights),
            TensorOp::Attention { sparse, .. } => Some(classify_attention(
                architecture,
                node,
                weights,
                width,
                sparse.is_some(),
            )),
            TensorOp::Delta { .. } => Some(classify_delta(node, weights, width)),
            _ => None,
        };
        if let Some((op, fmt, variant, fallback, reason)) = prefill {
            *counts
                .entry((prefill_graph.clone(), op, fmt, variant, fallback, reason))
                .or_default() += 1;
        }
        let decode = match &node.op {
            TensorOp::Linear => classify_linear_decode(node, weights, cublaslt),
            TensorOp::ExpertLinear { .. } => classify_expert_decode(node, weights),
            TensorOp::Attention { sparse, .. } => {
                Some(classify_attention_decode(node, weights, sparse.is_some()))
            }
            TensorOp::Delta { .. } => {
                Some(("delta", String::new(), "delta:step".to_owned(), false, None))
            }
            _ => None,
        };
        if let Some((op, fmt, variant, fallback, reason)) = decode {
            *counts
                .entry((decode_graph.clone(), op, fmt, variant, fallback, reason))
                .or_default() += 1;
        }
    }
    counts
        .into_iter()
        .map(
            |((graph, op, format, variant, fallback, reason), count)| KernelDispatchEntry {
                graph,
                op: op.to_owned(),
                format,
                variant,
                count,
                fallback,
                reason: reason.map(str::to_owned),
            },
        )
        .collect()
}

type OpAudit = (&'static str, String, String, bool, Option<&'static str>);

fn classify_linear(
    node: &TensorNode,
    weights: &ProgramWeights,
    (width, prompt_logits_node): (usize, bool),
    cublas: bool,
    cublaslt: bool,
    block_fp8_lt: bool,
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
    let (variant, fallback, reason) = match lowered {
        Ok(Lowering::Matvec) => ("linear:dense_gemv", false, None),
        Ok(Lowering::PromptDense) => {
            classify_dense_prompt(weights, width, outputs, columns, cublas)
        }
        Ok(Lowering::Quantized(Quantized::Fp8Token)) => {
            classify_fp8_prompt(weight, cublaslt, block_fp8_lt)
        }
        Ok(Lowering::Quantized(Quantized::Fp4(_))) => ("linear:nvfp4_mma", false, None),
        Ok(Lowering::PromptFp8) => (
            "linear:prompt_fp8_unquantized",
            true,
            Some("missing_fp8_activation_quant"),
        ),
        Ok(Lowering::PromptFp4) => (
            "linear:prompt_fp4_legacy",
            true,
            Some("missing_fp4_activation_scale"),
        ),
        Ok(Lowering::PromptGrouped) => ("linear:grouped_int_rows", false, None),
        _ => ("linear:fallback", true, Some("lowering_fallback")),
    };
    Some((
        "linear",
        fmt.to_owned(),
        variant.to_owned(),
        fallback,
        reason,
    ))
}

fn classify_dense_prompt(
    weights: &ProgramWeights,
    width: usize,
    outputs: usize,
    columns: usize,
    cublas: bool,
) -> (&'static str, bool, Option<&'static str>) {
    if delegate_dense_for(width, outputs, columns, !weights.expert_banks.is_empty()) {
        if cublas {
            ("linear:cublas_dense", false, None)
        } else {
            (
                "linear:prompt_dense_fallback",
                true,
                Some("cublas_unavailable"),
            )
        }
    } else if !weights.expert_banks.is_empty() {
        ("linear:precise_sparse", false, None)
    } else {
        ("linear:prompt_dense_tile", false, None)
    }
}

const fn classify_fp8_prompt(
    weight: &ProjectionWeight,
    cublaslt: bool,
    block_fp8_lt: bool,
) -> (&'static str, bool, Option<&'static str>) {
    match weight {
        ProjectionWeight::Fp8Block(_, _, Some(_)) if block_fp8_lt => {
            ("linear:fp8_block_cublaslt", false, None)
        }
        ProjectionWeight::Fp8Block(..) => ("linear:fp8_block_gemm", false, None),
        ProjectionWeight::Fp8(..) => {
            if cublaslt {
                ("linear:fp8_channel_lt_or_mma", false, None)
            } else {
                (
                    "linear:fp8_channel_no_lt",
                    true,
                    Some("cublaslt_unavailable"),
                )
            }
        }
        _ => ("linear:fp8_fallback", true, Some("unexpected_fp8_weight")),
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
    let (variant, fallback, reason) = match (weight, lowered) {
        (ProjectionWeight::Fp8Block(..), Ok(_)) => {
            if columns.is_multiple_of(DECODE_GEMV_FP8_BLOCK_ALIGN) {
                ("linear:fp8_block_gemv", false, None)
            } else {
                ("linear:fp8_block_gemm", false, None)
            }
        }
        (ProjectionWeight::Fp8(..), Ok(_)) => {
            if columns.is_multiple_of(DECODE_GEMV_FP8_CHANNEL_ALIGN) {
                ("linear:fp8_channel_gemv", false, None)
            } else if cublaslt {
                ("linear:fp8_channel_lt", false, None)
            } else {
                ("linear:fp8_channel_gemm", false, None)
            }
        }
        (ProjectionWeight::Fp4(..), Ok(Lowering::Quantized(Quantized::Fp4(_)))) => {
            ("linear:nvfp4_gemv", false, None)
        }
        (_, Ok(Lowering::Matvec | Lowering::PoolDense(_) | Lowering::Rows(_))) => {
            ("linear:dense_gemv", false, None)
        }
        _ => ("linear:decode_fallback", true, Some("lowering_fallback")),
    };
    Some((
        "linear",
        fmt.to_owned(),
        variant.to_owned(),
        fallback,
        reason,
    ))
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
    Some((
        "expert_linear",
        format.to_owned(),
        variant.to_owned(),
        false,
        None,
    ))
}

fn classify_attention_decode(
    node: &TensorNode,
    weights: &ProgramWeights,
    is_sparse: bool,
) -> OpAudit {
    if is_sparse {
        return (
            "attention",
            "kv".to_owned(),
            "attn:sparse_qsa".to_owned(),
            false,
            None,
        );
    }
    let fp8_kv = node.states.first().is_some_and(|id| weights.fp8_kv(id));
    let kv_format = if fp8_kv { "fp8-kv" } else { "dense-kv" };
    (
        "attention",
        kv_format.to_owned(),
        "attn:split_gqa_decode".to_owned(),
        false,
        None,
    )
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
    Some((
        "expert_linear",
        format.to_owned(),
        variant.to_owned(),
        fallback,
        reason,
    ))
}

fn classify_attention(
    architecture: &str,
    node: &TensorNode,
    weights: &ProgramWeights,
    width: usize,
    is_sparse: bool,
) -> OpAudit {
    if is_sparse {
        return (
            "attention",
            "kv".to_owned(),
            "attn:sparse_qsa".to_owned(),
            false,
            None,
        );
    }
    let fp8_kv = node.states.first().is_some_and(|id| weights.fp8_kv(id));
    let kv_format = if fp8_kv { "fp8-kv" } else { "dense-kv" };
    if node_eligible(architecture, node, weights, weights.fusion.is_some(), width) {
        return (
            "attention",
            kv_format.to_owned(),
            format!("attn:flashinfer_{}", weights.attention_profile.name()),
            false,
            None,
        );
    }
    let reason = if !weights.attention_profile.is_target_mma() {
        "canonical_attention_profile"
    } else if node.states.is_empty() {
        "attention_node_missing_states"
    } else {
        "attention_geometry_or_arch_unsupported"
    };
    (
        "attention",
        kv_format.to_owned(),
        "attn:canonical".to_owned(),
        true,
        Some(reason),
    )
}

fn classify_delta(node: &TensorNode, weights: &ProgramWeights, width: usize) -> OpAudit {
    if delta_chunk_enabled(weights, weights.chunked_recurrent)
        || delta_chunk_ordered(node, weights, width)
    {
        (
            "delta",
            String::new(),
            "delta:chunked_wy".to_owned(),
            false,
            None,
        )
    } else if !weights.expert_banks.is_empty() {
        (
            "delta",
            String::new(),
            "delta:per_row".to_owned(),
            true,
            Some("moe_chunked_recurrent_disabled"),
        )
    } else {
        (
            "delta",
            String::new(),
            "delta:per_row".to_owned(),
            true,
            Some("chunked_recurrent_disabled"),
        )
    }
}
