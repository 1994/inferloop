//! Load-time summary of kernel dispatch choices and optional vendor library availability.
use super::attention_mma::node_eligible;
use super::batch::{Dispatch32, dispatch32};
use super::moe::ExpertStorage;
use super::program::ProgramWeights;
use super::projection_lowering::{Format, Lowering, Mode, Quantized, lower};
use super::recurrent_prefill::{delta_chunk_enabled, delta_chunk_ordered};
use crate::constants::PREFILL_LANES;
use crate::device::{cublaslt, vendor_fp8};
use crate::mlp::ProjectionWeight;
use crate::tuning::prefill::delegate_dense;
use infer_ir::{DataflowGraph, KernelDispatchEntry, TensorNode, TensorOp, VendorLibraryStatus};
use std::collections::BTreeMap;

/// Graph input slot holding the projection matrix in `TensorOp::Linear`.
const LINEAR_WEIGHT_INPUT: usize = 1;
/// Graph input slot holding the expert weight bank in `TensorOp::ExpertLinear`.
const EXPERT_BANK_INPUT: usize = 2;

type AuditKey = (&'static str, String, String, bool, Option<&'static str>);

/// Reports whether runtime-loaded CUDA vendor GEMM libraries resolved on this host.
pub fn vendor_libraries() -> Vec<VendorLibraryStatus> {
    vec![
        VendorLibraryStatus {
            name: "cublas".to_owned(),
            available: cublaslt::available(),
        },
        VendorLibraryStatus {
            name: "cublasLt".to_owned(),
            available: vendor_fp8::available(),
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
) -> Vec<KernelDispatchEntry> {
    let width = weights.widest_prompt_width().max(PREFILL_LANES);
    let mut counts: BTreeMap<AuditKey, usize> = BTreeMap::new();
    for node in &graph.nodes {
        let entry = match &node.op {
            TensorOp::Linear => classify_linear(node, weights, width, cublas, cublaslt),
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
        if let Some(key) = entry {
            *counts.entry(key).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .map(
            |((op, format, variant, fallback, reason), count)| KernelDispatchEntry {
                graph: graph_name.to_owned(),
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

fn classify_linear(
    node: &TensorNode,
    weights: &ProgramWeights,
    width: usize,
    cublas: bool,
    cublaslt: bool,
) -> Option<AuditKey> {
    let weight_id = *node.inputs.get(LINEAR_WEIGHT_INPUT)?;
    let weight = weights.projections.get(&weight_id)?;
    let (fmt, col_mult) = weight.tuning_format();
    let [outputs, stored_cols] = weight.shape();
    let columns = stored_cols.saturating_mul(col_mult);
    let lowered = lower(
        Format::of(weight),
        weights.activation_quantization(weight_id),
        Mode::Prompt,
        [width, outputs, columns],
    );
    let (variant, fallback, reason) = match lowered {
        Ok(Lowering::PromptDense) => {
            classify_dense_prompt(weights, width, outputs, columns, cublas)
        }
        Ok(Lowering::Quantized(Quantized::Fp8Token)) => classify_fp8_prompt(weight, cublaslt),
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
    if delegate_dense(width, outputs, columns) {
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
) -> (&'static str, bool, Option<&'static str>) {
    match weight {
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

fn classify_expert(node: &TensorNode, weights: &ProgramWeights) -> Option<AuditKey> {
    let bank_id = *node.inputs.get(EXPERT_BANK_INPUT)?;
    let bank = weights.expert_banks.get(&bank_id)?;
    let batched = matches!(dispatch32(node, weights), Dispatch32::Batched);
    let (format, variant, fallback, reason) = match &bank.projection {
        ExpertStorage::Projection(projection) => {
            let fmt = projection.tuning_format().0;
            if batched {
                let variant = if matches!(projection, ProjectionWeight::Dense(_)) {
                    "expert:major_bf16"
                } else {
                    "expert:batched"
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
) -> AuditKey {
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

fn classify_delta(node: &TensorNode, weights: &ProgramWeights, width: usize) -> AuditKey {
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
