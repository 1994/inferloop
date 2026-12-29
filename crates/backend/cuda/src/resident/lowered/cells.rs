//! Pure load-time catalog cell resolution for every node in a [`LoweredGraph`](super::LoweredGraph).
//!
//! Resolves each lowered projection, attention, sparse-attention, and draft-fusion node against
//! the validated CUDA [`KernelCatalog`] once during [`super::LoweredGraph::lower`], so capture
//! planning and dispatch auditing read the same resolved [`CellProvenance`].
use super::facts::{ModelFacts, PreparedFacts};
use super::{
    AttentionPlan, FusedLaunch, LoweringMode, MlpDownKind, MlpGateUpKind, NodePlan,
    PerLaneAttentionKind, PrefillAttentionKind, ProjectionPlan,
};
use crate::AttentionProfile;
use crate::launch::attention_mma::catalog::Variant;
use crate::resident::attention_lowering::{
    Lowering as AttentionLowering, decode_verify_candidates, prefill_candidates,
};
use crate::resident::dense_attention::{AttentionKind, AttentionNode, DenseAttention};
use crate::resident::nvfp4_gemm::mlp_plan::linear_input;
use crate::resident::projection_lowering::{
    self, Lowering as ProjectionLowering, Mode as ProjectionMode, ProjectionCellChoice,
    lower as lower_projection,
};
use crate::resident::weights::format::Format;
use crate::strategy::projection::vendor_dense;
use crate::tuning::attention::Choice as AttentionChoice;
use infer_cuda_kernels::contract::catalog::{
    DRAFT_FUSION_BATCHED, DRAFT_FUSION_UNFUSED, KV_PAGE_TOKENS, catalog,
};
use infer_cuda_kernels::contract::{NARROW_GRANULE, VERIFY_LANES};
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellProvenance, CellScenario, CellTarget, KernelCatalog,
    KernelCell, NumericProfile, Phase, ProjectionGeometry,
};
use infer_ir::{DataflowGraph, KvCacheEncoding, TensorNode};
use std::num::NonZeroUsize;
use std::sync::OnceLock;

/// Process-wide validated CUDA [`KernelCatalog`] cache.
pub(super) fn cuda_catalog() -> Option<&'static KernelCatalog> {
    static CATALOG: OnceLock<Option<KernelCatalog>> = OnceLock::new();
    CATALOG.get_or_init(|| catalog().ok()).as_ref()
}

/// Resolve the catalog cell and provenance for every lowered node of `graph`.
pub(super) fn resolve_graph_cells(
    graph: &DataflowGraph,
    plans: &[NodePlan],
    model: &ModelFacts,
    prepared: &PreparedFacts,
    mode: &LoweringMode,
    catalog: Option<&KernelCatalog>,
    target: Option<&CellTarget>,
) -> Box<[Option<CellProvenance>]> {
    let (Some(catalog), Some(target)) = (catalog, target) else {
        return vec![None; plans.len()].into_boxed_slice();
    };
    graph
        .nodes
        .iter()
        .zip(plans)
        .map(|(node, &plan)| {
            resolve_node_cell(plans, node, plan, model, prepared, mode, catalog, target)
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Resolves one lowered node cell from pure graph, plan, model, prep, and catalog inputs"
)]
fn resolve_node_cell(
    plans: &[NodePlan],
    node: &TensorNode,
    plan: NodePlan,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    mode: &LoweringMode,
    catalog: &KernelCatalog,
    target: &CellTarget,
) -> Option<CellProvenance> {
    if matches!(plan, NodePlan::Omitted) {
        return None;
    }
    if let NodePlan::Fused(FusedLaunch::DraftFusion { wide }) = plan {
        let candidates: &'static [&'static KernelCell] = if wide {
            &[&DRAFT_FUSION_BATCHED, &DRAFT_FUSION_UNFUSED]
        } else {
            &[&DRAFT_FUSION_UNFUSED]
        };
        let scenario =
            CellScenario::new(CellFamily::DRAFT_FUSION, Phase::Draft, NumericProfile::BF16);
        return catalog.provenance(candidates, &scenario, target);
    }
    if let NodePlan::Attention(attn) = plan {
        return resolve_attention_cell(node, attn, model, prepared, mode, catalog, target);
    }
    if node.states.is_empty() && node.outputs.len() == 1 && linear_input(node).is_some() {
        return resolve_projection_cell(plans, node, plan, model, prepared, mode, catalog, target);
    }
    None
}

/// Whether a projection node multiplies BF16 rows without widening them first.
const fn reads_bf16(plan: NodePlan) -> bool {
    matches!(
        plan,
        NodePlan::Projection(
            ProjectionPlan::Prompt { bf16_input: true }
                | ProjectionPlan::Slots {
                    bf16_input: true,
                    ..
                }
        ) | NodePlan::Fused(FusedLaunch::MlpDown {
            kind: MlpDownKind::SwigluFp8Bf16
        })
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Resolves one linear projection cell from pure lowered plan, model, and catalog inputs"
)]
fn resolve_projection_cell(
    plans: &[NodePlan],
    node: &TensorNode,
    plan: NodePlan,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    mode: &LoweringMode,
    catalog: &KernelCatalog,
    target: &CellTarget,
) -> Option<CellProvenance> {
    let weight = node.inputs.get(1)?;
    let &fact = model.projections.get(weight)?;
    let profile = fact.numeric_profile();
    let (proj_mode, rows, phase) = projection_mode(plan, mode);
    let [outputs, _] = fact.shape;
    let columns = fact.logical_columns();
    let shape = [rows, outputs, columns];
    let lowering = lower_projection(fact.format, fact.activation, proj_mode, shape).ok()?;
    let narrow = matches!(plan, NodePlan::Projection(ProjectionPlan::PromptNarrow));
    let vendor = match plan {
        NodePlan::Projection(ProjectionPlan::Slots { vendor, .. }) => vendor,
        _ => {
            matches!(lowering, ProjectionLowering::PromptDense)
                && vendor_dense(rows, outputs, columns)
                && rows.saturating_mul(columns).is_multiple_of(NARROW_GRANULE)
        }
    };
    let block_fp8_lt = fact.format == Format::Fp8Block
        && fact.has_compact_fp8_scale
        && (model.block_fp8_lt || prepared.uses_vendor_fp8_block_any(shape));
    let owner_plan = match plan {
        NodePlan::Covered { by } => plans.get(by).copied().unwrap_or(plan),
        other => other,
    };
    let library_fp4 = matches!(
        owner_plan,
        NodePlan::Fused(
            FusedLaunch::MlpGateUp {
                kind: MlpGateUpKind::LibraryNvfp4,
            } | FusedLaunch::MlpDown {
                kind: MlpDownKind::LibraryPrequantized,
            }
        )
    );
    let candidates = projection_lowering::candidates(ProjectionCellChoice {
        format: fact.format,
        lowering,
        shape,
        narrow,
        vendor,
        block_fp8_lt,
        block_fp8_tile: reads_bf16(plan) && prepared.fp8_block_tiles.contains(&(*weight, rows)),
        library_fp4,
        has_experts: model.has_experts(),
    });
    let scenario = CellScenario::new(CellFamily::PROJECTION, phase, profile).with_projection(
        ProjectionGeometry {
            rows,
            outputs,
            columns,
        },
    );
    catalog.provenance(candidates, &scenario, target)
}

fn resolve_attention_cell(
    node: &TensorNode,
    attn: AttentionPlan,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    mode: &LoweringMode,
    catalog: &KernelCatalog,
    target: &CellTarget,
) -> Option<CellProvenance> {
    let attention = AttentionNode::of(node)?;
    let kv = node_kv_encoding(node, model);
    match attention.kind {
        AttentionKind::Sparse(sparse) => {
            let phase = mode_attention_phase(mode);
            let candidates = decode_verify_candidates(AttentionLowering::Sparse, false);
            let mut scenario =
                CellScenario::new(CellFamily::SPARSE_ATTENTION, phase, NumericProfile::BF16)
                    .with_attention(AttentionGeometry {
                        query_heads: sparse.query_heads,
                        kv_heads: sparse.kv_heads,
                        head_dim: sparse.head_dim,
                        lanes: None,
                        page_tokens: None,
                        window: sparse.window.and_then(NonZeroUsize::new),
                    });
            if let Some(encoding) = kv {
                scenario = scenario.with_kv(encoding);
            }
            catalog.provenance(candidates, &scenario, target)
        }
        AttentionKind::Dense(dense) if !attention.bidirectional => resolve_dense_attention_cell(
            node, attn, dense, kv, model, prepared, mode, catalog, target,
        ),
        AttentionKind::Biased(_) | AttentionKind::Dense(_) => None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Resolves one dense attention cell across prefill, decode, lane-batched, and verify modes"
)]
fn resolve_dense_attention_cell(
    node: &TensorNode,
    attn: AttentionPlan,
    dense: DenseAttention,
    kv: Option<KvCacheEncoding>,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    mode: &LoweringMode,
    catalog: &KernelCatalog,
    target: &CellTarget,
) -> Option<CellProvenance> {
    let profile = attention_numeric_profile(model);
    let lanes = mode_lanes(mode);
    match attn {
        AttentionPlan::Prefill(kind) => {
            let choice = match kind {
                PrefillAttentionKind::Tiled(_) => return None,
                PrefillAttentionKind::Prefill | PrefillAttentionKind::Bf16Prefill => None,
                PrefillAttentionKind::Mma
                | PrefillAttentionKind::Bf16Mma
                | PrefillAttentionKind::Simt => prepared
                    .prefill_attention
                    .get(&(node.outputs[0], lanes))
                    .and_then(|entry| entry.selected),
            };
            let candidates = prefill_candidates(choice, profile, kv, dense.head_dim);
            let scenario = dense_scenario(Phase::Prefill, profile, kv, dense, Some(lanes));
            catalog.provenance(candidates, &scenario, target)
        }
        AttentionPlan::Ragged => {
            let candidates = prefill_candidates(
                Some(AttentionChoice::Mma {
                    variant: Variant::FlashInfer,
                }),
                profile,
                kv,
                dense.head_dim,
            );
            let scenario = dense_scenario(Phase::Prefill, profile, kv, dense, None);
            catalog.provenance(candidates, &scenario, target)
        }
        AttentionPlan::Split | AttentionPlan::PerLane(PerLaneAttentionKind::Split) => {
            let candidates = decode_verify_candidates(AttentionLowering::Split, false);
            let scenario = dense_scenario(Phase::Decode, profile, kv, dense, Some(1));
            catalog.provenance(candidates, &scenario, target)
        }
        AttentionPlan::Decode | AttentionPlan::PerLane(PerLaneAttentionKind::Decode) => {
            let candidates = decode_verify_candidates(AttentionLowering::Decode, false);
            let scenario = dense_scenario(Phase::Decode, profile, kv, dense, Some(1));
            catalog.provenance(candidates, &scenario, target)
        }
        AttentionPlan::Lanes { backing, stacked } => {
            let candidates =
                decode_verify_candidates(AttentionLowering::Lanes { backing, stacked }, false);
            let scenario = dense_scenario(Phase::Decode, profile, kv, dense, Some(lanes));
            catalog.provenance(candidates, &scenario, target)
        }
        AttentionPlan::Grouped => {
            let (pooled, verify_lanes) = match *mode {
                LoweringMode::SlotVerify { slots, verify, .. }
                    if slots >= 2
                        && verify == VERIFY_LANES
                        && matches!(
                            kv,
                            Some(KvCacheEncoding::Fp8E4m3 | KvCacheEncoding::NvFp4)
                        ) =>
                {
                    (true, slots * verify)
                }
                _ => (false, VERIFY_LANES),
            };
            let candidates = decode_verify_candidates(AttentionLowering::Grouped, pooled);
            let scenario = dense_scenario(Phase::Verify, profile, kv, dense, Some(verify_lanes));
            catalog.provenance(candidates, &scenario, target)
        }
        AttentionPlan::Sparse { .. }
        | AttentionPlan::Biased
        | AttentionPlan::Tree
        | AttentionPlan::PerLane(PerLaneAttentionKind::Biased | PerLaneAttentionKind::Sparse) => {
            None
        }
    }
}

const fn dense_scenario(
    phase: Phase,
    profile: NumericProfile,
    kv: Option<KvCacheEncoding>,
    dense: DenseAttention,
    lanes: Option<usize>,
) -> CellScenario {
    let mut scenario = CellScenario::new(CellFamily::ATTENTION, phase, profile).with_attention(
        AttentionGeometry {
            query_heads: dense.query_heads,
            kv_heads: dense.kv_heads,
            head_dim: dense.head_dim,
            lanes,
            page_tokens: Some(KV_PAGE_TOKENS),
            window: match dense.window {
                Some(window) => NonZeroUsize::new(window),
                None => None,
            },
        },
    );
    if let Some(encoding) = kv {
        scenario = scenario.with_kv(encoding);
    }
    scenario
}

fn node_kv_encoding(node: &TensorNode, model: &ModelFacts) -> Option<KvCacheEncoding> {
    let state = node.states.first()?;
    if model.kv_scales.contains_key(state) {
        Some(model.kv_encoding)
    } else {
        Some(KvCacheEncoding::F32)
    }
}

const fn attention_numeric_profile(model: &ModelFacts) -> NumericProfile {
    match model.attention_profile {
        AttentionProfile::Fp16 if !model.has_fusion => NumericProfile::FP16,
        _ => NumericProfile::BF16,
    }
}

const fn projection_mode(plan: NodePlan, mode: &LoweringMode) -> (ProjectionMode, usize, Phase) {
    if matches!(plan, NodePlan::Projection(ProjectionPlan::PromptLogits)) {
        return (ProjectionMode::Logits, 1, Phase::Decode);
    }
    let lanes = mode_lanes(mode);
    match mode {
        LoweringMode::Prompt { .. } | LoweringMode::Ragged { .. } => {
            (ProjectionMode::Prompt, lanes, Phase::Prefill)
        }
        LoweringMode::Flat { .. } => (ProjectionMode::Single, 1, Phase::Decode),
        LoweringMode::Slots { .. }
        | LoweringMode::SlotVerify { .. }
        | LoweringMode::VerifyPair { .. }
        | LoweringMode::SelfDraft { .. } => {
            if lanes == 1 {
                (ProjectionMode::Single, 1, Phase::Decode)
            } else {
                (
                    ProjectionMode::Rows {
                        arithmetic_rows: lanes,
                    },
                    lanes,
                    Phase::Decode,
                )
            }
        }
    }
}

const fn mode_lanes(mode: &LoweringMode) -> usize {
    match *mode {
        LoweringMode::Flat { .. } => 1,
        LoweringMode::Slots { lanes, .. }
        | LoweringMode::VerifyPair { lanes, .. }
        | LoweringMode::Prompt { lanes, .. }
        | LoweringMode::Ragged { bucket: lanes } => lanes,
        LoweringMode::SlotVerify { slots, verify, .. } => slots * verify,
        LoweringMode::SelfDraft { slots, budget, .. } => slots * budget,
    }
}

const fn mode_attention_phase(mode: &LoweringMode) -> Phase {
    match mode {
        LoweringMode::Prompt { .. } | LoweringMode::Ragged { .. } => Phase::Prefill,
        LoweringMode::SlotVerify { .. } | LoweringMode::VerifyPair { .. } => Phase::Verify,
        LoweringMode::Flat { .. } | LoweringMode::Slots { .. } | LoweringMode::SelfDraft { .. } => {
            Phase::Decode
        }
    }
}
