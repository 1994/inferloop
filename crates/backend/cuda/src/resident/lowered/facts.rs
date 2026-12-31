//! Pure load-time and workspace-preparation facts consumed by [`super::LoweredGraph`].
//!
//! Every struct here holds immutable value data: shapes, weight encodings, kernel capability
//! flags, and pre-capture preparation tables. Nothing in this module borrows an
//! [`ActivationArena`](crate::resident::ActivationArena), mutable workspace, device buffer, or
//! CUDA stream recording.
use crate::AttentionProfile;
use crate::RecurrentProfile;
use crate::constants::GDN_PROJECTED_INPUTS;
use crate::device::{CudaDevice, DeviceProfile};
use crate::launch::attention_mma::catalog::Variant;
use crate::mlp::ProjectionWeight;
use crate::resident::ActivationArena;
use crate::resident::attention_decode;
use crate::resident::attention_lanes;
use crate::resident::attention_lowering::{
    LaneAttentionState, Prepared as AttentionPrepared, prefill_candidates,
};
use crate::resident::dense_attention::{AttentionKind, DenseAttention};
use crate::resident::fusion_batch::batched_shape;
use crate::resident::launch_eligibility;
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::nvfp4_gemm::{self, MlpExtents, QuantKind};
use crate::resident::recurrent_lowering::{ORDERED_BLOCK, Pinned};
use crate::resident::recurrent_prefill::{self, delta_chunk_enabled, delta_chunk_ordered};
use crate::resident::states::States;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::experts::ExpertStorage;
use crate::resident::weights::format::Format;
use crate::resident::weights::{ActivationQuantization, ProgramWeights};
#[cfg(test)]
use crate::resident::{fusion_batch, norm_fp4, norm_maximum, prefill_projection, small_gemm};
use crate::strategy::LinearTiling;
use crate::tuning::attention::decode::partitions;
use crate::tuning::attention::{
    Choice as AttentionChoice, Shape as AttentionShape, exact, float_kv, mma, shared, vector,
    vector_combined,
};
use crate::tuning::projection_budget::ProjectionShape;
use infer_core::{OpId, TensorId};
use infer_cuda_kernels::contract::target::Arch;
use infer_cuda_kernels::contract::{DecodePlan, STACKED_MMA_HEAD_DIMS};
use infer_ir::kernel_catalog::{CellTarget, NumericProfile};
use infer_ir::{DataflowGraph, GroupedIntFormat, KvCacheEncoding, TensorOp};
use std::collections::{BTreeMap, BTreeSet};

/// Probe head count for detecting whether the loaded attention backend supports stacked lanes.
const STACKS_PROBE_HEADS: usize = 4;
/// Probe KV head count for detecting whether the loaded attention backend supports stacked lanes.
const STACKS_PROBE_KV_HEADS: usize = 1;
/// Probe head dimension for detecting stacked lane support.
const STACKS_PROBE_DIM: usize = STACKED_MMA_HEAD_DIMS[0];
/// Probe page-block multiple for detecting stacked lane support.
const STACKS_PROBE_BLOCK: usize = 32;
/// Length of an `[rows, columns, hidden, outputs]` library MLP extent tuple.
pub(super) const LIBRARY_MLP_RANK: usize = 4;
/// Length of a `[outputs, columns]` weight matrix shape.
const MATRIX_RANK: usize = 2;
/// Logical values packed into each stored NVFP4 byte.
const FP4_VALUES_PER_BYTE: usize = 2;
/// State bindings carried by a sparse attention node (`[kv_cache, index_state]`).
const SPARSE_STATE_BINDINGS: usize = 2;
/// Number of KV scale factors `[key_scale, value_scale]`.
const KV_SCALE_COUNT: usize = 2;

/// Immutable kernel capability flags of the loaded CUDA kernel bundle.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent hardware/kernel capability flags queried once from immutable load state"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::resident) struct KernelSupport {
    pub fp8_row_norm: bool,
    pub dense_segments: bool,
    pub packed_moe: bool,
    pub raw_expert_tiles: bool,
    pub scatter_norm: bool,
    pub residual_projection: bool,
    pub conv_verify_staged: bool,
    pub delta_verify_staged: bool,
    pub stacks_lanes: bool,
}

impl KernelSupport {
    /// Query capability flags from loaded [`ProgramWeights`].
    #[must_use]
    pub(in crate::resident) fn from_weights(weights: &ProgramWeights) -> Self {
        let probe = DecodePlan {
            heads: STACKS_PROBE_HEADS,
            kv_heads: STACKS_PROBE_KV_HEADS,
            dim: STACKS_PROBE_DIM,
            window: 0,
            block: STACKS_PROBE_BLOCK,
        };
        let kernels = &weights.kernels;
        Self {
            fp8_row_norm: kernels.norm.supports_fp8_row(),
            dense_segments: kernels.projection.supports_dense_segments(),
            packed_moe: kernels.moe.supports_packed_moe(),
            raw_expert_tiles: kernels.moe.supports_raw_expert_tiles(),
            scatter_norm: kernels.stream_residual.supports_scatter_norm(),
            residual_projection: kernels.projection.supports_residual_projection(),
            conv_verify_staged: kernels.recurrent.supports_conv_verify_staged(),
            delta_verify_staged: kernels.recurrent_pool.supports_delta_verify_staged(),
            stacks_lanes: kernels.attention.stacks_lanes(
                &probe,
                1,
                false,
                KvCacheEncoding::Fp8E4m3,
            ),
        }
    }
}

/// Pure metadata for one loaded linear projection weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::resident) struct ProjectionFact {
    pub format: Format,
    pub shape: [usize; MATRIX_RANK],
    pub activation: Option<ActivationQuantization>,
    pub fp8_input: bool,
    pub has_compact_fp8_scale: bool,
    pub grouped_int_format: Option<GroupedIntFormat>,
}

impl ProjectionFact {
    /// Whether this projection carries NVFP4 weights.
    #[must_use]
    pub(in crate::resident) const fn is_nvfp4(self) -> bool {
        matches!(self.format, Format::Fp4)
    }

    /// Quantized-activation CSE contract matching `QuantPairPlan::new`.
    #[must_use]
    pub(in crate::resident) fn quant_kind(self) -> Option<QuantKind> {
        match (self.format, self.activation) {
            (Format::Fp4, Some(ActivationQuantization::Fp4(scale)))
                if scale.is_finite() && scale > 0.0 =>
            {
                Some(QuantKind::Fp4(scale.to_bits()))
            }
            (Format::Fp8, Some(ActivationQuantization::Fp8Token)) => Some(QuantKind::Fp8Token),
            (Format::Fp8Block, Some(ActivationQuantization::Fp8Token)) => Some(QuantKind::Fp8Block),
            _ => None,
        }
    }

    /// Logical input column count (`shape[1] * 2` for nibble-packed NVFP4, `shape[1]` otherwise).
    #[must_use]
    pub(in crate::resident) const fn logical_columns(self) -> usize {
        let mult = if matches!(self.format, Format::Fp4) {
            FP4_VALUES_PER_BYTE
        } else {
            1
        };
        self.shape[1].saturating_mul(mult)
    }

    /// Audit/tuning label matching `ProjectionWeight::tuning_format`.
    #[must_use]
    pub(in crate::resident) const fn format_label(self) -> &'static str {
        match self.format {
            Format::Dense => "bf16",
            Format::Fp8 => "fp8-channel",
            Format::Fp8Block => "fp8-block",
            Format::Fp4 => "nvfp4",
            Format::GroupedInt => match self.grouped_int_format {
                Some(format) => format.label(),
                None => "grouped-int",
            },
        }
    }

    /// Numeric profile declared by catalog cells for this projection format.
    #[must_use]
    pub(in crate::resident) const fn numeric_profile(self) -> NumericProfile {
        match self.format {
            Format::Dense => NumericProfile::BF16,
            Format::Fp8Block => NumericProfile::FP8_BLOCK_128,
            Format::Fp8 => NumericProfile::FP8_CHANNEL,
            Format::Fp4 => NumericProfile::NVFP4,
            Format::GroupedInt => NumericProfile::GROUPED_INT,
        }
    }
}

/// Storage encoding family of a routed expert bank relevant to `MoE` fused-run eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum ExpertBankKind {
    Nvfp4,
    RawGroupedInt(GroupedIntFormat),
    Other,
}

/// Storage encoding of a routed expert bank for dispatch auditing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum ExpertAuditStorage {
    Dense,
    Fp8Channel,
    Fp8Block,
    OtherProjection(&'static str),
    Nvfp4,
    Mxfp8,
    Q8_0,
    GroupedInt,
}

/// Pure metadata for one loaded routed expert bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) struct ExpertBankFact {
    pub kind: ExpertBankKind,
    pub audit_storage: ExpertAuditStorage,
    pub experts: usize,
    pub quantized_inputs: bool,
    pub batched_dispatch: bool,
}

/// Immutable model and device facts known at model load time.
#[derive(Clone, Debug)]
pub(in crate::resident) struct ModelFacts {
    pub constants: BTreeSet<TensorId>,
    pub projections: BTreeMap<TensorId, ProjectionFact>,
    pub embeddings: BTreeSet<TensorId>,
    pub expert_banks: BTreeMap<TensorId, ExpertBankFact>,
    pub rope_frequencies: BTreeSet<OpId>,
    pub kv_scales: BTreeMap<TensorId, [f32; KV_SCALE_COUNT]>,
    pub activation_dtype: ActivationDtype,
    pub attention_profile: AttentionProfile,
    pub bf16_attention_profile: bool,
    pub kv_encoding: KvCacheEncoding,
    pub has_fusion: bool,
    pub fusion_shape: Option<[usize; MATRIX_RANK]>,
    pub fusion_tiling: Option<LinearTiling>,
    pub architecture: String,
    pub cell_target: Option<CellTarget>,
    pub block_fp8_lt: bool,
    pub kernels: KernelSupport,
}

impl ModelFacts {
    /// Extract pure load-time facts from [`ProgramWeights`] and [`DeviceProfile`].
    #[must_use]
    pub(in crate::resident) fn from_weights(
        weights: &ProgramWeights,
        profile: &DeviceProfile,
    ) -> Self {
        Self::from_weights_and_arch(weights, &profile.architecture)
    }

    /// Extract pure load-time facts from [`ProgramWeights`] and a target GPU architecture name.
    #[must_use]
    pub(in crate::resident) fn from_weights_and_arch(
        weights: &ProgramWeights,
        architecture: &str,
    ) -> Self {
        let projections = weights
            .projections
            .iter()
            .map(|(&id, weight)| {
                let fact = projection_fact(weight, weights, id);
                (id, fact)
            })
            .collect();
        let expert_banks = weights
            .expert_banks
            .iter()
            .map(|(&id, bank)| {
                let kind = match &bank.projection {
                    ExpertStorage::Nvfp4 { .. } => ExpertBankKind::Nvfp4,
                    ExpertStorage::Q8_0 { .. } => {
                        ExpertBankKind::RawGroupedInt(GroupedIntFormat::Q8_0)
                    }
                    ExpertStorage::GroupedInt { format, .. } => {
                        ExpertBankKind::RawGroupedInt(*format)
                    }
                    ExpertStorage::Mxfp8 { .. } | ExpertStorage::Projection(_) => {
                        ExpertBankKind::Other
                    }
                };
                let audit_storage = match &bank.projection {
                    ExpertStorage::Projection(ProjectionWeight::Dense(_)) => {
                        ExpertAuditStorage::Dense
                    }
                    ExpertStorage::Projection(ProjectionWeight::Fp8(..)) => {
                        ExpertAuditStorage::Fp8Channel
                    }
                    ExpertStorage::Projection(ProjectionWeight::Fp8Block(..)) => {
                        ExpertAuditStorage::Fp8Block
                    }
                    ExpertStorage::Projection(other) => {
                        ExpertAuditStorage::OtherProjection(other.tuning_format().0)
                    }
                    ExpertStorage::Nvfp4 { .. } => ExpertAuditStorage::Nvfp4,
                    ExpertStorage::Mxfp8 { .. } => ExpertAuditStorage::Mxfp8,
                    ExpertStorage::Q8_0 { .. } => ExpertAuditStorage::Q8_0,
                    ExpertStorage::GroupedInt { .. } => ExpertAuditStorage::GroupedInt,
                };
                let batched_dispatch = matches!(
                    audit_storage,
                    ExpertAuditStorage::Dense
                        | ExpertAuditStorage::Fp8Channel
                        | ExpertAuditStorage::Fp8Block
                        | ExpertAuditStorage::Nvfp4
                        | ExpertAuditStorage::Mxfp8
                        | ExpertAuditStorage::Q8_0
                        | ExpertAuditStorage::GroupedInt
                );
                (
                    id,
                    ExpertBankFact {
                        kind,
                        audit_storage,
                        experts: bank.experts,
                        quantized_inputs: bank.quantized_inputs,
                        batched_dispatch,
                    },
                )
            })
            .collect();
        let (fusion_shape, fusion_tiling) =
            weights.fusion.as_ref().map_or((None, None), |fusion| {
                (
                    batched_shape(&fusion.projection),
                    fusion.projection.dense().map(|_| fusion.tiling),
                )
            });
        Self {
            constants: weights.constants.keys().copied().collect(),
            projections,
            embeddings: weights.embeddings.keys().copied().collect(),
            expert_banks,
            rope_frequencies: weights.rope_frequencies.keys().copied().collect(),
            kv_scales: weights.kv_scales.clone(),
            activation_dtype: weights.activation_dtype,
            attention_profile: weights.attention_profile,
            bf16_attention_profile: weights.attention_profile.is_bf16(),
            kv_encoding: weights.kv_element.encoding(),
            has_fusion: weights.fusion.is_some(),
            fusion_shape,
            fusion_tiling,
            architecture: architecture.to_owned(),
            cell_target: Arch::from_sm_name(architecture)
                .map(|arch| CellTarget::cuda_architecture(arch.capability())),
            block_fp8_lt: false,
            kernels: KernelSupport::from_weights(weights),
        }
    }

    /// Whether `id` is a loaded model constant.
    #[must_use]
    pub(in crate::resident) fn is_constant(&self, id: TensorId) -> bool {
        self.constants.contains(&id)
    }

    /// Whether any projection uses routed expert banks.
    #[must_use]
    pub(in crate::resident) const fn has_experts(&self) -> bool {
        !self.expert_banks.is_empty()
    }
}

fn projection_fact(
    weight: &ProjectionWeight,
    weights: &ProgramWeights,
    id: TensorId,
) -> ProjectionFact {
    let shape = weight.shape();
    let grouped_int_format = match weight {
        ProjectionWeight::GroupedInt { format, .. } => Some(*format),
        _ => None,
    };
    ProjectionFact {
        format: Format::of(weight),
        shape,
        activation: weights.activation_quantization(id),
        fp8_input: weights.fp8_inputs.contains(&id),
        has_compact_fp8_scale: matches!(weight, ProjectionWeight::Fp8Block(_, _, Some(_))),
        grouped_int_format,
    }
}

/// Static backing topology of one state tensor prepared before capture.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent per-state backing flags populated from static pool topology"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::resident) struct StateBacking {
    pub lane_attention: LaneAttentionState,
    pub has_fp8_state: bool,
    pub has_pooled_root: bool,
    pub has_checkpoint: bool,
    pub has_shared_sparse_index: bool,
    pub conv_history_tensors: usize,
}

/// Load-time prepared prefill attention facts for one `(output_tensor, lanes)` pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::resident) struct PrefillAttentionPrepared {
    pub selected: Option<AttentionChoice>,
    pub quantized: bool,
    pub fits_f32: bool,
    pub fits_bf16_mma: bool,
}

/// Load-time prepared recurrent prefill facts for one prompt chunk width.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::resident) struct RecurrentPrefillPrepared {
    pub lanes: usize,
    pub has_scratch: bool,
    pub prefers_wy: bool,
    pub wy_blocks: BTreeMap<TensorId, usize>,
}

/// Pre-capture slot-verify recurrent staging, ring, and parameter availability.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::resident) struct SlotVerifyRecurrentPrepared {
    pub has_replay_rings: bool,
    pub staged_conv_nodes: BTreeSet<usize>,
    pub staged_delta_nodes: BTreeSet<usize>,
    pub delta_parameters: BTreeSet<OpId>,
    pub delta_value_blocks: BTreeMap<OpId, usize>,
}

/// Thread-local reference-comparison diagnostic overrides active only in `#[cfg(test)]`.
#[cfg(test)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Snapshots independent test-only diagnostic override flags"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) struct CaptureTestOverrides {
    pub precise_dense: bool,
    pub separate_norm_fp4: bool,
    pub separate_norm_maximum: bool,
    pub dense_reference: bool,
    pub fusion_batch_disabled: bool,
    pub conv_verify_disabled: bool,
    pub recurrent_pinned: Pinned,
}

#[cfg(test)]
impl Default for CaptureTestOverrides {
    fn default() -> Self {
        Self {
            precise_dense: false,
            separate_norm_fp4: false,
            separate_norm_maximum: false,
            dense_reference: false,
            fusion_batch_disabled: false,
            conv_verify_disabled: false,
            recurrent_pinned: Pinned::No,
        }
    }
}

#[cfg(test)]
impl CaptureTestOverrides {
    /// Snapshot the current test thread's diagnostic toggles (slot-verify callers populate
    /// `conv_verify_disabled` separately so `lowered` stays below `slot_batch` in the DAG).
    #[must_use]
    pub(in crate::resident) fn current() -> Self {
        Self {
            precise_dense: small_gemm::precise_dense_enabled(),
            separate_norm_fp4: norm_fp4::separate(),
            separate_norm_maximum: norm_maximum::separate(),
            dense_reference: prefill_projection::dense_reference_enabled(),
            fusion_batch_disabled: fusion_batch::DISABLED.get(),
            conv_verify_disabled: false,
            recurrent_pinned: recurrent_prefill::pinned_override(),
        }
    }
}

/// Immutable load/prep workspace results needed to lower any capture mode of a graph.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent prepared workspace capability flags collected once before capture"
)]
#[derive(Clone, Debug, Default)]
pub(in crate::resident) struct PreparedFacts {
    pub fp4_buffers: BTreeSet<(usize, usize)>,
    pub fp8_buffers: BTreeSet<(usize, usize, usize)>,
    pub native_fp4_mma: bool,
    pub expert_scratch_elements: usize,
    pub vendor_fp8_block_shapes: BTreeSet<ProjectionShape>,
    pub vendor_fp8_block_bf16_shapes: BTreeSet<ProjectionShape>,
    /// The weights and row counts whose BF16 product a Hopper tile kernel computes. A node runs it
    /// only when it also reads BF16 rows.
    pub fp8_block_tiles: BTreeSet<(TensorId, usize)>,
    pub library_fp4_mlp_shapes: BTreeSet<[usize; LIBRARY_MLP_RANK]>,
    pub pool_vendor_enabled: bool,
    pub delegated_vendor_enabled: bool,
    /// Whether `batch::fusion::vendor(builder)` resolves to an enabled cuBLASLt support.
    pub draft_fusion_vendor_enabled: bool,
    pub attention_prepared: BTreeMap<(usize, usize), AttentionPrepared>,
    pub lanes_attention_geometries: BTreeSet<(usize, usize, usize)>,
    pub has_table_root: bool,
    pub states: BTreeMap<TensorId, StateBacking>,
    pub prefill_attention: BTreeMap<(TensorId, usize), PrefillAttentionPrepared>,
    pub recurrent_prefill: RecurrentPrefillPrepared,
    pub slot_verify_recurrent: SlotVerifyRecurrentPrepared,
    pub has_draft_fusion_workspace: bool,
    #[cfg(test)]
    pub test_overrides: CaptureTestOverrides,
}

impl PreparedFacts {
    /// Collect immutable load/prep facts from an [`nvfp4_gemm::Workspace`] and
    /// [`attention_decode::Workspace`] for a graph at `lanes` rows.
    #[must_use]
    pub(in crate::resident) fn from_workspaces(
        graph: &DataflowGraph,
        model: &ModelFacts,
        nvfp4: &nvfp4_gemm::Workspace,
        attention: &attention_decode::Workspace,
        lanes: usize,
    ) -> Self {
        let mut vendor_fp8_block_shapes = BTreeSet::new();
        let mut vendor_fp8_block_bf16_shapes = BTreeSet::new();
        let mut fp8_block_tiles = BTreeSet::new();
        let wide = ActivationArena::wide_projections(graph);
        for (&weight, fact) in &model.projections {
            if fact.format == Format::Fp8Block && fact.has_compact_fp8_scale {
                let shape = [lanes, fact.shape[0], fact.shape[1]];
                if nvfp4.uses_vendor_fp8_block_shape(true, shape) {
                    vendor_fp8_block_shapes.insert(shape);
                }
                if nvfp4.uses_vendor_fp8_block_bf16_shape(true, shape) {
                    vendor_fp8_block_bf16_shapes.insert(shape);
                }
                if !wide.contains(&weight) && nvfp4.uses_fp8_block_tile(shape) {
                    fp8_block_tiles.insert((weight, lanes));
                }
            }
        }
        let library_fp4_mlp_shapes = collect_library_mlp_shapes(graph, model, nvfp4, lanes);
        let attention_prepared = attention.prepared_geometries();
        Self {
            fp4_buffers: nvfp4.fp4_buffer_keys().collect(),
            fp8_buffers: nvfp4.fp8_buffer_keys().collect(),
            native_fp4_mma: nvfp4.native_fp4_mma(),
            expert_scratch_elements: nvfp4.expert_scratch_elements(),
            vendor_fp8_block_shapes,
            vendor_fp8_block_bf16_shapes,
            fp8_block_tiles,
            library_fp4_mlp_shapes,
            attention_prepared,
            #[cfg(test)]
            test_overrides: CaptureTestOverrides::current(),
            ..Self::default()
        }
    }

    /// Load-time decode audit facts derived from graph geometry and multiprocessor count alone.
    #[must_use]
    pub(in crate::resident) fn for_audit_decode(
        graph: &DataflowGraph,
        multiprocessors: usize,
    ) -> Self {
        let mut attention_prepared = BTreeMap::new();
        for attention in DenseAttention::all(graph) {
            if attention.query_heads == 0 || attention.head_dim == 0 {
                continue;
            }
            if partitions(attention.query_heads, attention.window, multiprocessors) > 1 {
                attention_prepared.insert(
                    (attention.query_heads, attention.head_dim),
                    AttentionPrepared {
                        split: true,
                        grouped_verify: false,
                    },
                );
            }
        }
        Self {
            attention_prepared,
            ..Self::default()
        }
    }

    /// Load-time prefill audit facts derived from weights, architecture, prompt width, and
    /// optional live device tuning memos (read-only; never runs new searches).
    #[must_use]
    pub(in crate::resident) fn for_audit_prompt(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        architecture: &str,
        width: usize,
        device: Option<&CudaDevice>,
        target: Option<&CellTarget>,
    ) -> Self {
        let prefill_attention =
            collect_audit_prefill_attention(graph, weights, architecture, width, device, target);
        let opted_in = weights.chunked_recurrent;
        let legacy_shapes = delta_chunk_enabled(weights, opted_in);
        let mut wy_blocks = BTreeMap::new();
        for node in &graph.nodes {
            if delta_chunk_ordered(node, weights, width) {
                wy_blocks.insert(node.outputs[0], ORDERED_BLOCK);
            } else if opted_in
                && let TensorOp::Delta {
                    key_dim, value_dim, ..
                } = node.op
                && key_dim == value_dim
                && node
                    .inputs
                    .get(..GDN_PROJECTED_INPUTS)
                    .is_some_and(|inputs| {
                        inputs.iter().all(|id| !weights.constants.contains_key(id))
                    })
            {
                wy_blocks.insert(node.outputs[0], ORDERED_BLOCK);
            }
        }
        let has_scratch = legacy_shapes || !wy_blocks.is_empty();
        let prefers_wy = opted_in || !legacy_shapes;
        Self {
            prefill_attention,
            recurrent_prefill: RecurrentPrefillPrepared {
                lanes: width,
                has_scratch,
                prefers_wy,
                wy_blocks,
            },
            ..Self::default()
        }
    }

    /// Attach lane-batched attention workspace geometries and table-root presence.
    pub(in crate::resident) fn populate_lanes_attention(
        &mut self,
        has_table_root: bool,
        workspace: Option<&attention_lanes::Workspace>,
    ) {
        self.has_table_root = has_table_root;
        if let Some(workspace) = workspace {
            self.lanes_attention_geometries = workspace.covered_geometries().collect();
        }
    }

    /// Populate state-backing facts for a single-sequence capture (`Flat`, `Prompt`, `VerifyPair`).
    pub(in crate::resident) fn populate_program_states(
        &mut self,
        graph: &DataflowGraph,
        model: &ModelFacts,
        states: &States,
        fp8_states: &NarrowCaches,
        checkpointed: &BTreeSet<TensorId>,
    ) {
        for spec in &graph.tensors {
            let id = spec.id;
            let has_fp8_state = fp8_states.contains_key(&id);
            let conv_history_tensors = states.get(&id).map_or(0, Vec::len);
            let has_pooled_root = states.contains_key(&id);
            let has_checkpoint = checkpointed.contains(&id);
            let scaled = model.kv_scales.contains_key(&id);
            let shared_paged = fp8_states
                .get(&id)
                .zip(model.kv_scales.get(&id).copied())
                .map(|(kv, scales)| kv.cache(scales).buffers.encoding());
            let all_pooled = fp8_states.get(&id).is_some_and(|kv| kv.pooled().is_some());
            if has_fp8_state || has_pooled_root || has_checkpoint || scaled {
                self.states.insert(
                    id,
                    StateBacking {
                        lane_attention: LaneAttentionState {
                            scaled,
                            shared_paged,
                            all_pooled,
                            pooled_root: has_pooled_root,
                        },
                        has_fp8_state,
                        has_pooled_root,
                        has_checkpoint,
                        has_shared_sparse_index: false,
                        conv_history_tensors,
                    },
                );
            }
        }
    }

    /// Populate state-backing facts for a pooled slot capture (`Slots`, `SlotVerify`).
    pub(in crate::resident) fn populate_pool_states(
        &mut self,
        graph: &DataflowGraph,
        model: &ModelFacts,
        roots: &States,
        lane_states: &[States],
        lane_fp8: &[NarrowCaches],
    ) {
        for node in &graph.nodes {
            for &id in &node.states {
                let scaled = model.kv_scales.contains_key(&id);
                let shared_paged = model
                    .kv_scales
                    .get(&id)
                    .copied()
                    .and_then(|scales| shared_paged_encoding(id, scales, lane_fp8));
                let all_pooled = scaled
                    && lane_fp8
                        .iter()
                        .all(|cache| cache.get(&id).is_some_and(|kv| kv.pooled().is_some()));
                let pooled_root = roots.contains_key(&id);
                let entry = self.states.entry(id).or_default();
                entry.lane_attention = LaneAttentionState {
                    scaled,
                    shared_paged,
                    all_pooled,
                    pooled_root,
                };
                entry.has_pooled_root = pooled_root;
                entry.has_fp8_state = lane_fp8.first().is_some_and(|c| c.contains_key(&id));
            }
            if let Some(AttentionKind::Sparse(sparse)) = AttentionKind::of(node)
                && node.states.len() == SPARSE_STATE_BINDINGS
                && let (Some(kv_id), Some(sparse_id)) = (sparse.state, sparse.index_state)
            {
                let shared =
                    has_shared_sparse_index(kv_id, sparse_id, lane_states, lane_fp8, roots);
                self.states
                    .entry(sparse_id)
                    .or_default()
                    .has_shared_sparse_index = shared;
            }
        }
    }

    /// Populate prompt prefill attention facts for every dense attention node at `lanes` rows.
    pub(in crate::resident) fn populate_prefill_attention(
        &mut self,
        graph: &DataflowGraph,
        model: &ModelFacts,
        attention: &attention_decode::Workspace,
        states: &States,
        fp8_states: &NarrowCaches,
        (lanes, capacity): (usize, usize),
    ) {
        for node in &graph.nodes {
            let Some(dense) = DenseAttention::of(node) else {
                continue;
            };
            let Some(state_id) = dense.state else {
                continue;
            };
            let output_id = node.outputs[0];
            let Some((encoding, scales, cache_rows)) =
                resolve_cache_shape(state_id, dense, model, states, fp8_states)
            else {
                continue;
            };
            let quantized = matches!(encoding, KvCacheEncoding::Fp8E4m3 | KvCacheEncoding::NvFp4);
            let selected = attention.selected_prefill(output_id, lanes);
            let geometry = (
                dense.query_heads,
                dense.kv_heads,
                dense.head_dim,
                lanes,
                capacity,
            );
            let window = i32::try_from(dense.window.unwrap_or(0)).unwrap_or(i32::MAX);
            let fits_f32 = match selected {
                Some(AttentionChoice::Mma { .. } | AttentionChoice::MmaF16) => attention
                    .prefill_mma_ref(output_id, lanes)
                    .is_some_and(|(mma, _)| {
                        mma.accepts_shape(encoding, scales, cache_rows, geometry, window)
                    }),
                Some(choice) if choice.uses_oxide() => attention
                    .prefill_oxide(output_id, lanes)
                    .is_some_and(|oxide| {
                        oxide.accepts_shape(encoding, scales, cache_rows, geometry)
                    }),
                _ => true,
            };
            let fits_bf16_mma =
                attention
                    .prefill_mma_ref(output_id, lanes)
                    .is_some_and(|(mma, _)| {
                        mma.accepts_bf16_shape(encoding, scales, cache_rows, geometry, window)
                    });
            self.prefill_attention.insert(
                (output_id, lanes),
                PrefillAttentionPrepared {
                    selected,
                    quantized,
                    fits_f32,
                    fits_bf16_mma,
                },
            );
        }
    }

    /// Populate recurrent prefill facts from an immutable [`recurrent_prefill::Workspace`].
    pub(in crate::resident) fn populate_recurrent_prefill(
        &mut self,
        workspace: &recurrent_prefill::Workspace,
        lanes: usize,
    ) {
        self.recurrent_prefill = RecurrentPrefillPrepared {
            lanes,
            has_scratch: workspace.has_scratch(),
            prefers_wy: workspace.prefers_wy(),
            wy_blocks: workspace.wy_blocks().clone(),
        };
    }

    /// Whether `nvfp4_gemm::Workspace::uses_vendor_fp8_block_shape` accepted `shape`.
    #[must_use]
    pub(in crate::resident) fn uses_vendor_fp8_block(&self, shape: ProjectionShape) -> bool {
        self.vendor_fp8_block_shapes.contains(&shape)
    }

    /// Whether either F32 or BF16 cuBLASLt block-FP8 is prepared for `shape`.
    #[must_use]
    pub(in crate::resident) fn uses_vendor_fp8_block_any(&self, shape: ProjectionShape) -> bool {
        self.vendor_fp8_block_shapes.contains(&shape)
            || self.vendor_fp8_block_bf16_shapes.contains(&shape)
    }

    /// Whether the library FP4 MLP was prepared for `extents`.
    #[must_use]
    pub(in crate::resident) fn library_mlp_prepared(&self, extents: MlpExtents) -> bool {
        self.library_fp4_mlp_shapes.contains(&[
            extents.rows,
            extents.columns,
            extents.hidden,
            extents.outputs,
        ])
    }

    /// Whether `attention_decode::Workspace` prepared split/verify partials for `(heads, dim)`.
    #[must_use]
    pub(in crate::resident) fn attention_prepared_for(
        &self,
        heads: usize,
        dim: usize,
    ) -> AttentionPrepared {
        self.attention_prepared
            .get(&(heads, dim))
            .copied()
            .unwrap_or_default()
    }

    /// Whether `attention_lanes::Workspace` covers `(heads, kv_heads, dim)`.
    #[must_use]
    pub(in crate::resident) fn lanes_attention_covers(
        &self,
        heads: usize,
        kv_heads: usize,
        dim: usize,
    ) -> bool {
        self.lanes_attention_geometries
            .contains(&(heads, kv_heads, dim))
    }

    /// Active test override for `precise_dense` (always `false` outside tests).
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            clippy::unused_self,
            reason = "Reads self.test_overrides under cfg(test)"
        )
    )]
    pub(in crate::resident) const fn precise_dense(&self) -> bool {
        #[cfg(test)]
        {
            self.test_overrides.precise_dense
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Active test override for `dense_reference` (always `false` outside tests).
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            clippy::unused_self,
            reason = "Reads self.test_overrides under cfg(test)"
        )
    )]
    pub(in crate::resident) const fn dense_reference(&self) -> bool {
        #[cfg(test)]
        {
            self.test_overrides.dense_reference
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Active test override for `fusion_batch::DISABLED` (always `false` outside tests).
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            clippy::unused_self,
            reason = "Reads self.test_overrides under cfg(test)"
        )
    )]
    pub(in crate::resident) const fn fusion_batch_disabled(&self) -> bool {
        #[cfg(test)]
        {
            self.test_overrides.fusion_batch_disabled
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Active test override for `slot_batch::convolution::DISABLED` (always `false` outside tests).
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            clippy::unused_self,
            reason = "Reads self.test_overrides under cfg(test)"
        )
    )]
    pub(in crate::resident) const fn conv_verify_disabled(&self) -> bool {
        #[cfg(test)]
        {
            self.test_overrides.conv_verify_disabled
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Active test override for `recurrent_prefill` pinned mode (`Pinned::No` outside tests).
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            clippy::unused_self,
            reason = "Reads self.test_overrides under cfg(test)"
        )
    )]
    pub(in crate::resident) const fn recurrent_pinned(&self) -> Pinned {
        #[cfg(test)]
        {
            self.test_overrides.recurrent_pinned
        }
        #[cfg(not(test))]
        {
            Pinned::No
        }
    }
}

fn collect_library_mlp_shapes(
    graph: &DataflowGraph,
    model: &ModelFacts,
    nvfp4: &nvfp4_gemm::Workspace,
    lanes: usize,
) -> BTreeSet<[usize; LIBRARY_MLP_RANK]> {
    let mut prepared = BTreeSet::new();
    if lanes == 0 || !model.bf16_attention_profile {
        return prepared;
    }
    let mut sizes = BTreeMap::new();
    for tensor in &graph.tensors {
        if let Ok(elements) = tensor.elements() {
            sizes.insert(tensor.id, elements);
        }
    }
    for node in &graph.nodes {
        let Some(&[input_id, weight_id]) = node.inputs.as_array() else {
            continue;
        };
        let Some(&[output_id]) = node.outputs.as_array() else {
            continue;
        };
        let Some(fact) = model.projections.get(&weight_id) else {
            continue;
        };
        if !fact.is_nvfp4() {
            continue;
        }
        let (Some(&columns), Some(&hidden)) = (sizes.get(&input_id), sizes.get(&output_id)) else {
            continue;
        };
        let extents = MlpExtents {
            rows: lanes,
            columns,
            hidden,
            outputs: columns,
        };
        if nvfp4.library_mlp_prepared(extents) {
            prepared.insert([lanes, columns, hidden, columns]);
        }
    }
    // Also check asymmetric down outputs by matching unique (gate, down) shapes in graph.
    let fp4_shapes: BTreeSet<[usize; MATRIX_RANK]> = model
        .projections
        .values()
        .filter(|fact| fact.is_nvfp4())
        .map(|fact| fact.shape)
        .collect();
    for &[hidden, columns] in &fp4_shapes {
        for &[outputs, down_in] in &fp4_shapes {
            if down_in != hidden {
                continue;
            }
            let extents = MlpExtents {
                rows: lanes,
                columns,
                hidden,
                outputs,
            };
            if nvfp4.library_mlp_prepared(extents) {
                prepared.insert([lanes, columns, hidden, outputs]);
            }
        }
    }
    prepared
}

fn shared_paged_encoding(
    state: TensorId,
    scales: [f32; KV_SCALE_COUNT],
    caches: &[NarrowCaches],
) -> Option<KvCacheEncoding> {
    let (first, rest) = caches.split_first()?;
    let shared = first.get(&state)?;
    if rest.iter().any(|slot| {
        !slot
            .get(&state)
            .is_some_and(|cache| cache.same_memory(shared))
    }) {
        return None;
    }
    Some(shared.cache(scales).buffers.encoding())
}

fn has_shared_sparse_index(
    kv_id: TensorId,
    sparse_id: TensorId,
    states: &[States],
    caches: &[NarrowCaches],
    roots: &States,
) -> bool {
    let Some([_, pool]) = roots.get(&sparse_id).map(Vec::as_slice) else {
        return false;
    };
    let Some(cache) = caches.first().and_then(|slot| slot.get(&kv_id)) else {
        return false;
    };
    caches
        .iter()
        .all(|slot| slot.get(&kv_id).is_some_and(|kv| kv.same_memory(cache)))
        && states.iter().all(|slot| {
            slot.get(&sparse_id)
                .and_then(|state| state.get(1))
                .is_some_and(|keys| keys.same_memory(pool))
        })
}

fn resolve_cache_shape(
    state_id: TensorId,
    dense: DenseAttention,
    model: &ModelFacts,
    states: &States,
    fp8_states: &NarrowCaches,
) -> Option<(KvCacheEncoding, [f32; KV_SCALE_COUNT], Option<usize>)> {
    if let Some(state) = fp8_states.get(&state_id) {
        let scales = model.kv_scales.get(&state_id).copied()?;
        let cache = state.cache(scales);
        return Some((cache.buffers.encoding(), scales, cache.rows()));
    }
    let tensors = states.get(&state_id)?;
    let [keys, _] = tensors.as_slice() else {
        return None;
    };
    let head_elems = dense.kv_heads.checked_mul(dense.head_dim)?.max(1);
    let rows = keys.len() / head_elems;
    let encoding = match keys.profile() {
        RecurrentProfile::Bf16 => KvCacheEncoding::Bf16,
        RecurrentProfile::F32 => KvCacheEncoding::F32,
    };
    Some((encoding, [1.0, 1.0], Some(rows)))
}

/// Whether `op` publishes per-layer n-gram embedding rows (matching `slot_batch::lead::is_embedding`).
#[must_use]
pub(super) const fn is_ple_embedding(op: &TensorOp) -> bool {
    matches!(op, TensorOp::PleEmbed { .. })
}

fn collect_audit_prefill_attention(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    architecture: &str,
    width: usize,
    device: Option<&CudaDevice>,
    target: Option<&CellTarget>,
) -> BTreeMap<(TensorId, usize), PrefillAttentionPrepared> {
    let mut prefill_attention = BTreeMap::new();
    let draft = weights.fusion.is_some();
    let oxide_available = device.is_some_and(|dev| launch_eligibility::takes_oxide(dev, graph));
    let profile = match weights.attention_profile {
        AttentionProfile::Fp16 if !draft => NumericProfile::FP16,
        _ => NumericProfile::BF16,
    };
    let mut memo = BTreeMap::new();
    for node in &graph.nodes {
        let Some(dense) = DenseAttention::of(node) else {
            continue;
        };
        let quantized = dense.state.is_some_and(|id| weights.paged_kv(&id));
        let fp8 = dense.state.is_some_and(|id| weights.fp8_kv(&id));
        let kv = dense.state.map(|id| weights.kv_encoding(&id));
        let mma_eligible =
            launch_eligibility::node_eligible(architecture, node, weights, draft, width);
        let f16_eligible = launch_eligibility::takes_f16(architecture, &dense, weights, width);
        if !(mma_eligible || (fp8 && oxide_available)) {
            continue;
        }
        let shape = dense.shape(width);
        let key = (shape, quantized, mma_eligible, f16_eligible, kv);
        let selected = *memo.entry(key).or_insert_with(|| {
            resolve_audit_prefill_choice(
                (device, target, architecture),
                weights,
                (shape, profile, kv),
                (quantized, mma_eligible, f16_eligible, oxide_available),
            )
        });
        prefill_attention.insert(
            (node.outputs[0], width),
            PrefillAttentionPrepared {
                selected: Some(selected),
                quantized,
                fits_f32: true,
                fits_bf16_mma: matches!(
                    selected,
                    AttentionChoice::Mma { .. } | AttentionChoice::MmaF16
                ),
            },
        );
    }
    prefill_attention
}

fn resolve_audit_prefill_choice(
    (device, target, architecture): (Option<&CudaDevice>, Option<&CellTarget>, &str),
    weights: &ProgramWeights,
    (shape, profile, kv): (AttentionShape, NumericProfile, Option<KvCacheEncoding>),
    (quantized, mma_eligible, f16_eligible, oxide_available): (bool, bool, bool, bool),
) -> AttentionChoice {
    let demote = |choices: &[AttentionChoice]| -> AttentionChoice {
        let Some(target) = target else {
            return choices.first().copied().unwrap_or(AttentionChoice::Simt);
        };
        choices
            .iter()
            .copied()
            .find(|&choice| {
                let candidates = prefill_candidates(Some(choice), profile, kv, shape.dim);
                candidates.first().is_none_or(|cell| cell.runs_on(target))
            })
            .unwrap_or(AttentionChoice::Simt)
    };
    if f16_eligible {
        return demote(&[AttentionChoice::MmaF16, AttentionChoice::Simt]);
    }
    let Some(dev) = device else {
        let variant = Variant::candidates(architecture)
            .first()
            .copied()
            .unwrap_or(Variant::FlashInfer);
        return demote(&[AttentionChoice::Mma { variant }, AttentionChoice::Simt]);
    };
    let tuning = &weights.resident_tuning;
    if !quantized {
        let choice = float_kv::select(
            dev,
            shape,
            kv.unwrap_or(KvCacheEncoding::F32),
            false,
            tuning,
        );
        let stages: Vec<_> = float_kv::stages(choice).collect();
        return demote(&stages);
    }
    let exact_choice = if oxide_available {
        exact::select(dev, shape, false, tuning)
    } else {
        AttentionChoice::Simt
    };
    let shared_choice = if oxide_available {
        shared::select(dev, shape, false, tuning, exact_choice)
    } else {
        exact_choice
    };
    let vector_choice = vector::select(dev, shape, false, tuning, shared_choice);
    let combined_choice = vector_combined::select(dev, shape, tuning, vector_choice);
    let top = if mma_eligible {
        mma::select(dev, shape, false, tuning, combined_choice)
    } else {
        combined_choice
    };
    demote(&[
        top,
        combined_choice,
        vector_choice,
        shared_choice,
        exact_choice,
        AttentionChoice::Simt,
    ])
}
