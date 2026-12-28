//! What a load binds for one program: device weights, the choices settled with them, and the
//! numeric profile every graph of the program records under.
pub mod activation;
pub mod exact_lm_head;
pub mod experts;
pub mod format;
pub mod projection;

use super::{ActivationDtype, narrow_kv};
use crate::RecurrentProfile;
use crate::constants::PREFILL_LANES;
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::runtime::{Allocation, DType, bf16};
use crate::tuning::resident_gemm::ResidentTuningSession;
use crate::{mlp::ProjectionWeight, strategy::LinearTiling};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{Kernels, Owner};
use infer_ir::{DeviceTimingMode, KvCacheEncoding};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use exact_lm_head::ExactLmHeadIndex;
use experts::ExpertBank;

pub struct FusionWeights {
    pub projection: ProjectionWeight,
    /// Tile for the fusion projection, selected like every other projection weight.
    pub tiling: LinearTiling,
    /// Embedding then hidden normalization weights, `[2, hidden]` row-major.
    pub norms: Allocation<f32>,
    pub epsilon: f32,
    pub offset: f32,
}

impl FusionWeights {
    pub(super) fn validate(&self, hidden: usize) -> Result<()> {
        self.projection.validate(hidden, 2 * hidden)?;
        if Some(self.norms.len()) != hidden.checked_mul(2)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || !self.offset.is_finite()
        {
            return Err(Error::invalid("MTP fusion dimensions or normalization"));
        }
        Ok(())
    }
}

/// How a prompt replay serves a prefix snapshot that ends inside its chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptBoundary {
    /// The executor ends one replay at the boundary and starts another after it.
    SplitsReplay,
    /// Prompt graphs store the recurrent state at the boundary while they pass it.
    InsideGraph,
}

pub struct ProgramWeights {
    /// This device's kernels, selected once at load.
    pub kernels: Arc<Kernels>,
    /// Measure uncovered resident GEMM geometries before graph capture.
    pub autotune: bool,
    /// One finite new-shape tuning allowance for this loaded model, shared with its draft.
    pub resident_tuning: Arc<ResidentTuningSession>,
    pub batch_width: usize,
    /// Widest captured prompt graph.
    pub prefill_width: usize,
    /// Second, narrower prompt graph captured alongside [`Self::prefill_width`]; zero when the
    /// program captures one prompt graph. A prompt chunk costs one fixed-width replay, so a
    /// 51-token prompt wants the narrow graph while a 511-token prompt wants the wide one.
    pub narrow_prefill_width: usize,
    pub kv_scales: BTreeMap<TensorId, [f32; 2]>,
    /// What every state with [`Self::kv_scales`] stores.
    pub kv_element: narrow_kv::NarrowElement,
    pub tiling: BTreeMap<TensorId, LinearTiling>,
    pub fusion: Option<FusionWeights>,
    /// Target prefill attention numerical profile, resolved once at load. The draft proposal
    /// program keeps its existing BF16 behavior regardless of this selection.
    pub attention_profile: crate::AttentionProfile,
    /// Storage of this program's gated-delta states, resolved once at load.
    pub recurrent_profile: RecurrentProfile,
    pub prompt_boundary: PromptBoundary,
    /// Element dtype of non-logits activation arena slots, resolved once at load.
    pub activation_dtype: ActivationDtype,
    pub projections: BTreeMap<TensorId, ProjectionWeight>,
    /// Weight encoding formats for host-only budget/planning tests without device allocations.
    #[cfg(test)]
    pub test_formats: BTreeMap<TensorId, format::Format>,
    pub input_scales: BTreeMap<TensorId, f32>,
    /// NVFP4 projections the load re-encoded from floating point. Their graph keeps BF16
    /// activations; a checkpoint's own NVFP4 projections keep the fused F32 paths.
    pub reencoded_fp4: BTreeSet<TensorId>,
    pub fp8_inputs: BTreeSet<TensorId>,
    /// Capture the chunked gated-delta prompt kernel rather than the per-token one.
    pub chunked_recurrent: bool,
    pub expert_banks: BTreeMap<TensorId, ExpertBank>,
    pub constants: BTreeMap<TensorId, Allocation<f32>>,
    pub embeddings: BTreeMap<TensorId, Allocation<bf16>>,
    /// Per-step host-staged Engram/PLE embedding rows `[ple_staging_rows(prefill_width), ple_width]`.
    pub ple_staging: Option<Allocation<f32>>,
    /// Optional INT8 index over a large BF16 `lm_head` for exact Cauchy-Schwarz greedy readout
    /// and fused block-draft top-k candidate selection.
    pub exact_lm_head: Option<Arc<ExactLmHeadIndex>>,
    pub rope_axes: BTreeMap<infer_core::OpId, Allocation<i32>>,
    pub rope_frequencies: BTreeMap<infer_core::OpId, Allocation<f32>>,
    /// Whether the model's `RoPE` carries three-axis (`t`, `h`, `w`) positions.
    pub mrope: bool,
    /// Per-node CUDA event timing mode configured by the executor (`DeviceTimingMode::Node`).
    pub device_timing: DeviceTimingMode,
    /// JSONL file receiving in-graph event timing, when the load asked for one.
    pub graph_profile: Option<PathBuf>,
    /// Event placement for in-graph timing.
    pub graph_scope: GraphProfileScope,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActivationQuantization {
    Fp4(f32),
    Fp8Token,
}
impl ProgramWeights {
    /// Whether `state` is an FP8 cache, the only layout the MMA, SIMT and pooled-page attention
    /// kernels read.
    #[must_use]
    pub fn fp8_kv(&self, state: &TensorId) -> bool {
        self.kv_element == narrow_kv::NarrowElement::Fp8 && self.kv_scales.contains_key(state)
    }

    /// How `state` stores its keys and values.
    #[must_use]
    pub fn kv_encoding(&self, state: &TensorId) -> KvCacheEncoding {
        if self.kv_scales.contains_key(state) {
            self.kv_element.encoding()
        } else {
            KvCacheEncoding::F32
        }
    }

    /// Whether `state` is a block-quantized paged cache, FP8 or NVFP4: the layouts the pooled
    /// and grouped verification kernels read.
    #[must_use]
    pub fn paged_kv(&self, state: &TensorId) -> bool {
        matches!(
            self.kv_element,
            narrow_kv::NarrowElement::Fp8 | narrow_kv::NarrowElement::NvFp4
        ) && self.kv_scales.contains_key(state)
    }

    /// What a captured graph reads by device pointer. A program or pool holds these, so they outlive
    /// its graphs whatever happens to the model that loaded them; replay never touches them.
    pub(super) fn owners(&self) -> Vec<Owner> {
        fn owner<T: DType>(memory: &Allocation<T>) -> Owner {
            Arc::new(memory.clone())
        }
        let mut owners: Vec<Owner> = Vec::new();
        owners.extend(self.constants.values().map(owner));
        owners.extend(self.embeddings.values().map(owner));
        owners.extend(self.rope_axes.values().map(owner));
        owners.extend(self.rope_frequencies.values().map(owner));
        owners.extend(self.projections.values().map(ProjectionWeight::owner));
        owners.extend(
            self.expert_banks
                .values()
                .map(|bank| bank.projection.owner()),
        );
        if let Some(fusion) = &self.fusion {
            owners.push(owner(&fusion.norms));
            owners.push(fusion.projection.owner());
        }
        owners
    }

    /// Prompt graph widths this program captures, widest first; empty when it captures none.
    ///
    /// A width below `PREFILL_LANES` is not a prompt graph: it is the verification width the
    /// program falls back to.
    #[must_use]
    pub fn prompt_widths(&self) -> Vec<usize> {
        let mut widths = Vec::with_capacity(2);
        for width in [self.prefill_width, self.narrow_prefill_width] {
            if width >= PREFILL_LANES && !widths.contains(&width) {
                widths.push(width);
            }
        }
        widths
    }

    /// Widest captured prompt graph, or zero when the program captures none.
    #[must_use]
    pub fn widest_prompt_width(&self) -> usize {
        self.prompt_widths().into_iter().max().unwrap_or(0)
    }

    /// Total prompt lanes across every captured prompt graph.
    #[must_use]
    pub fn prompt_lane_total(&self) -> usize {
        self.prompt_widths().into_iter().sum()
    }

    pub(super) fn activation_quantization(&self, id: TensorId) -> Option<ActivationQuantization> {
        self.input_scales
            .get(&id)
            .copied()
            .map(ActivationQuantization::Fp4)
            .or_else(|| {
                self.fp8_inputs
                    .contains(&id)
                    .then_some(ActivationQuantization::Fp8Token)
            })
    }
}
