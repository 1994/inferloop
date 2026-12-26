//! Capture-time split-KV planning and reusable scratch, independent of model identity.

use crate::buffers::buffer;
use crate::constants::{F32_BYTES, KV_BLOCK_TOKENS};
use crate::device::device_error as error;
use crate::device::{CudaDevice, DeviceProfile};
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::attention_lowering::Prepared;

use crate::resident::launch_eligibility::{self, takes_oxide};
use crate::tuning::attention::Choice;
use crate::tuning::attention::Shape;
use crate::tuning::attention::decode::{GROUPED_ROWS as GQA_ROWS, grouped_parts, partitions};
use crate::tuning::attention::enabled as attention_enabled;
use crate::tuning::attention::exact::select;
use crate::tuning::attention::mma::select as mma_select;
use crate::tuning::attention::mma_f32::select as mma_f32_select;
use crate::tuning::attention::select as attention_select;
use crate::tuning::attention::shared::select as shared_select;
use crate::tuning::attention::vector::select as vector_select;
use crate::tuning::attention::vector_combined::select as vector_combined_select;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_VERIFY_GROUPED, COMBINED_ATTENTION_ARTIFACT, CUTLASS_FMHA_SM90A_ARTIFACT,
    FLASHINFER_FA3_ARTIFACT, FLASHINFER_HEADER_WORDS, FLASHINFER_PREFILL_ARTIFACT,
    SHARED_ATTENTION_ARTIFACT, SIMT_ATTENTION_ARTIFACT, SPARSE_ATTENTION_FLASHINFER_QSA,
    VECTOR_ATTENTION_ARTIFACT, grouped_verify_geometry,
};
use infer_cuda_kernels::contract::{
    Attention, DecodeBf16Buffers, DecodeBuffers, DecodePlan, Partials as ContractPartials,
    Recording, SparseQsaScratch, SplitDecodePlan, VerifyDecodeBf16Buffers, VerifyDecodeBuffers,
    qsa_partial_rows,
};
use infer_ir::{DataflowGraph, TensorOp};
use std::collections::BTreeMap;
use std::collections::BTreeSet;

#[cfg(test)]
use super::tests::taps;

use super::ladder::Ladder;
use super::pooled;
use crate::launch::attention_mma;
use crate::launch::attention_mma::Support as MmaSupport;
use crate::launch::attention_mma::catalog;
use crate::launch::attention_mma::catalog::Variant;
use crate::launch::attention_mma::f16;
use crate::launch::attention_oxide;
use crate::launch::attention_oxide::Support as OxideSupport;
pub use infer_cuda_kernels::contract::VERIFY_LANES;
pub(super) use infer_cuda_kernels::contract::{STACKED_LANE_ROWS, STACKED_ROWS};
use infer_ir::kernel_catalog::ArtifactSet;

struct Buffers {
    /// KV heads of the grouped kernel's partial layout, or `None` for one partial per query head.
    grouped: Option<usize>,
    parts: usize,
    numerator: Allocation<f32>,
    maxima: Allocation<f32>,
    sums: Allocation<f32>,
    /// Stacked partials of the three-lane verification kernel, when a KV group fits one lane's
    /// rows of the stacked query tile.
    verify: Option<Partials>,
}

/// One lane's grouped split partials.
struct Partials {
    numerator: Allocation<f32>,
    maxima: Allocation<f32>,
    sums: Allocation<f32>,
}

/// Scratch for `FlashInfer` Tensor-Core QSA when `head_dim == 256` on `SM80+`.
struct SparseQsaAlloc {
    q_bf16: Allocation<bf16>,
    indices: Allocation<i32>,
    token_to_req: Allocation<i32>,
    causal_header: Allocation<i32>,
    partial_out: Allocation<f32>,
    partial_lse: Allocation<f32>,
    topk_tokens: usize,
    query_heads: usize,
}

/// Element counts of one [`SparseQsaAlloc`].
struct SparseQsaExtents {
    queries: usize,
    indices: usize,
    partial_heads: usize,
    partials: usize,
}

impl SparseQsaExtents {
    fn new(rows: usize, spec: SparseSpec, multiprocessors: usize) -> Result<Self> {
        let query_heads = spec.qsa_query_heads;
        let topk_tokens = spec.qsa_topk_tokens;
        let head_dim = catalog::HEAD_DIM_256;
        let q_elems = rows
            .checked_mul(query_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| Error::invalid("QSA Q scratch overflow"))?;
        let idx_elems = topk_tokens
            .checked_add(1)
            .and_then(|n| n.checked_mul(rows))
            .ok_or_else(|| Error::invalid("QSA indices scratch overflow"))?;
        let partial_heads = qsa_partial_rows(multiprocessors, rows, spec.qsa_kv_heads)
            .checked_mul(query_heads)
            .ok_or_else(|| Error::invalid("QSA partial LSE scratch overflow"))?;
        let partials = partial_heads
            .checked_mul(head_dim)
            .ok_or_else(|| Error::invalid("QSA partial out scratch overflow"))?;
        Ok(Self {
            queries: q_elems,
            indices: idx_elems,
            partial_heads,
            partials,
        })
    }

    /// Device bytes of the allocation, whose request table holds one word per row, with the causal
    /// launch's header, or `None` on overflow.
    fn bytes(&self, rows: usize) -> Option<usize> {
        let queries = self.queries.checked_mul(size_of::<bf16>())?;
        let words = self
            .indices
            .checked_add(rows)?
            .checked_add(FLASHINFER_HEADER_WORDS)?
            .checked_add(self.partials)?
            .checked_add(self.partial_heads)?;
        words.checked_mul(F32_BYTES)?.checked_add(queries)
    }
}

impl SparseQsaAlloc {
    fn new(device: &CudaDevice, rows: usize, spec: SparseSpec) -> Result<Self> {
        let runtime = device.runtime();
        let multiprocessors = usize::try_from(device.profile()?.multiprocessors)
            .map_err(|_| Error::invalid("CUDA multiprocessor count"))?;
        let extents = SparseQsaExtents::new(rows, spec, multiprocessors)?;
        Ok(Self {
            q_bf16: runtime.zeros(extents.queries)?,
            indices: runtime.zeros(extents.indices)?,
            token_to_req: runtime.zeros(rows)?,
            causal_header: runtime.zeros(FLASHINFER_HEADER_WORDS)?,
            partial_out: runtime.zeros(extents.partials)?,
            partial_lse: runtime.zeros(extents.partial_heads)?,
            topk_tokens: spec.qsa_topk_tokens,
            query_heads: spec.qsa_query_heads,
        })
    }

    fn as_buffers(&self) -> Result<SparseQsaScratch<'_>> {
        Ok(SparseQsaScratch {
            q_bf16: buffer(&self.q_bf16)?,
            indices: buffer(&self.indices)?,
            token_to_req: buffer(&self.token_to_req)?,
            causal_header: buffer(&self.causal_header)?,
            partial_out: buffer(&self.partial_out)?,
            partial_lse: buffer(&self.partial_lse)?,
            topk_tokens: self.topk_tokens,
        })
    }
}

#[derive(Clone, Copy)]
struct SparseSpec {
    top_blocks: usize,
    qsa_query_heads: usize,
    /// Fewest KV heads of a Tensor-Core node, whose launches split the KV most.
    qsa_kv_heads: usize,
    qsa_topk_tokens: usize,
}

/// Scratch for block-pooled sparse indexed attention (`selected_blocks` and `selected_counts`).
struct SparseScratch {
    selected_blocks: Allocation<i32>,
    selected_counts: Allocation<i32>,
    rows: usize,
    top_blocks: usize,
    qsa: Option<SparseQsaAlloc>,
}

impl SparseScratch {
    fn new(device: &CudaDevice, rows: usize, spec: SparseSpec) -> Result<Self> {
        let runtime = device.runtime();
        let total = rows
            .checked_mul(spec.top_blocks)
            .ok_or_else(|| Error::invalid("sparse attention scratch overflow"))?;
        let qsa_enabled = spec.qsa_query_heads > 0
            && SPARSE_ATTENTION_FLASHINFER_QSA.runs_on(&device.cell_target());
        let qsa = if qsa_enabled {
            Some(SparseQsaAlloc::new(device, rows, spec)?)
        } else {
            None
        };
        Ok(Self {
            selected_blocks: runtime.zeros(total)?,
            selected_counts: runtime.zeros(rows)?,
            rows,
            top_blocks: spec.top_blocks,
            qsa,
        })
    }
}

/// Peak sparse attention scratch dimensions across `graph`, or `None` if none exist.
fn max_sparse_spec(graph: &DataflowGraph) -> Option<SparseSpec> {
    let mut top_blocks = 0usize;
    let mut qsa_query_heads = 0usize;
    let mut qsa_kv_heads = usize::MAX;
    let mut qsa_topk_tokens = 0usize;
    for node in &graph.nodes {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            sparse: Some(sparse),
            ..
        } = node.op
        else {
            continue;
        };
        let compress = sparse.compress_ratio.max(1);
        let node_top = sparse.budget / compress;
        top_blocks = top_blocks.max(node_top);
        if head_dim == catalog::HEAD_DIM_256 && node_top > 0 {
            qsa_query_heads = qsa_query_heads.max(query_heads);
            qsa_kv_heads = qsa_kv_heads.min(kv_heads);
            qsa_topk_tokens =
                qsa_topk_tokens.max(node_top.saturating_mul(compress).saturating_add(compress));
        }
    }
    (top_blocks > 0).then_some(SparseSpec {
        top_blocks,
        qsa_query_heads,
        qsa_kv_heads,
        qsa_topk_tokens,
    })
}

/// Device bytes of the sparse attention scratch of `graph` over `rows` concurrent rows, zero
/// without a sparse node. Counts the `FlashInfer` partials whether or not the device runs them.
/// # Errors
/// Reports size overflow.
pub fn sparse_scratch_bytes(
    graph: &DataflowGraph,
    rows: usize,
    profile: &DeviceProfile,
) -> Result<usize> {
    let Some(spec) = max_sparse_spec(graph) else {
        return Ok(0);
    };
    let rows = rows.max(1);
    let selection = spec
        .top_blocks
        .checked_add(1)
        .and_then(|words| words.checked_mul(rows))
        .and_then(|words| words.checked_mul(size_of::<i32>()))
        .ok_or_else(|| Error::invalid("sparse attention scratch overflow"))?;
    if spec.qsa_query_heads == 0 {
        return Ok(selection);
    }
    let multiprocessors = usize::try_from(profile.multiprocessors)
        .map_err(|_| Error::invalid("CUDA multiprocessor count"))?;
    SparseQsaExtents::new(rows, spec, multiprocessors)?
        .bytes(rows)
        .and_then(|bytes| bytes.checked_add(selection))
        .ok_or_else(|| Error::invalid("sparse attention scratch overflow"))
}

pub struct Workspace {
    oxide_available: bool,
    mma: Option<launch_eligibility::Workspace>,
    mma_f16: Option<launch_eligibility::Workspace>,
    pub(in crate::resident) oxide: Option<attention_oxide::Support>,
    pub(in crate::resident) shared: Option<attention_oxide::Support>,
    vector: Option<attention_oxide::Support>,
    combined: Option<attention_oxide::Support>,
    sparse: Option<SparseScratch>,
    #[cfg(test)]
    pub taps: taps::Taps,
    buffers: BTreeMap<(usize, usize), Buffers>,
    pub(super) pooled: Option<pooled::Workspace>,
    prefill: BTreeMap<(TensorId, usize), Ladder>,
    precise_prefill: BTreeMap<(TensorId, usize), Ladder>,
    precise_active: bool,
    /// Prefill modules loaded into their slots, and those that failed and are never retried.
    loaded_artifacts: BTreeSet<&'static str>,
    failed_artifacts: BTreeSet<&'static str>,
}

impl Workspace {
    pub(crate) fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        _capacity: usize,
    ) -> Result<Self> {
        let mut buffers = BTreeMap::new();
        let sms = usize::try_from(device.profile()?.multiprocessors)
            .map_err(|_| Error::invalid("CUDA multiprocessor count"))?;
        for node in &graph.nodes {
            let TensorOp::Attention {
                query_heads,
                kv_heads,
                head_dim,
                window,
                sparse: None,
                ..
            } = node.op
            else {
                continue;
            };
            if query_heads == 0 || head_dim == 0 {
                return Err(Error::invalid("attention dimensions must be positive"));
            }
            let parts = partitions(query_heads, window, sms);
            if parts == 1 || buffers.contains_key(&(query_heads, head_dim)) {
                continue;
            }
            let runtime = device.runtime();
            let zeros = |shape: &[usize]| runtime.zeros::<f32>(shape.iter().product());
            let entry = if let Some(grouped) = grouped_parts(query_heads, kv_heads, sms) {
                let blocks = kv_heads * grouped;
                // Verification partials exist where the grouped verification cell accepts the
                // heads, the same declaration admission prices them from.
                let verify = if ATTENTION_VERIFY_GROUPED
                    .geometry()
                    .accepts(&grouped_verify_geometry(query_heads, kv_heads, head_dim))
                {
                    Some(Partials {
                        numerator: zeros(&[blocks, STACKED_ROWS, head_dim])?,
                        maxima: zeros(&[blocks, STACKED_ROWS])?,
                        sums: zeros(&[blocks, STACKED_ROWS])?,
                    })
                } else {
                    None
                };
                Buffers {
                    grouped: Some(kv_heads),
                    parts: grouped,
                    numerator: zeros(&[blocks, GQA_ROWS, head_dim])?,
                    maxima: zeros(&[blocks, GQA_ROWS])?,
                    sums: zeros(&[blocks, GQA_ROWS])?,
                    verify,
                }
            } else {
                Buffers {
                    grouped: None,
                    verify: None,
                    parts,
                    numerator: zeros(&[query_heads * parts, head_dim])?,
                    maxima: zeros(&[query_heads * parts, 1])?,
                    sums: zeros(&[query_heads * parts, 1])?,
                }
            };
            buffers.insert((query_heads, head_dim), entry);
        }
        let sparse = max_sparse_spec(graph)
            .map(|spec| SparseScratch::new(device, 1, spec))
            .transpose()?;
        Ok(Self {
            #[cfg(test)]
            taps: taps::Taps::default(),
            oxide_available: takes_oxide(device, graph),
            mma: None,
            mma_f16: None,
            oxide: None,
            shared: None,
            vector: None,
            combined: None,
            sparse,
            buffers,
            pooled: None,
            prefill: BTreeMap::new(),
            precise_prefill: BTreeMap::new(),
            precise_active: false,
            loaded_artifacts: BTreeSet::new(),
            failed_artifacts: BTreeSet::new(),
        })
    }

    /// Ensure block-selection scratch covers `rows` concurrent rows for every sparse attention
    /// node in `graph`.
    /// # Errors
    /// Reports CUDA allocation failures or overflow.
    pub(crate) fn prepare_sparse(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        rows: usize,
    ) -> Result<()> {
        let Some(spec) = max_sparse_spec(graph) else {
            return Ok(());
        };
        let rows = rows.max(1);
        let qsa_ok = |s: &SparseScratch| {
            spec.qsa_query_heads == 0
                || s.qsa.as_ref().is_none_or(|q| {
                    q.query_heads >= spec.qsa_query_heads && q.topk_tokens >= spec.qsa_topk_tokens
                })
        };
        if self
            .sparse
            .as_ref()
            .is_some_and(|s| s.rows >= rows && s.top_blocks >= spec.top_blocks && qsa_ok(s))
        {
            return Ok(());
        }
        self.sparse = Some(SparseScratch::new(device, rows, spec)?);
        Ok(())
    }

    /// Borrow sparse attention block-selection and optional `FlashInfer` QSA scratch.
    pub(in crate::resident) fn sparse_scratch(
        &self,
        rows: usize,
        top_blocks: usize,
    ) -> Result<(
        &Allocation<i32>,
        &Allocation<i32>,
        Option<SparseQsaScratch<'_>>,
    )> {
        let scratch = self
            .sparse
            .as_ref()
            .ok_or_else(|| error("missing sparse attention scratch"))?;
        if scratch.rows < rows || scratch.top_blocks < top_blocks {
            return Err(error("sparse attention scratch smaller than capture"));
        }
        let qsa = scratch
            .qsa
            .as_ref()
            .map(SparseQsaAlloc::as_buffers)
            .transpose()?;
        Ok((&scratch.selected_blocks, &scratch.selected_counts, qsa))
    }

    pub(crate) fn prepare_mma(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &super::super::ProgramWeights,
        capacity: usize,
        lanes: usize,
    ) -> Result<()> {
        #[cfg(test)]
        if attention_oxide::disabled() {
            return Ok(());
        }
        self.mma = None;
        self.mma_f16 = None;
        // FA4 gathers whole KV pages, but a private program's arena holds exactly the request's
        // capacity. An unaligned one (a short prompt before the pool exists) keeps the exact
        // attention paths, which bound reads by the arena instead of failing the request.
        if !capacity.is_multiple_of(KV_BLOCK_TOKENS) {
            return Ok(());
        }
        let architecture = device.profile()?.architecture.clone();
        let target = weights.fusion.is_none();
        let any_f16 = target
            && weights.attention_profile.is_fp16()
            && graph.nodes.iter().any(|node| {
                let TensorOp::Attention {
                    query_heads,
                    kv_heads,
                    head_dim,
                    window,
                    sparse: None,
                    ..
                } = node.op
                else {
                    return false;
                };
                node.states.first().is_some_and(|id| weights.fp8_kv(id))
                    && f16::supported(
                        &architecture,
                        query_heads,
                        kv_heads,
                        head_dim,
                        lanes,
                        window.unwrap_or(0),
                    )
            });
        if any_f16 {
            match launch_eligibility::Workspace::new(
                device,
                graph,
                weights,
                capacity,
                lanes,
                attention_mma::Arithmetic::F16,
            )
            .and_then(|workspace| {
                workspace
                    .map(|workspace| {
                        attention_mma::Support::prepare_variant(device, Variant::FlashInfer)?;
                        Ok(workspace)
                    })
                    .transpose()
            }) {
                Ok(Some(workspace)) => self.mma_f16 = Some(workspace),
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(target:"infer::tuning",%error,"FP16 target attention unavailable: canonical fallback");
                }
            }
        }
        if !any_f16 {
            self.mma = launch_eligibility::Workspace::new(
                device,
                graph,
                weights,
                capacity,
                lanes,
                attention_mma::Arithmetic::Bf16,
            )?;
        }
        Ok(())
    }

    pub(crate) fn prepare_prefill(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &super::super::ProgramWeights,
        lanes: usize,
    ) {
        let enabled = attention_enabled();
        #[cfg(test)]
        let enabled = enabled || taps::forced_choice().is_some();
        if !enabled && !self.oxide_available && self.mma.is_none() && self.mma_f16.is_none() {
            self.prefill.retain(|(_, width), _| *width != lanes);
            self.precise_prefill.retain(|(_, width), _| *width != lanes);
            return;
        }
        let architecture = device
            .profile()
            .map(|p| p.architecture.clone())
            .unwrap_or_default();
        let mut choices = BTreeMap::new();
        for node in &graph.nodes {
            let TensorOp::Attention {
                query_heads,
                kv_heads,
                head_dim,
                window,
                sparse: None,
                ..
            } = node.op
            else {
                continue;
            };
            let Some(state) = node.states.first() else {
                continue;
            };
            let fp8 = weights.fp8_kv(state);
            let paged = weights.paged_kv(state);
            let f16_route = weights.fusion.is_none()
                && weights.attention_profile.is_fp16()
                && fp8
                && self.mma_f16.is_some()
                && f16::supported(
                    &architecture,
                    query_heads,
                    kv_heads,
                    head_dim,
                    lanes,
                    window.unwrap_or(0),
                );
            if f16_route {
                self.prefill
                    .insert((node.outputs[0], lanes), Ladder::new([Choice::MmaF16]));
                continue;
            }
            // Target `AttentionProfile::Bf16` runs FlashInfer MMA on FP8, NVFP4, BF16, or F32 KV
            // whenever `self.mma` was loaded; Canonical and FP16 skip NVFP4/BF16/F32 here and
            // keep their canonical or FP16 paths.
            if !fp8 && self.mma.is_none() {
                continue;
            }
            let shape = Shape {
                heads: query_heads,
                kv_heads,
                dim: head_dim,
                lanes,
                window: window.unwrap_or(0),
            };
            let (choice, precise) = choices
                .entry((shape, paged))
                .or_insert_with(|| {
                    if paged {
                        self.fp8_prefill_ladders(device, shape, weights)
                    } else {
                        let choice = mma_f32_select(device, shape, false, &weights.resident_tuning);
                        let precise = if weights.fusion.is_none() {
                            Choice::Simt
                        } else {
                            choice
                        };
                        (Ladder::new([choice]), Ladder::new([precise]))
                    }
                })
                .clone();
            #[cfg(test)]
            let (choice, precise) = taps::forced_choice().map_or((choice, precise), |forced| {
                (Ladder::new([forced]), Ladder::new([forced]))
            });
            self.prefill.insert((node.outputs[0], lanes), choice);
            self.precise_prefill
                .insert((node.outputs[0], lanes), precise);
        }
        self.prepare_modules(device);
    }

    /// The ladders of the selected and of the precise (pre-MMA) prefill: every stage of the
    /// tuning chain, each qualified against the next, most preferred first.
    fn fp8_prefill_ladders(
        &self,
        device: &CudaDevice,
        shape: Shape,
        weights: &super::super::ProgramWeights,
    ) -> (Ladder, Ladder) {
        let tuning = &weights.resident_tuning;
        let exact = if self.oxide_available {
            select(device, shape, weights.autotune, tuning)
        } else if attention_enabled() {
            attention_select(device, shape, weights.autotune, tuning)
        } else {
            Choice::Simt
        };
        let shared = if self.oxide_available {
            shared_select(device, shape, weights.autotune, tuning, exact)
        } else {
            exact
        };
        let vector = vector_select(device, shape, false, tuning, shared);
        let combined = vector_combined_select(device, shape, tuning, vector);
        let baseline = [combined, vector, shared, exact];
        #[cfg(test)]
        if taps::forced_choice().is_some() {
            return (Ladder::new(baseline), Ladder::new(baseline));
        }
        let selected = if self.mma.is_some() {
            mma_select(device, shape, false, tuning, combined)
        } else {
            combined
        };
        (
            Ladder::new([selected, combined, vector, shared, exact]),
            Ladder::new(baseline),
        )
    }

    pub(crate) const fn precise_prefill(&mut self, enabled: bool) {
        self.precise_active = enabled;
    }

    fn prefill_choice(&self, output: TensorId, lanes: usize) -> Option<Choice> {
        let ladders = if self.precise_active {
            &self.precise_prefill
        } else {
            &self.prefill
        };
        ladders.get(&(output, lanes)).map(Ladder::choice)
    }

    /// Loads the kernel module of every recorded choice, demoting a node to the next qualified
    /// choice when its cell cannot run: the artifact is not built, the device does not meet the
    /// cell's requirements, or the module failed to load. Loading stops once every current
    /// choice runs, so a fallback's module loads only when a node falls back to it. Each pass
    /// loads or fails at least one new artifact, so the loop ends.
    fn prepare_modules(&mut self, device: &CudaDevice) {
        let mut target = device.cell_target();
        loop {
            if let ArtifactSet::Present(present) = &mut target.artifacts {
                present.retain(|artifact| !self.failed_artifacts.contains(artifact));
            }
            for ladder in self
                .prefill
                .values_mut()
                .chain(self.precise_prefill.values_mut())
            {
                ladder.demote(&target);
            }
            let pending: BTreeSet<_> = self
                .prefill
                .values()
                .chain(self.precise_prefill.values())
                .filter_map(Ladder::artifact)
                .filter(|artifact| {
                    !self.loaded_artifacts.contains(artifact)
                        && !self.failed_artifacts.contains(artifact)
                })
                .collect();
            if pending.is_empty() {
                return;
            }
            for artifact in pending {
                match self.load_module(device, artifact) {
                    Ok(()) => {
                        self.loaded_artifacts.insert(artifact);
                    }
                    Err(error) => {
                        tracing::warn!(target:"infer::tuning",%error,artifact,"attention prefill module unavailable: qualified fallback");
                        self.failed_artifacts.insert(artifact);
                    }
                }
            }
        }
    }

    /// Loads the module behind `artifact` into its slot.
    fn load_module(&mut self, device: &CudaDevice, artifact: &'static str) -> Result<()> {
        let unavailable = || Error::unsupported(format!("{artifact} is not available here"));
        match artifact {
            FLASHINFER_PREFILL_ARTIFACT => MmaSupport::prepare_variant(device, Variant::FlashInfer),
            FLASHINFER_FA3_ARTIFACT => MmaSupport::prepare_variant(device, Variant::FlashInferFa3),
            CUTLASS_FMHA_SM90A_ARTIFACT => {
                MmaSupport::prepare_variant(device, Variant::CutlassFmha)
            }
            SIMT_ATTENTION_ARTIFACT => {
                self.oxide = Some(OxideSupport::load(device)?.ok_or_else(unavailable)?);
                Ok(())
            }
            SHARED_ATTENTION_ARTIFACT => {
                self.shared = Some(OxideSupport::load_shared(device)?.ok_or_else(unavailable)?);
                Ok(())
            }
            VECTOR_ATTENTION_ARTIFACT => {
                self.vector = Some(OxideSupport::load_vector(device)?.ok_or_else(unavailable)?);
                Ok(())
            }
            COMBINED_ATTENTION_ARTIFACT => {
                self.combined = Some(OxideSupport::load_combined(device)?.ok_or_else(unavailable)?);
                Ok(())
            }
            _ => Err(Error::invariant(format!(
                "attention prefill has no loader for {artifact}"
            ))),
        }
    }

    pub(crate) fn prefill_mma(
        &mut self,
        output: TensorId,
        lanes: usize,
    ) -> Option<(&mut attention_mma::Support, Variant)> {
        match self.prefill_choice(output, lanes)? {
            Choice::Mma { variant } => Some((&mut self.mma.as_mut()?.support, variant)),
            Choice::MmaF16 => Some((&mut self.mma_f16.as_mut()?.support, Variant::FlashInfer)),
            _ => None,
        }
    }

    pub(crate) fn prefill_oxide(
        &self,
        output: TensorId,
        lanes: usize,
    ) -> Option<&attention_oxide::Support> {
        match self.prefill_choice(output, lanes) {
            Some(Choice::RustSimt) => self.oxide.as_ref(),
            Some(Choice::SharedKv) => self.shared.as_ref(),
            Some(Choice::VectorSharedKv) => self.vector.as_ref(),
            Some(Choice::VectorSharedKvCombined) => self.combined.as_ref(),
            _ => None,
        }
    }

    /// What this workspace prepared at load for the `(heads, dim)` geometry.
    pub(crate) fn prepared(&self, heads: usize, dim: usize) -> Prepared {
        self.buffers
            .get(&(heads, dim))
            .map_or_else(Prepared::default, |work| Prepared {
                split: true,
                grouped_verify: work.grouped.is_some() && work.verify.is_some(),
            })
    }

    /// The tuned prefill choice for `output` at `lanes`.
    pub(crate) fn selected_prefill(&self, output: TensorId, lanes: usize) -> Option<Choice> {
        self.prefill_choice(output, lanes)
    }

    /// Decode attention of the three lanes of one verification step: one grouped launch reads
    /// each KV block once, then each lane merges its own splits.
    pub(crate) fn record_verify(
        &self,
        attention: &dyn Attention,
        recording: &Recording<'_>,
        decode: DecodePlan,
        buffers: &VerifyDecodeBuffers<'_>,
    ) -> Result<()> {
        let work = self
            .buffers
            .get(&(decode.heads, decode.dim))
            .ok_or_else(|| error("split KV workspace"))?;
        let (Some(groups), Some(stacked)) = (work.grouped, work.verify.as_ref()) else {
            return Err(error("grouped verification workspace"));
        };
        attention
            .decode_verify(
                recording,
                SplitDecodePlan {
                    decode,
                    parts: work.parts,
                    groups: Some(groups),
                },
                partials(stacked)?,
                *buffers,
            )
            .map_err(error)
    }

    /// BF16 decode of the three lanes of one verification step.
    pub(crate) fn record_verify_bf16(
        &self,
        attention: &dyn Attention,
        recording: &Recording<'_>,
        decode: DecodePlan,
        buffers: &VerifyDecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let work = self
            .buffers
            .get(&(decode.heads, decode.dim))
            .ok_or_else(|| error("split KV workspace"))?;
        let (Some(groups), Some(stacked)) = (work.grouped, work.verify.as_ref()) else {
            return Err(error("grouped verification workspace"));
        };
        attention
            .decode_verify_bf16(
                recording,
                SplitDecodePlan {
                    decode,
                    parts: work.parts,
                    groups: Some(groups),
                },
                partials(stacked)?,
                *buffers,
            )
            .map_err(error)
    }

    /// Decode one lane through this geometry's split partials.
    pub(crate) fn record(
        &self,
        attention: &dyn Attention,
        recording: &Recording<'_>,
        decode: DecodePlan,
        buffers: DecodeBuffers<'_>,
    ) -> Result<()> {
        let work = self
            .buffers
            .get(&(decode.heads, decode.dim))
            .ok_or_else(|| error("split KV workspace"))?;
        attention
            .decode_split(
                recording,
                SplitDecodePlan {
                    decode,
                    parts: work.parts,
                    groups: work.grouped,
                },
                ContractPartials {
                    numerator: buffer(&work.numerator)?,
                    maxima: buffer(&work.maxima)?,
                    sums: buffer(&work.sums)?,
                },
                buffers,
            )
            .map_err(error)
    }

    /// Decode one BF16 lane through this geometry's split partials.
    pub(crate) fn record_bf16(
        &self,
        attention: &dyn Attention,
        recording: &Recording<'_>,
        decode: DecodePlan,
        buffers: DecodeBf16Buffers<'_>,
    ) -> Result<()> {
        let work = self
            .buffers
            .get(&(decode.heads, decode.dim))
            .ok_or_else(|| error("split KV workspace"))?;
        attention
            .decode_split_bf16(
                recording,
                SplitDecodePlan {
                    decode,
                    parts: work.parts,
                    groups: work.grouped,
                },
                ContractPartials {
                    numerator: buffer(&work.numerator)?,
                    maxima: buffer(&work.maxima)?,
                    sums: buffer(&work.sums)?,
                },
                buffers,
            )
            .map_err(error)
    }
}

fn partials(work: &Partials) -> Result<ContractPartials<'_>> {
    Ok(ContractPartials {
        numerator: buffer(&work.numerator)?,
        maxima: buffer(&work.maxima)?,
        sums: buffer(&work.sums)?,
    })
}
