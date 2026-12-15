//! Capture-time split-KV planning and reusable scratch, independent of model identity.

use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16, flashinfer_qsa_image};
use crate::resident::attention_lowering::Prepared;
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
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
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::catalog::SPARSE_ATTENTION_FLASHINFER_QSA;
use infer_cuda_kernels::contract::{
    Arch, Attention, DecodeBuffers, DecodePlan, Partials as ContractPartials, QSA_MAX_SPLITS,
    Recording, SparseQsaScratch, SplitDecodePlan, VerifyDecodeBuffers,
};
use infer_ir::{DataflowGraph, TensorOp};
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::mem::swap;

#[cfg(test)]
use super::tests::taps;

use super::super::attention_mma;
use super::super::attention_mma::catalog;
use super::super::attention_mma::f16;
use super::super::attention_oxide;
use super::pooled;
pub use infer_cuda_kernels::contract::VERIFY_LANES;
pub(super) use infer_cuda_kernels::contract::{STACKED_LANE_ROWS, STACKED_ROWS};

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
    partial_out: Allocation<f32>,
    partial_lse: Allocation<f32>,
    topk_tokens: usize,
    max_splits: usize,
    query_heads: usize,
}

impl SparseQsaAlloc {
    fn new(
        device: &CudaDevice,
        rows: usize,
        query_heads: usize,
        topk_tokens: usize,
    ) -> Result<Self> {
        let runtime = device.runtime();
        let head_dim = catalog::HEAD_DIM_256;
        let max_splits = QSA_MAX_SPLITS;
        let q_elems = rows
            .checked_mul(query_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| infer_core::Error::invalid("QSA Q scratch overflow"))?;
        let idx_elems = rows
            .checked_mul(topk_tokens + 1)
            .ok_or_else(|| infer_core::Error::invalid("QSA indices scratch overflow"))?;
        let partial_heads = max_splits
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(query_heads))
            .ok_or_else(|| infer_core::Error::invalid("QSA partial LSE scratch overflow"))?;
        let partial_elems = partial_heads
            .checked_mul(head_dim)
            .ok_or_else(|| infer_core::Error::invalid("QSA partial out scratch overflow"))?;
        Ok(Self {
            q_bf16: runtime.zeros(q_elems)?,
            indices: runtime.zeros(idx_elems)?,
            token_to_req: runtime.zeros(rows)?,
            partial_out: runtime.zeros(partial_elems)?,
            partial_lse: runtime.zeros(partial_heads)?,
            topk_tokens,
            max_splits,
            query_heads,
        })
    }

    fn as_buffers(&self) -> Result<SparseQsaScratch<'_>> {
        Ok(SparseQsaScratch {
            q_bf16: buffer(&self.q_bf16)?,
            indices: buffer(&self.indices)?,
            token_to_req: buffer(&self.token_to_req)?,
            partial_out: buffer(&self.partial_out)?,
            partial_lse: buffer(&self.partial_lse)?,
            topk_tokens: self.topk_tokens,
            max_splits: self.max_splits,
        })
    }
}

#[derive(Clone, Copy)]
struct SparseSpec {
    top_blocks: usize,
    qsa_query_heads: usize,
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
            .ok_or_else(|| infer_core::Error::invalid("sparse attention scratch overflow"))?;
        let qsa_enabled = spec.qsa_query_heads > 0
            && flashinfer_qsa_image().is_some()
            && Arch::from_sm_name(&device.profile()?.architecture)
                .is_some_and(|arch| arch.runs(&SPARSE_ATTENTION_FLASHINFER_QSA));
        let qsa = if qsa_enabled {
            Some(SparseQsaAlloc::new(
                device,
                rows,
                spec.qsa_query_heads,
                spec.qsa_topk_tokens,
            )?)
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
    let mut qsa_topk_tokens = 0usize;
    for node in &graph.nodes {
        let TensorOp::Attention {
            query_heads,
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
            qsa_topk_tokens = qsa_topk_tokens.max(node_top * compress + compress);
        }
    }
    (top_blocks > 0).then_some(SparseSpec {
        top_blocks,
        qsa_query_heads,
        qsa_topk_tokens,
    })
}

pub struct Workspace {
    oxide_available: bool,
    mma: Option<attention_mma::Workspace>,
    mma_f16: Option<attention_mma::Workspace>,
    pub(in crate::resident) oxide: Option<attention_oxide::Support>,
    pub(in crate::resident) shared: Option<attention_oxide::Support>,
    vector: Option<attention_oxide::Support>,
    combined: Option<attention_oxide::Support>,
    sparse: Option<SparseScratch>,
    #[cfg(test)]
    pub taps: taps::Taps,
    buffers: BTreeMap<(usize, usize), Buffers>,
    pub(super) pooled: Option<pooled::Workspace>,
    prefill: BTreeMap<(TensorId, usize), Choice>,
    precise_prefill: BTreeMap<(TensorId, usize), Choice>,
    precise_active: bool,
}

impl Workspace {
    pub(crate) fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        _capacity: usize,
    ) -> Result<Self> {
        let mut buffers = BTreeMap::new();
        let sms = usize::try_from(device.profile()?.multiprocessors)
            .map_err(|_| infer_core::Error::invalid("CUDA multiprocessor count"))?;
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
                return Err(infer_core::Error::invalid(
                    "attention dimensions must be positive",
                ));
            }
            let parts = partitions(query_heads, window, sms);
            if parts == 1 || buffers.contains_key(&(query_heads, head_dim)) {
                continue;
            }
            let runtime = device.runtime();
            let zeros = |shape: &[usize]| runtime.zeros::<f32>(shape.iter().product());
            let entry = if let Some(grouped) = grouped_parts(query_heads, kv_heads, sms) {
                let blocks = kv_heads * grouped;
                let verify = if query_heads / kv_heads <= STACKED_LANE_ROWS {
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
            oxide_available: attention_oxide::Support::eligible(device, graph),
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
            match attention_mma::Workspace::new(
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
                        attention_mma::Support::prepare_variant(
                            device,
                            catalog::Variant::FlashInfer,
                        )?;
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
            self.mma = attention_mma::Workspace::new(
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
                    .insert((node.outputs[0], lanes), Choice::MmaF16);
                continue;
            }
            // Target `AttentionProfile::Bf16` runs FlashInfer MMA on BF16/F32 KV whenever
            // `self.mma` was loaded; Canonical and FP16 leave `self.mma` unset here.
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
            let (choice, precise) = *choices.entry((shape, fp8)).or_insert_with(|| {
                if fp8 {
                    self.fp8_prefill_choices(device, shape, weights)
                } else {
                    let choice = mma_f32_select(device, shape, false, &weights.resident_tuning);
                    (
                        choice,
                        if weights.fusion.is_none() {
                            Choice::Simt
                        } else {
                            choice
                        },
                    )
                }
            });
            #[cfg(test)]
            let (choice, precise) = (
                taps::forced_choice().unwrap_or(choice),
                taps::forced_choice().unwrap_or(precise),
            );
            self.prefill.insert((node.outputs[0], lanes), choice);
            self.precise_prefill
                .insert((node.outputs[0], lanes), precise);
        }
        self.prepare_mma_modules(device);
        self.prepare_modules(device);
        swap(&mut self.prefill, &mut self.precise_prefill);
        self.prepare_modules(device);
        swap(&mut self.prefill, &mut self.precise_prefill);
    }

    fn fp8_prefill_choices(
        &self,
        device: &CudaDevice,
        shape: Shape,
        weights: &super::super::ProgramWeights,
    ) -> (Choice, Choice) {
        let baseline = if self.oxide_available {
            let baseline = select(device, shape, weights.autotune, &weights.resident_tuning);
            shared_select(
                device,
                shape,
                weights.autotune,
                &weights.resident_tuning,
                baseline,
            )
        } else if attention_enabled() {
            attention_select(device, shape, weights.autotune, &weights.resident_tuning)
        } else {
            Choice::Simt
        };
        let baseline = vector_select(device, shape, false, &weights.resident_tuning, baseline);
        let baseline = vector_combined_select(device, shape, baseline);
        #[cfg(test)]
        if taps::forced_choice().is_some() {
            return (baseline, baseline);
        }
        let selected = if self.mma.is_some() {
            mma_select(device, shape, false, &weights.resident_tuning, baseline)
        } else {
            baseline
        };
        (selected, baseline)
    }

    pub(crate) const fn precise_prefill(&mut self, enabled: bool) {
        self.precise_active = enabled;
    }

    fn prefill_choice(&self, output: TensorId, lanes: usize) -> Option<&Choice> {
        if self.precise_active {
            self.precise_prefill.get(&(output, lanes))
        } else {
            self.prefill.get(&(output, lanes))
        }
    }

    fn prepare_mma_modules(&mut self, device: &CudaDevice) {
        if self.mma.is_some() {
            let variants = self
                .prefill
                .values()
                .filter_map(|choice| {
                    if let Choice::Mma { variant } = choice {
                        Some(*variant)
                    } else {
                        None
                    }
                })
                .collect::<BTreeSet<_>>();
            for variant in variants {
                if let Err(error) = attention_mma::Support::prepare_variant(device, variant) {
                    tracing::warn!(target:"infer::tuning",%error,?variant,"MMA launch module unavailable: canonical fallback");
                    for choice in self.prefill.values_mut() {
                        if *choice == (Choice::Mma { variant }) {
                            *choice = if self.oxide_available {
                                Choice::RustSimt
                            } else {
                                Choice::Simt
                            };
                        }
                    }
                }
            }
        }
    }

    fn prepare_modules(&mut self, device: &CudaDevice) {
        self.prepare_oxide_module(device);
        self.prepare_shared_module(device);
        self.prepare_vector_module(device);
        self.prepare_combined_module(device);
    }

    fn prepare_oxide_module(&mut self, device: &CudaDevice) {
        if self.oxide.is_none() && self.prefill.values().any(|choice| choice.uses_oxide()) {
            match attention_oxide::Support::load(device) {
                Ok(Some(module)) => self.oxide = Some(module),
                result => {
                    tracing::warn!(target:"infer::tuning",error=?result.err(),"Rust attention module unavailable: cuTile fallback");
                    self.oxide_available = false;
                    for choice in self.prefill.values_mut() {
                        if choice.uses_oxide() {
                            *choice = Choice::Simt;
                        }
                    }
                }
            }
        }
    }

    fn prepare_shared_module(&mut self, device: &CudaDevice) {
        if self.shared.is_none()
            && self.prefill.values().any(|choice| {
                matches!(
                    choice,
                    Choice::SharedKv | Choice::VectorSharedKv | Choice::VectorSharedKvCombined
                )
            })
        {
            match attention_oxide::Support::load_shared(device) {
                Ok(Some(module)) => self.shared = Some(module),
                result => {
                    tracing::warn!(target:"infer::tuning",error=?result.err(),"shared KV module unavailable: exact fallback");
                    for choice in self.prefill.values_mut() {
                        if *choice == Choice::SharedKv {
                            *choice = Choice::RustSimt;
                        }
                    }
                }
            }
        }
    }

    fn prepare_vector_module(&mut self, device: &CudaDevice) {
        if self.vector.is_none()
            && self.prefill.values().any(|choice| {
                matches!(
                    choice,
                    Choice::VectorSharedKv | Choice::VectorSharedKvCombined
                )
            })
        {
            match attention_oxide::Support::load_vector(device) {
                Ok(Some(module)) => self.vector = Some(module),
                result => {
                    tracing::warn!(target:"infer::tuning",error=?result.err(),"vector shared module unavailable: qualified shared fallback");
                    let fallback = if self.shared.is_some() {
                        Choice::SharedKv
                    } else {
                        Choice::RustSimt
                    };
                    for choice in self.prefill.values_mut() {
                        if *choice == Choice::VectorSharedKv {
                            *choice = fallback;
                        }
                    }
                }
            }
        }
    }

    fn prepare_combined_module(&mut self, device: &CudaDevice) {
        if self.combined.is_none()
            && self
                .prefill
                .values()
                .any(|choice| *choice == Choice::VectorSharedKvCombined)
        {
            match attention_oxide::Support::load_combined(device) {
                Ok(Some(module)) => self.combined = Some(module),
                result => {
                    tracing::warn!(target:"infer::tuning",error=?result.err(),"vector combined module unavailable: qualified vector fallback");
                    let fallback = if self.vector.is_some() {
                        Choice::VectorSharedKv
                    } else if self.shared.is_some() {
                        Choice::SharedKv
                    } else {
                        Choice::RustSimt
                    };
                    for choice in self.prefill.values_mut() {
                        if *choice == Choice::VectorSharedKvCombined {
                            *choice = fallback;
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn prefill_mma(
        &mut self,
        output: TensorId,
        lanes: usize,
    ) -> Option<(&mut attention_mma::Support, catalog::Variant)> {
        match *self.prefill_choice(output, lanes)? {
            Choice::Mma { variant } => Some((&mut self.mma.as_mut()?.support, variant)),
            Choice::MmaF16 => Some((
                &mut self.mma_f16.as_mut()?.support,
                catalog::Variant::FlashInfer,
            )),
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
        self.prefill_choice(output, lanes).copied()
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
}

fn partials(work: &Partials) -> Result<ContractPartials<'_>> {
    Ok(ContractPartials {
        numerator: buffer(&work.numerator)?,
        maxima: buffer(&work.maxima)?,
        sums: buffer(&work.sums)?,
    })
}
