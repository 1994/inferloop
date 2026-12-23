use crate::AttentionProfile;
use crate::constants::CONV_KERNEL_SIZE;
use crate::constants::F32_BYTES;
use crate::constants::NVFP4_GROUP_SIZE;
use crate::device::CudaDevice;
use crate::device::vendor_fp8::nvfp4::SCALE_ROWS;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::bf16;
use crate::kernel_source::runtime::f8e4m3fn;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{Bf16, Buffer, Fp8};
use infer_ir::{DataflowGraph, TensorOp};
use std::collections::BTreeMap;
use std::mem::size_of;

/// Slot layout of one graph: `last_node` and element count per reused slot.
type ArenaLayout = (Vec<(usize, usize)>, BTreeMap<TensorId, usize>);
/// Sizes, tensor-to-slot map, and isolated logits slot of a planned arena.
type PlannedArena = (Vec<usize>, BTreeMap<TensorId, usize>, Option<usize>);

/// Element storage of an activation arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationDtype {
    F32,
    Bf16,
}

impl ActivationDtype {
    /// Device bytes per element.
    #[must_use]
    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::F32 => F32_BYTES,
            Self::Bf16 => size_of::<bf16>(),
        }
    }

    /// Resolve the activation dtype for `graph` and `weights` from `attention_profile` and an
    /// optional explicit override. Zero environment variables are read.
    #[must_use]
    pub fn resolve(
        graph: &DataflowGraph,
        weights: &super::ProgramWeights,
        attention_profile: AttentionProfile,
        explicit: Option<Self>,
    ) -> Self {
        if let Some(dtype) = explicit {
            return dtype;
        }
        if attention_profile == AttentionProfile::Canonical
            || weights.fusion.is_some()
            || !weights
                .projections
                .values()
                .all(|weight| weight.dense().is_some())
        {
            return Self::F32;
        }
        let all_supported = graph.nodes.iter().all(|node| match &node.op {
            TensorOp::Conv { kernel, .. } => *kernel == CONV_KERNEL_SIZE,
            TensorOp::Embedding
            | TensorOp::Linear
            | TensorOp::Norm { .. }
            | TensorOp::GatedNorm { .. }
            | TensorOp::Rope { .. }
            | TensorOp::Silu
            | TensorOp::Sigmoid
            | TensorOp::Add
            | TensorOp::Multiply
            | TensorOp::MediaFeature { .. }
            | TensorOp::Delta { .. }
            | TensorOp::Attention {
                bias: None,
                sinks: false,
                ..
            }
            | TensorOp::Split { .. } => true,
            // The BF16 scale reads its scalars as F32, which only a constant gate provides.
            TensorOp::Scale => weights.constants.contains_key(&node.inputs[1]),
            _ => false,
        });
        if all_supported { Self::Bf16 } else { Self::F32 }
    }
}

/// Reuses equal-sized device buffers after their last consumer.
///
/// Graph results stay live until readback. Batched arenas flatten lanes into one axis: every
/// slot is `[lanes * size]`. Views of an arena share its allocations, so a view, and any tensor
/// taken from one, stays valid whatever happens to the arena it came from.
pub struct ActivationArena {
    indices: BTreeMap<TensorId, usize>,
    slots: Vec<Slot>,
    lanes: usize,
    /// Whether slots hold concatenated lane rows. A one-lane arena is still batched when the
    /// pool captures a narrow decode rung over it, unlike a scalar `new` arena.
    batched: bool,
    dtype: ActivationDtype,
    /// Reusable F32 scratch for BF16→F32→BF16 bridges during graph capture; pre-allocated outside
    /// stream capture and shared across views serialized on one stream.
    bridge: Option<Allocation<f32>>,
}

impl ActivationArena {
    /// # Errors
    /// Rejects invalid graphs, overflowing budgets and failed device allocation.
    pub fn new(device: &CudaDevice, graph: &DataflowGraph, byte_budget: usize) -> Result<Self> {
        Self::plan(device, graph, 1, byte_budget, false, ActivationDtype::F32)
    }

    /// A single-row arena in the requested activation dtype, with logits kept F32.
    /// # Errors
    /// Rejects invalid graphs, overflowing budgets and failed device allocation.
    pub fn new_with_dtype(
        device: &CudaDevice,
        graph: &DataflowGraph,
        byte_budget: usize,
        dtype: ActivationDtype,
    ) -> Result<Self> {
        Self::plan(device, graph, 1, byte_budget, false, dtype)
    }

    /// One slot per plan entry holding `lanes` concatenated rows: activations of
    /// a whole prompt batch, laid out so row `lane` starts at `lane * size`.
    /// # Errors
    /// Rejects zero lanes, invalid graphs, overflowing budgets and failed device allocation.
    pub fn new_batched(
        device: &CudaDevice,
        graph: &DataflowGraph,
        lanes: usize,
        byte_budget: usize,
    ) -> Result<Self> {
        if lanes == 0 {
            return Err(Error::invalid("batched activation lanes"));
        }
        Self::plan(
            device,
            graph,
            lanes,
            byte_budget,
            true,
            ActivationDtype::F32,
        )
    }

    /// Batched arena in the requested activation dtype, with logits kept F32.
    /// # Errors
    /// Rejects zero lanes, invalid graphs, overflowing budgets and failed device allocation.
    pub fn new_batched_with_dtype(
        device: &CudaDevice,
        graph: &DataflowGraph,
        lanes: usize,
        byte_budget: usize,
        dtype: ActivationDtype,
    ) -> Result<Self> {
        if lanes == 0 {
            return Err(Error::invalid("batched activation lanes"));
        }
        Self::plan(device, graph, lanes, byte_budget, true, dtype)
    }

    /// Slot layout after last-consumer reuse, with the tensor-to-slot mapping. A `single`
    /// tensor gets a private slot that is never shared.
    fn layout(graph: &DataflowGraph, single: Option<TensorId>) -> Result<ArenaLayout> {
        let mut planned = graph.clone();
        planned.plan_lifetimes()?;
        let mut slots: Vec<(usize, usize)> = Vec::new();
        let mut indices = BTreeMap::new();
        for lifetime in &planned.lifetimes {
            if Some(lifetime.tensor) == single {
                slots.push((usize::MAX, lifetime.elements));
                indices.insert(lifetime.tensor, slots.len() - 1);
                continue;
            }
            let slot = slots
                .iter()
                .position(|(last, size)| *last < lifetime.first_node && *size == lifetime.elements)
                .unwrap_or_else(|| {
                    slots.push((0, lifetime.elements));
                    slots.len() - 1
                });
            slots[slot].0 = lifetime.last_node;
            indices.insert(lifetime.tensor, slot);
        }
        Ok((slots, indices))
    }

    /// Elements of every slot at `lanes` rows; the `single` tensor's slot holds one row.
    fn sizes(
        graph: &DataflowGraph,
        lanes: usize,
        single: Option<TensorId>,
    ) -> Result<(Vec<usize>, BTreeMap<TensorId, usize>)> {
        let (slots, indices) = Self::layout(graph, single)?;
        let single_slot = single.and_then(|id| indices.get(&id).copied());
        let sizes = slots
            .iter()
            .enumerate()
            .map(|(index, (_, size))| {
                if Some(index) == single_slot {
                    Some(*size)
                } else {
                    size.checked_mul(lanes)
                }
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::invalid("activation size overflow"))?;
        Ok((sizes, indices))
    }

    /// Device bytes this graph's activations occupy at `lanes` rows, without allocating.
    /// # Errors
    /// Rejects invalid graphs or overflowing sizes.
    pub fn required_bytes(graph: &DataflowGraph, lanes: usize) -> Result<usize> {
        Self::bytes_for(graph, lanes, None, ActivationDtype::F32)
    }

    /// [`Self::required_bytes`] for a prompt arena that keeps one row of logits.
    /// # Errors
    /// Rejects invalid graphs or overflowing sizes.
    pub fn required_prompt_bytes(graph: &DataflowGraph, lanes: usize) -> Result<usize> {
        Self::bytes_for(graph, lanes, graph.logits, ActivationDtype::F32)
    }

    /// Device bytes this graph's activations occupy at `lanes` rows in `dtype`.
    /// # Errors
    /// Rejects invalid graphs or overflowing sizes.
    pub fn required_bytes_for(
        graph: &DataflowGraph,
        lanes: usize,
        dtype: ActivationDtype,
    ) -> Result<usize> {
        Self::bytes_for(graph, lanes, None, dtype)
    }

    /// [`Self::required_bytes_for`] for a prompt arena that keeps one row of logits.
    /// # Errors
    /// Rejects invalid graphs or overflowing sizes.
    pub fn required_prompt_bytes_for(
        graph: &DataflowGraph,
        lanes: usize,
        dtype: ActivationDtype,
    ) -> Result<usize> {
        Self::bytes_for(graph, lanes, graph.logits, dtype)
    }

    fn planned_layout(
        graph: &DataflowGraph,
        lanes: usize,
        single: Option<TensorId>,
        dtype: ActivationDtype,
    ) -> Result<PlannedArena> {
        let isolate_logits = dtype == ActivationDtype::Bf16 && graph.logits.is_some();
        let (mut sizes, indices) = Self::sizes(
            graph,
            lanes,
            if isolate_logits { graph.logits } else { single },
        )?;
        let logits_slot = graph.logits.and_then(|id| indices.get(&id).copied());
        if isolate_logits
            && single.is_none()
            && let Some(slot) = logits_slot.and_then(|slot| sizes.get_mut(slot))
        {
            *slot = slot
                .checked_mul(lanes)
                .ok_or_else(|| Error::invalid("activation size overflow"))?;
        }
        Ok((sizes, indices, logits_slot))
    }

    fn planned_bytes(
        sizes: &[usize],
        logits_slot: Option<usize>,
        dtype: ActivationDtype,
    ) -> Result<usize> {
        sizes
            .iter()
            .enumerate()
            .try_fold(0usize, |sum, (slot, size)| {
                let bytes = if dtype == ActivationDtype::Bf16 && Some(slot) == logits_slot {
                    F32_BYTES
                } else {
                    dtype.bytes_per_element()
                };
                sum.checked_add(size.checked_mul(bytes)?)
            })
            .ok_or_else(|| Error::invalid("activation size overflow"))
    }

    fn bytes_for(
        graph: &DataflowGraph,
        lanes: usize,
        single: Option<TensorId>,
        dtype: ActivationDtype,
    ) -> Result<usize> {
        let (sizes, _, logits_slot) = Self::planned_layout(graph, lanes, single, dtype)?;
        Self::planned_bytes(&sizes, logits_slot, dtype)
    }

    /// One lane of this batched arena as a single-row arena whose slots are that lane's rows,
    /// so per-lane captures and whole-slot captures of the batched arena share storage.
    ///
    /// A lane's rows must not be used as concurrent mutable outputs together with the whole slot.
    /// # Errors
    /// Rejects a lane outside the arena or a slot that does not divide into lanes.
    pub(super) fn lane_view(&self, lane: usize) -> Result<Self> {
        let slots = self
            .slots
            .iter()
            .map(|slot| slot.row(self.lanes, lane))
            .collect::<Result<_>>()?;
        Ok(Self {
            indices: self.indices.clone(),
            slots,
            lanes: 1,
            batched: true,
            dtype: self.dtype,
            bridge: self.bridge.clone(),
        })
    }

    /// An arena whose slots are this one's storage.
    ///
    /// Prompt graphs of different sequences capture against views of one shared arena, so the
    /// activation memory is paid once per prompt width instead of once per admitted sequence.
    /// Replays through any two views must be serialized on one stream, and no activation may be
    /// read after another view's replay has started.
    /// # Errors
    /// Rejects a failed view construction.
    pub(super) fn shared_view(&self) -> Result<Self> {
        let slots = self
            .slots
            .iter()
            .map(|slot| slot.range(0, slot.len))
            .collect::<Result<_>>()?;
        Ok(Self {
            indices: self.indices.clone(),
            slots,
            lanes: self.lanes,
            batched: self.batched,
            dtype: self.dtype,
            bridge: self.bridge.clone(),
        })
    }

    /// An arena planned for `lanes` rows of `graph` whose slots are the leading elements of
    /// this wider arena's slots, so a narrower prompt graph needs no activation memory of its
    /// own. `single` is the tensor this arena keeps one row of, as when it was planned.
    /// Replays through it and through `self` must be serialized on one stream with no activation
    /// read across them.
    /// # Errors
    /// Rejects a wider `lanes` or a different slot layout.
    pub(super) fn narrowed(
        &self,
        graph: &DataflowGraph,
        lanes: usize,
        single: Option<TensorId>,
    ) -> Result<Self> {
        let (sizes, indices, _) = Self::planned_layout(graph, lanes, single, self.dtype)?;
        if lanes == 0 || lanes > self.lanes || indices != self.indices {
            return Err(Error::invalid("narrowed arena layout"));
        }
        let slots = self
            .slots
            .iter()
            .zip(&sizes)
            .map(|(slot, &size)| {
                if size > slot.len {
                    return Err(Error::invalid("narrowed arena slot"));
                }
                slot.range(0, size)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            indices,
            slots,
            lanes,
            batched: self.batched,
            dtype: self.dtype,
            bridge: self.bridge.clone(),
        })
    }

    /// Views of rows `start..start + rows` of every slot, as an arena of `rows` lanes.
    ///
    /// A slot holding one row whatever the lane count (the prompt logits row) is viewed whole.
    /// Replays through the views must be serialized on one stream.
    /// # Errors
    /// Rejects a layout that differs from this arena's or a segment outside it.
    pub(super) fn segment(
        &self,
        graph: &DataflowGraph,
        rows: usize,
        start: usize,
        single: Option<TensorId>,
    ) -> Result<Self> {
        let (sizes, indices, _) = Self::planned_layout(graph, rows, single, self.dtype)?;
        if rows == 0 || start + rows > self.lanes || indices != self.indices {
            return Err(Error::invalid("arena segment layout"));
        }
        let slots = self
            .slots
            .iter()
            .zip(&sizes)
            .map(|(slot, &size)| {
                let offset = if size == slot.len {
                    0
                } else {
                    start * (size / rows)
                };
                if offset + size > slot.len {
                    return Err(Error::invalid("arena segment slot"));
                }
                slot.range(offset, size)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            indices,
            slots,
            lanes: rows,
            batched: self.batched,
            dtype: self.dtype,
            bridge: self.bridge.clone(),
        })
    }

    /// Batched prompt arena whose logits slot holds only the final row: prompt graphs project
    /// just the last active lane onto the vocabulary.
    /// # Errors
    /// Rejects zero lanes, invalid graphs, overflowing budgets and failed device allocation.
    pub fn new_prompt(
        device: &CudaDevice,
        graph: &DataflowGraph,
        lanes: usize,
        byte_budget: usize,
    ) -> Result<Self> {
        if lanes == 0 {
            return Err(Error::invalid("batched activation lanes"));
        }
        Self::plan_with(
            device,
            graph,
            lanes,
            byte_budget,
            graph.logits,
            true,
            ActivationDtype::F32,
        )
    }

    /// Prompt arena in the requested activation dtype, with one-row F32 logits.
    /// # Errors
    /// Rejects zero lanes, invalid graphs, overflowing budgets and failed device allocation.
    pub fn new_prompt_with_dtype(
        device: &CudaDevice,
        graph: &DataflowGraph,
        lanes: usize,
        byte_budget: usize,
        dtype: ActivationDtype,
    ) -> Result<Self> {
        if lanes == 0 {
            return Err(Error::invalid("batched activation lanes"));
        }
        Self::plan_with(device, graph, lanes, byte_budget, graph.logits, true, dtype)
    }

    fn plan(
        device: &CudaDevice,
        graph: &DataflowGraph,
        lanes: usize,
        byte_budget: usize,
        batched: bool,
        dtype: ActivationDtype,
    ) -> Result<Self> {
        Self::plan_with(device, graph, lanes, byte_budget, None, batched, dtype)
    }

    fn plan_with(
        device: &CudaDevice,
        graph: &DataflowGraph,
        lanes: usize,
        byte_budget: usize,
        single: Option<TensorId>,
        batched: bool,
        dtype: ActivationDtype,
    ) -> Result<Self> {
        let (sizes, indices, logits_slot) = Self::planned_layout(graph, lanes, single, dtype)?;
        let bytes = Self::planned_bytes(sizes.as_slice(), logits_slot, dtype)?;
        if bytes > byte_budget {
            return Err(Error::invalid("device activation budget exceeded"));
        }
        let mut slots = Vec::with_capacity(sizes.len());
        for (index, size) in sizes.into_iter().enumerate() {
            let storage = if dtype == ActivationDtype::Bf16 && logits_slot != Some(index) {
                SlotStorage::Bf16(device.tile().zeros::<bf16>(size)?)
            } else {
                SlotStorage::F32(device.tile().zeros::<f32>(size)?)
            };
            slots.push(Slot::new(storage, 0, size)?);
        }
        Ok(Self {
            indices,
            slots,
            lanes,
            batched,
            dtype,
            bridge: None,
        })
    }

    /// Maximum F32 elements simultaneously required by any BF16→F32→BF16 bridge op at `lanes`
    /// rows. Returns zero for F32 arenas or pure native-BF16 graphs.
    /// # Errors
    /// Rejects invalid tensor specs or overflowing element counts.
    pub(crate) fn bridge_elements_for(
        graph: &DataflowGraph,
        weights: &super::ProgramWeights,
        dtype: ActivationDtype,
        lanes: usize,
    ) -> Result<usize> {
        if dtype == ActivationDtype::F32 || lanes == 0 {
            return Ok(0);
        }
        let sizes: BTreeMap<TensorId, usize> = graph
            .tensors
            .iter()
            .map(|tensor| Ok((tensor.id, tensor.elements()?)))
            .collect::<Result<_>>()?;
        let row_elems = |id: TensorId| {
            sizes
                .get(&id)
                .copied()
                .ok_or_else(|| Error::invalid("missing bridge tensor size"))
        };
        let mut peak = 0usize;
        for node in &graph.nodes {
            let needed = match &node.op {
                TensorOp::Linear => {
                    let non_dense = node
                        .inputs
                        .get(1)
                        .and_then(|id| weights.projections.get(id))
                        .is_some_and(|weight| weight.dense().is_none());
                    let is_act = node
                        .inputs
                        .first()
                        .is_some_and(|id| !weights.constants.contains_key(id));
                    if non_dense && is_act {
                        let input = row_elems(node.inputs[0])?;
                        let output = if graph.logits == Some(node.outputs[0]) {
                            0
                        } else {
                            row_elems(node.outputs[0])?
                        };
                        input
                            .checked_add(output)
                            .ok_or_else(|| Error::invalid("BF16 bridge size overflow"))?
                    } else {
                        0
                    }
                }
                TensorOp::Attention {
                    sparse: Some(_), ..
                } => {
                    let mut sum = row_elems(node.outputs[0])?
                        .checked_add(row_elems(node.inputs[0])?)
                        .and_then(|s| s.checked_add(row_elems(node.inputs[3]).ok()?))
                        .and_then(|s| s.checked_add(row_elems(node.inputs[4]).ok()?))
                        .ok_or_else(|| Error::invalid("BF16 sparse bridge size overflow"))?;
                    if !weights.constants.contains_key(&node.inputs[5]) {
                        sum = sum
                            .checked_add(row_elems(node.inputs[5])?)
                            .ok_or_else(|| Error::invalid("BF16 sparse bridge size overflow"))?;
                    }
                    sum
                }
                TensorOp::Attention { sparse: None, .. }
                    if matches!(
                        weights.kv_element,
                        super::NarrowElement::Fp8 | super::NarrowElement::NvFp4
                    ) =>
                {
                    let kv = row_elems(node.inputs[1])?
                        .checked_add(row_elems(node.inputs[2])?)
                        .ok_or_else(|| Error::invalid("BF16 attention bridge size overflow"))?;
                    let qo = row_elems(node.inputs[0])?
                        .checked_add(row_elems(node.outputs[0])?)
                        .ok_or_else(|| Error::invalid("BF16 attention bridge size overflow"))?;
                    kv.max(qo)
                }
                _ => 0,
            };
            let scaled = needed
                .checked_mul(lanes)
                .ok_or_else(|| Error::invalid("BF16 bridge size overflow"))?;
            peak = peak.max(scaled);
        }
        Ok(peak)
    }

    /// Pre-allocate reusable F32 bridge scratch outside CUDA stream capture.
    /// # Errors
    /// Reports a failed device allocation.
    pub(crate) fn allocate_bridge(&mut self, device: &CudaDevice, elements: usize) -> Result<()> {
        if elements == 0
            || self
                .bridge
                .as_ref()
                .is_some_and(|buf| buf.len() >= elements)
        {
            return Ok(());
        }
        self.bridge = Some(device.tile().zeros::<f32>(elements)?);
        Ok(())
    }

    /// Slice `N` disjoint sequential F32 bridge buffers without allocating during capture.
    /// # Errors
    /// Rejects an unallocated or undersized bridge scratch.
    pub(crate) fn bridge_slices<const N: usize>(
        &self,
        lens: [usize; N],
    ) -> Result<[Buffer<'_, f32>; N]> {
        let bridge = self
            .bridge
            .as_ref()
            .ok_or_else(|| Error::invalid("BF16 F32 bridge scratch not prepared"))?;
        let base = bridge.operand();
        let mut out = [base.slice(0..0)?; N];
        let mut offset = 0usize;
        for (dst, len) in out.iter_mut().zip(lens) {
            let end = offset
                .checked_add(len)
                .ok_or_else(|| Error::invalid("BF16 F32 bridge slice overflow"))?;
            if end > base.len() {
                return Err(Error::invalid("BF16 F32 bridge scratch too small"));
            }
            *dst = base.slice(offset..end)?;
            offset = end;
        }
        Ok(out)
    }

    /// Device bytes required for the reusable BF16 bridge scratch at `lanes` rows.
    /// # Errors
    /// Rejects invalid tensor specs or overflowing byte counts.
    pub(crate) fn required_bridge_bytes(
        graph: &DataflowGraph,
        weights: &super::ProgramWeights,
        dtype: ActivationDtype,
        lanes: usize,
    ) -> Result<usize> {
        Self::bridge_elements_for(graph, weights, dtype, lanes)?
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("BF16 bridge byte overflow"))
    }

    /// Element dtype of non-logits slots in this arena.
    #[must_use]
    pub(crate) const fn dtype(&self) -> ActivationDtype {
        self.dtype
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|slot| slot.len * slot.memory.bytes_per_element())
            .sum()
    }

    #[must_use]
    pub(crate) const fn lanes(&self) -> usize {
        self.lanes
    }

    /// Resolve once during graph preparation, not during token execution.
    /// # Errors
    /// Rejects tensors which are not graph activations.
    pub fn slot(&self, id: TensorId) -> Result<usize> {
        self.indices
            .get(&id)
            .copied()
            .ok_or_else(|| Error::invalid("unknown device activation"))
    }

    /// Activation `id` as its slot memory: a kernel operand of known length that holds a share
    /// of the arena.
    /// # Errors
    /// Rejects tensors which are not graph activations.
    pub(crate) fn get(&self, id: TensorId) -> Result<SlotMemory> {
        self.memory(self.slot(id)?)
    }

    /// Activation `id` as a kernel operand, kept alive by any recording that retains it.
    /// # Errors
    /// Rejects tensors which are not graph activations.
    pub(crate) fn activation(&self, id: TensorId) -> Result<Buffer<'_, f32>> {
        self.buffer(self.slot(id)?)
    }

    /// Activation `id` as a BF16 kernel operand.
    /// # Errors
    /// Rejects tensors which are not BF16 graph activations.
    pub fn activation_bf16(&self, id: TensorId) -> Result<Buffer<'_, Bf16>> {
        self.at(self.slot(id)?)?.buffer_bf16()
    }

    /// Slot `index` as a kernel operand, kept alive by any recording that retains it.
    /// # Errors
    /// Rejects an index outside the arena.
    pub(crate) fn buffer(&self, index: usize) -> Result<Buffer<'_, f32>> {
        self.at(index)?.buffer()
    }

    /// Slot `index` as memory a kernel writes, held apart from the arena: it shares the slot's
    /// allocation, so a capture can write it while it borrows the arena elsewhere.
    /// # Errors
    /// Rejects an index outside the arena.
    pub(crate) fn memory(&self, index: usize) -> Result<SlotMemory> {
        Ok(self.at(index)?.memory())
    }

    /// Row `lane` of batched slot `index`, as [`Self::memory`] gives the whole slot.
    /// # Errors
    /// Rejects an index outside the arena, a lane outside it or a slot that is not batched.
    pub(crate) fn row_memory(&self, index: usize, lane: usize) -> Result<SlotMemory> {
        Ok(self.at(index)?.row(self.lanes, lane)?.memory())
    }

    pub(super) fn at(&self, index: usize) -> Result<&Slot> {
        self.slots
            .get(index)
            .ok_or_else(|| Error::invalid("activation slot index"))
    }
}

/// Elements `offset..offset + len` of an arena slot, sharing its allocation.
#[derive(Clone)]
pub struct SlotMemory {
    memory: SlotStorage,
    offset: usize,
    len: usize,
}

impl SlotMemory {
    /// The memory as a kernel operand, kept alive by any recording that retains it.
    /// # Errors
    /// As [`Buffer::slice`], which cannot fail for a range the arena checked, or when the
    /// slot does not hold F32 elements.
    pub(crate) fn buffer(&self) -> Result<Buffer<'_, f32>> {
        let memory = self.memory.f32()?;
        memory.buffer().slice(self.offset..self.offset + self.len)
    }

    /// Element dtype of this slot.
    #[must_use]
    pub(crate) const fn dtype(&self) -> ActivationDtype {
        self.memory.dtype()
    }

    /// The memory as a BF16 kernel operand.
    /// # Errors
    /// Rejects an F32 slot or an invalid slice.
    pub(crate) fn buffer_bf16(&self) -> Result<Buffer<'_, Bf16>> {
        let memory = self.memory.bf16()?;
        memory
            .bf16_buffer()
            .slice(self.offset..self.offset + self.len)
    }

    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Ordinal of the device holding the memory.
    #[must_use]
    pub(crate) fn device(&self) -> usize {
        self.memory.device()
    }

    /// The slot as an allocation of its own, holding a share of the arena memory, for an owner
    /// that outlives this handle, such as a graph's readout rows.
    /// # Errors
    /// As [`Allocation::slice`], which cannot fail for a range the arena checked, or when the
    /// slot does not hold F32 elements.
    pub(crate) fn allocation(&self) -> Result<Allocation<f32>> {
        let memory = self.memory.f32()?;
        memory.slice(self.offset..self.offset + self.len)
    }
}

/// One slot's physical elements, either F32 or BF16.
#[derive(Clone)]
enum SlotStorage {
    F32(Allocation<f32>),
    Bf16(Allocation<bf16>),
}

impl SlotStorage {
    fn len(&self) -> usize {
        match self {
            Self::F32(memory) => memory.len(),
            Self::Bf16(memory) => memory.len(),
        }
    }

    const fn dtype(&self) -> ActivationDtype {
        match self {
            Self::F32(_) => ActivationDtype::F32,
            Self::Bf16(_) => ActivationDtype::Bf16,
        }
    }

    const fn bytes_per_element(&self) -> usize {
        match self {
            Self::F32(_) => F32_BYTES,
            Self::Bf16(_) => size_of::<bf16>(),
        }
    }

    fn f32(&self) -> Result<&Allocation<f32>> {
        if let Self::F32(memory) = self {
            Ok(memory)
        } else {
            Err(Error::invalid("activation slot is not F32"))
        }
    }

    fn bf16(&self) -> Result<&Allocation<bf16>> {
        if let Self::Bf16(memory) = self {
            Ok(memory)
        } else {
            Err(Error::invalid("activation slot is not BF16"))
        }
    }

    fn device(&self) -> usize {
        match self {
            Self::F32(memory) => memory.device(),
            Self::Bf16(memory) => memory.device(),
        }
    }
}

/// Elements `offset..offset + len` of an allocation that every view of the slot shares.
pub(super) struct Slot {
    memory: SlotStorage,
    pub(super) offset: usize,
    pub(super) len: usize,
}

impl Slot {
    fn new(memory: SlotStorage, offset: usize, len: usize) -> Result<Self> {
        if offset.checked_add(len).is_none_or(|end| end > memory.len()) {
            return Err(Error::invalid("activation slot range"));
        }
        Ok(Self {
            memory,
            offset,
            len,
        })
    }

    /// Elements `offset..offset + len` of this slot, sharing its memory.
    fn range(&self, offset: usize, len: usize) -> Result<Self> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::invalid("activation slot range"));
        }
        Self::new(self.memory.clone(), self.offset + offset, len)
    }

    /// Row `lane` of this slot taken as `lanes` concatenated rows.
    fn row(&self, lanes: usize, lane: usize) -> Result<Self> {
        if lanes == 0 || !self.len.is_multiple_of(lanes) {
            return Err(Error::invalid("activation slot is not batched"));
        }
        if lane >= lanes {
            return Err(Error::invalid("activation lane out of bounds"));
        }
        let row = self.len / lanes;
        self.range(lane * row, row)
    }

    #[cfg(all(test, feature = "cuda-tile"))]
    pub(super) fn f32_storage(&self) -> Result<&Allocation<f32>> {
        self.memory.f32()
    }

    fn buffer(&self) -> Result<Buffer<'_, f32>> {
        let memory = self.memory.f32()?;
        memory.buffer().slice(self.offset..self.offset + self.len)
    }

    fn buffer_bf16(&self) -> Result<Buffer<'_, Bf16>> {
        let memory = self.memory.bf16()?;
        memory
            .bf16_buffer()
            .slice(self.offset..self.offset + self.len)
    }

    fn memory(&self) -> SlotMemory {
        SlotMemory {
            memory: self.memory.clone(),
            offset: self.offset,
            len: self.len,
        }
    }
}

/// Float and byte views of an unused fused FP4 product, both holding the arena's memory: the
/// probe writes the floats, then scale packing reuses the bytes, ordered on the owning stream.
pub(super) struct Fp4Scratch {
    floats: Allocation<f32>,
    bytes: Allocation<f8e4m3fn>,
}

impl Fp4Scratch {
    /// The product as `[rows, columns]` floats.
    pub(super) fn floats(&self) -> Buffer<'_, f32> {
        self.floats.operand()
    }

    /// The product's bytes, `[rows / 2, groups * 128]` rows of the FP4 scale layout.
    pub(super) fn bytes(&self) -> Buffer<'_, Fp8> {
        self.bytes.operand()
    }

    /// Views of arena slot `slot` as a `[rows, columns]` product; `None` when the product's
    /// geometry does not fit the FP4 scale layout.
    /// # Errors
    /// Rejects an unknown slot and overflowing geometry.
    pub(super) fn new(
        arena: &ActivationArena,
        slot: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Option<Self>> {
        let elements = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::invalid("FP4 product overflow"))?;
        if rows == 0
            || columns == 0
            || !rows.is_multiple_of(SCALE_ROWS)
            || !columns.is_multiple_of(NVFP4_GROUP_SIZE)
            || arena.buffer(slot)?.len() != elements
        {
            return Ok(None);
        }
        let floats = arena.memory(slot)?.allocation()?;
        let bytes = floats.reinterpret()?;
        Ok(Some(Self { floats, bytes }))
    }
}
