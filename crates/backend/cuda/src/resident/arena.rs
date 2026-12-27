use crate::buffers::Operand;
use crate::constants::F32_BYTES;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::bf16;
use crate::resident::dense_attention::AttentionKind;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{Bf16, Buffer, FloatBuffer};
use infer_ir::{DataflowGraph, TensorNode, TensorOp, TensorSpec};
use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;

/// One reused slot while a graph's lifetimes are walked.
struct LiveSlot {
    last_node: usize,
    elements: usize,
    dtype: ActivationDtype,
}

/// One slot of a planned arena over all its lanes.
struct PlannedSlot {
    elements: usize,
    dtype: ActivationDtype,
}

/// Slots of a planned arena and the slot of every tensor.
type PlannedArena = (Vec<PlannedSlot>, BTreeMap<TensorId, usize>);

/// Pure load-time slot layout, element dtype, and single-row extent of every activation tensor
/// in a graph, computed from lifetimes without allocating device memory.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Consumed by LoweredGraph (T9 Step 1 parity, Step 2 production)"
    )
)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::resident) struct ArenaLayout {
    lanes: usize,
    dtype: ActivationDtype,
    single: Option<TensorId>,
    slot_elements: Vec<usize>,
    slot_dtypes: Vec<ActivationDtype>,
    indices: BTreeMap<TensorId, usize>,
    tensor_elements: BTreeMap<TensorId, usize>,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Consumed by LoweredGraph (T9 Step 1 parity, Step 2 production)"
    )
)]
impl ArenaLayout {
    /// Plan the activation slots of `graph` at `lanes` rows in `dtype`, keeping `single` at one
    /// row when set.
    /// # Errors
    /// Rejects invalid graphs or overflowing element counts.
    pub(in crate::resident) fn plan(
        graph: &DataflowGraph,
        lanes: usize,
        single: Option<TensorId>,
        dtype: ActivationDtype,
    ) -> Result<Self> {
        let (planned, indices) = ActivationArena::planned_layout(graph, lanes, single, dtype)?;
        let tensor_elements = graph
            .tensors
            .iter()
            .map(|tensor| Ok((tensor.id, tensor.elements()?)))
            .collect::<Result<_>>()?;
        let slot_elements = planned.iter().map(|slot| slot.elements).collect();
        let slot_dtypes = planned.iter().map(|slot| slot.dtype).collect();
        Ok(Self {
            lanes,
            dtype,
            single,
            slot_elements,
            slot_dtypes,
            indices,
            tensor_elements,
        })
    }

    /// Number of logical rows in the arena.
    #[must_use]
    pub(in crate::resident) const fn lanes(&self) -> usize {
        self.lanes
    }

    /// Primary element dtype of this arena's non-wide slots.
    #[must_use]
    pub(in crate::resident) const fn dtype(&self) -> ActivationDtype {
        self.dtype
    }

    /// Single-row tensor (e.g. prompt logits), if any.
    #[must_use]
    pub(in crate::resident) const fn single_row(&self) -> Option<TensorId> {
        self.single
    }

    /// Assigned arena slot index of activation `id`.
    #[must_use]
    pub(in crate::resident) fn slot(&self, id: TensorId) -> Option<usize> {
        self.indices.get(&id).copied()
    }

    /// Element dtype of activation `id`'s slot.
    #[must_use]
    pub(in crate::resident) fn tensor_dtype(&self, id: TensorId) -> Option<ActivationDtype> {
        self.slot(id)
            .and_then(|slot| self.slot_dtypes.get(slot).copied())
    }

    /// Whether activation `id` is stored as BF16 in this arena.
    #[must_use]
    pub(in crate::resident) fn is_bf16(&self, id: TensorId) -> bool {
        self.tensor_dtype(id) == Some(ActivationDtype::Bf16)
    }

    /// Single-row element count of tensor `id` declared by the graph.
    #[must_use]
    pub(in crate::resident) fn row_elements(&self, id: TensorId) -> Option<usize> {
        self.tensor_elements.get(&id).copied()
    }

    /// Total elements in the slot holding activation `id` (`lanes * row_elements`, or
    /// `row_elements` for the single-row tensor).
    #[must_use]
    pub(in crate::resident) fn slot_len(&self, id: TensorId) -> Option<usize> {
        self.slot(id)
            .and_then(|slot| self.slot_elements.get(slot).copied())
    }
}

/// Single-row element count of `id` from `tensors`, without touching any device buffer.
#[must_use]
pub(in crate::resident) fn tensor_elements(tensors: &[TensorSpec], id: TensorId) -> Option<usize> {
    tensors
        .iter()
        .find(|tensor| tensor.id == id)
        .and_then(|tensor| tensor.elements().ok())
}

/// Element count an operator sees for operand `id` at `rows` lanes (with optional `single_row`
/// tensor kept at one row): constants always hold one row; activations hold `rows` rows.
#[must_use]
pub(in crate::resident) fn operand_elements(
    tensors: &[TensorSpec],
    is_constant: bool,
    single_row: Option<TensorId>,
    id: TensorId,
    rows: usize,
) -> Option<usize> {
    let per_row = tensor_elements(tensors, id)?;
    if is_constant || single_row == Some(id) {
        Some(per_row)
    } else {
        per_row.checked_mul(rows)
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
    /// Single-row tensor (e.g. prompt logits) kept at 1 row instead of `lanes`.
    single: Option<TensorId>,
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

    /// Activations a BF16 arena keeps in F32: the logits, and what the expert operators hand each
    /// other. Routes carry expert indices next to their weights, and the expert kernels take and
    /// produce F32; only the island's input and its combined output cross to BF16.
    pub(super) fn wide_tensors(graph: &DataflowGraph) -> BTreeSet<TensorId> {
        let mut wide: BTreeSet<TensorId> = graph.logits.into_iter().collect();
        for node in &graph.nodes {
            let inside = match node.op {
                TensorOp::MoeRoute { .. } => {
                    wide.extend(node.inputs.first());
                    true
                }
                TensorOp::ExpertLinear { .. } => true,
                TensorOp::Silu | TensorOp::Sigmoid | TensorOp::Multiply => {
                    node.inputs.iter().all(|id| wide.contains(id))
                }
                _ => false,
            };
            if inside {
                wide.extend(&node.outputs);
            }
        }
        wide
    }

    /// Weights of the projections whose output stays F32 in a BF16 arena: the head and routers.
    pub(super) fn wide_projections(graph: &DataflowGraph) -> BTreeSet<TensorId> {
        let wide = Self::wide_tensors(graph);
        graph
            .nodes
            .iter()
            .filter(|node| node.op == TensorOp::Linear)
            .filter(|node| node.outputs.iter().any(|id| wide.contains(id)))
            .filter_map(|node| node.inputs.get(1).copied())
            .collect()
    }

    /// Slots after last-consumer reuse at `lanes` rows, with the tensor-to-slot mapping. The
    /// `single` tensor holds one row, and it and a BF16 arena's logits get slots nothing shares.
    fn planned_layout(
        graph: &DataflowGraph,
        lanes: usize,
        single: Option<TensorId>,
        dtype: ActivationDtype,
    ) -> Result<PlannedArena> {
        let mut planned = graph.clone();
        planned.plan_lifetimes()?;
        let wide = match dtype {
            ActivationDtype::F32 => BTreeSet::new(),
            ActivationDtype::Bf16 => Self::wide_tensors(graph),
        };
        let private =
            |id| Some(id) == single || (dtype == ActivationDtype::Bf16 && Some(id) == graph.logits);
        let mut slots: Vec<LiveSlot> = Vec::new();
        let mut indices = BTreeMap::new();
        let mut single_slot = None;
        for lifetime in &planned.lifetimes {
            let element = if wide.contains(&lifetime.tensor) {
                ActivationDtype::F32
            } else {
                dtype
            };
            let private = private(lifetime.tensor);
            let reusable = (!private)
                .then(|| {
                    slots.iter().position(|slot| {
                        slot.last_node < lifetime.first_node
                            && (slot.elements, slot.dtype) == (lifetime.elements, element)
                    })
                })
                .flatten();
            let slot = reusable.unwrap_or_else(|| {
                slots.push(LiveSlot {
                    last_node: 0,
                    elements: lifetime.elements,
                    dtype: element,
                });
                slots.len() - 1
            });
            slots[slot].last_node = if private {
                usize::MAX
            } else {
                lifetime.last_node
            };
            if Some(lifetime.tensor) == single {
                single_slot = Some(slot);
            }
            indices.insert(lifetime.tensor, slot);
        }
        let slots = slots
            .into_iter()
            .enumerate()
            .map(|(index, slot)| {
                let rows = if Some(index) == single_slot { 1 } else { lanes };
                let elements = slot
                    .elements
                    .checked_mul(rows)
                    .ok_or_else(|| Error::invalid("activation size overflow"))?;
                Ok(PlannedSlot {
                    elements,
                    dtype: slot.dtype,
                })
            })
            .collect::<Result<_>>()?;
        Ok((slots, indices))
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

    fn planned_bytes(slots: &[PlannedSlot]) -> Result<usize> {
        slots
            .iter()
            .try_fold(0usize, |sum, slot| {
                sum.checked_add(slot.elements.checked_mul(slot.dtype.bytes_per_element())?)
            })
            .ok_or_else(|| Error::invalid("activation size overflow"))
    }

    fn bytes_for(
        graph: &DataflowGraph,
        lanes: usize,
        single: Option<TensorId>,
        dtype: ActivationDtype,
    ) -> Result<usize> {
        Self::planned_bytes(&Self::planned_layout(graph, lanes, single, dtype)?.0)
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
            single: None,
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
            single: self.single,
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
        let (planned, indices) = Self::planned_layout(graph, lanes, single, self.dtype)?;
        if lanes == 0 || lanes > self.lanes || indices != self.indices {
            return Err(Error::invalid("narrowed arena layout"));
        }
        let slots = self
            .slots
            .iter()
            .zip(&planned)
            .map(|(slot, planned)| {
                let size = planned.elements;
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
            single,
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
        let (planned, indices) = Self::planned_layout(graph, lanes, single, dtype)?;
        if Self::planned_bytes(&planned)? > byte_budget {
            return Err(Error::invalid("device activation budget exceeded"));
        }
        let mut slots = Vec::with_capacity(planned.len());
        for PlannedSlot { elements, dtype } in planned {
            let storage = match dtype {
                ActivationDtype::F32 => SlotStorage::F32(device.tile().zeros::<f32>(elements)?),
                ActivationDtype::Bf16 => SlotStorage::Bf16(device.tile().zeros::<bf16>(elements)?),
            };
            slots.push(Slot::new(storage, 0, elements)?);
        }
        Ok(Self {
            indices,
            slots,
            lanes,
            single,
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
        let wide = Self::wide_tensors(graph);
        let mut peak = 0usize;
        for node in &graph.nodes {
            let needed = if let Some(kind) = AttentionKind::of(node) {
                Self::attention_bridge_elements(kind, node, weights, &sizes)?
            } else {
                match &node.op {
                    TensorOp::ExpertLinear { .. } if !wide.contains(&node.inputs[0]) => {
                        row_elems(node.inputs[0])?
                    }
                    TensorOp::MoeCombine { .. } => row_elems(node.outputs[0])?,
                    TensorOp::Scale if !weights.constants.contains_key(&node.inputs[1]) => {
                        row_elems(node.inputs[1])?
                    }
                    TensorOp::Linear => {
                        let encoded = weights.projection(graph, node).is_some_and(|projection| {
                            !projection.constant_input
                                && projection
                                    .weight
                                    .is_some_and(|weight| weight.dense().is_none())
                        });
                        if encoded {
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
                    _ => 0,
                }
            };
            let scaled = needed
                .checked_mul(lanes)
                .ok_or_else(|| Error::invalid("BF16 bridge size overflow"))?;
            peak = peak.max(scaled);
        }
        Ok(peak)
    }

    fn attention_bridge_elements(
        kind: AttentionKind,
        node: &TensorNode,
        weights: &super::ProgramWeights,
        sizes: &BTreeMap<TensorId, usize>,
    ) -> Result<usize> {
        let row_elems = |id: TensorId| {
            sizes
                .get(&id)
                .copied()
                .ok_or_else(|| Error::invalid("missing bridge tensor size"))
        };
        match kind {
            AttentionKind::Sparse(_) => {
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
                Ok(sum)
            }
            AttentionKind::Dense(_) | AttentionKind::Biased(_)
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
                Ok(kv.max(qo))
            }
            AttentionKind::Dense(_) | AttentionKind::Biased(_) => Ok(0),
        }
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

    /// Element dtype of this arena's slots, apart from the [`Self::wide_tensors`] of a BF16 one.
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

    /// Single-row tensor (e.g. prompt logits), if this arena keeps one at 1 row.
    #[must_use]
    pub(crate) const fn single_row(&self) -> Option<TensorId> {
        self.single
    }

    /// Element dtype of activation `id`'s slot, without borrowing its device storage.
    #[must_use]
    pub(crate) fn tensor_dtype(&self, id: TensorId) -> Option<ActivationDtype> {
        let slot = self.indices.get(&id).copied()?;
        self.slots.get(slot).map(|slot| slot.memory.dtype())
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

    /// Activation `id` in the element type its slot keeps.
    /// # Errors
    /// Rejects tensors which are not graph activations.
    pub(crate) fn float(&self, id: TensorId) -> Result<FloatBuffer<'_>> {
        self.at(self.slot(id)?)?.float()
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

    /// The memory as a kernel operand in the element type it holds.
    /// # Errors
    /// As [`Self::buffer`].
    pub(crate) fn float(&self) -> Result<FloatBuffer<'_>> {
        match self.dtype() {
            ActivationDtype::F32 => self.buffer().map(FloatBuffer::from),
            ActivationDtype::Bf16 => self.buffer_bf16().map(FloatBuffer::from),
        }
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

impl Operand for SlotMemory {
    type Marker = f32;

    fn operand(&self) -> Result<Buffer<'_, f32>> {
        self.buffer()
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

    fn float(&self) -> Result<FloatBuffer<'_>> {
        match self.memory.dtype() {
            ActivationDtype::F32 => self.buffer().map(FloatBuffer::from),
            ActivationDtype::Bf16 => self.buffer_bf16().map(FloatBuffer::from),
        }
    }

    fn memory(&self) -> SlotMemory {
        SlotMemory {
            memory: self.memory.clone(),
            offset: self.offset,
            len: self.len,
        }
    }
}
