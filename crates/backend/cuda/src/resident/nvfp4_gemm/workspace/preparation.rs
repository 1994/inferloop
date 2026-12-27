//! Allocate operands before planning; only captured standalone projections enter search.
use super::{Choice, Fp8Key, ResidentGemmWeightKey, WeightKey, Workspace, scale_tile_bytes};
use crate::buffers::buffer;
use crate::constants::{
    DEFAULT_TILE_COLUMNS, DEFAULT_TILE_ROWS, FP8_BLOCK_COLUMNS, NVFP4_GROUP_SIZE, PREFILL_LANES,
};
use crate::device::vendor_fp8::{BlockGemm, BlockOutput, Gemm};
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{bf16, f4e2m1fnx2, f8e4m3fn};
use crate::mlp::ProjectionWeight;
use crate::resident::ActivationArena;
use crate::resident::ActivationDtype;
use crate::resident::ProgramWeights;
use crate::resident::extent::{bytes_of, elements as product, total};
use crate::resident::nvfp4_gemm::mlp_plan::MlpPlan;
use crate::resident::pool_vendor::pool_vendor_extents;
use crate::resident::projection_lowering::single_lane;
use crate::resident::weights::ActivationQuantization;
use crate::strategy::LinearTiling;
use crate::strategy::projection::vendor_dense;
use crate::tuning::pool_dense;
use crate::tuning::{
    fp8_gemm::{self, library_choice, probe_inputs::Scope as ProbeInputsScope, select},
    projection_budget::{ProjectionKind, ProjectionShape},
    resident_gemm::{self, swiglu},
};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{ExpertPlan, MAX_DENSE_SEGMENT_ROWS, NARROW_GRANULE};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

/// Elements reserved for deterministic multi-row BF16 MMA Split-K partials (`8 * 16 * 4096` = 2 MiB).
const DENSE_SPLIT_SCRATCH_ELEMENTS: usize = 8 * MAX_DENSE_SEGMENT_ROWS * 4096;
/// FP4 activation codes one byte packs.
const FP4_CODES_PER_BYTE: usize = 2;
use infer_ir::{DataflowGraph, TensorOp};

struct SwigluProjection {
    gate: TensorId,
    up: TensorId,
    down: TensorId,
    shape: ProjectionShape,
}
struct Projection {
    weight: TensorId,
    output: TensorId,
    shape: ProjectionShape,
    kind: ProjectionKind,
}
/// Whether a pooled/slot BF16 projection of `shape` can ever reach `Lowering::PoolDense`.
pub(super) const fn pool_dense_eligible(shape: ProjectionShape, priced: bool) -> bool {
    let searchable = if priced {
        pool_dense::supported(shape)
    } else {
        pool_dense::searchable(shape)
    };
    searchable && !single_lane(shape[0], priced)
}

/// Whether a prompt BF16 projection of `shape` can reach `PromptBase`/`PromptTile` rather than
/// being unconditionally routed to `records_precise_sparse` or `cublaslt::Support::record_dense`.
pub(super) const fn prompt_dense_eligible(
    shape: ProjectionShape,
    has_experts: bool,
    delegated_dense: bool,
) -> bool {
    if !pool_dense::prompt_searchable(shape) || has_experts {
        return false;
    }
    let [rows, outputs, columns] = shape;
    let activation_elements = rows.saturating_mul(columns);
    !(delegated_dense
        && vendor_dense(rows, outputs, columns)
        && activation_elements.is_multiple_of(NARROW_GRANULE))
}

/// Elements of the widest sorted route table any routed expert projection of `graph` needs at
/// one of `widths`.
fn expert_routes_elements(graph: &DataflowGraph, widths: &[usize]) -> Result<usize> {
    let mut need = 0;
    for node in &graph.nodes {
        let TensorOp::ExpertLinear {
            experts,
            active,
            input,
            output,
            routed_input,
        } = node.op
        else {
            continue;
        };
        let plan = ExpertPlan {
            experts,
            active,
            rows: output,
            input,
            routed_input,
        };
        for &width in widths {
            let elements = plan
                .sorted_routes_elements(width)
                .ok_or_else(|| Error::invalid("expert route table size"))?;
            need = need.max(elements);
        }
    }
    Ok(need)
}

/// Elements of every buffer a workspace holds for graphs of some widths, except the library's
/// scale tiles ([`scale_tile_bytes`]).
#[derive(Default)]
struct Extents {
    /// FP4 codes and block scales by `(rows, columns)`.
    fp4: BTreeMap<(usize, usize), [usize; 2]>,
    /// FP8 codes and F32 scales by `(rows, columns, scale columns)`.
    fp8: BTreeMap<Fp8Key, [usize; 2]>,
    /// F32 split-K partials of the multi-row dense GEMM.
    split: usize,
    /// F32 elements of the widest sorted expert route table.
    routes: usize,
}

impl Extents {
    fn new(graph: &DataflowGraph, weights: &ProgramWeights, widths: &[usize]) -> Result<Self> {
        let splits = widths
            .iter()
            .any(|width| (2..=MAX_DENSE_SEGMENT_ROWS).contains(width))
            && weights.projections.values().any(|weight| {
                weight.dense().is_some()
                    || matches!(weight, ProjectionWeight::Fp8Block(_, _, Some(_)))
            });
        let mut extents = Self {
            split: if splits {
                DENSE_SPLIT_SCRATCH_ELEMENTS
            } else {
                0
            },
            routes: expert_routes_elements(graph, widths)?,
            ..Self::default()
        };
        for projection in weights.projections_of(graph) {
            let Some(activation) = projection.activation else {
                continue;
            };
            let columns = projection.columns()?;
            for &rows in widths.iter().filter(|&&rows| rows > 0) {
                match activation {
                    ActivationQuantization::Fp8Token => {
                        let scales = match projection.weight {
                            Some(ProjectionWeight::Fp8Block(..)) => columns / FP8_BLOCK_COLUMNS,
                            _ => 1,
                        };
                        extents.fp8.insert(
                            (rows, columns, scales),
                            [product(&[rows, columns])?, product(&[rows, scales])?],
                        );
                    }
                    ActivationQuantization::Fp4(_) => {
                        extents.fp4.insert(
                            (rows, columns),
                            [
                                product(&[rows, columns / FP4_CODES_PER_BYTE])?,
                                product(&[rows, columns / NVFP4_GROUP_SIZE])?,
                            ],
                        );
                    }
                }
            }
        }
        Ok(extents)
    }

    /// The route table shares the split partials' buffer when that is large enough.
    const fn separate_routes(&self) -> usize {
        if self.routes > self.split {
            self.routes
        } else {
            0
        }
    }

    fn bytes(&self) -> Result<u64> {
        total([
            bytes_of::<u8>(self.fp4.values().flatten().copied()),
            bytes_of::<u8>(self.fp8.values().map(|[codes, _]| *codes)),
            bytes_of::<f32>(self.fp8.values().map(|[_, scales]| *scales)),
            bytes_of::<f32>([self.split, self.separate_routes()]),
        ])
    }
}

/// Device bytes a workspace holds for graphs of `widths` rows, of which those up to
/// `library_rows` run library FP4 projections.
/// # Errors
/// Rejects invalid graphs and sizes past the byte range.
pub fn required_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    widths: &[usize],
    library_rows: usize,
) -> Result<u64> {
    total([
        Extents::new(graph, weights, widths)?.bytes(),
        scale_tile_bytes(graph, weights, library_rows),
    ])
}

impl Workspace {
    /// Allocate the split-K partials, and the sorted route table when they cannot hold it.
    fn allocate_scratch(&mut self, device: &CudaDevice, extents: &Extents) -> Result<()> {
        if self.dense_split_scratch.is_none() && extents.split > 0 {
            self.dense_split_scratch = Some(device.tile().zeros::<f32>(extents.split)?);
        }
        let held = match self
            .expert_routes
            .as_ref()
            .or(self.dense_split_scratch.as_ref())
        {
            Some(allocation) => buffer(allocation)?.len(),
            None => 0,
        };
        if extents.routes > held {
            self.expert_routes = Some(device.tile().zeros::<f32>(extents.routes)?);
        }
        Ok(())
    }

    /// Allocate the codes and scales of the shapes this workspace does not hold yet.
    fn allocate_inputs(&mut self, device: &CudaDevice, extents: Extents) -> Result<()> {
        let runtime = device.runtime();
        for (key, [codes, scales]) in extents.fp4 {
            if let Entry::Vacant(entry) = self.buffers.entry(key) {
                entry.insert((
                    runtime.zeros::<f4e2m1fnx2>(codes)?,
                    runtime.zeros::<f8e4m3fn>(scales)?,
                ));
            }
        }
        for (key, [codes, scales]) in extents.fp8 {
            if let Entry::Vacant(entry) = self.fp8.entry(key) {
                entry.insert((
                    runtime.zeros::<f8e4m3fn>(codes)?,
                    runtime.zeros::<f32>(scales)?,
                ));
            }
        }
        Ok(())
    }

    pub(super) fn extend(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        widths: &[usize],
    ) -> Result<()> {
        let extents = Extents::new(graph, weights, widths)?;
        self.allocate_scratch(device, &extents)?;
        let _probe_inputs = ProbeInputsScope::new(device)?;
        self.allocate_inputs(device, extents)?;
        self.prepare_fp8_block(device, graph, weights, widths)?;
        let projections = self.live_projections(graph, weights, widths)?;
        let fused = self.live_swiglu(graph, weights, widths)?;
        for projection in &projections {
            let trials = match projection.kind {
                ProjectionKind::Fp4 => resident_gemm::search_trials(projection.shape),
                ProjectionKind::Fp8 => fp8_gemm::search_trials(projection.shape),
                ProjectionKind::Swiglu | ProjectionKind::PoolDense { .. } => {
                    return Err(Error::invariant("standalone projection kind"));
                }
            };
            weights
                .resident_tuning
                .plan_projection(projection.kind, projection.shape, trials)?;
        }
        for projection in &fused {
            weights.resident_tuning.plan_projection(
                ProjectionKind::Swiglu,
                projection.shape,
                swiglu::search_trials(projection.shape),
            )?;
        }
        let fp4: Vec<_> = projections
            .iter()
            .filter(|projection| projection.kind == ProjectionKind::Fp4)
            .map(|projection| projection.shape)
            .collect();
        self.prepare_library_bf16(device, graph, weights, &fp4)?;
        for projection in projections {
            let [rows, _, columns] = projection.shape;
            if projection.kind == ProjectionKind::Fp8 {
                self.prepare_channel(
                    device,
                    graph,
                    weights,
                    projection.weight,
                    projection.output,
                    columns,
                    &[rows],
                )?;
            } else {
                self.prepare_fp4(device, weights, &projection)?;
            }
        }
        for projection in &fused {
            self.prepare_swiglu(device, weights, projection)?;
        }
        weights.resident_tuning.report_projection_work()
    }

    /// Only actual pooled decode/verify rows enter this search, never prompt or single rows.
    pub(crate) fn prepare_pool_dense(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        rows: usize,
    ) -> Result<()> {
        if rows <= 1 {
            return Ok(());
        }
        self.prepare_pool_rows(device, graph, weights, rows, (false, false))
    }

    /// Search one pool graph's row count, including the one-lane rung a lone request replays.
    /// `delegates` marks the rows of a graph that hands projections to the vendor GEMM; those need
    /// no search.
    pub(crate) fn prepare_pool_rows(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        rows: usize,
        (priced, delegates): (bool, bool),
    ) -> Result<()> {
        let mut projections = Vec::new();
        for projection in weights.projections_of(graph) {
            if projection.constant_input || projection.activation.is_some() {
                continue;
            }
            let Some(ProjectionWeight::Dense(weight)) = projection.weight else {
                continue;
            };
            let id = projection.weight_id;
            let shape = projection.shape(rows)?;
            if !pool_dense_eligible(shape, priced)
                || (delegates && pool_vendor_extents(weights, &projection, rows).is_some())
            {
                continue;
            }
            let tile = weights
                .tiling
                .get(&id)
                .copied()
                .unwrap_or(LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS)?);
            let binding = pool_dense::Binding::new(weight, shape, tile);
            if self.pool_dense_strategies.contains_key(&binding) {
                continue;
            }
            weights.resident_tuning.plan_projection(
                pool_dense::kind(tile),
                shape,
                pool_dense::search_trials(shape),
            )?;
            projections.push((id, shape, tile, binding));
        }
        for (id, shape, tile, binding) in projections {
            let Some(ProjectionWeight::Dense(weight)) = weights.projections.get(&id) else {
                return Err(Error::invariant("pooled dense preparation weight"));
            };
            let choice = pool_dense::select(
                device,
                weight,
                shape,
                tile,
                weights.autotune,
                &weights.resident_tuning,
            );
            self.pool_dense_strategies.insert(binding, choice);
        }
        weights.resident_tuning.report_projection_work()
    }

    /// Measure the output tile of every BF16 projection a prompt graph of `rows` replays.
    pub(crate) fn prepare_prompt_rows(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        rows: usize,
        delegated_dense: bool,
    ) -> Result<()> {
        let has_experts = !weights.expert_banks.is_empty();
        if has_experts {
            return Ok(());
        }
        let tile = LinearTiling::new(DEFAULT_TILE_ROWS, DEFAULT_TILE_COLUMNS)?;
        let mut projections = Vec::new();
        for projection in weights.projections_of(graph) {
            if projection.constant_input || projection.activation.is_some() || projection.is_head()
            {
                continue;
            }
            let Some(ProjectionWeight::Dense(weight)) = projection.weight else {
                continue;
            };
            let shape = projection.shape(rows)?;
            let binding = pool_dense::Binding::new(weight, shape, tile);
            if !prompt_dense_eligible(shape, has_experts, delegated_dense)
                || self.prompt_dense_strategies.contains_key(&binding)
            {
                continue;
            }
            weights.resident_tuning.plan_projection(
                pool_dense::kind(tile),
                shape,
                pool_dense::search_trials_for(pool_dense::Choice::PromptBase, shape),
            )?;
            projections.push((projection.weight_id, shape, binding));
        }
        for (id, shape, binding) in projections {
            let Some(ProjectionWeight::Dense(weight)) = weights.projections.get(&id) else {
                return Err(Error::invariant("prompt dense preparation weight"));
            };
            let choice = pool_dense::select_prompt(
                device,
                weight,
                shape,
                tile,
                weights.autotune,
                &weights.resident_tuning,
            );
            self.prompt_dense_strategies.insert(binding, choice);
        }
        weights.resident_tuning.report_projection_work()
    }

    fn live_swiglu(
        &self,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        widths: &[usize],
    ) -> Result<Vec<SwigluProjection>> {
        let mut fused = Vec::new();
        for &rows in widths.iter().filter(|rows| **rows >= PREFILL_LANES) {
            let plan = MlpPlan::new(graph, weights, (rows, self));
            let projection = |index: usize| {
                weights
                    .projection(graph, &graph.nodes[index])
                    .ok_or_else(|| Error::invariant("fused MLP projection"))
            };
            for (gate, up, down) in plan.fused_projections() {
                let gate = projection(gate)?;
                fused.push(SwigluProjection {
                    gate: gate.weight_id,
                    up: projection(up)?.weight_id,
                    down: projection(down)?.weight_id,
                    shape: gate.shape(rows)?,
                });
            }
        }
        Ok(fused)
    }

    fn prepare_swiglu(
        &mut self,
        device: &CudaDevice,
        weights: &ProgramWeights,
        projection: &SwigluProjection,
    ) -> Result<()> {
        let weight = |id| {
            weights
                .projections
                .get(&id)
                .ok_or_else(|| Error::invariant("SwiGLU projection weight"))
        };
        let scale = |id| match weights.activation_quantization(id) {
            Some(ActivationQuantization::Fp4(scale)) => Ok(scale),
            _ => Err(Error::invariant("SwiGLU activation scale")),
        };
        let pair = (weight(projection.gate)?, weight(projection.up)?);
        let scales = (scale(projection.gate)?, scale(projection.down)?);
        if scales.0.to_bits() != scale(projection.up)?.to_bits() {
            return Err(Error::invariant("SwiGLU shared activation scale"));
        }
        let binding = swiglu::Binding::new(pair, scales, projection.shape)?;
        if self.swiglu_strategies.contains_key(&binding) {
            return Ok(());
        }
        let config = swiglu::select(
            device,
            pair,
            scales,
            projection.shape,
            weights.autotune,
            &weights.resident_tuning,
        );
        self.swiglu_strategies.insert(binding, config);
        Ok(())
    }

    fn live_projections(
        &self,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        widths: &[usize],
    ) -> Result<Vec<Projection>> {
        let mut projections = Vec::new();
        for &rows in widths {
            if rows == 0 {
                continue;
            }
            let mlp = (rows >= PREFILL_LANES).then(|| MlpPlan::new(graph, weights, (rows, self)));
            for (index, node) in graph.nodes.iter().enumerate() {
                let Some(projection) = weights
                    .projection(graph, node)
                    .filter(|projection| projection.activation.is_some())
                else {
                    continue;
                };
                let kind = match projection.weight {
                    Some(ProjectionWeight::Fp4(..))
                        if !mlp.as_ref().is_some_and(|p| p.fuses_projection(index)) =>
                    {
                        ProjectionKind::Fp4
                    }
                    Some(ProjectionWeight::Fp8(..))
                        if !(rows >= PREFILL_LANES && projection.is_head()) =>
                    {
                        ProjectionKind::Fp8
                    }
                    _ => continue,
                };
                projections.push(Projection {
                    weight: projection.weight_id,
                    output: projection.output,
                    kind,
                    shape: projection.shape(rows)?,
                });
            }
        }
        Ok(projections)
    }

    fn prepare_fp4(
        &mut self,
        device: &CudaDevice,
        weights: &ProgramWeights,
        projection: &Projection,
    ) -> Result<()> {
        let [rows, outputs, columns] = projection.shape;
        let weight = weights
            .projections
            .get(&projection.weight)
            .ok_or_else(|| Error::invariant("FP4 preparation weight"))?;
        let scale = *weights
            .input_scales
            .get(&projection.weight)
            .ok_or_else(|| Error::invariant("FP4 preparation scale"))?;
        let key = (
            ResidentGemmWeightKey::new(weight, scale)?,
            rows,
            outputs,
            columns,
        );
        self.strategies.entry(key).or_insert_with(|| {
            resident_gemm::select(
                device,
                weight,
                scale,
                projection.shape,
                weights.autotune,
                &weights.resident_tuning,
            )
        });
        Ok(())
    }

    fn prepare_fp8_block(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        widths: &[usize],
    ) -> Result<()> {
        if !self.vendor_fp8.is_enabled() {
            return Ok(());
        }
        let bf16_arena = weights.activation_dtype == ActivationDtype::Bf16;
        let wide_weights = if bf16_arena {
            ActivationArena::wide_projections(graph)
        } else {
            BTreeSet::new()
        };
        let mut shapes: BTreeMap<ProjectionShape, (TensorId, bool, bool)> = BTreeMap::new();
        for &rows in widths {
            if rows < super::BLOCK_FP8_LT_MIN_ROWS {
                continue;
            }
            for projection in weights.projections_of(graph) {
                if projection.activation.is_none()
                    || (rows >= PREFILL_LANES && projection.is_head())
                    || !matches!(
                        projection.weight,
                        Some(ProjectionWeight::Fp8Block(_, _, Some(_)))
                    )
                {
                    continue;
                }
                let is_wide = !bf16_arena || wide_weights.contains(&projection.weight_id);
                let entry = shapes.entry(projection.shape(rows)?).or_insert((
                    projection.weight_id,
                    false,
                    false,
                ));
                entry.1 |= !is_wide;
                entry.2 |= is_wide;
            }
        }
        if shapes.is_empty() || !self.vendor_fp8.verify_block_support() {
            return Ok(());
        }
        let can_bf16 = bf16_arena && self.vendor_fp8.verify_block_bf16_support();
        let can_f32 = self.vendor_fp8.verify_block_f32_support();
        for (shape, (weight_id, needs_bf16, needs_f32)) in shapes {
            let prepared_bf16 = needs_bf16
                && can_bf16
                && self.prepare_fp8_block_shape(device, weights, shape, weight_id, true)?;
            let want_f32 = needs_f32 || (needs_bf16 && !prepared_bf16);
            if want_f32 && can_f32 {
                let _ = self.prepare_fp8_block_shape(device, weights, shape, weight_id, false)?;
            }
        }
        Ok(())
    }

    fn prepare_fp8_block_shape(
        &mut self,
        device: &CudaDevice,
        weights: &ProgramWeights,
        [rows, outputs, columns]: ProjectionShape,
        weight_id: TensorId,
        bf16_output: bool,
    ) -> Result<bool> {
        let Some(ProjectionWeight::Fp8Block(codes, _, Some(compact))) =
            weights.projections.get(&weight_id)
        else {
            return Ok(false);
        };
        let scale_columns = columns / FP8_BLOCK_COLUMNS;
        let Some((q, qs)) = self.fp8.get(&(rows, columns, scale_columns)) else {
            return Ok(false);
        };
        let (out_f32, out_bf16) = if bf16_output {
            (None, Some(device.runtime().zeros::<bf16>(rows * outputs)?))
        } else {
            (Some(device.runtime().zeros::<f32>(rows * outputs)?), None)
        };
        let output = match (out_bf16.as_ref(), out_f32.as_ref()) {
            (Some(buf), _) => BlockOutput::Bf16(buf.operand()),
            (_, Some(buf)) => BlockOutput::F32(buffer(buf).map_err(device_error)?),
            (None, None) => return Ok(false),
        };
        let gemm = BlockGemm {
            input: buffer(q).map_err(device_error)?,
            input_scales: buffer(qs).map_err(device_error)?,
            weight: buffer(codes).map_err(device_error)?,
            weight_scales: buffer(compact).map_err(device_error)?,
            output,
            extents: [rows, outputs, columns],
        };
        self.vendor_fp8.prepare_block(gemm)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Preparation carries graph weight/output identities and the captured widths before any CUDA scope starts"
    )]
    fn prepare_channel(
        &mut self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        weight_id: TensorId,
        output_id: TensorId,
        columns: usize,
        widths: &[usize],
    ) -> Result<()> {
        if let Some(weight @ ProjectionWeight::Fp8(codes, _)) = weights.projections.get(&weight_id)
        {
            let outputs = graph
                .tensors
                .iter()
                .find(|tensor| tensor.id == output_id)
                .ok_or_else(|| Error::invariant("FP8 output tensor"))?
                .elements()?;
            let weight_key = WeightKey::new(weight)?;
            for &rows in widths {
                // Prompt captures omit the batched vocabulary head and use a single final lane.
                if rows == 0 || (rows >= PREFILL_LANES && Some(output_id) == graph.logits) {
                    continue;
                }
                let key = (weight_key, rows, outputs, columns);
                if self.fp8_strategies.contains_key(&key) {
                    continue;
                }
                let library = self
                    .fp8
                    .get(&(rows, columns, 1))
                    .map(|(q, ..)| {
                        library_choice(
                            device,
                            &mut self.vendor_fp8,
                            buffer(q).map_err(device_error)?,
                            codes,
                            [rows, outputs, columns],
                        )
                    })
                    .transpose()?
                    .flatten();
                let choice = if let Some(choice) = library {
                    choice
                } else if self.vendor_diagnostic {
                    let q = &self
                        .fp8
                        .get(&(rows, columns, 1))
                        .ok_or_else(|| Error::invariant("FP8 diagnostic activation"))?
                        .0;
                    let out = device.runtime().zeros::<f32>(rows * outputs)?;
                    let gemm = Gemm {
                        input: buffer(q).map_err(device_error)?,
                        weight: buffer(codes).map_err(device_error)?,
                        output: buffer(&out).map_err(device_error)?,
                        extents: [rows, outputs, columns],
                    };
                    if let Err(error) = self.vendor_fp8.prepare(gemm) {
                        tracing::warn!(target: "infer::tuning", %error, "FP8 diagnostic preparation rejected: native fallback");
                    }
                    Choice::baseline(rows)
                } else {
                    select(
                        device,
                        &mut self.vendor_fp8,
                        weight,
                        [rows, outputs, columns],
                        weights.autotune,
                        &weights.resident_tuning,
                    )
                };
                self.fp8_strategies.insert(key, choice);
                if library.is_some() {
                    weights
                        .resident_tuning
                        .complete_projection(ProjectionKind::Fp8, [rows, outputs, columns])?;
                }
            }
        }
        Ok(())
    }
}
