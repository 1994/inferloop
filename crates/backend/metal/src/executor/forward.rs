use super::dispatch_policy::{AttentionRoute, DeltaLaunch, RopeLaunch};
use super::hazards::{Access, Hazards};
use super::pass::PassTables;
use super::{MetalBackend, Sequence};
use crate::catalog::{
    ATTENTION_GQA_VECTOR, ATTENTION_GQA_WIDE, ATTENTION_PER_ROW, ATTENTION_PREFILL_BLOCKED,
    ATTENTION_SHARED_HEADS, ENCODER_ATTENTION_BIDIR, ENCODER_PROJECTION_MATRIX,
    ENCODER_PROJECTION_VECTOR, PROJECTION_BLOCKS_MATRIX, PROJECTION_BLOCKS_VECTOR,
    PROJECTION_DENSE_MATRIX, PROJECTION_DENSE_SCALAR, PROJECTION_DENSE_VECTOR, catalog,
};
use crate::constants::{
    ATTENTION_BLOCK_DIMS, ATTENTION_BLOCK_PAGE_STEP, BIDIR_ATTENTION_LANE_DIMS,
    BIDIR_ATTENTION_SIMDGROUPS, GEMV_OUTPUTS, GEMV_SIMDGROUPS, GEMV_VECTOR, K_BLOCK_VALUES,
    LEGACY_BLOCK_VALUES, MAX_DEPTH_SOURCES, MAX_SIMDGROUPS, MMA_DEPTH, NORM_MAX_THREADS,
    SIMD_LANES, WIDE_BLOCK_VALUES,
};
use crate::device::primitives::MetalBuffer;
use crate::device::{
    Bindings, Bound, Dispatch, MetalDevice, Pipeline, RowTables, buffer_barrier, storage_label,
};
use infer_core::{Error, Result, TensorId};
use infer_executor::KvElement;
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellScenario, CellSource, CellTarget, KernelCatalog, KernelCell,
    NumericProfile, Phase,
};
use infer_ir::{
    DType, ExecutionTask, FusedRegion, FusedRegionKind, FusedRun, GroupedIntFormat,
    KernelDispatchEntry, KvCacheEncoding, OutputReadout, PlanStep, Pooling, PrecisionPlan,
    TensorLayout, TensorNode, TensorOp,
};
use infer_kernel_api::abi::{
    AttentionArgs, BinaryFunction, DeltaArgs, EXPERT_BANK_SLOT, EXPERT_SCALE_SLOT,
    ExpertLinearArgs, GreedyTokenArgs, INPUT_SLOTS, KvAppendArgs, LinearArgs, NodeArgs,
    PageGeometry, RowSpan, ScaleConstArgs, StorageEncoding,
};
use metal::{Buffer, MTLResourceUsage, ResourceRef};
use std::array::from_fn;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::ops::Range;

/// Rows left of a prompt below which a snapshot a few rows back serves as well as a new one.
const MIN_SPLIT_ROWS: usize = 64;

/// Which token row a node of the logits head computes when a pass reads only the last row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadRow {
    /// Reads the last row of full-row inputs (`first_row` is the pass's last row).
    Last,
    /// Reads the single row an earlier head node wrote (`first_row` is zero).
    Chained,
}

pub(super) struct ForwardNode {
    inputs: [Buffer; INPUT_SLOTS],
    /// Launches in order; a KV append writes the pool and binds the shared dummy as output.
    dispatches: Vec<NodeDispatch>,
    state: Option<TensorId>,
    pub(super) head: Option<HeadRow>,
    /// Buffers the node's kernels reach only through an address table (a depth mix's sources).
    indirect: Vec<Buffer>,
    /// What every launch of the node reads: its bound inputs, indirect sources and state.
    reads: Box<[Access]>,
}
struct NodeDispatch {
    dispatch: Dispatch,
    pub(super) output: Buffer,
    /// What the launch writes: its output (unless the shared dummy) and the node's state.
    writes: Box<[Access]>,
}
type DispatchStep = (Pipeline, Vec<u32>, u32, u64);

fn stream_and_ple_dispatch(args: &NodeArgs) -> Result<Vec<DispatchStep>> {
    Ok(match args {
        NodeArgs::StreamBroadcast(a) => vec![(
            Pipeline::StreamBroadcast,
            a.words().into(),
            a.streams
                .checked_mul(a.hidden)
                .ok_or_else(|| Error::invalid("stream broadcast width overflow"))?,
            0,
        )],
        NodeArgs::GroupedRmsNorm(a) => {
            let (_, threads) = norm_groups(a.streams * a.head_dim, a.head_dim);
            vec![(
                Pipeline::GroupedRmsNorm,
                a.words().into(),
                a.streams,
                threads,
            )]
        }
        NodeArgs::StreamGateMean(a) => {
            vec![(Pipeline::StreamGateMean, a.words().into(), a.hidden, 0)]
        }
        NodeArgs::StreamScatterAdd(a) => vec![(
            Pipeline::StreamScatterAdd,
            a.words().into(),
            a.streams
                .checked_mul(a.hidden)
                .ok_or_else(|| Error::invalid("stream scatter width overflow"))?,
            0,
        )],
        NodeArgs::PleEmbed(a) => vec![(Pipeline::PleEmbed, a.words().into(), a.width, 0)],
        NodeArgs::PleGate(a) => {
            let (_, threads) = norm_groups(a.streams * a.hidden, a.hidden);
            vec![(Pipeline::PleGate, a.words().into(), a.streams, threads)]
        }
        NodeArgs::DilatedConv(a) => vec![(Pipeline::DilatedConv, a.words().into(), a.channels, 0)],
        NodeArgs::CausalConv1d(a) => {
            vec![(Pipeline::CausalConv1d, a.words().into(), a.out_channels, 0)]
        }
        NodeArgs::CausalConvTranspose1d(a) => vec![(
            Pipeline::CausalConvTranspose1d,
            a.words().into(),
            a.out_channels,
            0,
        )],
        NodeArgs::SnakeBeta(a) => vec![(Pipeline::SnakeBeta, a.words().into(), a.channels, 0)],
        _ => {
            return Err(Error::invariant(
                "unexpected multi-stream residual or PLE dispatch",
            ));
        }
    })
}

/// The launches of the block-residual operators.
fn block_residual_dispatch(args: &NodeArgs) -> Result<Vec<DispatchStep>> {
    Ok(match args {
        NodeArgs::ShortConv(a) => {
            vec![(Pipeline::ShortConv, a.words().into(), a.channels, 0)]
        }
        NodeArgs::DepthMix(parts) => parts
            .iter()
            .map(|part| {
                let (_, threads) = norm_groups(part.hidden, part.hidden);
                (Pipeline::DepthMix, part.words().into(), 1, threads)
            })
            .collect(),
        NodeArgs::HeadClip(a) => {
            let (groups, threads) = norm_groups(a.width, a.head_dim);
            vec![(Pipeline::HeadClip, a.words().into(), groups, threads)]
        }
        NodeArgs::Softcap(a) => vec![(Pipeline::Softcap, a.words().into(), a.width, 0)],
        NodeArgs::SoftcapGlu(a) => {
            vec![(Pipeline::SoftcapGlu, a.words().into(), a.width, 0)]
        }
        NodeArgs::GatedUpdate(a) => {
            vec![(Pipeline::GatedUpdate, a.words().into(), a.width, 0)]
        }
        _ => return Err(Error::invariant("unexpected block-residual dispatch")),
    })
}

/// What one run of a pass reads back: its hidden rows, and the logits of pass row `row` when
/// `logits` is set, reduced on the device to a plain-greedy token in slot `greedy` when present.
pub(super) struct Readout {
    pub chunk: Range<usize>,
    pub row: usize,
    pub logits: bool,
    pub greedy: Option<usize>,
}

impl MetalBackend {
    pub(super) fn prepare_forward(&mut self) -> Result<()> {
        let pages = PageGeometry {
            page_tokens: self.executor.backend.config.block_size,
            pool_pages: self.executor.arena.kv_capacity(),
        };
        let caps = &self.description.capabilities;
        let precision = inferred_precision(&self.executor.backend.weight_formats);
        let (plan, report) = infer_compiler::plan_graph(
            Some(&self.executor.model),
            &self.executor.graph,
            &precision,
            caps,
        )?;
        let mut prepared = Vec::with_capacity(self.executor.graph.nodes.len());
        for entry in &plan.steps {
            match &entry.step {
                &PlanStep::Single { node } => {
                    prepared.push(self.prepare_node(&self.executor.graph.nodes[node], pages)?);
                }
                PlanStep::Fused(region) => {
                    self.prepare_region(region.as_ref(), pages, &mut prepared)?;
                }
            }
        }
        let kernel_catalog = catalog()?;
        let cell_target = self.cell_target();
        self.executor.backend.kernel_dispatches = summarize_dispatches(
            &self.executor.graph.nodes,
            &prepared,
            &self.executor.backend.weight_formats,
            &kernel_catalog,
            &cell_target,
            self.executor.backend.config.kv_cache,
            self.executor.backend.config.block_size,
        );
        self.executor.backend.compile_report = Some(report);
        self.executor.backend.forward_nodes = prepared;
        Ok(())
    }

    fn prepare_region(
        &self,
        region: &FusedRegion,
        pages: PageGeometry,
        prepared: &mut Vec<ForwardNode>,
    ) -> Result<()> {
        match &region.kind {
            FusedRegionKind::GatedProduct(run) => {
                prepared.push(self.prepare_fused(&FusedRun::GatedProduct(*run))?);
                for _ in 1..region.nodes.len() {
                    prepared.push(self.absorbed());
                }
            }
            FusedRegionKind::SigmoidGatedNorm(run) => {
                prepared.push(self.prepare_fused(&FusedRun::SigmoidGatedNorm(*run))?);
                for _ in 1..region.nodes.len() {
                    prepared.push(self.absorbed());
                }
            }
            FusedRegionKind::LastRowHead(chain) => {
                let mut linear =
                    self.prepare_node(&self.executor.graph.nodes[chain.linear_node], pages)?;
                linear.head = Some(HeadRow::Last);
                let mut logits =
                    self.prepare_node(&self.executor.graph.nodes[chain.logits_node], pages)?;
                logits.head = Some(HeadRow::Chained);
                prepared.push(linear);
                prepared.push(logits);
            }
            FusedRegionKind::NormProjection(_)
            | FusedRegionKind::NormConsumer(_)
            | FusedRegionKind::SiblingProjections(_)
            | FusedRegionKind::ElementwiseChain(_)
            | FusedRegionKind::StreamGateProjection(_)
            | FusedRegionKind::DepthMixNorm(_)
            | FusedRegionKind::GatedAddScatter(_)
            | FusedRegionKind::ScatterNorm(_)
            | FusedRegionKind::ScaledSilu(_)
            | FusedRegionKind::ScaleSplitSilu(_)
            | FusedRegionKind::ScalePairSilu(_)
            | FusedRegionKind::ExpertDownCombine(_)
            | FusedRegionKind::ExpertSwiGLU(_)
            | FusedRegionKind::RouteExpertSwiGLU(_)
            | FusedRegionKind::AttentionInputs(_)
            | FusedRegionKind::NormRope(_) => {
                for &member in &region.nodes {
                    prepared.push(self.prepare_node(&self.executor.graph.nodes[member], pages)?);
                }
            }
        }
        Ok(())
    }

    fn prepare_node(&self, node: &TensorNode, pages: PageGeometry) -> Result<ForwardNode> {
        if matches!(node.op, TensorOp::DepthMix { .. }) {
            return self.prepare_depth_mix(node, pages);
        }
        // An expert projection binds its activation, routes and the bank that replaced its first
        // expert's buffer at load.
        let bound = if matches!(node.op, TensorOp::ExpertLinear { .. }) {
            node.inputs
                .get(..=EXPERT_BANK_SLOT)
                .ok_or_else(|| Error::invalid("expert projection without experts"))?
        } else {
            &node.inputs
        };
        if node.states.len() > 1 {
            return Err(Error::unsupported("Metal forward binding capacity"));
        }
        let head = self
            .executor
            .graph
            .logits
            .is_some_and(|id| node.outputs.contains(&id))
            .then_some(HeadRow::Last);
        let (mut inputs, storage) = self.bind(bound)?;
        let outputs = self.outputs(&node.outputs);
        let mut args = NodeArgs::lower(node, &self.executor.specs, &storage, pages)?;
        if let NodeArgs::ExpertLinear(expert) = &mut args
            && let Some(scales) = bound
                .get(EXPERT_BANK_SLOT)
                .and_then(|bank| self.executor.backend.expert_scales.get(bank))
        {
            expert.scaled = 1;
            inputs[EXPERT_SCALE_SLOT] = scales.clone();
        }
        let dispatches = self.dispatches(args, &outputs)?;
        Ok(self.forward_node(
            inputs,
            dispatches,
            node.states.first().copied(),
            head,
            Vec::new(),
        ))
    }

    /// A depth mix binds its query weights and a table of its sources' device addresses, since
    /// its source count is unbounded by the input slots.
    fn prepare_depth_mix(&self, node: &TensorNode, pages: PageGeometry) -> Result<ForwardNode> {
        let (queries, sources) = node
            .inputs
            .split_first()
            .ok_or_else(|| Error::invalid("depth mix without queries"))?;
        if sources.is_empty() || sources.len() as u64 > MAX_DEPTH_SOURCES {
            return Err(Error::unsupported("Metal depth mix source count"));
        }
        let indirect = self.outputs(sources);
        let mut words = Vec::with_capacity(2 * indirect.len());
        for buffer in &indirect {
            // A device address is stored little-endian as two words.
            let address = buffer.gpu_address().to_le_bytes();
            for half in address.as_chunks::<{ size_of::<u32>() }>().0 {
                words.push(u32::from_le_bytes(*half));
            }
        }
        let (mut inputs, mut storage) = self.bind(&[*queries])?;
        inputs[1] = self.executor.device.upload_indices(&words)?;
        storage.push(StorageEncoding::F32);
        let outputs = self.outputs(&node.outputs);
        let dispatches = self.dispatches(
            NodeArgs::lower(node, &self.executor.specs, &storage, pages)?,
            &outputs,
        )?;
        Ok(self.forward_node(inputs, dispatches, None, None, indirect))
    }

    /// One kernel for a whole fused run, bound to the run's inputs and output.
    fn prepare_fused(&self, run: &FusedRun) -> Result<ForwardNode> {
        let (inputs, storage) = self.bind(&run.inputs())?;
        let outputs = self.outputs(&[run.output()]);
        let dispatches = self.dispatches(
            NodeArgs::lower_fused(run, &self.executor.specs, &storage)?,
            &outputs,
        )?;
        Ok(self.forward_node(inputs, dispatches, None, None, Vec::new()))
    }

    /// Assembles a prepared node with the accesses its launches make, for concurrent passes.
    fn forward_node(
        &self,
        inputs: [Buffer; INPUT_SLOTS],
        mut dispatches: Vec<NodeDispatch>,
        state: Option<TensorId>,
        head: Option<HeadRow>,
        indirect: Vec<Buffer>,
    ) -> ForwardNode {
        let dummy = Access::buffer(&self.executor.backend.dummy);
        let state_access = state.map(Access::State);
        let reads = inputs
            .iter()
            .chain(&indirect)
            .map(Access::buffer)
            .filter(|access| *access != dummy)
            .chain(state_access)
            .collect();
        for launch in &mut dispatches {
            launch.writes = Some(Access::buffer(&launch.output))
                .filter(|access| *access != dummy)
                .into_iter()
                .chain(state_access)
                .collect();
        }
        ForwardNode {
            inputs,
            dispatches,
            state,
            head,
            indirect,
            reads,
        }
    }

    /// A node whose work an earlier fused run already launched.
    fn absorbed(&self) -> ForwardNode {
        ForwardNode {
            inputs: from_fn(|_| self.executor.backend.dummy.clone()),
            dispatches: Vec::new(),
            state: None,
            head: None,
            indirect: Vec::new(),
            reads: Box::default(),
        }
    }

    /// The buffers bound to input slots `ids` (the shared dummy past them) and their storage.
    fn bind(&self, ids: &[TensorId]) -> Result<([Buffer; INPUT_SLOTS], Vec<StorageEncoding>)> {
        if ids.len() > INPUT_SLOTS {
            return Err(Error::unsupported("Metal forward binding capacity"));
        }
        let inputs = from_fn(|i| {
            ids.get(i).map_or_else(
                || self.executor.backend.dummy.clone(),
                |id| {
                    self.executor.backend.weights.get(id).map_or_else(
                        || self.executor.backend.scratch[self.executor.backend.slots[id]].clone(),
                        Clone::clone,
                    )
                },
            )
        });
        let storage = ids
            .iter()
            .map(|id| {
                self.executor
                    .backend
                    .weight_formats
                    .get(id)
                    .copied()
                    .unwrap_or_default()
            })
            .collect();
        Ok((inputs, storage))
    }

    fn outputs(&self, ids: &[TensorId]) -> Vec<Buffer> {
        ids.iter()
            .map(|id| self.executor.backend.scratch[self.executor.backend.slots[id]].clone())
            .collect()
    }

    fn dispatch_plan(&self, args: NodeArgs) -> Result<Vec<DispatchStep>> {
        Ok(match args {
            NodeArgs::Embedding(a) => {
                if block_values(StorageEncoding::unpack(a.encodings, 0)?)
                    .is_some_and(|values| !a.width.is_multiple_of(values))
                {
                    return Err(Error::invalid("embedding width is not whole stored blocks"));
                }
                vec![(Pipeline::Embedding, a.words().into(), a.width, 0)]
            }
            NodeArgs::Linear(a) => vec![linear(a)?],
            NodeArgs::Norm(a) => {
                let (groups, threads) = norm_groups(a.width, a.head_dim);
                vec![(Pipeline::Norm, a.words().into(), groups, threads)]
            }
            NodeArgs::LayerNorm(a) => {
                let (groups, threads) = norm_groups(a.width, a.width);
                vec![(Pipeline::LayerNorm, a.words().into(), groups, threads)]
            }
            NodeArgs::Bias(a) => vec![(Pipeline::Bias, a.words().into(), a.width, 0)],
            NodeArgs::MediaFeature(a) => {
                vec![(Pipeline::MediaFeature, a.words().into(), a.width, 0)]
            }
            NodeArgs::Split(parts) => parts
                .iter()
                .map(|part| (Pipeline::Split, part.words().into(), part.width, 0))
                .collect(),
            NodeArgs::Rope(a) => {
                let launch = RopeLaunch::select(&a)?;
                vec![(Pipeline::Rope, a.words().into(), launch.items, 0)]
            }
            NodeArgs::Attention { append, attention } => attention_dispatch(
                &self.executor.device,
                self.executor.kv_element(),
                append,
                attention,
            )?,
            NodeArgs::Conv(a) => vec![(Pipeline::Conv, a.words().into(), a.channels, 0)],
            NodeArgs::Delta(a) => {
                let (pipeline, launch) = match self.blocked_delta(&a) {
                    Some((_, launch)) => (Pipeline::DeltaStep, launch),
                    None => (Pipeline::Delta, DeltaLaunch::select(&a)?),
                };
                vec![(pipeline, a.words().into(), launch.groups, launch.threads)]
            }
            NodeArgs::GatedNorm(a) => {
                let (groups, threads) = norm_groups(a.width, a.head_dim);
                vec![(Pipeline::GatedNorm, a.words().into(), groups, threads)]
            }
            NodeArgs::Unary(a) => vec![(Pipeline::Unary, a.words().into(), a.width, 0)],
            NodeArgs::Binary(a) => {
                if a.function == BinaryFunction::Subtract.code() {
                    return Err(Error::unsupported("Metal binary subtract"));
                }
                vec![(Pipeline::Binary, a.words().into(), a.width, 0)]
            }
            NodeArgs::Concat(_) => return Err(Error::unsupported("Metal concat")),
            NodeArgs::ShortConv(_)
            | NodeArgs::DepthMix(_)
            | NodeArgs::HeadClip(_)
            | NodeArgs::Softcap(_)
            | NodeArgs::SoftcapGlu(_)
            | NodeArgs::GatedUpdate(_) => block_residual_dispatch(&args)?,
            NodeArgs::GatedProduct(a) => {
                vec![(Pipeline::GatedProduct, a.words().into(), a.width, 0)]
            }
            NodeArgs::MoeRoute(a) => vec![(Pipeline::MoeRoute, a.words().into(), 1, SIMD_LANES)],
            NodeArgs::ExpertLinear(a) => vec![expert(a)?],
            NodeArgs::MoeCombine(a) => vec![(Pipeline::MoeCombine, a.words().into(), a.hidden, 0)],
            NodeArgs::Scale(a) => vec![(Pipeline::Scale, a.words().into(), a.width, 0)],
            NodeArgs::ScaleConst(a) => vec![(Pipeline::ScaleConst, a.words().into(), a.width, 0)],
            NodeArgs::UnitNorm(a) => {
                let (groups, threads) = norm_groups(a.width, a.head_dim);
                vec![(Pipeline::UnitNorm, a.words().into(), groups, threads)]
            }
            NodeArgs::BidirectionalAttention(a) => {
                if u64::from(a.head_dim) > BIDIR_ATTENTION_LANE_DIMS * SIMD_LANES {
                    return Err(Error::unsupported(
                        "Metal bidirectional attention head_dim above 512",
                    ));
                }
                vec![(
                    Pipeline::BidirectionalAttention,
                    a.words().into(),
                    a.query_heads,
                    BIDIR_ATTENTION_SIMDGROUPS * SIMD_LANES,
                )]
            }
            NodeArgs::StreamBroadcast(_)
            | NodeArgs::GroupedRmsNorm(_)
            | NodeArgs::StreamGateMean(_)
            | NodeArgs::StreamScatterAdd(_)
            | NodeArgs::PleEmbed(_)
            | NodeArgs::PleGate(_)
            | NodeArgs::DilatedConv(_)
            | NodeArgs::CausalConv1d(_)
            | NodeArgs::CausalConvTranspose1d(_)
            | NodeArgs::SnakeBeta(_) => stream_and_ple_dispatch(&args)?,
        })
    }

    /// [`DeltaLaunch::blocked`] where the device runs its threadgroups.
    fn blocked_delta(&self, args: &DeltaArgs) -> Option<(Pipeline, DeltaLaunch)> {
        let device = &self.executor.device;
        DeltaLaunch::blocked(args).filter(|(pipeline, launch)| {
            launch.threads <= device.max_threads(*pipeline)
                && launch.threads <= device.max_threads(Pipeline::DeltaStep)
        })
    }

    /// Metal launch geometry for a lowered node: per token row, either grid work items or
    /// threadgroups of a chosen width for the cooperative kernels.
    fn dispatches(&self, args: NodeArgs, outputs: &[Buffer]) -> Result<Vec<NodeDispatch>> {
        let (columns, matrix, experts) = match &args {
            NodeArgs::Linear(a) => (
                a.outputs as usize,
                u64::from(a.inputs)
                    .is_multiple_of(MMA_DEPTH)
                    .then(|| StorageEncoding::unpack(a.encodings, 1))
                    .transpose()?
                    .map(Pipeline::LinearMatrix),
                None,
            ),
            NodeArgs::ExpertLinear(a) => (
                a.outputs as usize,
                u64::from(a.inputs)
                    .is_multiple_of(MMA_DEPTH)
                    .then(|| StorageEncoding::unpack(a.encodings, EXPERT_BANK_SLOT))
                    .transpose()?
                    .map(Pipeline::ExpertMatrix),
                Some(a.experts),
            ),
            _ => (0, None, None),
        };
        let long_runs = match &args {
            NodeArgs::Delta(a) => self.blocked_delta(a),
            _ => None,
        };
        let plan = self.dispatch_plan(args)?;
        let mut next_output = outputs.iter();
        let mut previous: Option<Buffer> = None;
        plan.into_iter()
            .map(|(pipeline, words, items, threads)| {
                if threads > self.executor.device.max_threads(pipeline) {
                    return Err(Error::unsupported(
                        "Metal threadgroup exceeds the pipeline's thread limit",
                    ));
                }
                let output = if pipeline.writes_state_only() {
                    self.executor.backend.dummy.clone()
                } else if pipeline.shares_output() {
                    previous
                        .clone()
                        .ok_or_else(|| Error::invariant("shared launch output"))?
                } else {
                    next_output
                        .next()
                        .cloned()
                        .ok_or_else(|| Error::invariant("dataflow node output"))?
                };
                previous = Some(output.clone());
                let mut dispatch = if threads == 0 {
                    Dispatch::new(pipeline, &words, items as usize)?
                } else {
                    Dispatch::grouped(pipeline, &words, items as usize, threads)?
                }
                .with_columns(columns);
                dispatch = match (matrix, experts) {
                    (Some(matrix), Some(experts)) => {
                        dispatch.with_expert_matrix(matrix, experts)?
                    }
                    (Some(matrix), None) => dispatch.with_matrix(matrix)?,
                    (None, _) => dispatch,
                };
                if let Some((long_pipeline, long)) = long_runs {
                    dispatch = dispatch.with_long_runs(
                        long_pipeline,
                        long.groups as usize,
                        long.threads,
                    )?;
                }
                Ok(NodeDispatch {
                    dispatch,
                    output,
                    writes: Box::default(),
                })
            })
            .collect()
    }

    /// Encodes node `index`'s launches over `span`, reading the pass's tables.
    pub(super) fn encode_node(
        &self,
        encoder: &metal::ComputeCommandEncoderRef,
        node: &ForwardNode,
        tables: &PassTables,
        index: usize,
        span: RowSpan,
        hazards: &mut Hazards,
    ) -> Result<usize> {
        let inputs = node.inputs.each_ref().map(|b| &**b);
        if !node.indirect.is_empty() {
            let resources: Vec<&ResourceRef> = node.indirect.iter().map(|b| &***b).collect();
            encoder.use_resources(&resources, MTLResourceUsage::Read);
        }
        let state = match (
            node.state
                .and_then(|id| self.executor.arena.kv_buffer(id))
                .map(MetalBuffer::raw),
            tables.states[index],
        ) {
            (Some(pool), _) => Bound::whole(pool),
            (None, Some(offset)) => Bound {
                buffer: &tables.tables,
                offset,
            },
            (None, None) => Bound::whole(&self.executor.backend.dummy),
        };
        let row_tables = RowTables {
            pages: Bound {
                buffer: &tables.pages,
                offset: tables.pages_offset,
            },
            rows: Bound {
                buffer: &tables.tables,
                offset: tables.rows,
            },
            runs: Bound {
                buffer: &tables.tables,
                offset: tables.runs,
            },
        };
        for launch in &node.dispatches {
            if hazards.admit(&node.reads, &launch.writes) {
                buffer_barrier(encoder);
            }
            self.executor.device.encode(
                encoder,
                &launch.dispatch,
                &Bindings {
                    inputs: &inputs,
                    state,
                    output: &launch.output,
                    dummy: &self.executor.backend.dummy,
                    tables: row_tables,
                },
                span,
            )?;
        }
        Ok(node.dispatches.len())
    }

    /// Copies a chunk's hidden rows and, when computed, its logits from the scratch slots, where
    /// the chunk's first row sits at token row `row`.
    pub(super) fn encode_readout(
        &self,
        command: &metal::CommandBufferRef,
        s: &Sequence,
        readout: Readout,
    ) -> Result<()> {
        let Readout {
            chunk,
            row,
            logits,
            greedy,
        } = readout;
        let hidden = self
            .executor
            .graph
            .hidden
            .ok_or_else(|| Error::invariant("compiled hidden"))?;
        let hidden_width = self.executor.model.embedding_width();
        let source = &self.executor.backend.scratch[self.executor.backend.slots[&hidden]];
        if matches!(s.record.readout, OutputReadout::Pooled(Pooling::Mean)) {
            let width = super::u32_size(hidden_width)?;
            let count = super::u32_size(chunk.len())?;
            let first_row = super::u32_size(row)?;
            #[expect(
                clippy::cast_precision_loss,
                reason = "Chunk length is bounded by model context far below 2^24"
            )]
            let inv_count = 1.0 / count as f32;
            let args = ScaleConstArgs {
                width,
                scale: inv_count,
            };
            let dispatch = Dispatch::new(Pipeline::PoolMean, &args.words(), hidden_width)?;
            let dummy = Bound::whole(&self.executor.backend.dummy);
            let encoder = command.new_compute_command_encoder();
            let result = self.executor.device.encode(
                encoder,
                &dispatch,
                &Bindings {
                    inputs: &[source],
                    state: dummy,
                    output: s.hidden.raw(),
                    dummy: &self.executor.backend.dummy,
                    tables: RowTables {
                        pages: dummy,
                        rows: dummy,
                        runs: dummy,
                    },
                },
                RowSpan {
                    rows: count,
                    first_row,
                    runs: 1,
                },
            );
            encoder.end_encoding();
            result?;
        } else {
            let (source_offset, destination_offset, rows) =
                if s.record.readout == OutputReadout::Full {
                    (row * hidden_width, chunk.start * hidden_width, chunk.len())
                } else {
                    ((row + chunk.len() - 1) * hidden_width, 0, 1)
                };
            MetalDevice::copy_range(
                command,
                source,
                source_offset,
                s.hidden.raw(),
                destination_offset,
                rows * hidden_width,
            )?;
        }
        if logits {
            let id = self
                .executor
                .graph
                .logits
                .ok_or_else(|| Error::invariant("compiled logits"))?;
            MetalDevice::copy_range(
                command,
                &self.executor.backend.scratch[self.executor.backend.slots[&id]],
                row * self.executor.model.vocab_size,
                s.logits.raw(),
                0,
                self.executor.model.vocab_size,
            )?;
            if let Some(slot) = greedy {
                self.encode_greedy(
                    command,
                    &self.executor.backend.scratch[self.executor.backend.slots[&id]],
                    row,
                    slot,
                )?;
            }
        }
        Ok(())
    }

    /// Reduces logits row `row` of `logits` to its plain-greedy token in `slot` of `greedy`.
    fn encode_greedy(
        &self,
        command: &metal::CommandBufferRef,
        logits: &Buffer,
        row: usize,
        slot: usize,
    ) -> Result<()> {
        let args = GreedyTokenArgs {
            vocab: super::u32_size(self.executor.model.vocab_size)?,
            slot: super::u32_size(slot)?,
        };
        let threads = MAX_SIMDGROUPS * SIMD_LANES;
        let dispatch = Dispatch::grouped(Pipeline::GreedyToken, &args.words(), 1, threads)?;
        let dummy = Bound::whole(&self.executor.backend.dummy);
        let encoder = command.new_compute_command_encoder();
        let result = self.executor.device.encode(
            encoder,
            &dispatch,
            &Bindings {
                inputs: &[logits],
                state: dummy,
                output: self.executor.greedy.raw(),
                dummy: &self.executor.backend.dummy,
                tables: RowTables {
                    pages: dummy,
                    rows: dummy,
                    runs: dummy,
                },
            },
            RowSpan {
                rows: 1,
                first_row: super::u32_size(row)?,
                runs: 1,
            },
        );
        encoder.end_encoding();
        result
    }

    /// The next layer-major chunk of `task`'s tokens `start..end`. With prefix caching, a chunk
    /// stops at the last block boundary before its end and publishes a snapshot there, which a
    /// longer or identical prompt can continue from. Every split reads all weights again for a few
    /// rows, so three chunks stay whole: one inside a prompt that ends on a block already, one
    /// before a conversation boundary that is still ahead, and a short rest that starts at a
    /// snapshot.
    pub(super) fn next_chunk(
        &self,
        task: &ExecutionTask,
        start: usize,
        end: usize,
    ) -> Result<Range<usize>> {
        let config = &self.executor.backend.config;
        let ends_on_block =
            task.tokens.readout() == OutputReadout::None && end.is_multiple_of(config.block_size);
        let splits = config.prefix_budget() > 0
            && !ends_on_block
            && task.next_prefix.is_none()
            && !(end.saturating_sub(start) < MIN_SPLIT_ROWS && self.snapshot_at(task, start)?);
        let prefix_block = splits.then_some(config.block_size);
        Ok(infer_executor::next_prefill_chunk(
            start,
            end,
            self.executor.backend.config.prefill_chunk_tokens,
            prefix_block,
        ))
    }

    /// Whether the state of `task`'s sequence after `position` tokens is already cached.
    fn snapshot_at(&self, task: &ExecutionTask, position: usize) -> Result<bool> {
        let Some(sequence) = self.executor.arena.sequence(task.state) else {
            return Ok(false);
        };
        let tokens = task.tokens.prefix(&sequence.record.tokens, position)?;
        Ok(self.executor.arena.holds_prefix(&tokens))
    }
}

/// Launch steps for a causal paged attention node (append, GQA/per-row decode, optional blocked prompt).
fn attention_dispatch(
    gpu: &MetalDevice,
    kv_element: KvElement,
    append: KvAppendArgs,
    attention: AttentionArgs,
) -> Result<Vec<DispatchStep>> {
    let lines = Pipeline::AttentionHeads(kv_element, attention.head_dim);
    let hosts_lines = ATTENTION_BLOCK_DIMS.contains(&attention.head_dim)
        && gpu.max_threads(lines) >= u64::from(attention.head_dim);
    let route = AttentionRoute::select(&attention, hosts_lines)?;
    let (attn_pipeline, attn_groups, attn_threads) = match route {
        AttentionRoute::GqaVector { groups, threads } => {
            (Pipeline::AttentionGqa(kv_element), groups, threads)
        }
        AttentionRoute::GqaVectorWide { groups, threads } => {
            (Pipeline::AttentionGqaWide(kv_element), groups, threads)
        }
        AttentionRoute::Heads { groups, threads } => (lines, groups, threads),
        AttentionRoute::PerRow { groups, threads } => {
            (Pipeline::Attention(kv_element), groups, threads)
        }
    };
    let attn_threads = AttentionRoute::clamp_threads(attn_threads, gpu.max_threads(attn_pipeline))?;
    let mut steps = vec![
        (
            Pipeline::KvAppend(kv_element),
            append.words().into(),
            append.kv_width,
            0,
        ),
        (
            attn_pipeline,
            attention.words().into(),
            attn_groups,
            attn_threads,
        ),
    ];
    // Prompt rows: blocks of one run go to the blocked kernel, which the per-row
    // kernel then skips; both decide coverage from the same row tables.
    if ATTENTION_BLOCK_DIMS.contains(&attention.head_dim)
        && attention
            .page_tokens
            .is_multiple_of(ATTENTION_BLOCK_PAGE_STEP)
    {
        steps.push((
            Pipeline::AttentionBlock(kv_element, attention.head_dim),
            attention.words().into(),
            attention.query_heads,
            u64::from(attention.head_dim),
        ));
    }
    Ok(steps)
}

/// Threadgroups and their width for a norm over `group`-wide slices of a `width`-wide row.
pub(super) fn norm_groups(width: u32, group: u32) -> (u32, u64) {
    let threads = u64::from(group)
        .next_multiple_of(SIMD_LANES)
        .clamp(SIMD_LANES, NORM_MAX_THREADS);
    (width / group.max(1), threads)
}

/// The vectorized GEMV for the weight's storage when rows are 16-byte aligned; otherwise the
/// scalar SIMD-row kernel.
pub(super) fn linear(args: LinearArgs) -> Result<(Pipeline, Vec<u32>, u32, u64)> {
    let encoding = StorageEncoding::unpack(args.encodings, 1)?;
    if encoding.is_dense() && !args.inputs.is_multiple_of(GEMV_VECTOR) {
        return Ok((Pipeline::Linear, args.words().into(), args.outputs, 0));
    }
    let pipeline = match encoding {
        StorageEncoding::F32 => Pipeline::LinearVectorF32,
        StorageEncoding::Bf16 => Pipeline::LinearVectorBf16,
        StorageEncoding::F16 => Pipeline::LinearVectorF16,
        blocks => {
            if block_values(blocks).is_some_and(|values| !args.inputs.is_multiple_of(values)) {
                return Err(Error::invalid(
                    "projection inputs are not whole stored blocks",
                ));
            }
            Pipeline::LinearBlocks(blocks)
        }
    };
    let per_group = GEMV_SIMDGROUPS * GEMV_OUTPUTS;
    let groups = u32::try_from(u64::from(args.outputs).div_ceil(per_group))
        .map_err(|_| Error::invalid("GEMV group count overflow"))?;
    Ok((
        pipeline,
        args.words().into(),
        groups,
        GEMV_SIMDGROUPS * SIMD_LANES,
    ))
}

/// Values in one stored block: a 256-value super-block, a 32- or 64-value block or an MLX group;
/// `None` for dense storage.
const fn block_values(encoding: StorageEncoding) -> Option<u32> {
    match encoding {
        StorageEncoding::F32 | StorageEncoding::Bf16 | StorageEncoding::F16 => None,
        StorageEncoding::Grouped(
            GroupedIntFormat::Q4K
            | GroupedIntFormat::Q5K
            | GroupedIntFormat::Q6K
            | GroupedIntFormat::Iq4Xs
            | GroupedIntFormat::Iq2Xxs
            | GroupedIntFormat::Iq2Xs
            | GroupedIntFormat::Iq2S
            | GroupedIntFormat::Iq3Xxs
            | GroupedIntFormat::Iq1S,
        ) => Some(K_BLOCK_VALUES),
        StorageEncoding::Grouped(GroupedIntFormat::Nvfp4 | GroupedIntFormat::Q2_0) => {
            Some(WIDE_BLOCK_VALUES)
        }
        StorageEncoding::Grouped(
            GroupedIntFormat::Q4_0
            | GroupedIntFormat::Q4_1
            | GroupedIntFormat::Q5_0
            | GroupedIntFormat::Q5_1
            | GroupedIntFormat::Q8_0
            | GroupedIntFormat::Iq4Nl
            | GroupedIntFormat::Mxfp4,
        ) => Some(LEGACY_BLOCK_VALUES),
        StorageEncoding::Affine(format) => Some(format.group()),
    }
}

/// The routed expert projection for its bank's storage: one threadgroup per (row, rank) and
/// output group, like the vector GEMV.
fn expert(args: ExpertLinearArgs) -> Result<(Pipeline, Vec<u32>, u32, u64)> {
    let encoding = StorageEncoding::unpack(args.encodings, EXPERT_BANK_SLOT)?;
    let aligned = block_values(encoding).unwrap_or(GEMV_VECTOR);
    if !args.inputs.is_multiple_of(aligned) {
        return Err(Error::unsupported(
            "Metal expert projections need inputs in whole blocks or multiples of four",
        ));
    }
    let per_group = GEMV_SIMDGROUPS * GEMV_OUTPUTS;
    let groups = u64::from(args.outputs)
        .div_ceil(per_group)
        .checked_mul(u64::from(args.active))
        .and_then(|groups| u32::try_from(groups).ok())
        .ok_or_else(|| Error::invalid("expert group count overflow"))?;
    Ok((
        Pipeline::ExpertLinear(encoding),
        args.words().into(),
        groups,
        GEMV_SIMDGROUPS * SIMD_LANES,
    ))
}

fn inferred_precision(weight_formats: &BTreeMap<TensorId, StorageEncoding>) -> PrecisionPlan {
    let mut bf16 = 0usize;
    let mut f16 = 0usize;
    for encoding in weight_formats.values() {
        match encoding {
            StorageEncoding::Bf16 => bf16 += 1,
            StorageEncoding::F16 => f16 += 1,
            _ => {}
        }
    }
    if bf16 > f16 {
        PrecisionPlan::bf16()
    } else if f16 > 0 {
        PrecisionPlan {
            storage: DType::F16,
            compute: DType::F16,
            accumulator: DType::F32,
            scale: None,
            layout: TensorLayout::RowMajor,
        }
    } else {
        PrecisionPlan::f32()
    }
}

fn pipeline_variant(pipeline: Pipeline) -> (String, bool, Option<&'static str>) {
    match pipeline {
        Pipeline::AttentionGqa(_) => ("attention_gqa".to_owned(), false, None),
        Pipeline::AttentionGqaWide(_) => ("attention_gqa_wide".to_owned(), false, None),
        Pipeline::AttentionHeads(..) => ("attention_heads".to_owned(), false, None),
        Pipeline::Attention(_) => (
            "attention_scalar".to_owned(),
            true,
            Some("single_head_attention_fallback"),
        ),
        Pipeline::Delta => ("delta_sram_tiled".to_owned(), false, None),
        Pipeline::Rope => ("rope_sincos".to_owned(), false, None),
        Pipeline::Norm | Pipeline::LayerNorm | Pipeline::GatedNorm | Pipeline::UnitNorm => {
            ("norm_vec4".to_owned(), false, None)
        }
        Pipeline::GatedProduct => ("fused_gated_product".to_owned(), false, None),
        other => (other.name().into_owned(), false, None),
    }
}

type CellRef = (&'static str, &'static str, CellSource);

/// One reported bucket of dispatched Metal kernels and their resolved catalog cell.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DispatchKey {
    graph: &'static str,
    op: String,
    format: String,
    variant: String,
    fallback: bool,
    reason: Option<&'static str>,
    cell: Option<CellRef>,
}

struct DispatchContext<'a> {
    catalog: &'a KernelCatalog,
    target: &'a CellTarget,
    kv_cache: KvCacheEncoding,
    block_size: usize,
    encoder: bool,
}

const fn storage_profile(encoding: StorageEncoding) -> NumericProfile {
    match encoding {
        StorageEncoding::F32 => NumericProfile::F32,
        StorageEncoding::Bf16 => NumericProfile::BF16,
        StorageEncoding::F16 => NumericProfile::FP16,
        StorageEncoding::Grouped(_) => NumericProfile::GROUPED_INT,
        StorageEncoding::Affine(_) => NumericProfile::MLX_AFFINE,
    }
}

fn attention_geometry(node: &TensorNode, block_size: usize) -> Option<AttentionGeometry> {
    match node.op {
        TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            bidirectional,
            ..
        } => Some(AttentionGeometry {
            query_heads,
            kv_heads,
            head_dim,
            lanes: None,
            page_tokens: (!bidirectional).then_some(block_size),
            window: window.and_then(NonZeroUsize::new),
        }),
        _ => None,
    }
}

fn resolve_cell(
    ctx: &DispatchContext<'_>,
    candidates: &[&'static KernelCell],
    scenario: &CellScenario,
) -> Option<CellRef> {
    let provenance = ctx.catalog.provenance(candidates, scenario, ctx.target)?;
    Some((
        provenance.cell.id().as_str(),
        provenance.cell.framework().label(),
        provenance.source,
    ))
}

fn dispatch_cell(
    node: &TensorNode,
    pipeline: Pipeline,
    encoding: StorageEncoding,
    ctx: &DispatchContext<'_>,
) -> Option<CellRef> {
    match pipeline {
        Pipeline::AttentionHeads(..)
        | Pipeline::AttentionGqa(_)
        | Pipeline::AttentionGqaWide(_)
        | Pipeline::Attention(_) => {
            let candidate = match pipeline {
                Pipeline::AttentionHeads(..) => &ATTENTION_SHARED_HEADS,
                Pipeline::AttentionGqa(_) => &ATTENTION_GQA_VECTOR,
                Pipeline::AttentionGqaWide(_) => &ATTENTION_GQA_WIDE,
                _ => &ATTENTION_PER_ROW,
            };
            let scenario = CellScenario {
                family: CellFamily::ATTENTION,
                phase: Phase::Decode,
                profile: NumericProfile::F32,
                kv: Some(ctx.kv_cache),
                attention: attention_geometry(node, ctx.block_size),
                projection: None,
            };
            resolve_cell(ctx, &[candidate], &scenario)
        }
        Pipeline::BidirectionalAttention => {
            let scenario = CellScenario {
                family: CellFamily::ENCODER_ATTENTION,
                phase: Phase::Encoder,
                profile: NumericProfile::F32,
                kv: None,
                attention: attention_geometry(node, ctx.block_size),
                projection: None,
            };
            resolve_cell(ctx, &[&ENCODER_ATTENTION_BIDIR], &scenario)
        }
        Pipeline::Linear
        | Pipeline::LinearVectorF32
        | Pipeline::LinearVectorBf16
        | Pipeline::LinearVectorF16
        | Pipeline::LinearBlocks(_)
            if matches!(node.op, TensorOp::Linear) =>
        {
            let (family, phase, candidate) = if ctx.encoder {
                (
                    CellFamily::ENCODER,
                    Phase::Encoder,
                    &ENCODER_PROJECTION_VECTOR,
                )
            } else {
                let cell = match pipeline {
                    Pipeline::Linear => &PROJECTION_DENSE_SCALAR,
                    Pipeline::LinearBlocks(_) => &PROJECTION_BLOCKS_VECTOR,
                    _ => &PROJECTION_DENSE_VECTOR,
                };
                (CellFamily::PROJECTION, Phase::Decode, cell)
            };
            let scenario = CellScenario::new(family, phase, storage_profile(encoding));
            resolve_cell(ctx, &[candidate], &scenario)
        }
        _ => None,
    }
}

fn prefill_matrix_entry(
    node: &TensorNode,
    pipeline: Pipeline,
    encoding: StorageEncoding,
    ctx: &DispatchContext<'_>,
) -> Option<(&'static str, String, Option<CellRef>)> {
    if !matches!(node.op, TensorOp::Linear) {
        return None;
    }
    let is_blocks = matches!(pipeline, Pipeline::LinearBlocks(_));
    let (family, phase, candidate, variant) = if ctx.encoder {
        (
            CellFamily::ENCODER,
            Phase::Encoder,
            &ENCODER_PROJECTION_MATRIX,
            "linear_matrix",
        )
    } else if is_blocks {
        (
            CellFamily::PROJECTION,
            Phase::Prefill,
            &PROJECTION_BLOCKS_MATRIX,
            "linear_matrix_blocks",
        )
    } else {
        (
            CellFamily::PROJECTION,
            Phase::Prefill,
            &PROJECTION_DENSE_MATRIX,
            "linear_matrix",
        )
    };
    let scenario = CellScenario::new(family, phase, storage_profile(encoding));
    Some((
        "metal_prefill",
        variant.to_owned(),
        resolve_cell(ctx, &[candidate], &scenario),
    ))
}

fn summarize_dispatches(
    nodes: &[TensorNode],
    prepared: &[ForwardNode],
    weight_formats: &BTreeMap<TensorId, StorageEncoding>,
    catalog: &KernelCatalog,
    target: &CellTarget,
    kv_cache: KvCacheEncoding,
    block_size: usize,
) -> Vec<KernelDispatchEntry> {
    let ctx = DispatchContext {
        catalog,
        target,
        kv_cache,
        block_size,
        encoder: nodes.iter().any(|node| {
            matches!(
                node.op,
                TensorOp::Attention {
                    bidirectional: true,
                    ..
                }
            )
        }),
    };
    let mut counts: BTreeMap<DispatchKey, usize> = BTreeMap::new();
    for (node, fwd) in nodes.iter().zip(prepared) {
        let encoding = node
            .inputs
            .iter()
            .find_map(|id| weight_formats.get(id).copied())
            .unwrap_or_default();
        let format = storage_label(encoding);
        let op = node.op.label().to_owned();
        for launch in &fwd.dispatches {
            let pipeline = launch.dispatch.pipeline();
            if matches!(pipeline, Pipeline::KvAppend(_)) {
                continue;
            }
            if matches!(pipeline, Pipeline::AttentionBlock(..)) {
                let scenario = CellScenario {
                    family: CellFamily::ATTENTION,
                    phase: Phase::Prefill,
                    profile: NumericProfile::F32,
                    kv: Some(ctx.kv_cache),
                    attention: attention_geometry(node, ctx.block_size),
                    projection: None,
                };
                let key = DispatchKey {
                    graph: "metal_prefill",
                    op: op.clone(),
                    format: format.clone(),
                    variant: "attention_block".to_owned(),
                    fallback: false,
                    reason: None,
                    cell: resolve_cell(&ctx, &[&ATTENTION_PREFILL_BLOCKED], &scenario),
                };
                *counts.entry(key).or_insert(0) += 1;
                continue;
            }
            let (variant, fallback, reason) = pipeline_variant(pipeline);
            let key = DispatchKey {
                graph: "metal_forward",
                op: op.clone(),
                format: format.clone(),
                variant,
                fallback,
                reason,
                cell: dispatch_cell(node, pipeline, encoding, &ctx),
            };
            *counts.entry(key).or_insert(0) += 1;
            if launch.dispatch.has_matrix()
                && let Some((graph, matrix_variant, cell)) =
                    prefill_matrix_entry(node, pipeline, encoding, &ctx)
            {
                let matrix_key = DispatchKey {
                    graph,
                    op: op.clone(),
                    format: format.clone(),
                    variant: matrix_variant,
                    fallback: false,
                    reason: None,
                    cell,
                };
                *counts.entry(matrix_key).or_insert(0) += 1;
            }
        }
    }
    counts
        .into_iter()
        .map(|(key, count)| {
            let (cell, framework, source) = match key.cell {
                Some((id, fw, src)) => (Some(id.to_owned()), Some(fw.to_owned()), Some(src)),
                None => (None, None, None),
            };
            KernelDispatchEntry {
                graph: key.graph.to_owned(),
                op: key.op,
                format: key.format,
                variant: key.variant,
                count,
                fallback: key.fallback,
                reason: key.reason.map(ToOwned::to_owned),
                cell,
                framework,
                source,
            }
        })
        .collect()
}
