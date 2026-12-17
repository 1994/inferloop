use super::super::selection::Binder;
use infer_core::{ErrorCode, OpId, Result};
use infer_ir::kernel_catalog::{
    CellFamily, CellGeometry, CellId, CellRequirements, CellTarget, CudaCellRequirements, DimSet,
    KernelCatalog, KernelCell, KernelFramework, NumericProfile, Phase, Phases, SelectionGroup,
};
use infer_ir::{ComputeCapability, DataflowGraph, TensorNode, TensorOp};

const AMPERE: ComputeCapability = ComputeCapability::new(8, 0);
const TURING: ComputeCapability = ComputeCapability::new(7, 5);
const DRIVER: u32 = 12_000;
const BF16: &[NumericProfile] = &[NumericProfile::BF16];
const PORTABLE: CellRequirements =
    CellRequirements::Cuda(CudaCellRequirements::portable(AMPERE, DRIVER));
const MAX_HEAD_DIM: usize = 256;

static PREFILL: KernelCell = KernelCell::new(
    CellId::new("test.attention.prefill"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "test prefill",
    PORTABLE,
)
.serves(Phases::of(&[Phase::Prefill]), BF16)
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(MAX_HEAD_DIM),
    ..CellGeometry::ANY
});
static DECODE: KernelCell = KernelCell::new(
    CellId::new("test.attention.decode"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "test decode",
    PORTABLE,
)
.serves(Phases::of(&[Phase::Decode]), BF16)
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(MAX_HEAD_DIM),
    sliding_window: false,
    ..CellGeometry::ANY
});
static ENCODER: KernelCell = KernelCell::new(
    CellId::new("test.encoder"),
    CellFamily::ENCODER,
    KernelFramework::Aot,
    "test encoder",
    PORTABLE,
)
.serves(Phases::of(&[Phase::Encoder]), BF16);
static ENCODER_ATTENTION: KernelCell = KernelCell::new(
    CellId::new("test.encoder_attention"),
    CellFamily::ENCODER_ATTENTION,
    KernelFramework::Aot,
    "test encoder attention",
    PORTABLE,
)
.serves(Phases::of(&[Phase::Encoder]), BF16)
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(&[64]),
    ..CellGeometry::ANY
});

fn catalog(cells: &[&'static KernelCell]) -> Result<KernelCatalog> {
    KernelCatalog::new(cells.iter().copied())
}

fn node(op: TensorOp) -> TensorNode {
    TensorNode {
        id: OpId::ONE,
        layer: Some(0),
        op,
        inputs: vec![],
        outputs: vec![],
        states: vec![],
    }
}

fn attention(head_dim: usize, window: Option<usize>, bidirectional: bool) -> TensorOp {
    TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim,
        window,
        bias: None,
        sinks: false,
        bidirectional,
        scale: None,
        sparse: None,
    }
}

fn graph(ops: Vec<TensorOp>) -> DataflowGraph {
    DataflowGraph {
        nodes: ops.into_iter().map(node).collect(),
        ..DataflowGraph::default()
    }
}

fn bind(
    catalog: &KernelCatalog,
    capability: ComputeCapability,
    graph: &DataflowGraph,
    op: TensorOp,
) -> Result<Option<SelectionGroup>> {
    let target = Some(CellTarget::cuda_architecture(capability));
    let binder = Binder::new(Some(catalog), target, graph)?
        .ok_or_else(|| infer_core::Error::invariant("binder for a declared catalog"))?;
    binder.bind(&node(op))
}

#[test]
fn attention_binds_its_family_phases_and_head_geometry() -> Result<()> {
    let catalog = catalog(&[&PREFILL, &DECODE])?;
    let graph = graph(vec![attention(128, None, false)]);
    let group = bind(&catalog, AMPERE, &graph, attention(128, None, false))?
        .ok_or_else(|| infer_core::Error::invariant("attention selection"))?;
    assert_eq!(group.family(), CellFamily::ATTENTION);
    assert_eq!(
        group.phases().iter().collect::<Vec<_>>(),
        [Phase::Prefill, Phase::Decode]
    );
    let constraints = group
        .attention()
        .ok_or_else(|| infer_core::Error::invariant("attention constraints"))?;
    assert_eq!((constraints.query_heads, constraints.kv_heads), (8, 2));
    assert_eq!(constraints.head_dim, 128);
    Ok(())
}

#[test]
fn a_phase_without_an_eligible_cell_fails_compilation_with_every_reason() -> Result<()> {
    let catalog = catalog(&[&PREFILL, &DECODE])?;
    let graph = graph(vec![]);
    // Too wide for every cell: the first phase already has no cell.
    let wide = bind(&catalog, AMPERE, &graph, attention(512, None, false))
        .err()
        .ok_or_else(|| infer_core::Error::invariant("a 512 head dim was accepted"))?;
    assert_eq!(wide.code, ErrorCode::Unsupported);
    assert!(
        wide.message.contains("no attention cell for prefill"),
        "{wide}"
    );
    assert!(wide.message.contains("head dim 512"), "{wide}");
    assert_eq!(wide.context(), ["binding node 1"]);
    // Prefill runs a window, decode does not: decode is the missing phase.
    let windowed = bind(&catalog, AMPERE, &graph, attention(128, Some(4096), false))
        .err()
        .ok_or_else(|| infer_core::Error::invariant("a windowed decode was accepted"))?;
    assert!(
        windowed.message.contains("no attention cell for decode"),
        "{windowed}"
    );
    assert!(windowed.message.contains("sliding window"), "{windowed}");
    // The architecture is checked like any other constraint.
    let old = bind(&catalog, TURING, &graph, attention(128, None, false))
        .err()
        .ok_or_else(|| infer_core::Error::invariant("sm_75 was accepted"))?;
    assert!(old.message.contains("requires sm_80+"), "{old}");
    Ok(())
}

#[test]
fn operations_outside_declared_families_bind_nothing() -> Result<()> {
    let catalog = catalog(&[&PREFILL, &DECODE])?;
    let graph = graph(vec![]);
    assert_eq!(bind(&catalog, AMPERE, &graph, TensorOp::Silu)?, None);
    // No projection cell is declared, so a linear stays unbound rather than failing.
    assert_eq!(bind(&catalog, AMPERE, &graph, TensorOp::Linear)?, None);
    let biased = TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim: 128,
        window: None,
        bias: None,
        sinks: true,
        bidirectional: false,
        scale: None,
        sparse: None,
    };
    assert_eq!(bind(&catalog, AMPERE, &graph, biased)?, None);
    assert!(Binder::new(None, Some(CellTarget::cuda_architecture(AMPERE)), &graph)?.is_none());
    // A declared catalog that cannot be proven is an error, never a silent skip.
    assert!(Binder::new(Some(&catalog), None, &graph).is_err());
    Ok(())
}

#[test]
fn an_encoder_graph_binds_encoder_families() -> Result<()> {
    let catalog = catalog(&[&PREFILL, &DECODE, &ENCODER, &ENCODER_ATTENTION])?;
    let graph = graph(vec![attention(64, None, true), TensorOp::Linear]);
    let linear = bind(&catalog, AMPERE, &graph, TensorOp::Linear)?
        .ok_or_else(|| infer_core::Error::invariant("encoder linear selection"))?;
    assert_eq!(linear.family(), CellFamily::ENCODER);
    assert_eq!(linear.phases().iter().collect::<Vec<_>>(), [Phase::Encoder]);
    let attention_group = bind(&catalog, AMPERE, &graph, attention(64, None, true))?
        .ok_or_else(|| infer_core::Error::invariant("encoder attention selection"))?;
    assert_eq!(attention_group.family(), CellFamily::ENCODER_ATTENTION);
    // Decoder attention cells never serve an encoder's head width.
    let error = bind(&catalog, AMPERE, &graph, attention(128, None, true))
        .err()
        .ok_or_else(|| infer_core::Error::invariant("an encoder head dim of 128 was accepted"))?;
    assert!(
        error
            .message
            .contains("no encoder_attention cell for encoder"),
        "{error}"
    );
    Ok(())
}
