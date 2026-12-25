//! Compile provider-owned dataflow at load time; topology belongs to the model.
use crate::passes::precision::validate_precision;
use crate::pipeline::{CompileContext, PassPipeline};
use crate::selection::Binder;
use infer_core::{Error, ErrorCode, ProgramId, Result};
use infer_ir::kernel_catalog::CellTarget;
use infer_ir::{
    CapabilityRequirements, CompileReport, CompiledGraphPlan, CompiledOp, DataflowGraph,
    DeviceCapabilities, ExecutionIr, ExecutionProgram, Head, ModelIr, OperationIr, PrecisionPlan,
    TensorNode,
};
use infer_kernel_api::KernelRegistry;

/// Byte width of one scratch element; dataflow tensors are always `DType::F32`.
const F32_BYTES: u64 = 4;

/// # Errors
/// Returns an invalid-input or unsupported error for an invalid model graph or unsupported model operations.
pub fn lower(
    model: &ModelIr,
    graph: DataflowGraph,
    precision: PrecisionPlan,
) -> Result<ExecutionIr> {
    validate_precision(&precision)?;
    model.validate()?;
    graph.validate()?;
    if model.heads.contains(&Head::LanguageModel) && graph.logits.is_none() {
        return Err(Error::invalid("language-model graph has no logits result"));
    }
    let operations = graph
        .nodes
        .iter()
        .map(|node| operation_ir(&graph, node, &precision))
        .collect::<Result<Vec<_>>>()?;
    Ok(ExecutionIr {
        model: model.id,
        precision,
        operations,
        dataflow: graph,
    })
}

/// The dataflow owns operation geometry and identity; a caller can only add capability limits.
fn operation_ir(
    graph: &DataflowGraph,
    node: &TensorNode,
    precision: &PrecisionPlan,
) -> Result<OperationIr> {
    let tensor = graph
        .tensors
        .iter()
        .find(|t| t.id == node.outputs[0])
        .ok_or_else(|| Error::invariant("lowered output"))?;
    Ok(OperationIr {
        id: node.id,
        operation: node
            .op
            .operation(graph.logits.is_some_and(|id| node.outputs.contains(&id))),
        layer: node.layer,
        shape: tensor.shape.clone(),
        requirements: CapabilityRequirements {
            compute_dtypes: vec![precision.compute],
            ..Default::default()
        },
    })
}

/// Run the multi-pass partitioner, analytical cost model, and report builder on `graph`.
///
/// # Errors
/// Returns an invalid-input or unsupported error when precision or graph invariants fail.
pub fn plan_graph(
    model: Option<&ModelIr>,
    graph: &DataflowGraph,
    precision: &PrecisionPlan,
    caps: &DeviceCapabilities,
) -> Result<(CompiledGraphPlan, CompileReport)> {
    graph.validate()?;
    let mut ctx = CompileContext::new(model, graph, precision, caps);
    PassPipeline::default_pipeline().run(&mut ctx)?;
    let report = ctx
        .report
        .ok_or_else(|| Error::invariant("compile_report pass did not produce a report"))?;
    Ok((ctx.plan, report))
}

/// # Errors
/// Returns an invalid-input, unsupported, or capacity error if the graph cannot be lowered to compatible kernels within the workspace budget.
pub fn compile(
    id: ProgramId,
    ir: ExecutionIr,
    registry: &KernelRegistry,
    caps: &DeviceCapabilities,
    workspace_limit: u64,
) -> Result<ExecutionProgram> {
    ir.dataflow.validate()?;
    let mut planned = ir.dataflow.clone();
    planned.plan_lifetimes()?;
    if planned != ir.dataflow || ir.operations.len() != ir.dataflow.nodes.len() {
        return Err(Error::invalid(
            "execution IR dependency/lifetime/kernel mapping mismatch",
        ));
    }
    for (op, node) in ir.operations.iter().zip(&ir.dataflow.nodes) {
        let canonical = operation_ir(&ir.dataflow, node, &ir.precision)?;
        if op.id != canonical.id
            || op.operation != canonical.operation
            || op.shape != canonical.shape
            || op.layer != canonical.layer
            || !op
                .requirements
                .compute_dtypes
                .contains(&ir.precision.compute)
        {
            return Err(Error::invalid(
                "execution IR operation metadata/compute requirements mismatch",
            ));
        }
    }
    let mut operations = Vec::with_capacity(ir.operations.len());
    let mut workspace_bytes = 0;
    let binder = Binder::new(
        registry.catalog(caps.backend_kind()),
        CellTarget::from_capabilities(caps),
        &ir.dataflow,
    )?;
    for (op, node) in ir.operations.into_iter().zip(&ir.dataflow.nodes) {
        let kernel = registry.select(&op, &ir.precision, caps, workspace_limit)?;
        workspace_bytes = workspace_bytes.max(kernel.workspace_bytes);
        let selection = match &binder {
            Some(binder) => binder.bind(node)?,
            None => None,
        };
        operations.push(CompiledOp {
            op,
            kernel: kernel.id,
            selection,
        });
    }
    let scratch = u64::try_from(ir.dataflow.scratch_elements)
        .ok()
        .and_then(|n| n.checked_mul(F32_BYTES))
        .ok_or_else(|| Error::invalid("dataflow workspace overflow"))?;
    workspace_bytes = workspace_bytes.max(scratch);
    if workspace_bytes > workspace_limit {
        return Err(Error::new(
            ErrorCode::Capacity,
            "dataflow scratch exceeds program workspace budget",
        ));
    }
    let (plan, report) = plan_graph(None, &ir.dataflow, &ir.precision, caps)?;
    Ok(ExecutionProgram {
        backend: caps.backend_kind(),
        id,
        model: ir.model,
        precision: ir.precision,
        operations: operations.into(),
        workspace_bytes,
        dataflow: ir.dataflow.into(),
        plan: Some(plan.into()),
        report: Some(report.into()),
    })
}
