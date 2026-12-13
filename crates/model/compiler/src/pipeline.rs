//! Multi-pass compilation pipeline and shared mutable state across compiler passes.
use crate::passes::{
    cost_model::AnalyticalCostPass, diagnostics::CompileReportPass, fusion::FusionPartitionPass,
    precision::PrecisionValidationPass,
};
use infer_core::Result;
use infer_ir::{
    CompileReport, CompileWarning, CompiledGraphPlan, DataflowGraph, DeviceCapabilities, ModelIr,
    ModelTraits, PassSummary, PrecisionPlan,
};

/// Shared input/output state threaded through every [`GraphPass`] in a [`PassPipeline`].
pub struct CompileContext<'a> {
    pub model: Option<&'a ModelIr>,
    pub model_traits: Option<ModelTraits>,
    pub graph: &'a DataflowGraph,
    pub precision: &'a PrecisionPlan,
    pub caps: &'a DeviceCapabilities,
    pub plan: CompiledGraphPlan,
    pub pass_trace: Vec<PassSummary>,
    pub warnings: Vec<CompileWarning>,
    pub report: Option<CompileReport>,
}

impl<'a> CompileContext<'a> {
    /// Construct a fresh context for lowering and planning `graph` under `precision` on `caps`.
    #[must_use]
    pub fn new(
        model: Option<&'a ModelIr>,
        graph: &'a DataflowGraph,
        precision: &'a PrecisionPlan,
        caps: &'a DeviceCapabilities,
    ) -> Self {
        Self {
            model,
            model_traits: model.map(ModelIr::traits),
            graph,
            precision,
            caps,
            plan: CompiledGraphPlan::default(),
            pass_trace: Vec::new(),
            warnings: Vec::new(),
            report: None,
        }
    }
}

/// Strategy interface implemented by each compilation pass over [`CompileContext`].
pub trait GraphPass: Send + Sync {
    /// Stable lowercase identifier recorded in [`CompileReport::pass_trace`].
    fn name(&self) -> &'static str;

    /// Transform or analyze `ctx` and return a summary count of changes performed.
    ///
    /// # Errors
    /// Returns an invalid-input or unsupported error when a graph or precision invariant fails.
    fn run(&self, ctx: &mut CompileContext<'_>) -> Result<PassSummary>;
}

/// Ordered sequence of [`GraphPass`] stages forming the load-time graph compiler.
pub struct PassPipeline {
    passes: Vec<Box<dyn GraphPass>>,
}

impl Default for PassPipeline {
    fn default() -> Self {
        Self::default_pipeline()
    }
}

impl PassPipeline {
    /// Construct a pipeline from an explicit sequence of passes.
    #[must_use]
    pub fn new(passes: Vec<Box<dyn GraphPass>>) -> Self {
        Self { passes }
    }

    /// Standard multi-pass pipeline: precision validation, fusion partitioning, cost model, report.
    #[must_use]
    pub fn default_pipeline() -> Self {
        Self::new(vec![
            Box::new(PrecisionValidationPass),
            Box::new(FusionPartitionPass::default()),
            Box::new(AnalyticalCostPass),
            Box::new(CompileReportPass),
        ])
    }

    /// Execute every registered pass in order, recording each pass summary in [`CompileContext::pass_trace`].
    ///
    /// # Errors
    /// Propagates the first failing pass without masking its error code.
    pub fn run(&self, ctx: &mut CompileContext<'_>) -> Result<()> {
        for pass in &self.passes {
            let summary = pass.run(ctx)?;
            ctx.pass_trace.push(summary);
        }
        Ok(())
    }
}
