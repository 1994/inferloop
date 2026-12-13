//! Pass 4: assemble deterministic [`CompileReport`] telemetry from the partitioned [`CompiledGraphPlan`].
use crate::passes::cost_model::compute_glue_share_tenths;
use crate::pipeline::{CompileContext, GraphPass};
use infer_core::Result;
use infer_ir::{CompileReport, CompiledRegionSummary, DispatchTrack, PassSummary, PlanStep};
use std::collections::BTreeMap;

/// Summarizes partitioned steps, fused regions, track counts, and warnings into [`CompileReport`].
pub struct CompileReportPass;

impl GraphPass for CompileReportPass {
    fn name(&self) -> &'static str {
        "compile_report"
    }

    fn run(&self, ctx: &mut CompileContext<'_>) -> Result<PassSummary> {
        let mut by_kind: BTreeMap<(&'static str, DispatchTrack), (usize, usize)> = BTreeMap::new();
        let mut fused_regions = 0usize;
        let mut absorbed_nodes = 0usize;
        let mut anchor_steps = 0usize;
        let mut codegen_steps = 0usize;
        let mut fallback_steps = 0usize;

        for entry in &ctx.plan.steps {
            match entry.track {
                DispatchTrack::TrackAAnchor => anchor_steps += 1,
                DispatchTrack::TrackBFusedCodegen => codegen_steps += 1,
                DispatchTrack::ScalarFallback => fallback_steps += 1,
            }
            if let PlanStep::Fused(region) = &entry.step {
                fused_regions += 1;
                let absorbed = region.nodes.len().saturating_sub(1);
                absorbed_nodes += absorbed;
                let slot = by_kind
                    .entry((region.kind_label(), entry.track))
                    .or_insert((0, 0));
                slot.0 += 1;
                slot.1 += absorbed;
            }
        }

        let regions = by_kind
            .into_iter()
            .map(|((kind, track), (count, absorbed))| CompiledRegionSummary {
                kind: kind.to_owned(),
                count,
                absorbed_nodes: absorbed,
                track,
            })
            .collect();

        let pass_summary = PassSummary {
            pass: self.name().to_owned(),
            transformations: fused_regions,
        };
        let mut pass_trace = ctx.pass_trace.clone();
        pass_trace.push(pass_summary.clone());

        ctx.report = Some(CompileReport {
            precision: ctx.precision.clone(),
            total_nodes: ctx.graph.nodes.len(),
            planned_steps: ctx.plan.steps.len(),
            fused_regions,
            absorbed_nodes,
            track_a_steps: anchor_steps,
            track_b_steps: codegen_steps,
            fallback_steps,
            glue_share_pct_tenths: compute_glue_share_tenths(&ctx.plan.steps),
            regions,
            pass_trace,
            warnings: ctx.warnings.clone(),
        });

        Ok(pass_summary)
    }
}
