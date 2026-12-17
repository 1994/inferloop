use super::super::readiness::{StartupReadinessStatus, evaluate};
use infer_ir::{
    CompileReport, CompileWarning, ExecutionProfileInspection, KernelDispatchEntry, PrecisionPlan,
    VendorLibraryStatus,
};

fn base_compile_report() -> CompileReport {
    CompileReport {
        precision: PrecisionPlan::bf16(),
        total_nodes: 435,
        planned_steps: 279,
        fused_regions: 78,
        absorbed_nodes: 156,
        track_a_steps: 279,
        track_b_steps: 0,
        fallback_steps: 0,
        glue_share_pct_tenths: 0,
        regions: Vec::new(),
        pass_trace: Vec::new(),
        warnings: Vec::new(),
    }
}

fn base_profile(report: Option<CompileReport>) -> ExecutionProfileInspection {
    ExecutionProfileInspection {
        concurrency: None,
        prefill_width: 512,
        pooled_prefill_width: None,
        batch_width: 1,
        draft_depth: 0,
        automatic_prefill: true,
        arena_budget_bytes: 1024,
        attention_profile: "bf16".to_owned(),
        precise_prefix_positions: Some(0),
        kernel_dispatches: vec![
            KernelDispatchEntry {
                graph: "target:prefill".to_owned(),
                op: "linear".to_owned(),
                format: "bf16".to_owned(),
                variant: "cublas:gemm".to_owned(),
                count: 187,
                fallback: false,
                reason: None,
                cell: None,
                framework: None,
                source: None,
            },
            KernelDispatchEntry {
                graph: "target:decode".to_owned(),
                op: "attention".to_owned(),
                format: "f16_kv".to_owned(),
                variant: "mma_f16".to_owned(),
                count: 6,
                fallback: false,
                reason: None,
                cell: None,
                framework: None,
                source: None,
            },
            KernelDispatchEntry {
                graph: "target:prefill".to_owned(),
                op: "norm".to_owned(),
                format: "f32".to_owned(),
                variant: "rms_norm".to_owned(),
                count: 61,
                fallback: false,
                reason: None,
                cell: None,
                framework: None,
                source: None,
            },
        ],
        vendor_libraries: vec![
            VendorLibraryStatus {
                name: "cublas".to_owned(),
                available: true,
                detail: None,
            },
            VendorLibraryStatus {
                name: "cublasLt".to_owned(),
                available: true,
                detail: None,
            },
        ],
        compile_report: report,
    }
}

#[test]
fn fast_path_ready_when_no_fallbacks_missing_libs_or_warnings() {
    let report = base_compile_report();
    let profile = base_profile(Some(report.clone()));
    let evaluated = evaluate(Some(&profile), Some(&report));
    assert_eq!(evaluated.status, StartupReadinessStatus::FastPathReady);
    assert_eq!(evaluated.fast_groups, 3);
    assert_eq!(evaluated.fallback_groups, 0);
    assert_eq!(evaluated.unavailable_vendor_libs, 0);
    assert_eq!(evaluated.vendor_libs_summary, "cublas=ok,cublasLt=ok");
    assert_eq!(
        evaluated.key_bindings_summary,
        "target:prefill/linear=cublas:gemm(187), target:decode/attention=mma_f16(6)"
    );
}

#[test]
fn degraded_when_kernel_fallback_or_vendor_library_missing() {
    let report = base_compile_report();
    let mut with_fallback = base_profile(Some(report.clone()));
    with_fallback.kernel_dispatches[1].variant = "attention_scalar".to_owned();
    with_fallback.kernel_dispatches[1].fallback = true;
    with_fallback.kernel_dispatches[1].reason = Some("single_head_attention_fallback".to_owned());
    let evaluated = evaluate(Some(&with_fallback), Some(&report));
    assert_eq!(evaluated.status, StartupReadinessStatus::Degraded);
    assert_eq!(evaluated.fallback_groups, 1);

    let mut missing_vendor = base_profile(Some(report.clone()));
    missing_vendor.vendor_libraries[1].available = false;
    let evaluated = evaluate(Some(&missing_vendor), Some(&report));
    assert_eq!(evaluated.status, StartupReadinessStatus::Degraded);
    assert_eq!(evaluated.unavailable_vendor_libs, 1);
    assert_eq!(evaluated.vendor_libs_summary, "cublas=ok,cublasLt=missing");

    let mut compile_fallback = base_compile_report();
    compile_fallback.fallback_steps = 2;
    let evaluated = evaluate(Some(&base_profile(None)), Some(&compile_fallback));
    assert_eq!(evaluated.status, StartupReadinessStatus::Degraded);
}

#[test]
fn suboptimal_when_compiler_reports_warnings_or_high_glue() {
    let mut warning_report = base_compile_report();
    warning_report.warnings.push(CompileWarning {
        code: "GLUE_BOUND".to_owned(),
        message: "residual chain left unfused".to_owned(),
        node: Some(12),
    });
    let profile = base_profile(Some(warning_report.clone()));
    let evaluated = evaluate(Some(&profile), Some(&warning_report));
    assert_eq!(evaluated.status, StartupReadinessStatus::Suboptimal);
    assert_eq!(evaluated.compiler_warnings, 1);

    let mut high_glue = base_compile_report();
    high_glue.glue_share_pct_tenths = 200;
    let profile = base_profile(Some(high_glue.clone()));
    let evaluated = evaluate(Some(&profile), Some(&high_glue));
    assert_eq!(evaluated.status, StartupReadinessStatus::Suboptimal);
}
