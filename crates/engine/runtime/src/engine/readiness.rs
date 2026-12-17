//! Startup white-box kernel readiness summary emitted right after backend validation.

use infer_ir::kernel_catalog::CellSource;
use infer_ir::{BackendKind, CompileReport, ExecutionProfileInspection};

/// Divisor converting `CompileReport::glue_share_pct_tenths` to percentage points.
const TENTHS_PER_PERCENT: f64 = 10.0;
/// Unfused non-anchor glue threshold (`15.0%`) above which startup marks compilation suboptimal.
const GLUE_WARNING_THRESHOLD_TENTHS: u32 = 150;
/// Anchor kernel operations surfaced verbatim in the startup white-box summary.
const KEY_OPS: [&str; 4] = ["linear", "expert_linear", "attention", "delta"];

/// Overall kernel binding & compilation readiness verdict printed at server startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StartupReadinessStatus {
    FastPathReady,
    Suboptimal,
    Degraded,
}

impl StartupReadinessStatus {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::FastPathReady => "FAST_PATH_READY",
            Self::Suboptimal => "SUBOPTIMAL",
            Self::Degraded => "DEGRADED",
        }
    }

    const fn next_step(self) -> &'static str {
        match self {
            Self::FastPathReady => {
                "all static fast-path bindings active (run `infer diagnose <model>` for runtime roofline)"
            }
            Self::Suboptimal => {
                "run `infer diagnose <model>` to inspect compiler warnings and glue overhead"
            }
            Self::Degraded => {
                "run `infer diagnose <model>` to inspect fallbacks and library search paths"
            }
        }
    }
}

/// Aggregated white-box readiness metrics derived from [`ExecutionProfileInspection`] and [`CompileReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct StartupReadinessReport {
    pub(super) status: StartupReadinessStatus,
    pub(super) fast_groups: usize,
    pub(super) fallback_groups: usize,
    pub(super) unavailable_vendor_libs: usize,
    pub(super) compiler_warnings: usize,
    pub(super) vendor_libs_summary: String,
    pub(super) key_bindings_summary: String,
}

/// Evaluate startup readiness from reported kernel dispatches, vendor libraries, and compiler state.
pub(super) fn evaluate(
    profile: Option<&ExecutionProfileInspection>,
    report: Option<&CompileReport>,
) -> StartupReadinessReport {
    let mut fast_groups = 0usize;
    let mut fallback_groups = 0usize;
    let mut key_bindings = Vec::new();
    let mut vendor_libs = Vec::new();
    let mut unavailable_vendor_libs = 0usize;

    if let Some(profile) = profile {
        for entry in &profile.kernel_dispatches {
            if entry.fallback {
                fallback_groups += 1;
            } else {
                fast_groups += 1;
            }
            if KEY_OPS.contains(&entry.op.as_str()) {
                key_bindings.push(format!(
                    "{}/{}={}({})",
                    entry.graph, entry.op, entry.variant, entry.count
                ));
            }
        }
        for lib in &profile.vendor_libraries {
            if !lib.available {
                unavailable_vendor_libs += 1;
            }
            let state = if lib.available { "ok" } else { "missing" };
            vendor_libs.push(format!("{}={state}", lib.name));
        }
    }

    let compiler_warnings = report.map_or(0, |r| r.warnings.len());
    let status = classify_status(
        fallback_groups,
        unavailable_vendor_libs,
        compiler_warnings,
        report,
    );

    StartupReadinessReport {
        status,
        fast_groups,
        fallback_groups,
        unavailable_vendor_libs,
        compiler_warnings,
        vendor_libs_summary: if vendor_libs.is_empty() {
            "none".to_owned()
        } else {
            vendor_libs.join(",")
        },
        key_bindings_summary: if key_bindings.is_empty() {
            "none".to_owned()
        } else {
            key_bindings.join(", ")
        },
    }
}

fn classify_status(
    fallback_groups: usize,
    unavailable_vendor_libs: usize,
    compiler_warnings: usize,
    report: Option<&CompileReport>,
) -> StartupReadinessStatus {
    let compiler_fallbacks = report.is_some_and(|r| r.fallback_steps > 0);
    if fallback_groups > 0 || unavailable_vendor_libs > 0 || compiler_fallbacks {
        return StartupReadinessStatus::Degraded;
    }
    let glue_high = report.is_some_and(|r| {
        r.glue_share_pct_tenths > GLUE_WARNING_THRESHOLD_TENTHS || r.track_b_steps > 0
    });
    if compiler_warnings > 0 || glue_high {
        return StartupReadinessStatus::Suboptimal;
    }
    StartupReadinessStatus::FastPathReady
}

/// Emit `infer::compile` summary plus structured white-box `infer::readiness` diagnostics.
pub(super) fn emit_startup_report(
    backend: BackendKind,
    profile: Option<&ExecutionProfileInspection>,
    fallback_report: Option<&CompileReport>,
) {
    let report = profile
        .and_then(|inspection| inspection.compile_report.as_ref())
        .or(fallback_report);
    if let Some(report) = report {
        tracing::info!(
            target: "infer::compile",
            backend = ?backend,
            precision = ?report.precision.storage,
            total_nodes = report.total_nodes,
            planned_steps = report.planned_steps,
            fused_regions = report.fused_regions,
            absorbed_nodes = report.absorbed_nodes,
            track_a_steps = report.track_a_steps,
            track_b_steps = report.track_b_steps,
            fallback_steps = report.fallback_steps,
            glue_share_pct = f64::from(report.glue_share_pct_tenths) / TENTHS_PER_PERCENT,
            warnings = report.warnings.len(),
            "compiled graph plan"
        );
    }

    let summary = evaluate(profile, report);
    emit_degraded_details(profile, report);

    let precision = report.map_or_else(
        || "unknown".to_owned(),
        |r| format!("{:?}", r.precision.storage),
    );
    let attention_profile = profile.map_or("unknown", |p| {
        if p.attention_profile.is_empty() {
            "unknown"
        } else {
            p.attention_profile.as_str()
        }
    });
    let prefill_width = profile.map_or(0, |p| p.prefill_width);
    let batch_width = profile.map_or(0, |p| p.batch_width);

    if summary.status == StartupReadinessStatus::FastPathReady {
        tracing::info!(
            target: "infer::readiness",
            status = summary.status.as_str(),
            backend = ?backend,
            %precision,
            attention_profile,
            prefill_width,
            batch_width,
            fast_groups = summary.fast_groups,
            fallback_groups = summary.fallback_groups,
            vendor_libs = %summary.vendor_libs_summary,
            key_bindings = %summary.key_bindings_summary,
            next_step = summary.status.next_step(),
            "startup kernel readiness report"
        );
    } else {
        tracing::warn!(
            target: "infer::readiness",
            status = summary.status.as_str(),
            backend = ?backend,
            %precision,
            attention_profile,
            prefill_width,
            batch_width,
            fast_groups = summary.fast_groups,
            fallback_groups = summary.fallback_groups,
            unavailable_vendor_libs = summary.unavailable_vendor_libs,
            compiler_warnings = summary.compiler_warnings,
            vendor_libs = %summary.vendor_libs_summary,
            key_bindings = %summary.key_bindings_summary,
            next_step = summary.status.next_step(),
            "startup kernel readiness report"
        );
    }
}

fn emit_degraded_details(
    profile: Option<&ExecutionProfileInspection>,
    report: Option<&CompileReport>,
) {
    if let Some(profile) = profile {
        emit_dispatch_warnings(profile);
        emit_vendor_warnings(profile);
    }
    if let Some(report) = report {
        emit_compiler_warnings(report);
    }
}

fn emit_dispatch_warnings(profile: &ExecutionProfileInspection) {
    for entry in &profile.kernel_dispatches {
        if entry.source == Some(CellSource::Ineligible) {
            tracing::warn!(
                target: "infer::readiness",
                graph = %entry.graph,
                op = %entry.op,
                variant = %entry.variant,
                cell = entry.cell.as_deref().unwrap_or("unknown"),
                count = entry.count,
                "dispatch runs a kernel cell its catalog rules out for this step"
            );
        }
        if !entry.fallback {
            continue;
        }
        tracing::warn!(
            target: "infer::readiness",
            graph = %entry.graph,
            op = %entry.op,
            format = %entry.format,
            variant = %entry.variant,
            count = entry.count,
            reason = entry.reason.as_deref().unwrap_or("unspecified"),
            "fallback kernel selected at startup"
        );
    }
}

fn emit_vendor_warnings(profile: &ExecutionProfileInspection) {
    for lib in &profile.vendor_libraries {
        if lib.available {
            continue;
        }
        tracing::warn!(
            target: "infer::readiness",
            library = %lib.name,
            detail = lib.detail.as_deref().unwrap_or("not found in linker or toolkit search paths"),
            "optional vendor GEMM library unavailable"
        );
    }
}

fn emit_compiler_warnings(report: &CompileReport) {
    for warning in &report.warnings {
        tracing::warn!(
            target: "infer::readiness",
            code = %warning.code,
            node = warning.node,
            "{}",
            warning.message
        );
    }
}
