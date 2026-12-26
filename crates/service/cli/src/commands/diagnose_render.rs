//! Human-readable terminal renderer for `infer diagnose`.

use super::diagnose::{
    DiagnoseReport, EnvironmentSection, FallbackIssue, LibraryDiagnostic, ModelAuditSection,
    PhaseHotspots, RuntimeProbeSection, TuningCacheSummary, u64_to_f64,
};
use infer_ir::kernel_catalog::{CellSource, KernelSelectionStatus};
use infer_ir::{HardwareCompatibilityRow, KernelCompatibilityEntry, KernelTierStatus};
use std::env::var_os;
use std::fmt::Write as _;
use std::io::{IsTerminal, stdout};

/// Key kernel families summarized per cell in the `--matrix` Cartesian table.
const MATRIX_COLUMNS: [(&str, &str); 5] = [
    ("fp8_block_gemm", "fp8-blk"),
    ("fp8_channel_gemm", "fp8-ch"),
    ("nvfp4_gemm", "nvfp4"),
    ("flashinfer_prefill", "attn"),
    ("pdl_and_clusters", "pdl"),
];

/// Maximum searched directories listed in one missing-library diagnostic block.
const MAX_DISPLAY_SEARCH_DIRS: usize = 6;
/// Bytes per gibibyte for VRAM formatting.
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
/// Milliseconds threshold when formatting microsecond hotspot timings.
const US_PER_MS_F64: f64 = 1000.0;
/// Width of the horizontal divider printed under each diagnose section.
const RULE_WIDTH: usize = 70;

pub(super) fn render_human_report(report: &DiagnoseReport) -> String {
    let color = stdout().is_terminal() && var_os("NO_COLOR").is_none();
    render_with_color(report, color)
}

pub(super) fn render_with_color(report: &DiagnoseReport, color: bool) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n  {}  {}\n  {}",
        style(color, "1;36", "◆ infer diagnose"),
        style(color, "2", concat!("v", env!("CARGO_PKG_VERSION"))),
        style(color, "2", &"─".repeat(RULE_WIDTH)),
    );
    render_environment(&mut out, &report.environment, color);
    if !report.compatibility_matrix.is_empty() {
        render_compatibility_matrix(&mut out, &report.compatibility_matrix, color);
    }
    if let Some(model) = &report.model {
        render_model_audit(&mut out, model, color);
    }
    if let Some(probe) = &report.runtime_probe {
        render_runtime_probe(&mut out, probe, color);
    }
    out
}

fn style(color: bool, code: &str, text: &str) -> String {
    if color {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

fn render_environment(out: &mut String, env: &EnvironmentSection, color: bool) {
    let _ = writeln!(out, "\n{}", style(color, "1", "[Environment]"));
    let _ = writeln!(out, "  Backend       {}", env.backend);
    if let Some(driver) = &env.driver_version {
        let _ = writeln!(out, "  Driver        {driver}");
    }
    if let Some(device) = &env.device {
        let gib = u64_to_f64(device.total_memory_bytes) / GIB_F64;
        let _ = writeln!(
            out,
            "  Device        [{}] {} · {} · {} SMs · {:.1} GiB · {:.0} GB/s",
            device.ordinal,
            device.name,
            device.architecture,
            device.multiprocessors,
            gib,
            device.peak_bandwidth_gbps,
        );
    }
    if let Some(matrix) = &env.kernel_matrix {
        let tiers: Vec<String> = matrix
            .tiers
            .iter()
            .filter(|tier| matches!(tier.status, KernelTierStatus::Active))
            .map(|tier| tier.tier.clone())
            .collect();
        if !tiers.is_empty() {
            let _ = writeln!(out, "  Active Tiers  {}", tiers.join(" · "));
        }
    }
    if let Some(cache) = &env.tuning_cache {
        let state = if cache.exists {
            format!(
                "{} records ({})",
                cache.total_records,
                format_families(cache)
            )
        } else {
            "not initialized yet".to_owned()
        };
        let path = cache.path.as_deref().unwrap_or("<unavailable>");
        let _ = writeln!(out, "  Tuning Cache  {state} · {path}");
    }
    if let Some(note) = &env.note {
        let _ = writeln!(out, "  Note          {note}");
    }
    if !env.vendor_libraries.is_empty() {
        render_libraries(out, &env.vendor_libraries, color);
    }
    if !env.compatibility.is_empty() {
        render_host_compatibility(out, &env.compatibility, color);
    }
    if !env.kernel_selections.is_empty() {
        render_kernel_selections(out, &env.kernel_selections, color);
    }
}

fn render_kernel_selections(out: &mut String, selections: &[KernelSelectionStatus], color: bool) {
    let _ = writeln!(
        out,
        "\n{}",
        style(color, "1", "[Kernel Catalog (Baseline Resolution)]"),
    );
    for selection in selections {
        let point = format!(
            "{} {} {}",
            selection.family, selection.phase, selection.profile
        );
        if let (Some(cell), Some(framework)) = (&selection.cell, &selection.framework) {
            let icon = status_icon(KernelTierStatus::Active, color);
            let _ = writeln!(out, "  {icon} {point:<34} → {cell} [{framework}]");
        } else {
            let icon = status_icon(KernelTierStatus::Unsupported, color);
            let _ = writeln!(out, "  {icon} {point:<34} → unsupported");
        }
        for rejected in &selection.rejected {
            let _ = writeln!(out, "      ✗ {rejected}");
        }
    }
}

fn status_icon(status: KernelTierStatus, color: bool) -> String {
    match status {
        KernelTierStatus::Active => style(color, "32", "✓"),
        KernelTierStatus::Fallback => style(color, "33", "~"),
        KernelTierStatus::Unsupported => style(color, "31", "✖"),
    }
}

fn render_host_compatibility(out: &mut String, entries: &[KernelCompatibilityEntry], color: bool) {
    let active = entries
        .iter()
        .filter(|entry| entry.status == KernelTierStatus::Active)
        .count();
    let _ = writeln!(
        out,
        "\n{} ({active}/{} active)",
        style(color, "1", "[Kernel Compatibility (Current Host)]"),
        entries.len(),
    );
    for entry in entries {
        let icon = status_icon(entry.status, color);
        let detail = entry
            .reason
            .as_deref()
            .map_or_else(String::new, |why| format!("  [{why}]"));
        let _ = writeln!(
            out,
            "  {icon} {:<20} {:<14} → {}{detail}",
            entry.family, entry.recipe, entry.variant,
        );
    }
}

fn render_compatibility_matrix(out: &mut String, rows: &[HardwareCompatibilityRow], color: bool) {
    let _ = writeln!(
        out,
        "\n{} (assuming cublas & cublasLt installed; use --json for all families)",
        style(color, "1", "[Compatibility Matrix (GPU x CUDA Driver)]"),
    );
    let mut last_arch = String::new();
    for row in rows {
        if row.architecture != last_arch {
            last_arch.clone_from(&row.architecture);
            let _ = writeln!(
                out,
                "\n  {} ({})",
                style(color, "1;36", &row.label),
                row.architecture,
            );
        }
        let active = row
            .entries
            .iter()
            .filter(|entry| entry.status == KernelTierStatus::Active)
            .count();
        let cols: Vec<String> = MATRIX_COLUMNS
            .iter()
            .map(|&(family, short)| {
                row.entries.iter().find(|e| e.family == family).map_or_else(
                    || format!("{short}: ?"),
                    |entry| {
                        format!(
                            "{}{} {}",
                            status_icon(entry.status, color),
                            short,
                            entry.variant
                        )
                    },
                )
            })
            .collect();
        let _ = writeln!(
            out,
            "    {:<12} ({:>2}/{:<2})  {}",
            row.driver_label,
            active,
            row.entries.len(),
            cols.join(" | "),
        );
    }
}

fn format_families(cache: &TuningCacheSummary) -> String {
    if cache.families.is_empty() {
        return "empty".to_owned();
    }
    cache
        .families
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn render_libraries(out: &mut String, libs: &[LibraryDiagnostic], color: bool) {
    let _ = writeln!(out, "\n{}", style(color, "1", "[Vendor Libraries]"));
    for lib in libs {
        if lib.available {
            let icon = style(color, "32", "✓");
            let path = lib.resolved_path.as_deref().unwrap_or("loaded");
            let _ = writeln!(out, "  {icon} {:<12}{path}", lib.name);
            continue;
        }
        let icon = style(color, "31", "✖");
        let err = lib.error.as_deref().unwrap_or("not found");
        let _ = writeln!(out, "  {icon} {:<12}MISSING ({err})", lib.name);
        if lib.searched_dirs.is_empty() {
            let _ = writeln!(
                out,
                "    searched:   none of the standard CUDA/Conda library directories exist"
            );
        } else {
            let preview: Vec<&str> = lib
                .searched_dirs
                .iter()
                .take(MAX_DISPLAY_SEARCH_DIRS)
                .map(String::as_str)
                .collect();
            let extra = lib
                .searched_dirs
                .len()
                .saturating_sub(MAX_DISPLAY_SEARCH_DIRS);
            let suffix = if extra > 0 {
                format!(" (+{extra} more)")
            } else {
                String::new()
            };
            let _ = writeln!(out, "    searched:   {}{suffix}", preview.join(", "));
        }
        if let Some(remediation) = &lib.remediation {
            let _ = writeln!(out, "    fix:        {remediation}");
        }
    }
}

fn render_model_audit(out: &mut String, model: &ModelAuditSection, color: bool) {
    let _ = writeln!(out, "\n{}", style(color, "1", "[Kernel Audit]"));
    let badge = match model.status.as_str() {
        "FAST_PATH_READY" => style(color, "1;32", "● FAST PATH READY"),
        "SUBOPTIMAL" => style(color, "1;33", "▲ SUBOPTIMAL"),
        _ => style(color, "1;31", "✖ DEGRADED"),
    };
    let _ = writeln!(
        out,
        "  Status        {badge}  ({} fast · {} fallbacks)",
        model.fast_groups, model.fallback_groups
    );
    let _ = writeln!(out, "  Model         {}", model.path);
    let _ = writeln!(
        out,
        "  Config        attn={} · prefill={} · batch={} · draft={}",
        model.attention_profile, model.prefill_width, model.batch_width, model.draft_depth
    );
    if let Some(compile) = &model.compile {
        let _ = writeln!(
            out,
            "  Compiler      {} → {} steps · {} fused · {} absorbed · {} · glue {:.1}%",
            compile.total_nodes,
            compile.planned_steps,
            compile.fused_regions,
            compile.absorbed_nodes,
            compile.precision,
            compile.glue_share_pct
        );
        for warning in &compile.warnings {
            let _ = writeln!(out, "  {} {warning}", style(color, "33", "⚠"));
        }
    }
    for entry in &model.fast_bindings {
        let _ = write!(
            out,
            "  {} {:<16} {:<14} → {} ({}x)",
            style(color, "32", "✓"),
            entry.graph,
            entry.op,
            entry.variant,
            entry.count
        );
        render_cell(out, entry.cell.as_deref(), entry.source);
    }
    if !model.fallbacks.is_empty() {
        render_fallbacks(out, &model.fallbacks, color);
    }
}

/// Ends a dispatch line with the catalog cell it runs and how that cell was chosen.
fn render_cell(out: &mut String, cell: Option<&str>, source: Option<CellSource>) {
    if let (Some(cell), Some(source)) = (cell, source) {
        let _ = write!(out, " cell {cell} [{}]", source.label());
    }
    let _ = writeln!(out);
}

fn render_fallbacks(out: &mut String, fallbacks: &[FallbackIssue], color: bool) {
    let _ = writeln!(
        out,
        "\n{}",
        style(color, "1;33", "[Fallbacks & Remediation]")
    );
    for item in fallbacks {
        let _ = write!(
            out,
            "  {} {}/{} ({}) → {} [{}x] ({})",
            style(color, "31", "✖"),
            item.graph,
            item.op,
            item.format,
            item.variant,
            item.count,
            item.reason
        );
        render_cell(out, item.cell.as_deref(), item.source);
        let _ = writeln!(out, "    fix: {}", item.remediation);
    }
}

fn render_runtime_probe(out: &mut String, probe: &RuntimeProbeSection, color: bool) {
    let _ = writeln!(out, "\n{}", style(color, "1", "[Runtime Node Hotspots]"));
    let ttft = probe
        .ttft_ms
        .map_or_else(|| "n/a".to_owned(), |ms| format!("{ms:.2}ms"));
    let tpot = probe
        .tpot_ms
        .map_or_else(|| "n/a".to_owned(), |ms| format!("{ms:.2}ms"));
    let tok_s = probe
        .decode_tok_s
        .map_or_else(|| "n/a".to_owned(), |tps| format!("{tps:.1} tok/s"));
    let _ = writeln!(
        out,
        "  Probe         prompt={} · decode={} · TTFT={ttft} · TPOT={tpot} · {tok_s} · e2e={:.2}ms",
        probe.prompt_tokens, probe.decode_tokens, probe.e2e_ms
    );
    if let Some(idle) = &probe.idle {
        let other = if idle.unattributed_us > 0.0 {
            format!(" · other={}", format_us(idle.unattributed_us))
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  Idle          {} ({:.1}% of {} step(s))  transfer={} · memory={} · input_prep={} · completion={}{other}",
            format_us(idle.idle_total_us),
            idle.idle_share_pct,
            idle.steps,
            format_us(idle.transfer_us),
            format_us(idle.memory_us),
            format_us(idle.input_preparation_us),
            format_us(idle.completion_us),
        );
    }
    if let Some(note) = &probe.note {
        let _ = writeln!(out, "  {} {note}", style(color, "33", "⚠"));
    }
    for phase in &probe.phases {
        render_phase_hotspots(out, phase, color);
    }
}

fn render_phase_hotspots(out: &mut String, phase: &PhaseHotspots, color: bool) {
    let _ = writeln!(
        out,
        "\n  {} ({} step(s), measured sum {})",
        style(color, "36", &phase.phase),
        phase.steps,
        format_us(phase.total_us),
    );
    for entry in &phase.entries {
        let label = format!("{}:{} ({})", entry.graph, entry.op, entry.variant);
        let _ = writeln!(
            out,
            "    {:<42} {:>5.1}%  {:>9}  {:>4}x  (avg {})",
            label,
            entry.share_pct,
            format_us(entry.total_us),
            entry.calls,
            format_us(entry.mean_us),
        );
    }
}

fn format_us(us: f64) -> String {
    if us >= US_PER_MS_F64 {
        format!("{:.2}ms", us / US_PER_MS_F64)
    } else {
        format!("{us:.1}us")
    }
}
