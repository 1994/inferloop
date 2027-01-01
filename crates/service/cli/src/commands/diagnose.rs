//! Built-in `infer diagnose` subcommand: environment, library paths, bindings, and hotspots.

use super::DiagnoseOptions;
use super::diagnose_render::render_human_report;
#[cfg(native_backend)]
use crate::support::{configured_engine, example, results, run_to_idle, run_to_idle_with};
use crate::{backend, support::print, support::write_json};
#[cfg(cuda_backend)]
use infer_backend_cuda::device::{CudaDevice, cuda_compatibility_matrix, format_driver_version};
#[cfg(cuda_backend)]
use infer_backend_cuda::launch::capability::vendor_library_probes;
#[cfg(cuda_backend)]
use infer_backend_cuda::tuning::{TilingTable, table_path_from};
#[cfg(all(metal_backend, not(cuda_backend)))]
use infer_backend_metal::{MetalBackend, catalog as metal_catalog};
use infer_core::{Error, Result};
use infer_ir::kernel_catalog::{CellSource, KernelSelectionStatus};
#[cfg(native_backend)]
use infer_ir::{
    CompileReport, DeviceTimingMode, ExecutionProfileInspection, RequestInput, Workload,
};
use infer_ir::{
    HardwareCompatibilityRow, HardwareKernelMatrix, KernelCompatibilityEntry, KernelDispatchEntry,
};
#[cfg(all(metal_backend, not(cuda_backend)))]
use infer_ir::{KernelTierCapability, KernelTierStatus};
#[cfg(any(native_backend, test))]
use infer_ir::{TimedGraph, TimedPhase};
#[cfg(any(native_backend, test))]
use infer_observe::DeviceTimelineQuery;
#[cfg(native_backend)]
use infer_observe::MAX_DEVICE_TIMELINE_QUERY;
#[cfg(native_backend)]
use infer_observe::RequestMeasurement;
#[cfg(native_backend)]
use infer_runtime::Engine;
use serde::Serialize;
use std::collections::BTreeMap;
#[cfg(cuda_backend)]
use std::env::var_os;
use std::io::{self, Write};
use std::path::Path;

/// Divisor converting bytes/sec into gigabytes/sec for peak DRAM bandwidth display.
#[cfg(cuda_backend)]
const BYTES_PER_GB: f64 = 1e9;
/// Microseconds per millisecond.
#[cfg(native_backend)]
const US_PER_MS: f64 = 1000.0;
/// Microseconds per second for decode throughput conversion.
#[cfg(native_backend)]
const US_PER_SECOND: f64 = 1_000_000.0;
/// Nanoseconds per microsecond.
#[cfg(any(native_backend, test))]
const NS_PER_US: f64 = 1000.0;
/// Maximum percentage scale.
#[cfg(any(native_backend, test))]
const PERCENT_SCALE: f64 = 100.0;
/// Threshold in tenths of a percent (`15.0%`) above which glue overhead flags `SUBOPTIMAL`.
#[cfg(native_backend)]
const GLUE_WARNING_THRESHOLD_TENTHS: u32 = 150;
/// Divisor converting tenths of a percent to percentage points.
#[cfg(native_backend)]
const TENTHS_PER_PERCENT: f64 = 10.0;
/// Warmup prompt length executed before the measured node-level probe.
#[cfg(native_backend)]
const WARMUP_PROMPT_TOKENS: usize = 16;
/// Warmup decode length executed before the measured node-level probe.
#[cfg(native_backend)]
const WARMUP_DECODE_TOKENS: usize = 4;
/// Batch page size when reading back recorded device timelines.
#[cfg(native_backend)]
const TIMELINE_QUERY_LIMIT: usize = MAX_DEVICE_TIMELINE_QUERY;
/// Maximum number of top hotspots kept per execution phase.
#[cfg(any(native_backend, test))]
const TOP_HOTSPOTS_PER_PHASE: usize = 8;

#[derive(Debug, Clone, Serialize)]
pub(super) struct DeviceSummary {
    pub(super) ordinal: usize,
    pub(super) name: String,
    pub(super) architecture: String,
    pub(super) multiprocessors: u32,
    pub(super) total_memory_bytes: u64,
    pub(super) peak_bandwidth_gbps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct LibraryDiagnostic {
    pub(super) name: String,
    pub(super) available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) resolved_path: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) searched_dirs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) remediation: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct TuningCacheSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) path: Option<String>,
    pub(super) exists: bool,
    pub(super) total_records: usize,
    pub(super) families: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct EnvironmentSection {
    pub(super) backend: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) driver_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) device: Option<DeviceSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) kernel_matrix: Option<HardwareKernelMatrix>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) compatibility: Vec<KernelCompatibilityEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) kernel_selections: Vec<KernelSelectionStatus>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) vendor_libraries: Vec<LibraryDiagnostic>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tuning_cache: Option<TuningCacheSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct CompileSummary {
    pub(super) precision: String,
    pub(super) total_nodes: usize,
    pub(super) planned_steps: usize,
    pub(super) fused_regions: usize,
    pub(super) absorbed_nodes: usize,
    pub(super) fallback_steps: usize,
    pub(super) glue_share_pct: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct FallbackIssue {
    pub(super) graph: String,
    pub(super) op: String,
    pub(super) format: String,
    pub(super) variant: String,
    pub(super) count: usize,
    pub(super) reason: String,
    pub(super) remediation: String,
    /// The catalog cell the bucket runs, when the audit names one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cell: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) source: Option<CellSource>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct ModelAuditSection {
    pub(super) path: String,
    pub(super) status: String,
    pub(super) attention_profile: String,
    pub(super) prefill_width: usize,
    pub(super) batch_width: usize,
    pub(super) draft_depth: usize,
    pub(super) fast_groups: usize,
    pub(super) fallback_groups: usize,
    pub(super) fast_bindings: Vec<KernelDispatchEntry>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) fallbacks: Vec<FallbackIssue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) compile: Option<CompileSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct HotspotEntry {
    pub(super) graph: String,
    pub(super) op: String,
    pub(super) variant: String,
    pub(super) calls: usize,
    pub(super) total_us: f64,
    pub(super) mean_us: f64,
    pub(super) share_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct PhaseHotspots {
    pub(super) phase: String,
    pub(super) steps: usize,
    pub(super) total_us: f64,
    pub(super) entries: Vec<HotspotEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct RuntimeProbeSection {
    pub(super) prompt_tokens: usize,
    pub(super) decode_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ttft_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tpot_ms: Option<f64>,
    pub(super) e2e_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) decode_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) idle: Option<IdleSummary>,
    pub(super) phases: Vec<PhaseHotspots>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct IdleSummary {
    pub(super) steps: usize,
    pub(super) device_total_us: f64,
    pub(super) idle_total_us: f64,
    pub(super) idle_share_pct: f64,
    pub(super) transfer_us: f64,
    pub(super) memory_us: f64,
    pub(super) input_preparation_us: f64,
    pub(super) completion_us: f64,
    pub(super) unattributed_us: f64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct DiagnoseReport {
    pub(super) environment: EnvironmentSection,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) compatibility_matrix: Vec<HardwareCompatibilityRow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) model: Option<ModelAuditSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) runtime_probe: Option<RuntimeProbeSection>,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Diagnostic latency, bandwidth, and capacity summaries only need floating-point display precision"
)]
pub(super) const fn u64_to_f64(value: u64) -> f64 {
    value as f64
}

#[cfg(any(native_backend, test))]
#[expect(
    clippy::cast_precision_loss,
    reason = "Diagnostic nanosecond phase sums and call counts only need floating-point display precision"
)]
const fn u128_to_f64(value: u128) -> f64 {
    value as f64
}

#[cfg(any(native_backend, test))]
#[expect(
    clippy::cast_precision_loss,
    reason = "Diagnostic hotspot call counts only need floating-point division for averages"
)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

/// Inspect active GPU environment, libraries, kernel bindings, and runtime bottlenecks.
/// # Errors
/// Returns errors when model loading, validation, or probe execution fails.
pub fn diagnose(options: &DiagnoseOptions, selection: &backend::Selection) -> Result<()> {
    let package = options.model_path.as_deref().or(options.package.as_deref());
    let environment = inspect_environment(selection)?;
    let compatibility_matrix = if options.matrix {
        build_compatibility_matrix()
    } else {
        Vec::new()
    };
    let (model, runtime_probe) = match package {
        Some(path) => inspect_and_probe_model(path, options, selection, &environment)?,
        None => (None, None),
    };
    let report = DiagnoseReport {
        environment,
        compatibility_matrix,
        model,
        runtime_probe,
    };
    if let Some(output_path) = &options.output {
        write_json(output_path, &report)?;
    }
    if options.json {
        print(&report)
    } else {
        let mut out = io::stdout().lock();
        writeln!(out, "{}", render_human_report(&report)).map_err(|e| Error::invalid(e.to_string()))
    }
}

#[cfg(cuda_backend)]
fn build_compatibility_matrix() -> Vec<HardwareCompatibilityRow> {
    cuda_compatibility_matrix(true, true)
}

#[cfg(not(cuda_backend))]
const fn build_compatibility_matrix() -> Vec<HardwareCompatibilityRow> {
    Vec::new()
}

#[cfg(cuda_backend)]
fn inspect_environment(selection: &backend::Selection) -> Result<EnvironmentSection> {
    let probes = vendor_library_probes();
    let vendor_libraries: Vec<LibraryDiagnostic> = probes
        .into_iter()
        .map(|probe| LibraryDiagnostic {
            remediation: library_remediation(probe.name, probe.available),
            name: probe.name.to_owned(),
            available: probe.available,
            resolved_path: probe.resolved_path,
            searched_dirs: probe.searched_dirs,
            error: probe.error,
        })
        .collect();
    let cublas_ok = vendor_libraries
        .iter()
        .any(|lib| lib.name == "cublas" && lib.available);
    let cublas_lt_ok = vendor_libraries
        .iter()
        .any(|lib| lib.name == "cublasLt" && lib.available);
    let driver_version = CudaDevice::driver_version().ok().map(format_driver_version);
    let (device, kernel_matrix, compatibility, kernel_selections, note) =
        match CudaDevice::new(selection.device) {
            Ok(cuda) => {
                let profile = cuda.profile();
                let device = profile.ok().map(|p| DeviceSummary {
                    ordinal: selection.device,
                    name: p.name.clone(),
                    architecture: p.architecture.clone(),
                    multiprocessors: p.multiprocessors,
                    total_memory_bytes: p.total_memory_bytes,
                    peak_bandwidth_gbps: u64_to_f64(p.memory_bandwidth_bytes_per_second())
                        / BYTES_PER_GB,
                });
                let compatibility = cuda.compatibility_entries(cublas_ok, cublas_lt_ok);
                let kernel_selections = cuda.kernel_selections()?;
                (
                    device,
                    Some(cuda.kernel_matrix()),
                    compatibility,
                    kernel_selections,
                    None,
                )
            }
            Err(error) => (
                None,
                None,
                Vec::new(),
                Vec::new(),
                Some(format!(
                    "CUDA device {} unavailable: {error}",
                    selection.device
                )),
            ),
        };
    let tuning_cache = inspect_tuning_cache();
    Ok(EnvironmentSection {
        backend: "cuda",
        driver_version,
        device,
        kernel_matrix,
        compatibility,
        kernel_selections,
        vendor_libraries,
        tuning_cache: Some(tuning_cache),
        note,
    })
}

#[cfg(cuda_backend)]
fn inspect_tuning_cache() -> TuningCacheSummary {
    let Some(path) = table_path_from(var_os) else {
        return TuningCacheSummary {
            path: None,
            exists: false,
            total_records: 0,
            families: BTreeMap::new(),
        };
    };
    let path_str = path.display().to_string();
    if !path.exists() {
        return TuningCacheSummary {
            path: Some(path_str),
            exists: false,
            total_records: 0,
            families: BTreeMap::new(),
        };
    }
    match TilingTable::load(&path) {
        Ok(table) => {
            let families: BTreeMap<String, usize> = table
                .records
                .iter()
                .map(|(k, v)| (k.clone(), v.len()))
                .collect();
            let total_records = families.values().sum();
            TuningCacheSummary {
                path: Some(path_str),
                exists: true,
                total_records,
                families,
            }
        }
        Err(_) => TuningCacheSummary {
            path: Some(path_str),
            exists: true,
            total_records: 0,
            families: BTreeMap::new(),
        },
    }
}

#[cfg(all(metal_backend, not(cuda_backend)))]
fn inspect_environment(_selection: &backend::Selection) -> Result<EnvironmentSection> {
    let tier = |name: &str, status: KernelTierStatus| KernelTierCapability {
        tier: name.to_owned(),
        status,
    };
    let Some(target) = MetalBackend::system_cell_target() else {
        return Ok(EnvironmentSection {
            backend: "metal",
            driver_version: None,
            device: None,
            kernel_matrix: None,
            compatibility: Vec::new(),
            kernel_selections: Vec::new(),
            vendor_libraries: Vec::new(),
            tuning_cache: None,
            note: Some("No unified-memory Metal device available.".into()),
        });
    };
    let kernel_matrix = HardwareKernelMatrix {
        architecture: "metal".into(),
        tiers: vec![
            tier("metal_shaders", KernelTierStatus::Active),
            tier("simdgroup_matrix", KernelTierStatus::Active),
            tier("unified_memory_kv", KernelTierStatus::Active),
        ],
    };
    let compatibility = metal_catalog::compatibility_entries(&target);
    let kernel_selections = metal_catalog::kernel_selections(&target)?;
    Ok(EnvironmentSection {
        backend: "metal",
        driver_version: None,
        device: None,
        kernel_matrix: Some(kernel_matrix),
        compatibility,
        kernel_selections,
        vendor_libraries: Vec::new(),
        tuning_cache: None,
        note: Some("Metal compiles shaders natively without external cuBLAS libraries.".into()),
    })
}

#[cfg(not(native_backend))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the fallible signature shared with native backends"
)]
fn inspect_environment(_selection: &backend::Selection) -> Result<EnvironmentSection> {
    Ok(EnvironmentSection {
        backend: "none",
        driver_version: None,
        device: None,
        kernel_matrix: None,
        compatibility: Vec::new(),
        kernel_selections: Vec::new(),
        vendor_libraries: Vec::new(),
        tuning_cache: None,
        note: Some(
            "No native GPU backend enabled in this build (build with --features cuda or metal)."
                .into(),
        ),
    })
}

#[cfg(not(native_backend))]
fn inspect_and_probe_model(
    _path: &Path,
    _options: &DiagnoseOptions,
    _selection: &backend::Selection,
    _environment: &EnvironmentSection,
) -> Result<(Option<ModelAuditSection>, Option<RuntimeProbeSection>)> {
    Err(Error::unsupported(
        "model diagnosis requires a binary built with --features cuda (Linux, Windows) or Metal (macOS)",
    ))
}

#[cfg(native_backend)]
fn inspect_and_probe_model(
    path: &Path,
    options: &DiagnoseOptions,
    selection: &backend::Selection,
    environment: &EnvironmentSection,
) -> Result<(Option<ModelAuditSection>, Option<RuntimeProbeSection>)> {
    let probe_selection = backend::Selection {
        device_timing: if options.static_only {
            DeviceTimingMode::Off
        } else {
            DeviceTimingMode::Node
        },
        device_timing_sample_every: Some(1),
        ..selection.clone()
    };
    let mut engine = configured_engine(
        None,
        None,
        Some(path),
        options.host_memory_mib,
        probe_selection,
    )?;
    let inspection = engine.inspect();
    let audit = inspection
        .execution_profile
        .as_ref()
        .map(|profile| build_model_audit(path, profile, &environment.vendor_libraries));
    let probe = if options.static_only {
        None
    } else {
        Some(run_runtime_probe(&mut engine, options)?)
    };
    Ok((audit, probe))
}

#[cfg(native_backend)]
fn build_model_audit(
    path: &Path,
    profile: &ExecutionProfileInspection,
    env_libs: &[LibraryDiagnostic],
) -> ModelAuditSection {
    let mut fast_bindings = Vec::new();
    let mut fallbacks = Vec::new();
    for entry in &profile.kernel_dispatches {
        if entry.fallback {
            let reason = entry
                .reason
                .clone()
                .unwrap_or_else(|| "unspecified".to_owned());
            fallbacks.push(FallbackIssue {
                graph: entry.graph.clone(),
                op: entry.op.clone(),
                format: entry.format.clone(),
                variant: entry.variant.clone(),
                count: entry.count,
                remediation: remediation_for_reason(&reason).to_owned(),
                reason,
                cell: entry.cell.clone(),
                source: entry.source,
            });
        } else {
            fast_bindings.push(entry.clone());
        }
    }
    let compile = profile.compile_report.as_ref().map(summarize_compile);
    let unavailable_libs = profile
        .vendor_libraries
        .iter()
        .filter(|lib| !lib.available)
        .count()
        .max(
            env_libs
                .iter()
                .filter(|lib| lib.name != "nvjpeg" && !lib.available)
                .count(),
        );
    let status = classify_audit_status(
        fallbacks.len(),
        unavailable_libs,
        profile.compile_report.as_ref(),
    );
    ModelAuditSection {
        path: path.display().to_string(),
        status: status.to_owned(),
        attention_profile: profile.attention_profile.clone(),
        prefill_width: profile.prefill_width,
        batch_width: profile.batch_width,
        draft_depth: profile.draft_depth,
        fast_groups: fast_bindings.len(),
        fallback_groups: fallbacks.len(),
        fast_bindings,
        fallbacks,
        compile,
    }
}

#[cfg(native_backend)]
fn summarize_compile(report: &CompileReport) -> CompileSummary {
    CompileSummary {
        precision: format!("{:?}", report.precision.storage),
        total_nodes: report.total_nodes,
        planned_steps: report.planned_steps,
        fused_regions: report.fused_regions,
        absorbed_nodes: report.absorbed_nodes,
        fallback_steps: report.fallback_steps,
        glue_share_pct: f64::from(report.glue_share_pct_tenths) / TENTHS_PER_PERCENT,
        warnings: report
            .warnings
            .iter()
            .map(|w| format!("{}: {}", w.code, w.message))
            .collect(),
    }
}

#[cfg(native_backend)]
fn classify_audit_status(
    fallback_groups: usize,
    unavailable_libs: usize,
    compile: Option<&CompileReport>,
) -> &'static str {
    if fallback_groups > 0 || unavailable_libs > 0 || compile.is_some_and(|c| c.fallback_steps > 0)
    {
        return "DEGRADED";
    }
    let glue_high = compile.is_some_and(|c| {
        !c.warnings.is_empty()
            || c.glue_share_pct_tenths > GLUE_WARNING_THRESHOLD_TENTHS
            || c.track_b_steps > 0
    });
    if glue_high {
        "SUBOPTIMAL"
    } else {
        "FAST_PATH_READY"
    }
}

#[cfg(native_backend)]
fn run_runtime_probe(
    engine: &mut Engine<backend::SelectedBackend>,
    options: &DiagnoseOptions,
) -> Result<RuntimeProbeSection> {
    let max_seq = engine.model().max_sequence;
    if options.prompt_tokens == 0
        || options.decode_tokens == 0
        || options
            .prompt_tokens
            .checked_add(options.decode_tokens)
            .is_none_or(|total| total > max_seq)
    {
        return Err(Error::invalid(format!(
            "diagnose probe tokens exceed model max_sequence ({max_seq})"
        )));
    }
    let vocab = engine.model().vocab_size;
    let warmup_prompt = WARMUP_PROMPT_TOKENS.min(max_seq.saturating_sub(1)).max(1);
    let warmup_decode = WARMUP_DECODE_TOKENS
        .min(max_seq.saturating_sub(warmup_prompt))
        .max(1);
    let _ = submit_probe_request(engine, 1, vocab, warmup_prompt, warmup_decode, None)?;
    let (mut cursor, baseline_evicted) = drain_timeline_cursor(engine)?;
    let mut timeline = DeviceTimelineQuery {
        records: Vec::new(),
        next: cursor,
        evicted: 0,
        variants: Vec::new(),
    };
    let measurement = submit_probe_request(
        engine,
        2,
        vocab,
        options.prompt_tokens,
        options.decode_tokens,
        Some((&mut cursor, &mut timeline)),
    )?;
    drain_timelines_into(engine, &mut cursor, &mut timeline)?;
    let evicted = timeline.evicted.saturating_sub(baseline_evicted);
    let phases = aggregate_hotspots(&timeline);
    let idle = aggregate_idle(&timeline);
    let note = probe_note(evicted, &phases);
    let decode_tok_s = measurement
        .max_tpot_us
        .filter(|us| *us > 0)
        .map(|us| US_PER_SECOND / u64_to_f64(us));
    Ok(RuntimeProbeSection {
        prompt_tokens: options.prompt_tokens,
        decode_tokens: options.decode_tokens,
        ttft_ms: measurement.ttft_us.map(|us| u64_to_f64(us) / US_PER_MS),
        tpot_ms: measurement.max_tpot_us.map(|us| u64_to_f64(us) / US_PER_MS),
        e2e_ms: u64_to_f64(measurement.e2e_us) / US_PER_MS,
        decode_tok_s,
        note,
        idle,
        phases,
    })
}

#[cfg(any(native_backend, test))]
pub(super) fn probe_note(evicted: u64, phases: &[PhaseHotspots]) -> Option<String> {
    match (evicted > 0, phases.is_empty()) {
        (true, true) => Some(format!(
            "No device timeline steps retained ({evicted} step(s) evicted from ring buffer); node breakdown unavailable"
        )),
        (true, false) => Some(format!(
            "{evicted} device timeline step(s) evicted from ring buffer before readback; hotspot totals omit those steps"
        )),
        (false, true) => Some(
            "No device timeline records collected; step timing skipped or non-device execution"
                .to_owned(),
        ),
        (false, false) => None,
    }
}

#[cfg(native_backend)]
fn submit_probe_request(
    engine: &mut Engine<backend::SelectedBackend>,
    id: u64,
    vocab: usize,
    prompt_tokens: usize,
    output_tokens: usize,
    mut timeline_sink: Option<(&mut u64, &mut DeviceTimelineQuery)>,
) -> Result<RequestMeasurement> {
    let mut request = example(
        id,
        Workload::Generate {
            max_new_tokens: output_tokens,
        },
    )?;
    let req_id = request.id;
    request.input = RequestInput::Sequence {
        tokens: (0..prompt_tokens)
            .map(|i| {
                u32::try_from(i % vocab).map_err(|_| Error::invalid("vocabulary exceeds token ABI"))
            })
            .collect::<Result<Vec<_>>>()?
            .into(),
        media: vec![],
    };
    engine.submit(request)?;
    match &mut timeline_sink {
        Some((cursor, timeline)) => {
            let _ = run_to_idle_with(engine, |eng| drain_timelines_into(eng, cursor, timeline))?;
        }
        None => {
            let _ = run_to_idle(engine)?;
        }
    }
    results(engine, &[req_id])?
        .into_iter()
        .next()
        .map(|completed| completed.measurement)
        .ok_or_else(|| Error::invariant("missing completed diagnose probe request"))
}

#[cfg(native_backend)]
fn drain_timeline_cursor(engine: &Engine<backend::SelectedBackend>) -> Result<(u64, u64)> {
    let mut cursor = 0u64;
    let mut evicted = 0u64;
    loop {
        let query = engine.device_timelines(cursor, TIMELINE_QUERY_LIMIT)?;
        cursor = query.next;
        evicted = evicted.max(query.evicted);
        if query.records.is_empty() {
            return Ok((cursor, evicted));
        }
    }
}

#[cfg(native_backend)]
fn drain_timelines_into(
    engine: &Engine<backend::SelectedBackend>,
    cursor: &mut u64,
    combined: &mut DeviceTimelineQuery,
) -> Result<()> {
    loop {
        let query = engine.device_timelines(*cursor, TIMELINE_QUERY_LIMIT)?;
        *cursor = query.next;
        combined.next = query.next;
        combined.evicted = combined.evicted.max(query.evicted);
        if !query.variants.is_empty() {
            combined.variants = query.variants;
        }
        if query.records.is_empty() {
            return Ok(());
        }
        combined.records.extend(query.records);
    }
}

#[cfg(any(native_backend, test))]
pub(super) fn aggregate_idle(query: &DeviceTimelineQuery) -> Option<IdleSummary> {
    if query.records.is_empty() {
        return None;
    }
    let mut device_total_ns = 0u128;
    let mut inter_step_gap_ns = 0u128;
    let mut idle_total_ns = 0u128;
    let mut transfer_ns = 0u128;
    let mut memory_ns = 0u128;
    let mut input_preparation_ns = 0u128;
    let mut completion_ns = 0u128;
    let mut unattributed_ns = 0u128;
    for record in &query.records {
        let sample = &record.sample;
        device_total_ns += u128::from(sample.total_ns());
        inter_step_gap_ns += u128::from(sample.inter_step_gap_ns);
        idle_total_ns += u128::from(sample.idle.total_ns);
        transfer_ns += u128::from(sample.idle.transfer_ns);
        memory_ns += u128::from(sample.idle.memory_ns);
        input_preparation_ns += u128::from(sample.idle.input_preparation_ns);
        completion_ns += u128::from(sample.idle.completion_ns);
        unattributed_ns += u128::from(sample.idle.unattributed_ns());
    }
    let span_ns = device_total_ns + inter_step_gap_ns;
    let idle_share_pct = if span_ns > 0 {
        (u128_to_f64(idle_total_ns) / u128_to_f64(span_ns)) * PERCENT_SCALE
    } else {
        0.0
    };
    Some(IdleSummary {
        steps: query.records.len(),
        device_total_us: u128_to_f64(device_total_ns) / NS_PER_US,
        idle_total_us: u128_to_f64(idle_total_ns) / NS_PER_US,
        idle_share_pct,
        transfer_us: u128_to_f64(transfer_ns) / NS_PER_US,
        memory_us: u128_to_f64(memory_ns) / NS_PER_US,
        input_preparation_us: u128_to_f64(input_preparation_ns) / NS_PER_US,
        completion_us: u128_to_f64(completion_ns) / NS_PER_US,
        unattributed_us: u128_to_f64(unattributed_ns) / NS_PER_US,
    })
}

#[cfg(any(native_backend, test))]
pub(super) fn aggregate_hotspots(query: &DeviceTimelineQuery) -> Vec<PhaseHotspots> {
    type BucketKey = (&'static str, &'static str, &'static str, String);
    let mut phase_steps: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut phase_total_ns: BTreeMap<&'static str, u128> = BTreeMap::new();
    let mut buckets: BTreeMap<BucketKey, (usize, u128)> = BTreeMap::new();

    for record in &query.records {
        let mut step_phases: Vec<&'static str> = record
            .sample
            .intervals
            .iter()
            .map(|interval| interval.phase.label())
            .collect();
        step_phases.sort_unstable();
        step_phases.dedup();
        for phase in step_phases {
            *phase_steps.entry(phase).or_default() += 1;
        }
        if record.sample.segments.is_empty() {
            for interval in &record.sample.intervals {
                let phase = interval.phase.label();
                let dur = u128::from(interval.duration_ns);
                *phase_total_ns.entry(phase).or_default() += dur;
                let entry = buckets
                    .entry((phase, "target", "phase_total", phase.to_owned()))
                    .or_default();
                entry.0 += 1;
                entry.1 += dur;
            }
            continue;
        }
        for segment in &record.sample.segments {
            let phase = segment.phase.label();
            let graph = match segment.graph {
                TimedGraph::Target => "target",
                TimedGraph::Draft => "draft",
            };
            let variant = segment
                .variant
                .and_then(|idx| query.variants.get(usize::from(idx)))
                .map_or_else(|| "default".to_owned(), Clone::clone);
            let dur = u128::from(segment.duration_ns);
            *phase_total_ns.entry(phase).or_default() += dur;
            let entry = buckets
                .entry((phase, graph, segment.op.label(), variant))
                .or_default();
            entry.0 += 1;
            entry.1 += dur;
        }
    }

    build_phase_hotspot_list(&phase_steps, &phase_total_ns, buckets)
}

#[cfg(any(native_backend, test))]
fn build_phase_hotspot_list(
    phase_steps: &BTreeMap<&'static str, usize>,
    phase_total_ns: &BTreeMap<&'static str, u128>,
    buckets: BTreeMap<(&'static str, &'static str, &'static str, String), (usize, u128)>,
) -> Vec<PhaseHotspots> {
    let mut by_phase: BTreeMap<&'static str, Vec<HotspotEntry>> = BTreeMap::new();
    for ((phase, graph, op, variant), (calls, dur_ns)) in buckets {
        let total_phase = phase_total_ns.get(phase).copied().unwrap_or(0);
        let total_us = u128_to_f64(dur_ns) / NS_PER_US;
        let share_pct = if total_phase > 0 {
            (u128_to_f64(dur_ns) / u128_to_f64(total_phase)) * PERCENT_SCALE
        } else {
            0.0
        };
        by_phase.entry(phase).or_default().push(HotspotEntry {
            graph: graph.to_owned(),
            op: op.to_owned(),
            variant,
            calls,
            total_us,
            mean_us: total_us / usize_to_f64(calls),
            share_pct,
        });
    }
    let mut phases = Vec::new();
    for phase in TimedPhase::ALL {
        let label = phase.label();
        let Some(mut entries) = by_phase.remove(label) else {
            continue;
        };
        entries.sort_by(|a, b| b.total_us.total_cmp(&a.total_us));
        entries.truncate(TOP_HOTSPOTS_PER_PHASE);
        phases.push(PhaseHotspots {
            phase: label.to_owned(),
            steps: phase_steps.get(label).copied().unwrap_or(0),
            total_us: u128_to_f64(phase_total_ns.get(label).copied().unwrap_or(0)) / NS_PER_US,
            entries,
        });
    }
    phases
}

#[cfg(any(cuda_backend, test))]
pub(super) fn library_remediation(name: &str, available: bool) -> Option<String> {
    if available {
        return None;
    }
    Some(match name {
        "cublas" | "cublasLt" => {
            "Install cuBLAS in the active Python environment (pip install nvidia-cublas) or with a CUDA Toolkit, or add the directory containing libcublas.so.* and libcublasLt.so.* to LD_LIBRARY_PATH (e.g. /usr/local/cuda/lib64), on Windows to PATH."
                .to_owned()
        }
        "nvjpeg" => {
            "Install libnvjpeg from the CUDA toolkit (optional; only needed for GPU JPEG image decoding)."
                .to_owned()
        }
        _ => format!("Ensure `{name}` shared library is installed and readable in toolkit/linker paths."),
    })
}

#[cfg(any(native_backend, test))]
pub(super) fn remediation_for_reason(reason: &str) -> &'static str {
    match reason {
        "cublas_unavailable" => {
            "libcublas.so could not be opened: install CUDA toolkit libraries or add their directory to LD_LIBRARY_PATH (e.g. /usr/local/cuda/lib64), on Windows to PATH."
        }
        "cublaslt_unavailable" => {
            "libcublasLt.so could not be opened: install it (CUDA toolkit) or add its directory to LD_LIBRARY_PATH, on Windows to PATH, to enable FP8 tensor cores."
        }
        "missing_fp8_activation_quant" => {
            "Activations were not dynamically quantized to FP8 before Linear; check model quantization config or activation quantizer binding."
        }
        "missing_fp4_activation_scale" => {
            "NVFP4 dynamic activation scale is missing for this shape/mode; check FP4 workspace preparation."
        }
        "canonical_attention_profile" => {
            "Run without overriding --cuda-attention-profile=canonical (or pass --cuda-attention-profile bf16) to enable FlashInfer MMA attention."
        }
        "attention_geometry_or_arch_unsupported" => {
            "Attention head geometry or architecture falls outside FlashInfer MMA support; verify head_dim/GQA alignment."
        }
        "chunked_recurrent_disabled" | "moe_chunked_recurrent_disabled" => {
            "Chunked WY recurrence is disabled for this geometry/MoE path, falling back to per-token recurrence."
        }
        "unbatched_fp8_expert" | "unbatched_expert_row" => {
            "Expert linear fell back to unbatched row execution; widen prefill batch width or check grouped-expert alignment."
        }
        _ => {
            "Check kernel dispatch constraints and vendor library availability in Environment section above."
        }
    }
}
