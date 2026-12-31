use super::{SelectedBackend, Selection};
use crate::constants::{
    DEFAULT_GPU_MEMORY_UTILIZATION, DEFAULT_UNIFIED_MEMORY_UTILIZATION, GIB_U64, MIB_U64,
};
use crate::support::memory::utilization_bytes;
use infer_backend_cuda::Arch;
use infer_backend_cuda::device::{ColdPath, CudaDevice, DeviceProfile};
use infer_backend_cuda::diagnostics::DiagnosticsConfig;
use infer_backend_cuda::tuning::{TuningReport, kernel_identity_dir_from, table_path_from};
use infer_backend_cuda::{
    executor::CudaBackend,
    loading::{LoadOptions, LoadedModel, resolve_kv_cache},
};
use infer_core::{Error, ErrorCode, Fault, ModelId, Result};
use infer_ir::{BackboneKind, DType, DeviceTimingConfig};
use infer_models::{
    QuantizedPackage, SOLOSPEC_MASK_TOKEN, WeightEncoding, resolve_solospec_token_id,
};
use std::env::var_os;
use std::fs;
use std::path::Path;

use super::defaults;
use super::speculation;
use infer_explain::human_bytes;
use infer_model_providers::{attach_draft, default_registry};
use std::time::Instant;

/// Divisor extracting the major CUDA driver API version from `cuDriverGetVersion`.
const DRIVER_MAJOR_DIVISOR: u32 = 1000;
/// Divisor extracting the minor CUDA driver API version from the remainder.
const DRIVER_MINOR_DIVISOR: u32 = 10;
/// Initial attempt plus staged fallbacks: drop automatic MTP first, then BF16 `FlashInfer`.
const MAX_AUTOMATIC_LOAD_ATTEMPTS: usize = 3;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct AutoProfileState {
    pub(super) mtp_active: bool,
    pub(super) bf16_attention: bool,
}

pub(super) fn next_conservative_selection(
    selection: &Selection,
    auto: AutoProfileState,
) -> Option<(Selection, &'static str)> {
    if auto.mtp_active {
        // The attention profile stays automatic, so the next shortage can still lower it.
        return Some((
            Selection {
                num_speculative_tokens: Some(super::SpeculativeTokens::Depth(0)),
                ..selection.clone()
            },
            "automatic execution profile with MTP did not fit; retrying without MTP while preserving fast BF16 attention",
        ));
    }
    if auto.bf16_attention {
        return Some((
            Selection {
                attention_profile: Some(super::CudaAttentionProfile::Canonical),
                ..selection.clone()
            },
            "automatic BF16 attention profile did not fit; retrying with canonical attention",
        ));
    }
    None
}

pub fn load(path: &Path, memory_bytes: u64, selection: &Selection) -> Result<SelectedBackend> {
    let mut current = selection.clone();
    for _attempt in 0..MAX_AUTOMATIC_LOAD_ATTEMPTS {
        let mut auto = AutoProfileState::default();
        match load_once(path, memory_bytes, &current, &mut auto) {
            Ok(backend) => return Ok(backend),
            Err(error) if may_be_device_shortage(&error) => {
                let Some((next, reason)) = next_conservative_selection(&current, auto) else {
                    return Err(error);
                };
                tracing::warn!(target: "infer::load", %error, "{reason}");
                let recovery = open_device(current.device)?;
                recovery.synchronize(ColdPath::diagnostics())?;
                drop(recovery);
                current = next;
            }
            Err(error) => return Err(error),
        }
    }
    Err(Error::invariant("automatic CUDA load retry loop exhausted"))
}

fn load_once(
    path: &Path,
    memory_bytes: u64,
    selection: &Selection,
    auto: &mut AutoProfileState,
) -> Result<SelectedBackend> {
    if selection.num_gpu_blocks_override.is_some() || selection.upload_staging_mib.is_some() {
        return Err(Error::unsupported(
            "CUDA physical KV blocks/upload staging overrides are not implemented",
        ));
    }
    let started = Instant::now();
    CudaDevice::check_runtime_prerequisites()?;
    CudaDevice::enable_kernel_cache()?;
    CudaDevice::enable_identity_cache(kernel_identity_dir_from(var_os).as_deref());
    let device = open_device(selection.device)?;
    let (_, total) = device.memory_info(ColdPath::diagnostics())?;
    // A retry may reuse freed blocks still reserved in this context's pool.
    let free = device.allocatable_memory_bytes(ColdPath::diagnostics())?;
    // Account for CUDA context and any pre-existing allocations so --gpu-memory-utilization
    // bounds real driver-visible (nvidia-smi) usage.
    let pre_load_driver_used = total.saturating_sub(free);
    let utilization = memory_utilization(selection, device.shares_host_memory());
    // vLLM semantics: the utilization fraction bounds the whole engine, context and weights included.
    let share = utilization_bytes(total, utilization)?;
    let requested = share.min(if memory_bytes == 0 {
        total
    } else {
        memory_bytes
    });
    let limit = requested.min(total.saturating_sub(GIB_U64));
    let budget = LoadBudget {
        limit,
        free,
        total,
        utilization,
    };
    let (summary, mut package) =
        preflight_and_report(path, &device, budget, limit, memory_bytes, selection, auto)?;
    attach_selected_draft(path, selection, &mut package)?;
    let loaded = LoadedModel::open_package(
        device,
        package,
        build_load_options(selection, &summary, limit),
    )
    .map_err(|error| load_failure(&error, budget))?;
    report_tuning(loaded.tuning());
    // Prompt scratch is allocated with the first sequence and shared by all of them.
    let weights_used = free.saturating_sub(
        loaded
            .device()
            .allocatable_memory_bytes(ColdPath::diagnostics())?,
    );
    let shared_scratch = loaded.shared_scratch_bytes()?;
    let used = pre_load_driver_used
        .saturating_add(weights_used)
        .saturating_add(shared_scratch);
    let Some(state_budget) = limit.checked_sub(used).filter(|bytes| *bytes > 0) else {
        let error = Error::from_fault(Fault::DeviceMemoryShort {
            what: "the CUDA context, weights, and room for request state".to_owned(),
            needed: used,
            available: limit,
        });
        return Err(load_failure(&error, budget));
    };
    tracing::info!(
        target: "infer::load",
        pre_load_driver_mib = pre_load_driver_used / MIB_U64,
        weights_mib = weights_used / MIB_U64,
        shared_scratch_mib = shared_scratch / MIB_U64,
        state_budget_mib = state_budget / MIB_U64,
        limit_mib = limit / MIB_U64,
        total_mib = total / MIB_U64,
        "accounted CUDA context and load-time VRAM budget"
    );
    let device_states = if loaded.is_encoder() {
        loaded.encoder_concurrency_bound(state_budget)?
    } else {
        loaded.profile().resident_states()
    };
    let maximum_states = selection
        .max_num_seqs
        .unwrap_or(device_states)
        .min(device_states)
        .min(selection.tuned_pool_width.unwrap_or(usize::MAX));
    tracing::info!(
        target: "infer::load",
        resident = %human_bytes(used),
        state_budget = %human_bytes(state_budget),
        max_resident_states = maximum_states,
        prefill_width = loaded.execution_profile().prefill_width,
        elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        "model loaded"
    );
    let is_encoder = loaded.is_encoder();
    let require_pool = (auto.bf16_attention || auto.mtp_active) && !is_encoder;
    let backend = resident_backend(
        loaded,
        state_budget,
        maximum_states,
        require_pool,
        selection.max_num_seqs.is_none(),
        if is_encoder {
            super::PoolCapture::OnDemand
        } else {
            selection.pool_capture
        },
    )
    .map_err(|error| load_failure(&error, budget))?;
    Ok(SelectedBackend::Cuda(Box::new(backend)))
}

fn attach_selected_draft(
    path: &Path,
    selection: &Selection,
    package: &mut QuantizedPackage,
) -> Result<()> {
    let Some(draft) = &selection.draft_model else {
        return Ok(());
    };
    attach_draft(default_registry()?, package, draft)?;
    if let Some(super::SpeculativeTokens::Depth(depth)) = selection.num_speculative_tokens {
        if depth == 0 {
            return Err(Error::invalid(
                "--num-speculative-tokens 0 cannot be combined with --draft-model",
            ));
        }
        let block_size = depth
            .checked_add(1)
            .ok_or_else(|| Error::invalid("draft block size overflow"))?;
        package.set_draft_block_size(block_size)?;
    }
    if let Some(spec) = package.solospec.as_mut()
        && spec.mask_token_id.is_none()
    {
        let primary = path.join("tokenizer.json");
        let tok_path = if primary.is_file() {
            primary
        } else {
            path.join("tokenizer-compat").join("tokenizer.json")
        };
        let raw = fs::read(&tok_path).map_err(|err| {
            Error::invalid(format!(
                "failed to read {} for SoloSpec mask token: {err}",
                tok_path.display()
            ))
        })?;
        spec.mask_token_id = Some(resolve_solospec_token_id(&raw, SOLOSPEC_MASK_TOKEN)?);
    }
    Ok(())
}

fn preflight_and_report(
    path: &Path,
    device: &CudaDevice,
    budget: LoadBudget,
    limit: u64,
    memory_bytes: u64,
    selection: &Selection,
    auto: &mut AutoProfileState,
) -> Result<(PackageSummary, QuantizedPackage)> {
    tracing::info!(
        target: "infer::load",
        phase = "package",
        path = %path.display(),
        "reading checkpoint metadata"
    );
    let metadata_started = Instant::now();
    let (summary, package) = preflight(
        path,
        device.target(),
        &device.profile()?.architecture,
        limit,
        selection,
    )
    .map_err(|error| load_failure(&error, budget))?;
    tracing::info!(
        target: "infer::load",
        phase = "package",
        elapsed_ms = u64::try_from(metadata_started.elapsed().as_millis()).unwrap_or(u64::MAX),
        "reading checkpoint metadata finished"
    );
    *auto = AutoProfileState {
        mtp_active: selection.num_speculative_tokens.is_none() && summary.mtp_depth > 0,
        bf16_attention: selection.attention_profile.is_none()
            && summary.attention_profile == super::CudaAttentionProfile::Bf16,
    };
    report_environment(device.profile()?, budget, selection, memory_bytes, &summary);
    report_model(path, &summary);
    Ok((summary, package))
}

fn build_load_options(
    selection: &Selection,
    summary: &PackageSummary,
    memory_budget: u64,
) -> LoadOptions {
    LoadOptions {
        prefill_width: if summary.is_encoder {
            0
        } else {
            selection.max_num_batched_tokens.unwrap_or(0)
        },
        mtp_depth: summary.mtp_depth,
        memory_budget: Some(memory_budget),
        max_model_len: selection.max_model_len,
        autotune: selection.autotune,
        device_timing: DeviceTimingConfig {
            mode: selection.device_timing,
            sample_every: selection
                .device_timing_sample_every
                .unwrap_or_else(|| DeviceTimingConfig::default().sample_every),
        },
        attention_profile: summary.attention_profile.into(),
        media: selection.media_limits,
        kv_cache: selection.kv_cache_dtype,
        projections: selection.quantize_projections.into(),
        diagnostics: DiagnosticsConfig::from_lookup(var_os),
        tuning_table: table_path_from(var_os),
        ..LoadOptions::default()
    }
}

/// Open the ordinal this deployment selected, naming it in a failure instead of leaving only the
/// driver's generic "invalid device ordinal".
fn open_device(ordinal: usize) -> Result<CudaDevice> {
    CudaDevice::new(ordinal).map_err(|error| {
        if error.fault().is_some() {
            error.with_context(format!("open CUDA device {ordinal}"))
        } else {
            Error::from_fault(Fault::DeviceUnavailable {
                device: ordinal,
                reason: error.message,
            })
        }
    })
}

/// Automatic fast execution requires the complete batching resources it was selected for.
fn resident_backend(
    loaded: LoadedModel,
    budget: u64,
    maximum: usize,
    require_pool: bool,
    automatic_concurrency: bool,
    capture: super::PoolCapture,
) -> Result<CudaBackend> {
    let backend = if automatic_concurrency {
        CudaBackend::new_automatic(loaded, budget, maximum)?
    } else {
        CudaBackend::new(loaded, budget, maximum)?
    };
    let backend = match capture {
        super::PoolCapture::AtLoad => {
            let capture_started = Instant::now();
            tracing::info!(
                target: "infer::load",
                phase = "pool_capture",
                "capturing CUDA serving graphs"
            );
            let captured = backend.with_pool_captured()?;
            tracing::info!(
                target: "infer::load",
                phase = "pool_capture",
                elapsed_ms = u64::try_from(capture_started.elapsed().as_millis())
                    .unwrap_or(u64::MAX),
                "capturing CUDA serving graphs finished"
            );
            captured
        }
        super::PoolCapture::OnDemand => backend,
    };
    let profile = backend.execution_profile();
    if require_pool && profile.pooled_prefill_width.is_none() && !backend.starts_without_pool() {
        return Err(Error::new(
            ErrorCode::Capacity,
            "automatic fast execution could not fund a complete pooled serving plan",
        ));
    }
    Ok(backend)
}

/// Device budget a load was admitted against, reported when the load cannot fit.
#[derive(Debug, Clone, Copy)]
struct LoadBudget {
    /// Usable byte budget the load was admitted against.
    limit: u64,
    /// Free device memory when the load started.
    free: u64,
    /// Total device memory.
    total: u64,
    /// Fraction of the total this load may use.
    utilization: f64,
}

/// Fraction of the device this load may use, given whether the host computes in the same memory.
fn memory_utilization(selection: &Selection, unified: bool) -> f64 {
    selection.gpu_memory_utilization.unwrap_or(if unified {
        DEFAULT_UNIFIED_MEMORY_UTILIZATION
    } else {
        DEFAULT_GPU_MEMORY_UTILIZATION
    })
}

/// Attach the load budget to a failure more device memory could fix, so its report shows what
/// the plan had to work with; other failures pass through unchanged.
fn load_failure(error: &Error, budget: LoadBudget) -> Error {
    if !may_be_device_shortage(error) {
        return error.clone();
    }
    error.clone().with_context(format!(
        "load within {} (--gpu-memory-utilization {}) of {} total, {} free before the load",
        human_bytes(budget.limit),
        budget.utilization,
        human_bytes(budget.total),
        human_bytes(budget.free)
    ))
}

/// Whether more device memory could fix a failure, so a conservative profile is worth a retry.
/// A typed fault answers for itself; an unclassified error only by its code.
pub(super) fn may_be_device_shortage(error: &Error) -> bool {
    error
        .fault()
        .map_or(error.code == ErrorCode::Capacity, Fault::is_device_memory)
}

fn format_driver_version(version: Option<u32>) -> String {
    version.map_or_else(
        || "unknown".to_owned(),
        |raw| {
            let major = raw / DRIVER_MAJOR_DIVISOR;
            let minor = (raw % DRIVER_MAJOR_DIVISOR) / DRIVER_MINOR_DIVISOR;
            format!("{major}.{minor}")
        },
    )
}

/// Announce the device, the budget derived from it and the operator's effective options, so the
/// log starts with everything that decided the outcome.
fn report_environment(
    profile: &DeviceProfile,
    budget: LoadBudget,
    selection: &Selection,
    memory_bytes: u64,
    summary: &PackageSummary,
) {
    let driver = format_driver_version(CudaDevice::driver_version().ok());
    tracing::info!(
        target: "infer::load",
        device = selection.device,
        gpu = %profile.name,
        architecture = %profile.architecture,
        driver = %driver,
        sms = profile.multiprocessors,
        "cuda device {}: {} total, {} free",
        selection.device,
        human_bytes(budget.total),
        human_bytes(budget.free)
    );
    tracing::info!(
        target: "infer::load",
        gpu_memory_utilization = budget.utilization,
        "device budget {} of {} total after {} reservation",
        human_bytes(budget.limit),
        human_bytes(budget.total),
        human_bytes(GIB_U64)
    );
    tracing::info!(
        target: "infer::load",
        mtp_depth = summary.mtp_depth,
        automatic_mtp = (selection.num_speculative_tokens.is_none() && summary.mtp_depth > 0)
            || selection.num_speculative_tokens == Some(super::SpeculativeTokens::Auto),
        attention_profile = summary.attention_profile.name(),
        autotune = selection.autotune,
        max_num_batched_tokens = %optional(selection.max_num_batched_tokens),
        block_size = %optional(selection.block_size),
        host_memory_mib = %optional_mib(memory_bytes),
        "effective options"
    );
}

/// Announce which model was identified and how much payload it declares.
fn report_model(path: &Path, summary: &PackageSummary) {
    tracing::info!(
        target: "infer::load",
        provider = %summary.provider,
        layers = summary.layers,
        hidden = summary.hidden,
        vocab = summary.vocab,
        max_sequence = summary.max_sequence,
        "model {} identified",
        path.display()
    );
    tracing::info!(
        target: "infer::load",
        weights = summary.tensors,
        mtp_tensors = summary.mtp_tensors,
        encoded = %human_bytes(summary.payload_bytes),
        kv = %summary.kv_cache,
        native_fp4 = summary.native_fp4,
        "checkpoint payload"
    );
}

/// Render an optional operator override, so a log line never leaves a parameter unstated.
fn optional(value: Option<usize>) -> String {
    value.map_or_else(|| "auto".to_owned(), |value| value.to_string())
}

/// Render an optional host-memory budget in MiB.
fn optional_mib(bytes: u64) -> String {
    if bytes == 0 {
        "auto".to_owned()
    } else {
        (bytes / MIB_U64).to_string()
    }
}

fn report_tuning(report: &TuningReport) {
    for decision in &report.measured {
        tracing::debug!(
            target: "infer::load",
            tile = %decision.key,
            rows = decision.tiling.rows(),
            columns = decision.tiling.columns(),
            speedup = decision.speedup,
            "autotuned projection tile"
        );
    }
    for failure in &report.fallback {
        tracing::warn!(
            target: "infer::load",
            "kept the conservative tile, measurement failed: {failure}"
        );
    }
    if !report.measured.is_empty() {
        tracing::info!(
            target: "infer::load",
            measured = report.measured.len(),
            cached = report.cached,
            "projection tiles measured"
        );
    }
}

/// Checkpoint facts a load reports before binding a byte: what the package claims to be and how
/// much payload it declares. Returned by [`preflight`] so the identity and the budget check come
/// from one read of the metadata.
struct PackageSummary {
    provider: String,
    is_encoder: bool,
    layers: usize,
    hidden: usize,
    vocab: usize,
    max_sequence: usize,
    tensors: usize,
    mtp_tensors: usize,
    mtp_depth: usize,
    attention_profile: super::CudaAttentionProfile,
    payload_bytes: u64,
    native_fp4: bool,
    kv_cache: &'static str,
}

fn preflight(
    path: &Path,
    target: Arch,
    architecture: &str,
    budget: u64,
    selection: &Selection,
) -> Result<(PackageSummary, QuantizedPackage)> {
    let package = QuantizedPackage::open_with(default_registry()?, path, ModelId::ONE)?;
    // The checkpoint's provider declares the precision preference; the device answers what it can
    // compute. A decoded fallback costs two bytes per element instead of the packed storage.
    let native_fp4 = package
        .imported
        .precision
        .resolve(|dtype| target.supports_compute(dtype))
        .storage
        == DType::Fp4E2M1;
    let mut minimum = 0_u64;
    for weight in package.weights.values() {
        let bytes = if weight.encoding() == WeightEncoding::Nvfp4 && !native_fp4 {
            weight
                .shape()
                .iter()
                .try_fold(2_u64, |n, d| n.checked_mul(*d as u64))
                .ok_or_else(|| Error::invalid("CUDA weight budget overflow"))?
        } else {
            weight.data().bytes
        };
        minimum = minimum
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("CUDA weight budget overflow"))?;
    }
    if minimum >= budget {
        return Err(Error::from_fault(Fault::DeviceMemoryShort {
            what: "the checkpoint payload".to_owned(),
            needed: minimum,
            available: budget,
        }));
    }
    // vLLM serves the model-dtype attention kernel (FlashInfer/FA) for every prefill and never
    // gates that choice on speculation or on the weight format, so the only admission gates
    // left are the ones a backend can actually fail: declared FP8-KV scales and a supported
    // geometry. DFlash2 under BF16 attention measured 441/512 on GSM8K against 474 canonical,
    // which is the trade-off vLLM's default also carries; `--cuda-attention-profile canonical`
    // opts out.
    let fast_supported = infer_backend_cuda::AttentionProfile::supports_bf16_prefill(
        architecture,
        &package.graph,
        selection.max_num_batched_tokens.unwrap_or(0),
    );
    let (requested_depth, attention_profile) = defaults::resolve(
        selection.num_speculative_tokens,
        selection.attention_profile,
        fast_supported,
    );
    let summary = PackageSummary {
        provider: package.provider.metadata().name,
        is_encoder: package.imported.model.backbone == BackboneKind::Encoder,
        layers: package.imported.model.mixers.len(),
        hidden: package.imported.model.hidden_size,
        vocab: package.imported.model.vocab_size,
        max_sequence: package.imported.model.max_sequence,
        tensors: package.weights.len(),
        mtp_tensors: package.mtp.len(),
        // A separate draft replaces the checkpoint's own MTP head.
        mtp_depth: if selection.draft_model.is_some() {
            0
        } else {
            speculation::resolve(requested_depth, selection.max_num_batched_tokens, &package)
        },
        attention_profile,
        payload_bytes: minimum,
        native_fp4,
        kv_cache: kv_cache_label(&package, target, selection.kv_cache_dtype),
    };
    Ok((summary, package))
}

/// KV storage the load selects, in operator terms: the encoding the loader's KV policy resolves
/// from the explicit `--kv-cache-dtype`, the package and the target.
fn kv_cache_label(
    package: &QuantizedPackage,
    target: Arch,
    explicit: Option<infer_ir::KvCacheEncoding>,
) -> &'static str {
    resolve_kv_cache(package, target, explicit).map_or("invalid", infer_ir::KvCacheEncoding::label)
}
