#[cfg(cuda_backend)]
mod cuda;
#[cfg(all(native_backend, not(cuda_backend)))]
#[path = "cuda_unavailable.rs"]
mod cuda;
#[cfg(metal_backend)]
mod metal;
#[cfg(native_backend)]
mod selected;
#[cfg(any(test, cuda_backend, metal_backend))]
mod speculation;
#[cfg(cuda_backend)]
use infer_backend_cuda::device::CudaDevice;
#[cfg(cuda_backend)]
use infer_backend_cuda::executor::CudaBackend;
#[cfg(cuda_backend)]
use infer_backend_cuda::loading::ProjectionQuantization;
#[cfg(any(test, native_backend))]
use infer_core::{Error, Result};
use infer_spi::media::MediaLimits;
use std::path::PathBuf;
use std::result::Result as ParseResult;
use std::str::FromStr;

#[cfg(native_backend)]
pub use selected::{SelectedBackend, load};
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum BackendChoice {
    #[default]
    Auto,
    Metal,
    Cuda,
}
/// Explicit CLI draft-depth override; absence is resolved with the attention profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeTokens {
    Auto,
    Depth(usize),
}
impl FromStr for SpeculativeTokens {
    type Err = String;

    fn from_str(value: &str) -> ParseResult<Self, Self::Err> {
        if value == "auto" {
            Ok(Self::Auto)
        } else {
            value
                .parse::<usize>()
                .map(Self::Depth)
                .map_err(|_| "expected 'auto' or a non-negative draft token count".into())
        }
    }
}
/// `--quantize-projections`: how a load re-encodes floating-point projections.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum QuantizeProjections {
    /// Keep the checkpoint's own encoding.
    #[default]
    Off,
    /// FP8 with one scale per output channel; inputs are quantized per token.
    Fp8,
    /// NVFP4 blocks of sixteen values; inputs are quantized the same way, uncalibrated.
    Nvfp4,
}
#[cfg(cuda_backend)]
impl From<QuantizeProjections> for ProjectionQuantization {
    fn from(value: QuantizeProjections) -> Self {
        match value {
            QuantizeProjections::Off => Self::Stored,
            QuantizeProjections::Fp8 => Self::Fp8,
            QuantizeProjections::Nvfp4 => Self::Nvfp4,
        }
    }
}
/// `--device-timing`: how much device time a backend measures.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DeviceTiming {
    Off,
    #[default]
    Graph,
    Node,
}
impl From<DeviceTiming> for infer_ir::DeviceTimingMode {
    fn from(timing: DeviceTiming) -> Self {
        match timing {
            DeviceTiming::Off => Self::Off,
            DeviceTiming::Graph => Self::Graph,
            DeviceTiming::Node => Self::Node,
        }
    }
}
/// Explicit target attention numerical profile.
///
/// `Canonical` retains F32 attention. Omitted, `Bf16` serves wherever the device and the model's
/// attention geometry support it.
/// `Fp16` remains an explicit experimental override.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CudaAttentionProfile {
    #[default]
    Canonical,
    Bf16,
    Fp16,
}
impl CudaAttentionProfile {
    /// Stable startup-log name.
    #[cfg(cuda_backend)]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
        }
    }
}
#[cfg(cuda_backend)]
impl From<CudaAttentionProfile> for infer_backend_cuda::AttentionProfile {
    fn from(value: CudaAttentionProfile) -> Self {
        match value {
            CudaAttentionProfile::Canonical => Self::Canonical,
            CudaAttentionProfile::Bf16 => Self::Bf16,
            CudaAttentionProfile::Fp16 => Self::Fp16,
        }
    }
}
#[cfg(metal_backend)]
pub fn metal_available() -> bool {
    metal::available()
}
#[cfg(not(metal_backend))]
pub const fn metal_available() -> bool {
    false
}

/// Whether the selected backend exposes `ordinal` to this process.
///
/// Metal presents one system device, so only ordinal 0 is selectable; CUDA ordinals are bounded
/// by `CUDA_VISIBLE_DEVICES` and the installed driver.
#[cfg(metal_backend)]
pub fn metal_device_available(ordinal: usize) -> bool {
    ordinal == 0 && metal_available()
}
/// Whether the selected backend exposes `ordinal` to this process.
///
/// Metal presents one system device, so only ordinal 0 is selectable; CUDA ordinals are bounded
/// by `CUDA_VISIBLE_DEVICES` and the installed driver.
#[cfg(not(metal_backend))]
pub const fn metal_device_available(ordinal: usize) -> bool {
    ordinal == 0 && metal_available()
}
/// Whether CUDA exposes `ordinal` to this process, bounded by `CUDA_VISIBLE_DEVICES`.
#[cfg(cuda_backend)]
pub fn cuda_device_available(ordinal: usize) -> bool {
    CudaDevice::new(ordinal).is_ok()
}
/// Whether CUDA exposes `ordinal` to this process, bounded by `CUDA_VISIBLE_DEVICES`.
#[cfg(not(cuda_backend))]
pub const fn cuda_device_available(_ordinal: usize) -> bool {
    false
}
#[cfg(cuda_backend)]
pub fn cuda_available() -> bool {
    cuda_device_available(0)
}
#[cfg(not(cuda_backend))]
pub const fn cuda_available() -> bool {
    cuda_device_available(0)
}
pub fn catalog() -> serde_json::Value {
    serde_json::json!({"primary_target":"cuda","supported":["cuda","metal"],"auto_priority":["cuda","metal"],
        "cuda":{"implemented":cfg!(cuda_backend),"available":cuda_available(),"execution":"resident CUDA graphs, synchronous provider", "build_feature":"cuda"},
        "metal":{"implemented":cfg!(metal_backend),"available":metal_device_available(0)},
        "testing_backends":{"enabled":false,"supported_for_deployment":false}})
}
/// When a backend captures its shared serving pool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(
    not(native_backend),
    allow(
        dead_code,
        reason = "The portable CLI records the capture point even when no native backend reads it"
    )
)]
pub enum PoolCapture {
    /// At the first reservation that needs it, priced for that request's length.
    #[default]
    OnDemand,
    /// While loading, so the first concurrent requests batch at once.
    AtLoad,
}
#[derive(Debug, Clone)]
#[cfg_attr(
    not(native_backend),
    allow(
        dead_code,
        reason = "The portable CLI parses GPU allocation options even when no native execution backend is compiled"
    )
)]
pub struct Selection {
    pub kind: BackendChoice,
    /// Device ordinal inside the backend's visible set (`--device`).
    pub device: usize,
    pub num_gpu_blocks_override: Option<usize>,
    pub block_size: Option<usize>,
    pub max_num_batched_tokens: Option<usize>,
    /// Total context per sequence, prompt and output together (`--max-model-len`).
    pub max_model_len: Option<usize>,
    /// Service cap on generated tokens per request (`--max-output-tokens`).
    pub max_output_tokens: Option<usize>,
    /// Cap on sequences the scheduler runs at once (`--max-num-seqs`).
    pub max_num_seqs: Option<usize>,
    /// Name clients address this deployment by (`--served-model-name`).
    pub served_model_name: Option<String>,
    pub upload_staging_mib: Option<usize>,
    /// Absence selects automatic MTP with the automatic fast attention profile, else no MTP.
    pub num_speculative_tokens: Option<SpeculativeTokens>,
    /// Separate `DFlash2` draft package (`--draft-model`); excludes an MTP depth.
    pub draft_model: Option<PathBuf>,
    /// Explicit target attention profile; absence selects the fast one where it is supported.
    #[cfg(cuda_backend)]
    pub attention_profile: Option<CudaAttentionProfile>,
    /// KV cache storage (`--kv-cache-dtype`); `None` follows the package.
    pub kv_cache_dtype: Option<infer_ir::KvCacheEncoding>,
    /// Lossy load-time encoding of floating-point projections (`--quantize-projections`).
    pub quantize_projections: QuantizeProjections,
    /// Fraction of device memory the engine may use; `None` selects the backend's default.
    pub gpu_memory_utilization: Option<f64>,
    /// Measure uncovered geometries; both modes reuse validated cached choices.
    pub autotune: bool,
    /// Device time the backend measures (`--device-timing`).
    pub device_timing: infer_ir::DeviceTimingMode,
    /// Sampling interval for recorded device timings (`None` = runtime default).
    pub device_timing_sample_every: Option<u32>,
    /// Per-prompt media item limits; a modality limited to zero loads no encoder for it.
    pub media_limits: MediaLimits,
    /// A server captures before it listens; one-shot commands and tuning workers on demand.
    pub pool_capture: PoolCapture,
    /// Widest pool the tuning preparation measured; a server stays within it.
    #[cfg(cuda_backend)]
    pub tuned_pool_width: Option<usize>,
}
#[cfg(any(test, native_backend))]
fn resolve(
    choice: BackendChoice,
    cuda_available: bool,
    metal_available: bool,
) -> Result<BackendChoice> {
    if choice != BackendChoice::Auto {
        return Ok(choice);
    }
    if cuda_available {
        return Ok(BackendChoice::Cuda);
    }
    if metal_available {
        return Ok(BackendChoice::Metal);
    }
    Err(Error::unsupported(
        "no supported GPU backend available (CUDA or Metal); CPU execution is test-only",
    ))
}
/**
 * Static checkpoint/encoding capabilities of the backend a selection resolves to.
 *
 * # Errors
 * Returns an unsupported error when no GPU backend is available.
 */
#[cfg(native_backend)]
pub fn formats(choice: BackendChoice) -> Result<infer_ir::BackendFormats> {
    match resolve(choice, cuda_available(), metal_available())? {
        #[cfg(cuda_backend)]
        BackendChoice::Cuda => Ok(CudaBackend::FORMATS),
        #[cfg(metal_backend)]
        BackendChoice::Metal => Ok(infer_backend_metal::MetalBackend::FORMATS),
        _ => Err(Error::unsupported("no supported GPU backend available")),
    }
}

#[cfg(test)]
mod tests;

#[cfg(any(test, cuda_backend))]
mod defaults;
