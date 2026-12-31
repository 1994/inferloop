//! Arguments executable responsibilities.
use super::{backend, commands};
use clap::error::ErrorKind;
use clap::{Parser, Subcommand};
use infer_spi::media::MediaLimits;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "infer",
    version,
    subcommand_negates_reqs = true,
    subcommand_precedence_over_arg = true,
    arg_required_else_help = true,
    about = "Rust-native inference runtime with Safetensors-backed incremental execution across native backends."
)]
pub struct Cli {
    /// Local model package to serve. Backend and runtime configuration are automatic.
    #[arg(
        value_name = "MODEL_PATH",
        required_unless_present = "package",
        conflicts_with = "package"
    )]
    pub(super) model_path: Option<PathBuf>,
    #[command(flatten)]
    pub(super) serve: commands::ServeOptions,
    #[arg(long, global = true, value_enum, default_value = "auto")]
    pub(super) backend: backend::BackendChoice,
    /// Device ordinal within the selected backend's visible devices. Metal exposes one device.
    ///
    /// `CUDA_VISIBLE_DEVICES` still bounds which devices a process may see; this option names the
    /// ordinal inside that set and makes the choice explicit in logs and tuning identity.
    #[arg(long, global = true, value_name = "ORDINAL", default_value_t = 0)]
    pub(super) device: usize,
    /// Number of GPU blocks to use, overriding the profiled count; automatic when omitted.
    #[arg(long, global = true)]
    pub(super) num_gpu_blocks_override: Option<usize>,
    /// Token block size for contiguous chunks of tokens.
    #[arg(long, global = true)]
    pub(super) block_size: Option<usize>,
    /// Maximum number of tokens batched together per step.
    #[arg(long, global = true)]
    pub(super) max_num_batched_tokens: Option<usize>,
    /// Total context per sequence, prompt and output together; defaults to the model limit.
    #[arg(long, global = true, value_name = "TOKENS")]
    pub(super) max_model_len: Option<usize>,
    /// Service cap on generated tokens per request; defaults to the total context.
    #[arg(long, global = true, value_name = "TOKENS")]
    pub(super) max_output_tokens: Option<usize>,
    /// Cap on sequences the scheduler runs at once; defaults to the runtime batch limit.
    #[arg(long, global = true, value_name = "SEQUENCES")]
    pub(super) max_num_seqs: Option<usize>,
    /// Name clients address this deployment by; defaults to the model identity.
    #[arg(long, global = true, value_name = "NAME")]
    pub(super) served_model_name: Option<String>,
    /// Bounded temporary weight upload memory, independent of device residency.
    #[arg(long, global = true)]
    pub(super) upload_staging_mib: Option<usize>,
    /// Disable new tuning measurements; reuse validated cached choices or conservative defaults.
    /// The server still times the CUDA library's own algorithms at load, which no cache can hold.
    #[arg(long, global = true)]
    pub(super) no_autotune: bool,
    /// Draft tokens per step; 0 disables MTP, 'auto' selects a complete supported head.
    /// Omitted, CUDA selects 'auto' when the attention profile is also automatic and fast.
    #[arg(long, global = true, value_name = "COUNT|auto")]
    pub(super) num_speculative_tokens: Option<backend::SpeculativeTokens>,
    /// Separate `DFlash2` or `DSpine` draft package to speculate with (CUDA); replaces the MTP head.
    /// With a `DSpine` draft, `--num-speculative-tokens N` narrows its served block size to `N + 1`.
    #[arg(long, global = true, value_name = "PATH")]
    pub(super) draft_model: Option<PathBuf>,
    /// Device time measured per step and served raw at `/native/v1/device/timelines`: `graph`
    /// (default) brackets execution phases without touching kernels; `node` also times every
    /// dataflow node, at the cost of kernel overlap; `off` measures nothing.
    #[arg(long, global = true, value_enum, default_value = "graph")]
    pub(super) device_timing: backend::DeviceTiming,
    /// Sample one out of every N executed steps into `/native/v1/device/timelines` (default 16;
    /// set to 1 to capture every prefill and decode step for TTFT/E2E breakdowns).
    #[arg(long, global = true, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub(super) device_timing_sample_every: Option<u32>,
    /// Target prefill attention profile. Omitted, the fast BF16 profile wherever the device and
    /// model support it, whatever the speculation depth; naming one turns off automatic MTP.
    #[arg(long, global = true, value_enum)]
    pub(super) cuda_attention_profile: Option<backend::CudaAttentionProfile>,
    /// KV cache storage: `f32`, `f16`, `bf16`, `fp8` or `nvfp4`; the last two use the checkpoint's
    /// static scales when it has them. Omitted, CUDA follows the weights: an NVFP4 checkpoint
    /// stores `nvfp4` and an FP8 one `fp8`. Otherwise it resolves as vLLM's `auto`: the
    /// checkpoint's declaration (GGUF packages declare `f16`), else the model's dtype on CUDA
    /// (`f16` for an F16 checkpoint, else `bf16`) and `f32` on Metal.
    #[arg(long, global = true, value_name = "DTYPE")]
    pub(super) kv_cache_dtype: Option<infer_ir::KvCacheEncoding>,
    /// Re-encode the large projections a checkpoint keeps in floating point while loading (CUDA).
    /// Faster and half the memory, but it changes the model's numerics; off by default. Weights
    /// the checkpoint already quantized are not touched.
    #[arg(long, global = true, value_enum, default_value = "off")]
    pub(super) quantize_projections: backend::QuantizeProjections,
    /// Per-prompt multimodal item limits as JSON, as in vLLM (for example
    /// `{"image":1,"video":1}`). All-zero limits serve text only and skip loading the vision
    /// tower; media inputs are then rejected.
    #[arg(long, global = true, value_name = "JSON", value_parser = parse_media_limits)]
    pub(super) limit_mm_per_prompt: Option<MediaLimits>,
    /// Fraction of device memory the engine may use, as in vLLM (0 disables the cap). By default
    /// it uses the whole GPU except a small reserve, or 0.9 of what a Mac recommends for its GPU.
    #[arg(long, global = true)]
    pub(super) gpu_memory_utilization: Option<f64>,
    #[command(subcommand)]
    pub(super) command: Option<Command>,
}
#[derive(Subcommand)]
pub enum Command {
    /// Serve native token HTTP/SSE and package tokenizer text requests.
    Serve(commands::ServeOptions),
    /// Run canonical requests with a Safetensors package or reference fixture.
    Run(commands::RunOptions),
    /// Exercise Generate, Embed, Rerank and Decision together.
    /// Compare numeric arrays, or verify batch/chunk invariance of the fixture.
    Verify(commands::VerifyOptions),
    /// Replay journal actions, or resume a quiescent execution checkpoint.
    Replay(commands::ReplayOptions),
    /// Measure B3 CPU reference engine throughput and request latency.
    Benchmark(commands::BenchmarkOptions),
    /// Gate a candidate benchmark with correctness and latency constraints.
    Compare(commands::CompareOptions),
    /// Import an HF Qwen configuration and optionally check a weight index budget.
    InspectModel(commands::InspectModelOptions),
    /// Inspect supported execution paths and host environment.
    Doctor,
    /// Local JSON-RPC over stdin/stdout for inspect, explain, replay and control.
    Agent(commands::AgentOptions),
    /// Read shard headers and validate every text-backbone weight binding.
    InspectPackage(commands::InspectPackageOptions),
    /// Encode plain text or package chat template with native Rust assets.
    Tokenize(commands::TokenizeOptions),
    /// Inspect active GPU kernel-tier readiness and measured tuning table records.
    Tuning(commands::TuningOptions),
    /// Profile & diagnose GPU environment, libraries, kernel bindings, and per-kernel GPU latencies.
    Diagnose(commands::DiagnoseOptions),
}

impl Cli {
    pub fn into_command(self) -> Result<Command, clap::Error> {
        if self.command.is_some()
            && (self.model_path.is_some()
                || self.serve.package.is_some()
                || self.serve.config.is_some()
                || self.serve.image_decoder != commands::ImageDecoder::Auto
                || self.serve.host_memory_mib != 0
                || self.serve.listen != commands::ServeOptions::default_listen())
        {
            return Err(clap::Error::raw(
                ErrorKind::ArgumentConflict,
                "model launch arguments cannot be combined with a subcommand; put subcommand options after its name",
            ));
        }
        Ok(self.command.unwrap_or_else(|| {
            let mut options = self.serve;
            options.package = self.model_path.or(options.package);
            Command::Serve(options)
        }))
    }
}

/// Parse the vLLM-style per-prompt media limits.
fn parse_media_limits(value: &str) -> Result<MediaLimits, String> {
    let limits: BTreeMap<String, u64> =
        serde_json::from_str(value).map_err(|error| format!("modality limits: {error}"))?;
    let mut parsed = MediaLimits::default();
    let mut seen = false;
    for (modality, limit) in limits {
        let limit = usize::try_from(limit)
            .map_err(|_| format!("modality limit for `{modality}` is too large"))?;
        match modality.as_str() {
            "image" => parsed.images = limit,
            "video" => parsed.videos = limit,
            "audio" => parsed.audios = limit,
            _ => return Err(format!("unsupported modality limit `{modality}`")),
        }
        seen = true;
    }
    if !seen {
        return Err("modality limits must not be empty".into());
    }
    parsed.validate().map_err(|error| error.to_string())?;
    Ok(parsed)
}
