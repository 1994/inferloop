//! Options commands.
use crate::constants::{
    DEFAULT_DIAGNOSE_DECODE_TOKENS, DEFAULT_DIAGNOSE_PROMPT_TOKENS, DEFAULT_LISTEN_PORT,
};
use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Image decoding preference for the serving entry point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ImageDecoder {
    /// Select a supported device decoder when available.
    #[default]
    Auto,
    /// Decode images on CPU before device preprocessing.
    Cpu,
}

#[derive(clap::Args)]
pub struct ServeOptions {
    #[arg(long, default_value_t = Self::default_listen())]
    pub listen: SocketAddr,
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub package: Option<PathBuf>,
    /// Image processor options as a vLLM-compatible JSON object.
    #[arg(long, value_name = "JSON")]
    pub mm_processor_kwargs: Option<String>,
    /// Image decoder: use an available device decoder automatically, or force CPU decoding.
    #[arg(long, value_enum, default_value_t = ImageDecoder::Auto)]
    pub image_decoder: ImageDecoder,
    /// Retain Responses state in process for `store`, `previous_response_id`, retrieval,
    /// background jobs and cancellation. Off by default; state is lost on restart and is not
    /// shared by replicas. Same as `--storage responses=memory`.
    #[arg(long)]
    pub enable_response_store: bool,
    /// Where a domain keeps its state, as DOMAIN=LOCATION: `responses=memory`,
    /// `responses=sqlite:PATH` (kept across restarts) or `responses=postgres://...` (shared by
    /// replicas). Repeat for other domains.
    #[arg(long = "storage", value_name = "DOMAIN=LOCATION")]
    pub storage: Vec<super::StorageBinding>,
    #[arg(long, default_value_t = 0, hide = true)]
    pub host_memory_mib: u64,
}
impl ServeOptions {
    pub const fn default_listen() -> SocketAddr {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), DEFAULT_LISTEN_PORT)
    }
}
#[derive(clap::Args)]
pub struct RunOptions {
    #[arg(long)]
    pub requests: PathBuf,
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub model: Option<PathBuf>,
    #[arg(long, conflicts_with = "model")]
    pub package: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub host_memory_mib: u64,
    #[arg(long)]
    pub op_trace: Option<PathBuf>,
    #[arg(long)]
    pub journal: Option<PathBuf>,
    #[arg(long)]
    pub snapshot: Option<PathBuf>,
    #[arg(long)]
    pub events: Option<PathBuf>,
}
#[derive(clap::Args)]
pub struct VerifyOptions {
    #[arg(long, requires = "candidate")]
    pub reference: Option<PathBuf>,
    #[arg(long, requires = "reference")]
    pub candidate: Option<PathBuf>,
    #[arg(long, default_value_t = crate::constants::DEFAULT_ATOL)]
    pub atol: f64,
    #[arg(long, default_value_t = crate::constants::DEFAULT_RTOL)]
    pub rtol: f64,
    #[arg(long, conflicts_with = "reference", requires = "golden")]
    pub package: Option<PathBuf>,
    #[arg(long, requires = "package")]
    pub golden: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub host_memory_mib: u64,
}
#[derive(clap::Args)]
pub struct ReplayOptions {
    #[arg(
        long,
        conflicts_with = "snapshot",
        required_unless_present = "snapshot"
    )]
    pub journal: Option<PathBuf>,
    #[arg(long, conflicts_with = "journal")]
    pub snapshot: Option<PathBuf>,
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub model: Option<PathBuf>,
    #[arg(long, conflicts_with = "model")]
    pub package: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub host_memory_mib: u64,
}
#[derive(clap::Args)]
pub struct ProfileOptions {
    /// Model package directory or GGUF file to inspect and profile with per-kernel GPU timing.
    #[arg(value_name = "MODEL_PATH", conflicts_with_all = ["package", "journal"])]
    pub model_path: Option<PathBuf>,
    /// Model package path (alternative to positional `MODEL_PATH`).
    #[arg(long, conflicts_with = "model_path")]
    pub package: Option<PathBuf>,
    /// Replay journal actions instead of running the live GPU kernel probe (requires `--output`).
    #[arg(long, requires = "output")]
    pub journal: Option<PathBuf>,
    /// Write the JSON profile or trace report to `PATH`.
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Skip the runtime node-level timing probe and inspect only environment, libraries, and bindings.
    #[arg(long, default_value_t = false)]
    pub static_only: bool,
    /// Print the full GPU architecture x CUDA driver kernel compatibility matrix.
    #[arg(long, default_value_t = false)]
    pub matrix: bool,
    /// Prompt tokens used by the single-request node-level latency probe.
    #[arg(long, default_value_t = DEFAULT_DIAGNOSE_PROMPT_TOKENS)]
    pub prompt_tokens: usize,
    /// Output tokens generated during the single-request node-level latency probe.
    #[arg(long, default_value_t = DEFAULT_DIAGNOSE_DECODE_TOKENS)]
    pub decode_tokens: usize,
    /// Emit structured JSON instead of a human-readable report.
    #[arg(long, default_value_t = false)]
    pub json: bool,
    #[arg(long, default_value_t = 0)]
    pub host_memory_mib: u64,
}
#[derive(clap::Args)]
pub struct BenchmarkOptions {
    #[arg(long, default_value_t = crate::constants::DEFAULT_BENCHMARK_REQUESTS)]
    pub requests: usize,
    #[arg(long, default_value_t = crate::constants::DEFAULT_BENCHMARK_INPUT_TOKENS)]
    pub input_tokens: usize,
    #[arg(long, default_value_t = crate::constants::DEFAULT_BENCHMARK_OUTPUT_TOKENS)]
    pub output_tokens: usize,
    #[arg(long, default_value_t = crate::constants::DEFAULT_TTFT_SLO_US)]
    pub ttft_slo_us: u64,
    #[arg(long, default_value_t = crate::constants::DEFAULT_TPOT_SLO_US)]
    pub tpot_slo_us: u64,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub package: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub host_memory_mib: u64,
}
#[derive(clap::Args)]
pub struct CompareOptions {
    #[arg(long)]
    pub baseline: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
    #[arg(long)]
    pub correctness_passed: bool,
    #[arg(long, default_value_t = crate::constants::DEFAULT_MAX_P99_REGRESSION)]
    pub max_p99_regression: f64,
}
#[derive(clap::Args)]
pub struct InspectModelOptions {
    #[arg(long)]
    pub config: PathBuf,
    #[arg(long)]
    pub index: Option<PathBuf>,
    #[arg(long, default_value_t = crate::constants::DEFAULT_CONTEXT_TOKENS)]
    pub context_tokens: usize,
    #[arg(long, default_value_t = 1)]
    pub sequences: usize,
    #[arg(long, default_value_t = crate::constants::DEFAULT_DEVICE_MEMORY_GIB)]
    pub device_memory_gib: u64,
}
#[derive(clap::Args)]
pub struct AgentOptions {
    #[arg(long)]
    pub package: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub host_memory_mib: u64,
    #[arg(long, default_value_t = 0)]
    pub probe_memory_mib: u64,
}
#[derive(clap::Args)]
pub struct InspectPackageOptions {
    #[arg(long)]
    pub package: PathBuf,
    /// Fail inspection when resident weights exceed this optional budget.
    #[arg(long)]
    pub host_memory_mib: Option<u64>,
    #[arg(long, default_value_t = crate::constants::DEFAULT_STAGING_MIB)]
    pub staging_memory_mib: usize,
    /// Inspect expanded F32 storage instead of the source storage format.
    #[arg(long)]
    pub weights_f32: bool,
}
#[derive(clap::Args)]
pub struct TokenizeOptions {
    #[arg(long)]
    pub package: PathBuf,
    #[arg(
        long,
        conflicts_with = "messages",
        required_unless_present = "messages"
    )]
    pub text: Option<String>,
    #[arg(long, conflicts_with = "text")]
    pub messages: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    pub enable_thinking: bool,
}
#[derive(clap::Args)]
pub struct TuningOptions {
    /// Inspect an explicit tuning table file instead of the user cache path.
    #[arg(long, value_name = "PATH", conflicts_with = "shipped")]
    pub table: Option<PathBuf>,
    /// Inspect the repository's shipped baseline tuning table instead of the local cache.
    #[arg(long, default_value_t = false, conflicts_with = "table")]
    pub shipped: bool,
}

#[derive(clap::Args)]
pub struct DiagnoseOptions {
    /// Optional model package directory or GGUF file to inspect and probe.
    #[arg(value_name = "MODEL_PATH", conflicts_with = "package")]
    pub model_path: Option<PathBuf>,
    /// Model package path (alternative to positional `MODEL_PATH`).
    #[arg(long, conflicts_with = "model_path")]
    pub package: Option<PathBuf>,
    /// Skip the runtime node-level timing probe and inspect only environment, libraries, and bindings.
    #[arg(long, default_value_t = false)]
    pub static_only: bool,
    /// Print the full GPU architecture x CUDA driver kernel compatibility matrix.
    #[arg(long, default_value_t = false)]
    pub matrix: bool,
    /// Prompt tokens used by the single-request node-level latency probe.
    #[arg(long, default_value_t = DEFAULT_DIAGNOSE_PROMPT_TOKENS)]
    pub prompt_tokens: usize,
    /// Output tokens generated during the single-request node-level latency probe.
    #[arg(long, default_value_t = DEFAULT_DIAGNOSE_DECODE_TOKENS)]
    pub decode_tokens: usize,
    /// Emit structured JSON instead of a human-readable report.
    #[arg(long, default_value_t = false)]
    pub json: bool,
    /// Write the full structured JSON diagnostic/profile report to `PATH`.
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Host memory budget in MiB for loading the inspected model (`0` = automatic).
    #[arg(long, default_value_t = 0)]
    pub host_memory_mib: u64,
}
