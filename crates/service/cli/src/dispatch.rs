//! Dispatch executable responsibilities.
#[cfg(native_backend)]
use crate::support::agent;
use crate::support::flush_logs;
use crate::support::init_logging;
use crate::{arguments::Cli, arguments::Command, backend, commands, support::print};
use clap::Parser;
use infer_core::{Error, Result};
use infer_explain::explain;
use std::env::consts::ARCH;
use std::env::consts::OS;
use std::io::{self, Write};
use std::panic::{set_hook, take_hook};
use std::process::exit;
use std::thread::current;

pub fn run() {
    init_logging();
    report_main_thread_panics();
    let cli = Cli::parse();
    let selection = backend::Selection {
        kind: cli.backend,
        device: cli.device,
        num_gpu_blocks_override: cli.num_gpu_blocks_override,
        block_size: cli.block_size,
        max_num_batched_tokens: cli.max_num_batched_tokens,
        max_model_len: cli.max_model_len,
        max_output_tokens: cli.max_output_tokens,
        max_num_seqs: cli.max_num_seqs,
        served_model_name: cli.served_model_name.clone(),
        upload_staging_mib: cli.upload_staging_mib,
        num_speculative_tokens: cli.num_speculative_tokens,
        draft_model: cli.draft_model.clone(),
        #[cfg(cuda_backend)]
        attention_profile: cli.cuda_attention_profile,
        kv_cache_dtype: cli.kv_cache_dtype,
        gpu_memory_utilization: cli.gpu_memory_utilization,
        autotune: !cli.no_autotune,
        device_timing: cli.device_timing.into(),
        device_timing_sample_every: None,
        media_limits: cli.limit_mm_per_prompt.unwrap_or_default(),
        pool_capture: backend::PoolCapture::OnDemand,
        #[cfg(cuda_backend)]
        tuned_pool_width: None,
    };
    if let Err(error) = execute(
        cli.into_command().unwrap_or_else(|error| error.exit()),
        selection,
    ) {
        report_failure(&error);
        flush_logs();
        exit(1);
    }
}

/// Route a main-thread panic through the same failure exit as an error, after the default
/// message. Worker threads may catch and survive their panics, so only the main thread, whose
/// panic ends the process, reports one.
fn report_main_thread_panics() {
    let default = take_hook();
    set_hook(Box::new(move |info| {
        default(info);
        if current().name() != Some("main") {
            return;
        }
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str))
            .unwrap_or("non-text payload");
        let location = info
            .location()
            .map_or_else(String::new, |at| format!(" at {}:{}", at.file(), at.line()));
        report_failure(&Error::invariant(format!("panic{location}: {payload}")));
    }));
}

/// The process's one failure exit: a report a person can act on, then the error as one JSON line
/// that scripts read as the last line of stderr. A preparation worker writes only the JSON line;
/// its parent renders the report.
fn report_failure(error: &Error) {
    let mut stderr = io::stderr().lock();
    if !commands::reports_to_parent() {
        let _ = write!(stderr, "{}", explain(error));
    }
    let _ = serde_json::to_writer(&mut stderr, error);
    let _ = writeln!(stderr);
}

// Host-only builds route the selection into subcommands that take it by value but never
// consume it, which the ownership lint flags there and only there.
#[cfg_attr(
    not(native_backend),
    expect(
        clippy::needless_pass_by_value,
        reason = "The dispatcher owns the single request-local selection in host-only builds"
    )
)]
pub fn execute(command: Command, backend_choice: backend::Selection) -> Result<()> {
    match command {
        #[cfg(not(native_backend))]
        Command::Run(options) if options.package.is_none() => {
            Err(Error::invalid("a device backend requires --package"))
        }
        #[cfg(native_backend)]
        Command::Serve(options) => commands::serve(options, backend_choice),
        #[cfg(native_backend)]
        Command::Run(options) => commands::run(options, backend_choice),
        Command::Verify(options) => commands::verify(options, &backend_choice),
        #[cfg(native_backend)]
        Command::Replay(options) => commands::replay(options, backend_choice),
        #[cfg(native_backend)]
        Command::Profile(options) => commands::profile(options, backend_choice),
        #[cfg(native_backend)]
        Command::Benchmark(options) => commands::benchmark(options, backend_choice),
        Command::Compare(options) => commands::compare(options),
        Command::InspectModel(options) => commands::inspect_model(options),
        Command::InspectPackage(options) => commands::inspect_package(options),
        Command::Tokenize(options) => commands::tokenize(options),
        Command::Tuning(options) => commands::tuning(&options, &backend_choice),
        Command::Diagnose(options) => commands::diagnose(&options, &backend_choice),
        Command::Doctor => print(
            &serde_json::json!({"host_arch":ARCH,"host_os":OS,"backends":backend::catalog(),"qwen38_config_import":true,"safetensors_weight_binding":true,"native_tokenizer":true,"incremental_hybrid_state":true,"cuda_execution":"resident CUDA BackendProvider; requires Linux --features cuda","qwen38_27b_execution_validated":false,"native_workloads":["generate","embed","rerank","decision"]}),
        ),
        #[cfg(native_backend)]
        Command::Agent(options) => agent(
            options.package.as_deref(),
            options.host_memory_mib,
            options.probe_memory_mib,
            backend_choice,
        ),
        #[cfg(not(native_backend))]
        _ => Err(Error::unsupported(match backend_choice.kind {
            backend::BackendChoice::Cuda => {
                "CUDA execution requires Linux and a build with --features cuda"
            }
            backend::BackendChoice::Metal => {
                "Metal backend requires macOS and a supported Metal device"
            }
            backend::BackendChoice::Auto => {
                "no supported GPU backend available (CUDA or Metal); CPU execution is test-only"
            }
        })),
    }
}
