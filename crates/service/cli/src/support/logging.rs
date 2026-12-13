//! Process logging setup.
//!
//! The binary owns the subscriber; backends, the runtime and the HTTP frontdoor only emit
//! `tracing` events. Lines go to stderr, so a command's JSON result on stdout stays
//! machine-readable. The default level is `info`; `INFER_LOG` (or `RUST_LOG`) selects more
//! detail, for example `INFER_LOG=info,infer::tuning=debug` adds per-shape tuning decisions and
//! `INFER_LOG=infer=debug` adds per-weight load progress and per-request detail. A second `init` is ignored, so a re-entrant path cannot replace its own reporting.
use infer_core::step_layer;
use std::io::stderr;
use std::io::{IsTerminal, Write};
use tracing_subscriber::fmt::layer;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer, registry};

/// Install the process subscriber: log lines to stderr, plus the step layer that lets every
/// error name the platform steps that were running when it was created.
///
/// The log filter applies to the log layer alone, so TRACE-level steps stay out of the log at the
/// default level while errors still record them.
pub fn init() {
    let filter = EnvFilter::try_from_env("INFER_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("info"));
    let log = layer()
        .with_writer(stderr)
        .with_target(true)
        .with_ansi(stderr().is_terminal())
        .with_filter(filter);
    let _ = registry().with(log).with(step_layer()).try_init();
}

/// Flush stderr before a hard exit, so a reported failure is never lost to buffering.
pub fn flush() {
    let _ = stderr().flush();
}
