//! Process logging setup.
//!
//! The binary owns the subscriber; backends, the runtime and the HTTP frontdoor only emit
//! `tracing` events. Lines go to stderr, so a command's JSON result on stdout stays
//! machine-readable. The default level is `info`; `INFER_LOG` (or `RUST_LOG`) selects more
//! detail, for example `INFER_LOG=info,infer::tuning=debug` adds per-shape tuning decisions and
//! `INFER_LOG=infer=debug` adds per-weight load progress and per-request detail. A second `init` is ignored, so a re-entrant path cannot replace its own reporting.
use super::tty_log::TtyLogLayer;
use infer_core::step_layer;
use std::env::var_os;
use std::io::stderr;
use std::io::{IsTerminal, Write};
use tracing_subscriber::fmt::layer;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer, registry};

/// Install the process subscriber: interactive TTY output when connected to a terminal without
/// an explicit `INFER_LOG`/`RUST_LOG` filter override, or structured lines otherwise.
///
/// Lines go to stderr, so a command's JSON result on stdout stays machine-readable.
/// The log filter applies to the log layer alone, so TRACE-level steps stay out of the log at the
/// default level while errors still record them.
pub fn init() {
    let custom_filter = var_os("INFER_LOG").is_some() || var_os("RUST_LOG").is_some();
    if stderr().is_terminal() && !custom_filter {
        let color = var_os("NO_COLOR").is_none();
        let interactive = TtyLogLayer::new(color).with_filter(EnvFilter::new("info"));
        let _ = registry().with(interactive).with(step_layer()).try_init();
        return;
    }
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
