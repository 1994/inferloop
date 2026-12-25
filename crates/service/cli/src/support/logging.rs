//! Process logging setup.
//!
//! The binary owns the subscriber; backends, the runtime and the HTTP frontdoor only emit
//! `tracing` events. Lines go to stderr, so a command's JSON result on stdout stays
//! machine-readable. The default level is `info`; `INFER_LOG` (or `RUST_LOG`) selects more
//! detail, for example `INFER_LOG=info,infer::tuning=debug` adds per-shape tuning decisions and
//! `INFER_LOG=infer=debug` adds per-weight load progress and per-request detail. A second `init` is ignored, so a re-entrant path cannot replace its own reporting.
use super::tty_log::{PostStartupFilter, TtyLogLayer};
use infer_core::step_layer;
use std::env::var_os;
use std::io::stderr;
use std::io::{IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use tracing::Level;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::layer;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer, registry};

/// Whether interactive human-readable TTY startup formatting is active on stderr.
pub fn is_interactive_tty() -> bool {
    stderr().is_terminal() && var_os("INFER_LOG").is_none() && var_os("RUST_LOG").is_none()
}

/// Install the process subscriber: interactive TTY output when connected to a terminal without
/// an explicit `INFER_LOG`/`RUST_LOG` filter override, or structured lines otherwise.
///
/// Lines go to stderr, so a command's JSON result on stdout stays machine-readable.
/// The log filter applies to the log layer alone, so TRACE-level steps stay out of the log at the
/// default level while errors still record them.
pub fn init() {
    if is_interactive_tty() {
        let color = var_os("NO_COLOR").is_none();
        let startup_done = Arc::new(AtomicBool::new(false));
        let startup =
            TtyLogLayer::new(color, Arc::clone(&startup_done)).with_filter(EnvFilter::new("info"));
        let runtime = layer()
            .with_writer(stderr)
            .with_target(true)
            .with_ansi(color)
            .with_filter(PostStartupFilter::new(startup_done));
        let installed = registry()
            .with(startup)
            .with(runtime)
            .with(step_layer())
            .try_init();
        if installed.is_ok() {
            log::set_max_level(log::LevelFilter::Info);
        }
        return;
    }
    let filter = EnvFilter::try_from_env("INFER_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("info"));
    let dependencies = dependency_level(&filter);
    let log = layer()
        .with_writer(stderr)
        .with_target(true)
        .with_ansi(stderr().is_terminal())
        .with_filter(filter);
    let installed = registry().with(log).with(step_layer()).try_init();
    if installed.is_ok() {
        log::set_max_level(dependencies);
    }
}

/// Level up to which dependencies using the `log` facade build their records.
///
/// The step layer takes every level and only sees spans, so installing the subscriber opens the
/// facade fully; the tokenizer's regex engine then sends trace records through every layer.
pub(super) fn dependency_level(filter: &EnvFilter) -> log::LevelFilter {
    match filter.max_level_hint().and_then(LevelFilter::into_level) {
        Some(Level::ERROR) => log::LevelFilter::Error,
        Some(Level::WARN) => log::LevelFilter::Warn,
        Some(Level::INFO) => log::LevelFilter::Info,
        Some(Level::DEBUG) => log::LevelFilter::Debug,
        Some(Level::TRACE) => log::LevelFilter::Trace,
        None if filter.max_level_hint().is_none() => log::LevelFilter::Trace,
        None => log::LevelFilter::Off,
    }
}

/// Flush stderr before a hard exit, so a reported failure is never lost to buffering.
pub fn flush() {
    let _ = stderr().flush();
}
