//! Process logging setup.
//!
//! The binary owns the subscriber; backends, the runtime and the HTTP frontdoor only emit
//! `tracing` events. Lines go to stderr, so a command's JSON result on stdout stays
//! machine-readable. The default level is `info`; `INFER_LOG` (or `RUST_LOG`) selects more
//! detail, for example `INFER_LOG=infer=debug` adds per-weight load progress and per-request
//! detail. A second `init` is ignored, so a re-entrant path cannot replace its own reporting.
use std::io::stderr;
use std::io::{IsTerminal, Write};
use tracing_subscriber::EnvFilter;

/// Install the process subscriber, reporting to stderr.
pub fn init() {
    let filter = EnvFilter::try_from_env("INFER_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(stderr)
        .with_target(true)
        .with_ansi(stderr().is_terminal())
        .try_init();
}

/// Flush stderr before a hard exit, so a reported failure is never lost to buffering.
pub fn flush() {
    let _ = stderr().flush();
}
