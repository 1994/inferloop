//! Keep preparation-only CUDA modules out of the serving process's memory budget.
#[cfg(cuda_backend)]
use crate::backend::{self, BackendChoice, Selection};
use crate::support::is_interactive_tty;
#[cfg(cuda_backend)]
use infer_backend_cuda::tuning::{
    preparation::{Prepared, allocatable_bytes, prepared_width, record_prepared as record_width},
    table_path_from,
};
use infer_core::{Error, ErrorCode, Result};
use std::env::var_os;
#[cfg(cuda_backend)]
use std::env::{args_os, current_exe};
use std::ffi::{OsStr, OsString};
#[cfg(cuda_backend)]
use std::fs::metadata;
use std::fs::{OpenOptions, create_dir_all, remove_file};
use std::io::{self, BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{ChildStderr, Command, Stdio, abort, id};
use std::result::Result as StdResult;
use std::thread::{Builder, JoinHandle, sleep};
use std::time::{Duration, Instant};

pub(super) const WORKER_ENV: &str = "INFER_INTERNAL_CUDA_TUNING_WORKER";
/// The width a preparation reports when it captured no pool and served each sequence on its
/// own private program (`ConcurrencyInspection::selected`).
#[cfg(any(cuda_backend, test))]
pub(super) const SERIAL_WIDTH: usize = 1;
/// The marker's mode; the launcher appends `:<allocatable bytes>` it measured before starting.
pub(super) const WORKER_VALUE: &str = "prepare";
const PREPARATION_TIMEOUT: Duration = Duration::from_mins(10);
const POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Bound on waiting for a sent group SIGKILL to arrive before aborting instead.
const SELF_KILL_GRACE: Duration = Duration::from_secs(1);

/// What a preparation worker records once its pool is measured: the allocatable device memory
/// its launcher saw before starting it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Launch {
    pub(super) free_bytes: u64,
}

/// Returns the selection to serve with, and the launch when this process is the preparation
/// worker rather than the server.
#[cfg(cuda_backend)]
pub(super) fn prepare(mut selection: Selection) -> Result<(Selection, Option<Launch>)> {
    let mode = var_os(WORKER_ENV);
    if let Some(launch) = worker_mode(mode.as_deref())? {
        monitor_parent()?;
        return Ok((selection, Some(launch)));
    }
    if !selection.autotune
        || selection.kind == BackendChoice::Metal
        || !backend::cuda_device_available(selection.device)
    {
        return Ok((selection, None));
    }
    let Some(table) = table_path_from(var_os).filter(|path| writable_cache(path)) else {
        return Ok((selection, None));
    };
    // A completed preparation for this exact binary, command line and device needs no second
    // capture. It also bounds the pool to the width it measured: the worker sees less free memory
    // than the server, and a wider server pool would replay shapes nothing measured.
    if let Some(width) = prepared_width(&table, &invocation(), selection.device) {
        selection.autotune = false;
        selection.tuned_pool_width = pool_bound(width);
        tracing::info!(target: "infer::tuning", width, "reusing completed CUDA tuning preparation");
        return Ok((selection, None));
    }
    run_preparation(selection.device)?;
    // The serving process still validates cached choices against its own live weights.
    selection.autotune = false;
    selection.tuned_pool_width =
        prepared_width(&table, &invocation(), selection.device).and_then(pool_bound);
    tracing::info!(target: "infer::tuning", "CUDA preparation exited; serving reuses validated tuning cache");
    Ok((selection, None))
}

/// The serving concurrency a preparation's measured width bounds. A preparation that captured no
/// pool measured no pooled shapes, so it bounds nothing: private programs serve concurrently up to
/// the memory bound, and clamping to its serial width would serve one request at a time.
#[cfg(any(cuda_backend, test))]
pub(super) const fn pool_bound(width: usize) -> Option<usize> {
    if width > SERIAL_WIDTH {
        Some(width)
    } else {
        None
    }
}

/// Fill the tuning cache in a child. A crash or timeout leaves the server its validated cache or
/// defaults; a classified failure the server would meet too (a missing tensor, a tool, a host
/// limit) fails here once instead of loading the model a second time.
/// # Errors
/// Returns the worker's reported error when its fault is not one more device memory could fix.
#[cfg(cuda_backend)]
fn run_preparation(device: usize) -> Result<()> {
    tracing::info!(
        target: "infer::tuning",
        "preparing CUDA tuning cache in an isolated process (first run measures kernels; subsequent starts reuse the cache)"
    );
    let started = Instant::now();
    // Measured here, as before a reuse, so the stamp compares readings of one process state.
    let launch = allocatable_bytes(device)
        .map(|free_bytes| Launch { free_bytes })
        .ok_or_else(|| {
            WorkerFailure::Contained(Error::new(
                ErrorCode::Backend,
                "CUDA device memory unavailable",
            ))
        });
    let prepared = launch.and_then(|launch| {
        let executable =
            current_exe().map_err(|error| WorkerFailure::Contained(io_error(&error)))?;
        let mut command = Command::new(executable);
        command
            .args(args_os().skip(1))
            .env(WORKER_ENV, launch.marker());
        run_worker(&mut command)
    });
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let error = match prepared {
        Ok(()) => {
            tracing::info!(
                target: "infer::tuning",
                elapsed_ms,
                "CUDA tuning preparation finished"
            );
            return Ok(());
        }
        Err(WorkerFailure::Reported(error)) if fails_serving(&error) => {
            return Err(error.with_context("prepare CUDA tuning in an isolated process"));
        }
        Err(WorkerFailure::Reported(error) | WorkerFailure::Contained(error)) => error,
    };
    tracing::warn!(
        target: "infer::tuning",
        %error,
        elapsed_ms,
        "CUDA tuning preparation did not finish; serving continues with the validated cache or conservative defaults"
    );
    Ok(())
}

/// Whether a worker's reported failure would recur in the server: a classified fault that more
/// device memory cannot fix. Memory faults may be the worker's measurements alone, and an
/// unclassified error may be too, so those keep the fallback.
#[cfg(any(cuda_backend, test))]
pub(super) fn fails_serving(error: &Error) -> bool {
    error.fault().is_some_and(|fault| !fault.is_device_memory())
}

/// Whether this process is a preparation worker, whose failures its parent reports.
#[cfg(cuda_backend)]
pub(super) fn is_worker() -> bool {
    var_os(WORKER_ENV).is_some()
}

/// Serving options that never reach the device: changing one must not discard a preparation.
const HOST_ONLY_OPTIONS: [&str; 4] = [
    "--listen",
    "--served-model-name",
    "--enable-response-store",
    "--storage",
];
/// Of [`HOST_ONLY_OPTIONS`], those that take a value.
const HOST_ONLY_VALUED: [&str; 3] = ["--listen", "--served-model-name", "--storage"];

/// The binary and command line that decide which geometries a preparation measures. The
/// backend adds its own device identity.
#[cfg(cuda_backend)]
fn invocation() -> Vec<Vec<u8>> {
    let mut parts = geometry_arguments(args_os().skip(1));
    if let Ok(file) = current_exe().and_then(metadata) {
        parts.push(format!("{}:{:?}", file.len(), file.modified().ok()).into_bytes());
    }
    parts
}

/// Runs in the worker once its pool is captured and measured. A worker that failed or captured
/// nothing leaves no record, so the next start prepares again.
#[cfg(cuda_backend)]
pub(super) fn record_prepared(device: usize, launch: Launch, width: Option<usize>) {
    if let Some(width) = width {
        let prepared = Prepared {
            width,
            free_bytes: launch.free_bytes,
        };
        if let Some(table) = table_path_from(var_os) {
            record_width(&table, &invocation(), device, prepared);
        }
    }
}

/// The command line without [`HOST_ONLY_OPTIONS`], in either `--name value` or `--name=value`
/// form. Anything else, including options this list does not know, still keys the preparation.
pub(super) fn geometry_arguments(arguments: impl IntoIterator<Item = OsString>) -> Vec<Vec<u8>> {
    let mut kept = Vec::new();
    let mut skip_value = false;
    for argument in arguments {
        if skip_value {
            skip_value = false;
            continue;
        }
        let bytes = argument.as_encoded_bytes();
        let name = bytes.split(|&byte| byte == b'=').next().unwrap_or(bytes);
        if HOST_ONLY_OPTIONS
            .iter()
            .any(|option| option.as_bytes() == name)
        {
            skip_value = name.len() == bytes.len()
                && HOST_ONLY_VALUED
                    .iter()
                    .any(|option| option.as_bytes() == name);
            continue;
        }
        kept.push(bytes.to_vec());
    }
    kept
}

impl Launch {
    /// The worker marker that carries this launch.
    pub(super) fn marker(self) -> String {
        format!("{WORKER_VALUE}:{}", self.free_bytes)
    }
}

/// The launch a worker marker carries; `None` for a process that is not a preparation worker.
pub(super) fn worker_mode(value: Option<&OsStr>) -> Result<Option<Launch>> {
    let Some(value) = value else {
        return Ok(None);
    };
    value
        .to_str()
        .and_then(|value| value.strip_prefix(WORKER_VALUE)?.strip_prefix(':'))
        .and_then(|free| free.parse().ok())
        .map(|free_bytes| Some(Launch { free_bytes }))
        .ok_or_else(|| Error::invalid("invalid internal CUDA preparation mode"))
}

/// Test atomic-cache replacement permissions without creating an empty tuning table.
pub(super) fn writable_cache(path: &Path) -> bool {
    if path.file_name().is_none() {
        return false;
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.is_empty())
        .unwrap_or_else(|| Path::new("."));
    if create_dir_all(parent).is_err() {
        return false;
    }
    let probe = parent.join(format!(".infer-tuning-{}.probe", id()));
    let Ok(file) = OpenOptions::new().write(true).create_new(true).open(&probe) else {
        return false;
    };
    drop(file);
    remove_file(probe).is_ok()
}

/// Why a preparation worker did not finish.
#[derive(Debug)]
pub(super) enum WorkerFailure {
    /// The worker failed with the typed error it reported on its last stderr line.
    Reported(Error),
    /// The worker crashed, timed out or could not start: isolation contained the failure.
    Contained(Error),
}

/// The pipe stays open through wait; closing it cancels an orphaned preparation group.
pub(super) fn run_worker(command: &mut Command) -> StdResult<(), WorkerFailure> {
    run_worker_for(command, PREPARATION_TIMEOUT)
}

pub(super) fn run_worker_for(
    command: &mut Command,
    timeout: Duration,
) -> StdResult<(), WorkerFailure> {
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| WorkerFailure::Contained(io_error(&error)))?;
    let (Some(keepalive), Some(stderr)) = (child.stdin.take(), child.stderr.take()) else {
        kill_group(child.id());
        let _ = child.kill();
        let _ = child.wait();
        return Err(WorkerFailure::Contained(Error::invariant(
            "CUDA preparation pipes missing",
        )));
    };
    let relay = relay_stderr(stderr);
    let started = Instant::now();
    let result = loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break Ok(()),
            Ok(Some(status)) => {
                break Err(Error::new(
                    ErrorCode::Backend,
                    format!("CUDA tuning preparation exited with {status}"),
                ));
            }
            Err(error) => break Err(io_error(&error)),
            Ok(None) if started.elapsed() >= timeout => {
                break Err(Error::new(
                    ErrorCode::Backend,
                    "CUDA tuning preparation timed out",
                ));
            }
            Ok(None) => sleep(POLL_INTERVAL),
        }
    };
    if result.is_err() {
        kill_group(child.id());
        let _ = child.kill();
        let _ = child.wait();
    }
    drop(keepalive);
    // The group is gone, so every writer of the pipe has closed it and the relay ends.
    let reported = relay.ok().and_then(|relay| relay.join().ok()).flatten();
    result.map_err(|contained| {
        reported.map_or(WorkerFailure::Contained(contained), WorkerFailure::Reported)
    })
}

/// Animation frames shown while the isolated tuning child process runs on an interactive TTY.
const WORKER_SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Forward a worker's stderr line by line, keeping back the typed error it reports so the
/// parent renders that failure once instead of echoing it.
fn relay_stderr(stderr: ChildStderr) -> Result<JoinHandle<Option<Error>>> {
    let interactive = is_interactive_tty();
    let color = var_os("NO_COLOR").is_none();
    Builder::new()
        .name("cuda-tuning-stderr".into())
        .spawn(move || {
            let mut reported = None;
            let mut forward = io::stderr();
            let mut stage = "initializing";
            let mut tick = 0usize;
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else {
                    break;
                };
                if let Ok(error) = serde_json::from_str::<Error>(&line) {
                    reported = Some(error);
                    continue;
                }
                if !interactive {
                    let _ = writeln!(forward, "{line}");
                    continue;
                }
                relay_interactive_line(&mut forward, &line, &mut stage, &mut tick, color);
            }
            if interactive {
                let _ = write!(forward, "\r\x1b[2K");
                let _ = forward.flush();
            }
            reported
        })
        .map_err(|error| io_error(&error))
}

fn relay_interactive_line(
    forward: &mut io::Stderr,
    line: &str,
    stage: &mut &'static str,
    tick: &mut usize,
    color: bool,
) {
    if line.contains(" WARN ") || line.contains(" ERROR ") {
        let prefix = if color { "\x1b[33m  !\x1b[0m" } else { "  !" };
        let summary = line
            .split_once("WARN ")
            .or_else(|| line.split_once("ERROR "))
            .map_or(line, |(_, rest)| rest);
        let _ = writeln!(forward, "\r\x1b[2K{prefix} {summary}");
        return;
    }
    if let Some(next) = detect_worker_stage(line) {
        *stage = next;
    }
    let frame = WORKER_SPINNER[*tick % WORKER_SPINNER.len()];
    *tick = tick.wrapping_add(1);
    let badge = if color {
        format!("\x1b[36m{frame}\x1b[0m")
    } else {
        ">>".to_owned()
    };
    let _ = write!(
        forward,
        "\r\x1b[2K  {badge} Tuning      preparing CUDA cache ({stage})..."
    );
    let _ = forward.flush();
}

fn detect_worker_stage(line: &str) -> Option<&'static str> {
    if line.contains("phase=\"weights\"") {
        Some("uploading weights")
    } else if line.contains("phase=\"attention_tuning\"") {
        Some("benchmarking attention")
    } else if line.contains("phase=\"pool_capture\"") {
        Some("profiling projections & graphs")
    } else {
        None
    }
}

/// The child owns its process group, including any JIT compiler subprocesses. Returns whether
/// the signal was sent.
#[cfg(unix)]
pub(super) fn kill_group(group: u32) -> bool {
    // `kill` runs in its own process group: inside the target group it would kill itself too and
    // report failure, so the caller would abort before the group's SIGKILL arrives.
    Command::new("/bin/kill")
        .args(["-KILL", "--", &format!("-{group}")])
        .process_group(0)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Windows has no process groups, and no kernel source that builds there starts a compiler: the
/// worker is the whole group, so its callers end it directly.
#[cfg(not(unix))]
pub(super) const fn kill_group(_: u32) -> bool {
    false
}

pub(super) fn monitor_parent() -> Result<()> {
    let monitor = Builder::new()
        .name("cuda-tuning-parent".into())
        .spawn(|| {
            let _ = io::stdin().read_exact(&mut [0]);
            // A sent SIGKILL reaches this process asynchronously; aborting at once could win the
            // race and leave the JIT children of the group running.
            if kill_group(id()) {
                sleep(SELF_KILL_GRACE);
            }
            // Also the fallback for systems without /bin/kill; do not run CUDA atexit handlers.
            abort();
        })
        .map_err(|error| io_error(&error))?;
    drop(monitor);
    Ok(())
}

fn io_error(error: &io::Error) -> Error {
    Error::new(ErrorCode::Backend, error.to_string())
}
