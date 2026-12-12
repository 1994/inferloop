use super::super::tuning_worker::*;
use infer_core::Result;
use std::env::{current_exe, temp_dir, var_os};
use std::error::Error as StdError;
use std::ffi::{OsStr, OsString};
use std::fs::{read_to_string, remove_dir_all, write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::exit;
use std::process::{Command, Stdio, id};
use std::result::Result as StdResult;
use std::thread::park;
use std::thread::sleep;
use std::time::Instant;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PROBE_ENV: &str = "INFER_TUNING_PARENT_PIPE_TEST";
const PROBE_TEST: &str = "commands::tests::tuning_worker::parent_link_survives_wait";
const PROBE_LIFETIME: Duration = Duration::from_millis(200);
const PARENT_LINK_TIMEOUT: Duration = Duration::from_secs(5);
const PARENT_LINK_POLL: Duration = Duration::from_millis(10);

fn probe_command() -> StdResult<Command, Box<dyn StdError>> {
    let mut command = Command::new(current_exe()?);
    command
        .args(["--exact", PROBE_TEST, "--test-threads=1"])
        .env(PROBE_ENV, "child")
        .env(WORKER_ENV, Launch { free_bytes: 1 }.marker())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    Ok(command)
}

#[test]
fn parent_link_survives_wait() -> StdResult<(), Box<dyn StdError>> {
    if var_os(PROBE_ENV).is_some() {
        assert!(worker_mode(var_os(WORKER_ENV).as_deref())?.is_some());
        monitor_parent()?;
        if var_os(PROBE_ENV).as_deref() == Some(OsStr::new("wait")) {
            loop {
                park();
            }
        }
        if var_os(PROBE_ENV).as_deref() == Some(OsStr::new("fail")) {
            exit(7);
        }
        sleep(PROBE_LIFETIME);
        return Ok(());
    }
    run_worker(&mut probe_command()?)?;
    Ok(())
}

#[test]
fn preparation_stops_when_parent_link_closes() -> StdResult<(), Box<dyn StdError>> {
    let mut child = probe_command()?
        .env(PROBE_ENV, "wait")
        .process_group(0)
        .stdin(Stdio::piped())
        .spawn()?;
    drop(child.stdin.take());
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if started.elapsed() >= PARENT_LINK_TIMEOUT {
            kill_group(child.id());
            let _ = child.kill();
            let status = child.wait()?;
            return Err(
                format!("parent-link monitor timed out; child exited with {status}").into(),
            );
        }
        sleep(PARENT_LINK_POLL);
    };
    assert_eq!(status.signal(), Some(9));
    Ok(())
}

#[test]
fn preparation_marker_is_closed_and_explicit() -> Result<()> {
    assert_eq!(worker_mode(None)?, None);
    let launch = Launch {
        free_bytes: 25 << 30,
    };
    assert_eq!(
        worker_mode(Some(OsStr::new(&launch.marker())))?,
        Some(launch)
    );
    for unknown in [
        WORKER_VALUE,
        "prepare:",
        "prepare:-1",
        "prepare 5",
        "unknown:5",
    ] {
        assert!(worker_mode(Some(OsStr::new(unknown))).is_err(), "{unknown}");
    }
    Ok(())
}

#[test]
fn cache_probe_preserves_table_and_detects_unusable_parent() -> StdResult<(), Box<dyn StdError>> {
    let root = temp_dir().join(format!(
        "infer-tuning-{}-{}",
        id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    let table = root.join("nested/tuning.json");
    assert!(writable_cache(&table));
    assert!(!table.exists());
    write(&table, "existing table")?;
    assert!(writable_cache(&table));
    assert_eq!(read_to_string(&table)?, "existing table");
    assert!(!writable_cache(&table.join("blocked.json")));
    remove_dir_all(root)?;
    Ok(())
}

#[test]
fn preparation_timeout_and_nonzero_exit_are_bounded_failures() -> StdResult<(), Box<dyn StdError>> {
    let mut blocked = probe_command()?;
    blocked.env(PROBE_ENV, "wait");
    let error = run_worker_for(&mut blocked, Duration::from_millis(30))
        .err()
        .ok_or("preparation did not time out")?;
    assert!(error.to_string().contains("timed out"));
    let mut failed = probe_command()?;
    failed.env(PROBE_ENV, "fail");
    assert!(run_worker(&mut failed).is_err());
    Ok(())
}

#[test]
fn host_only_options_do_not_key_a_preparation() {
    let key = |arguments: &[&str]| geometry_arguments(arguments.iter().map(OsString::from));
    let base = key(&["serve", "--package", "/models/a", "--max-num-seqs", "4"]);
    assert_eq!(
        key(&[
            "serve",
            "--listen",
            "0.0.0.0:9000",
            "--package",
            "/models/a",
            "--served-model-name=chat",
            "--enable-response-store",
            "--storage",
            "responses=postgres://user:secret@db/infer",
            "--max-num-seqs",
            "4",
        ]),
        base
    );
    assert_eq!(
        key(&[
            "serve",
            "--listen=127.0.0.1:1",
            "--package",
            "/models/a",
            "--max-num-seqs",
            "4"
        ]),
        base
    );
    assert_ne!(
        key(&["serve", "--package", "/models/a", "--max-num-seqs", "8"]),
        base
    );
    assert_ne!(
        key(&["serve", "--package", "/models/b", "--max-num-seqs", "4"]),
        base
    );
}

#[test]
fn a_preparation_without_a_pool_does_not_serialize_serving() {
    assert_eq!(pool_bound(SERIAL_WIDTH), None);
    assert_eq!(pool_bound(0), None);
    assert_eq!(pool_bound(28), Some(28));
}
