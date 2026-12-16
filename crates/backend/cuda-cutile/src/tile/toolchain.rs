//! CUDA JIT compiler (`tileiras`) preflight discovery and actionable diagnostics.
use infer_core::{Error, Fault, Result};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

/// Executable name of the cuTile PTX/TileIR assembler.
pub(super) const TILEIRAS_BIN: &str = if cfg!(windows) {
    "tileiras.exe"
} else {
    "tileiras"
};

/// Unix mode bits indicating any execute permission (user, group, or other).
#[cfg(unix)]
const EXEC_MASK: u32 = 0o111;

/// Compiler variable that disables hoisting bounds checks out of loops.
const DISABLE_CHECK_HOISTING_VAR: &str = "CUTILE_DISABLE_CHECK_HOISTING";
/// Compiler variable that keeps every bounds check on the device.
const FORCE_DEVICE_CHECKS_VAR: &str = "CUTILE_FORCE_DEVICE_CHECKS";

/// The check overrides the cuTile compiler reads from this process: they change emitted code.
pub(super) fn check_overrides() -> (Option<OsString>, Option<OsString>) {
    (
        env::var_os(DISABLE_CHECK_HOISTING_VAR),
        env::var_os(FORCE_DEVICE_CHECKS_VAR),
    )
}

/// Verify that `tileiras` is executable on `PATH`, or fail with an actionable install/PATH hint.
/// # Errors
/// Returns [`Fault::ToolMissing`] when `tileiras` cannot be executed from `PATH`.
pub fn check_tileiras() -> Result<()> {
    let mut candidates = Vec::new();
    for var in ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = env::var_os(var) {
            push_unique(
                &mut candidates,
                PathBuf::from(root).join("bin").join(TILEIRAS_BIN),
            );
        }
    }
    for root in ["/usr/local/cuda", "/opt/cuda"] {
        push_unique(
            &mut candidates,
            Path::new(root).join("bin").join(TILEIRAS_BIN),
        );
    }
    let mut versioned = Vec::new();
    if let Ok(entries) = fs::read_dir("/usr/local") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(version) = parse_cuda_dir_version(&name.to_string_lossy()) {
                versioned.push((version, entry.path().join("bin").join(TILEIRAS_BIN)));
            }
        }
    }
    versioned.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1)));
    for (_, path) in versioned {
        push_unique(&mut candidates, path);
    }
    check_tileiras_in(env::var_os("PATH").as_deref(), &candidates)
}

/// Pure, environment-injected `tileiras` check against `path_env` and fallback `candidates`.
/// # Errors
/// Returns [`Fault::ToolMissing`], naming an installed copy outside `PATH` when one exists.
pub fn check_tileiras_in(path_env: Option<&OsStr>, candidates: &[PathBuf]) -> Result<()> {
    if let Some(paths) = path_env {
        for dir in env::split_paths(paths) {
            if is_executable(&dir.join(TILEIRAS_BIN)) {
                return Ok(());
            }
        }
    }
    let found_at = candidates
        .iter()
        .find(|path| is_executable(path))
        .map(|path| path.display().to_string());
    Err(Error::from_fault(Fault::ToolMissing {
        tool: TILEIRAS_BIN.to_owned(),
        found_at,
    }))
}

pub(super) fn parse_cuda_dir_version(name: &str) -> Option<(u32, u32)> {
    let suffix = name.strip_prefix("cuda-")?;
    let (major, minor) = suffix.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn push_unique(paths: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !paths.contains(&candidate) {
        paths.push(candidate);
    }
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && (meta.permissions().mode() & EXEC_MASK) != 0)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}
