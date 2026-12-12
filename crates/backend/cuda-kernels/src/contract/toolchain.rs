//! CUDA JIT compiler (`tileiras`) preflight discovery and actionable diagnostics.
use infer_core::{Error, ErrorCode, Result};
use std::env;
use std::ffi::OsStr;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

/// Executable name of the cuTile PTX/TileIR assembler.
const TILEIRAS_BIN: &str = if cfg!(windows) {
    "tileiras.exe"
} else {
    "tileiras"
};

/// Unix mode bits indicating any execute permission (user, group, or other).
#[cfg(unix)]
const EXEC_MASK: u32 = 0o111;

/// Verify that `tileiras` is executable on `PATH`, or fail with an actionable install/PATH hint.
/// # Errors
/// Returns `ErrorCode::Backend` when `tileiras` cannot be executed from `PATH`.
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
/// Returns `ErrorCode::Backend` naming a discovered fallback binary or installation requirements.
pub fn check_tileiras_in(path_env: Option<&OsStr>, candidates: &[PathBuf]) -> Result<()> {
    if let Some(paths) = path_env {
        for dir in env::split_paths(paths) {
            if is_executable(&dir.join(TILEIRAS_BIN)) {
                return Ok(());
            }
        }
    }
    if let Some(found) = candidates.iter().find(|path| is_executable(path))
        && let Some(bin_dir) = found.parent()
    {
        return Err(Error::new(
            ErrorCode::Backend,
            format!(
                "CUDA JIT compiler `tileiras` was not found in PATH, but exists at {}; add it to \
                 PATH before running `infer` (for example: `export PATH=\"{}:$PATH\"`)",
                found.display(),
                bin_dir.display()
            ),
        ));
    }
    Err(Error::new(
        ErrorCode::Backend,
        concat!(
            "CUDA JIT compiler `tileiras` was not found in PATH or standard CUDA Toolkit ",
            "directories (/usr/local/cuda, /opt/cuda). The CUDA cuTile backend requires CUDA ",
            "Toolkit 13.2+ (which provides `bin/tileiras`) and a matching NVIDIA driver; install ",
            "CUDA Toolkit 13.2+ and add its `bin` directory to PATH.",
        ),
    ))
}

fn parse_cuda_dir_version(name: &str) -> Option<(u32, u32)> {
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

#[cfg(test)]
mod tests;
