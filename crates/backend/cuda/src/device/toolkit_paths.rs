//! Safe discovery and probing of optional CUDA vendor shared libraries.
//!
//! Linux binaries often run in containers or virtual environments where `libcublas.so.*`,
//! `libcublasLt.so.*`, or `libnvjpeg.so.*` live under `/usr/local/cuda`, `/opt/cuda`, Conda, or
//! Python `nvidia/*` wheel directories that are absent from `LD_LIBRARY_PATH` and `/etc/ld.so.cache`.
//! On Windows the installer puts the toolkit's `bin` on `PATH`, but Conda and wheel directories are
//! as invisible to the loader there.
//! Keeping path discovery here lets each audited FFI loader retain its minimal `unsafe` `dlopen`
//! call without duplicating search logic.

use serde::Serialize;
use std::collections::BTreeSet;
use std::env::var_os;
use std::ffi::OsStr;
use std::fmt::Display;
use std::fs::read_dir;
use std::path::{Path, PathBuf};
use std::result::Result as StdResult;

const ENV_TOOLKIT_VARS: [&str; 4] = [
    "CUDA_HOME",
    "CUDA_PATH",
    "CUDA_ROOT",
    "CUDA_TOOLKIT_ROOT_DIR",
];

cfg_select! {
    target_os = "windows" => {
        const STANDARD_TOOLKIT_ROOTS: &[&str] = &[];
        const VERSIONED_PARENT_DIRS: &[&str] =
            &[r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"];
        /// What precedes the version in the name of an installed toolkit's directory.
        pub const VERSIONED_DIR_PREFIX: &str = "v";
        const SYSTEM_LIB_DIRS: &[&str] = &[];
        const PYTHON_SYSTEM_PREFIXES: &[&str] = &[];
        /// CUDA 13 moved its libraries below `bin` into one directory per architecture.
        const TOOLKIT_SUBDIRS: &[&str] = &[r"bin\x64", "bin"];
        const CONDA_LIB_DIR: &str = r"Library\bin";
        const WHEEL_LIB_DIRS: &[&str] = &[r"bin\x86_64", "bin"];
    }
    _ => {
        const STANDARD_TOOLKIT_ROOTS: &[&str] = &["/usr/local/cuda", "/opt/cuda"];
        const VERSIONED_PARENT_DIRS: &[&str] = &["/usr/local", "/opt"];
        /// What precedes the version in the name of an installed toolkit's directory.
        pub const VERSIONED_DIR_PREFIX: &str = "cuda-";
        const SYSTEM_LIB_DIRS: &[&str] = &[
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib64",
        ];
        const PYTHON_SYSTEM_PREFIXES: &[&str] = &["/usr/local/lib", "/usr/lib"];
        const TOOLKIT_SUBDIRS: &[&str] = &[
            "lib64",
            "targets/x86_64-linux/lib",
            "targets/aarch64-linux/lib",
            "lib",
        ];
        const CONDA_LIB_DIR: &str = "lib";
        const WHEEL_LIB_DIRS: &[&str] = &["lib"];
    }
}

/// Resolution outcome for one runtime-loaded CUDA vendor shared library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LibraryProbeStatus {
    pub name: &'static str,
    pub available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_path: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub searched_dirs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Where Windows keeps the driver's libraries.
#[cfg(target_os = "windows")]
pub fn system_directory() -> Option<PathBuf> {
    Some(PathBuf::from(var_os("SystemRoot")?).join("System32"))
}

/// Candidate library directories discovered from the active environment, ordered by priority.
#[must_use]
pub fn search_directories() -> Vec<PathBuf> {
    let env_roots: Vec<PathBuf> = ENV_TOOLKIT_VARS
        .into_iter()
        .filter_map(|key| var_os(key).filter(|val| !val.is_empty()).map(PathBuf::from))
        .collect();
    let mut conda_roots = Vec::new();
    if let Some(prefix) = var_os("CONDA_PREFIX").filter(|val| !val.is_empty()) {
        conda_roots.push(PathBuf::from(prefix));
    }
    if let Some(venv) = var_os("VIRTUAL_ENV").filter(|val| !val.is_empty()) {
        conda_roots.push(PathBuf::from(venv));
    }
    conda_roots.push(PathBuf::from("/opt/conda"));

    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    collect_toolkit_env_and_standard(&env_roots, &mut out, &mut seen);
    collect_versioned_under_parents(VERSIONED_PARENT_DIRS, &mut out, &mut seen);
    for dir in SYSTEM_LIB_DIRS {
        push_existing_dir(&mut out, &mut seen, Path::new(dir));
    }
    collect_python_and_conda_dirs(&conda_roots, PYTHON_SYSTEM_PREFIXES, &mut out, &mut seen);
    out
}

/// Probe and open a CUDA vendor library using bare sonames first, then discovered toolkit paths.
pub fn open_toolkit_library<L, E, F>(
    name: &'static str,
    sonames: &[&str],
    open: F,
) -> (Option<L>, LibraryProbeStatus)
where
    E: Display,
    F: FnMut(&OsStr) -> StdResult<L, E>,
{
    let dirs = search_directories();
    open_toolkit_library_in_dirs(name, sonames, &dirs, open)
}

/// Probe and open a CUDA vendor library using bare sonames first, then explicit `dirs`.
pub fn open_toolkit_library_in_dirs<L, E, F>(
    name: &'static str,
    sonames: &[&str],
    dirs: &[PathBuf],
    mut open: F,
) -> (Option<L>, LibraryProbeStatus)
where
    E: Display,
    F: FnMut(&OsStr) -> StdResult<L, E>,
{
    let mut bare_error = None;
    for soname in sonames {
        match open(OsStr::new(soname)) {
            Ok(lib) => {
                return (
                    Some(lib),
                    LibraryProbeStatus {
                        name,
                        available: true,
                        resolved_path: Some((*soname).to_owned()),
                        searched_dirs: Vec::new(),
                        error: None,
                    },
                );
            }
            Err(err) => {
                bare_error = Some(format!("{soname}: {err}"));
            }
        }
    }

    let searched_dirs: Vec<String> = dirs.iter().map(|dir| dir.display().to_string()).collect();
    let mut disk_error = None;
    for dir in dirs {
        for soname in sonames {
            let candidate = dir.join(soname);
            if !candidate.exists() {
                continue;
            }
            match open(candidate.as_os_str()) {
                Ok(lib) => {
                    return (
                        Some(lib),
                        LibraryProbeStatus {
                            name,
                            available: true,
                            resolved_path: Some(candidate.display().to_string()),
                            searched_dirs,
                            error: None,
                        },
                    );
                }
                Err(err) => {
                    disk_error = Some(format!("{}: {err}", candidate.display()));
                }
            }
        }
    }

    let err_str = disk_error
        .or(bare_error)
        .unwrap_or_else(|| "no candidate soname found".to_owned());
    tracing::warn!(
        target: "infer::cuda",
        library = name,
        reason = %err_str,
        searched_dirs = searched_dirs.len(),
        "CUDA vendor library unavailable"
    );
    (
        None,
        LibraryProbeStatus {
            name,
            available: false,
            resolved_path: None,
            searched_dirs,
            error: Some(err_str),
        },
    )
}

fn push_existing_dir(out: &mut Vec<PathBuf>, seen: &mut BTreeSet<PathBuf>, path: &Path) {
    if path.is_dir() && seen.insert(path.to_path_buf()) {
        out.push(path.to_path_buf());
    }
}

fn push_toolkit_subdirs(out: &mut Vec<PathBuf>, seen: &mut BTreeSet<PathBuf>, root: &Path) {
    for sub in TOOLKIT_SUBDIRS {
        push_existing_dir(out, seen, &root.join(sub));
    }
}

fn collect_toolkit_env_and_standard(
    env_roots: &[PathBuf],
    out: &mut Vec<PathBuf>,
    seen: &mut BTreeSet<PathBuf>,
) {
    for root in env_roots {
        push_toolkit_subdirs(out, seen, root);
    }
    for root in STANDARD_TOOLKIT_ROOTS {
        push_toolkit_subdirs(out, seen, Path::new(root));
    }
}

pub fn versioned_cuda_roots(parent: &Path) -> Vec<PathBuf> {
    let Ok(entries) = read_dir(parent) else {
        return Vec::new();
    };
    let mut matches: Vec<(Vec<u64>, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(version_str) = name.strip_prefix(VERSIONED_DIR_PREFIX)
            && entry.path().is_dir()
        {
            matches.push((parse_version_key(version_str), name, entry.path()));
        }
    }
    matches.sort_by(|a, b| b.cmp(a));
    matches.into_iter().map(|(_, _, path)| path).collect()
}

fn parse_version_key(version: &str) -> Vec<u64> {
    version
        .split('.')
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

fn collect_versioned_under_parents(
    parents: &[&str],
    out: &mut Vec<PathBuf>,
    seen: &mut BTreeSet<PathBuf>,
) {
    for parent in parents {
        for root in versioned_cuda_roots(Path::new(parent)) {
            push_toolkit_subdirs(out, seen, &root);
        }
    }
}

fn collect_python_and_conda_dirs(
    conda_roots: &[PathBuf],
    system_lib_prefixes: &[&str],
    out: &mut Vec<PathBuf>,
    seen: &mut BTreeSet<PathBuf>,
) {
    for root in conda_roots {
        push_existing_dir(out, seen, &root.join(CONDA_LIB_DIR));
        cfg_select! {
            // One interpreter per environment, so its packages are not below a version.
            target_os = "windows" => {
                push_wheel_libs(&root.join(r"Lib\site-packages\nvidia"), out, seen);
            }
            _ => {
                push_nvidia_wheel_libs_under(&root.join("lib"), &["site-packages"], out, seen);
            }
        }
    }
    for prefix in system_lib_prefixes {
        push_nvidia_wheel_libs_under(
            Path::new(prefix),
            &["dist-packages", "site-packages"],
            out,
            seen,
        );
    }
}

fn push_nvidia_wheel_libs_under(
    lib_dir: &Path,
    package_dirs: &[&str],
    out: &mut Vec<PathBuf>,
    seen: &mut BTreeSet<PathBuf>,
) {
    let Ok(entries) = read_dir(lib_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("python") || !entry.path().is_dir() {
            continue;
        }
        for pkg_dir in package_dirs {
            push_wheel_libs(&entry.path().join(pkg_dir).join("nvidia"), out, seen);
        }
    }
}

/// The library directories of the NVIDIA wheels installed below `nvidia_dir`.
fn push_wheel_libs(nvidia_dir: &Path, out: &mut Vec<PathBuf>, seen: &mut BTreeSet<PathBuf>) {
    let Ok(wheels) = read_dir(nvidia_dir) else {
        return;
    };
    let mut wheel_libs: Vec<PathBuf> = wheels
        .flatten()
        .flat_map(|wheel| WHEEL_LIB_DIRS.iter().map(move |dir| wheel.path().join(dir)))
        .collect();
    wheel_libs.sort();
    for dir in wheel_libs {
        push_existing_dir(out, seen, &dir);
    }
}
