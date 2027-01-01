//! Host toolchain discovery, diagnostics, and Zig/SDK preflight checks.

use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::plan::{BACKEND_CUDA, BACKEND_METAL, Plan};

const MIN_CUDA_VERSION: u32 = 12_040;
const MIN_TILE_CUDA_VERSION: u32 = 13_020;
const MIN_CMAKE_VERSION: (u32, u32) = (3, 20);
const CUDA_VERSION_MAJOR_DIVISOR: u32 = 1_000;
const CUDA_VERSION_MINOR_DIVISOR: u32 = 10;
const DEFAULT_CUDA_ROOTS: &[&str] = &["/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda"];
const DEFAULT_LLVM_LIB_DIRS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
];
const MIN_LLVM_MAJOR: u32 = 14;
const MAX_LLVM_MAJOR: u32 = 25;

/// Output captured from running a host tool subprocess.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    /// Whether the process exited with status zero.
    pub success: bool,
    /// Captured UTF-8 stdout (lossy).
    pub stdout: String,
    /// Captured UTF-8 stderr (lossy).
    pub stderr: String,
}

/// Severity of an environment probe check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckSeverity {
    /// Prerequisite was already configured and valid.
    Ok,
    /// Prerequisite was auto-discovered and injected into build env.
    Auto,
    /// Optional or advisory warning that does not block building.
    Warn,
    /// Blocking error with an actionable fix hint.
    Error,
    /// Informational status (e.g. optional cross-build tools).
    Info,
}

impl CheckSeverity {
    /// Short bracketed label for terminal output.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Auto => "auto",
            Self::Warn => "warn",
            Self::Error => "FAIL",
            Self::Info => "info",
        }
    }
}

/// Single diagnostic row reported by preflight or `check-env`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckEntry {
    /// Outcome level.
    pub severity: CheckSeverity,
    /// Short component label (e.g. `cuda-toolkit`, `c-headers`, `sdk`).
    pub component: &'static str,
    /// Human-readable status or failure explanation.
    pub detail: String,
    /// Suggested shell command or remediation if applicable.
    pub fix: Option<String>,
}

/// Result of preparing native host environment variables and validating prerequisites.
#[derive(Debug, Clone, Default)]
pub struct NativeReport {
    /// Environment variables to apply when spawning Cargo.
    pub env_updates: Vec<(String, String)>,
    /// Ordered diagnostic entries collected during probing.
    pub checks: Vec<CheckEntry>,
}

impl NativeReport {
    /// Returns `true` if any check failed with [`CheckSeverity::Error`].
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.checks
            .iter()
            .any(|entry| entry.severity == CheckSeverity::Error)
    }

    /// Formats all blocking errors into one actionable diagnostic string.
    #[must_use]
    pub fn format_errors(&self) -> String {
        let mut lines = Vec::new();
        for entry in &self.checks {
            if entry.severity != CheckSeverity::Error {
                continue;
            }
            lines.push(format!("- [{}] {}", entry.component, entry.detail));
            if let Some(fix) = &entry.fix {
                lines.push(format!("  fix: {fix}"));
            }
        }
        lines.join("\n")
    }
}

/// Abstraction over host environment variables, filesystem checks, and tool invocations.
pub trait Probe {
    /// Reads an environment variable as UTF-8, returning `None` if unset or non-Unicode.
    fn env(&self, key: &str) -> Option<String>;
    /// Reads the raw `PATH` environment variable.
    fn path_var(&self) -> Option<OsString>;
    /// Executes `program` with `args` and captures stdout/stderr.
    ///
    /// # Errors
    ///
    /// Returns an error if the process could not be spawned.
    fn run(&self, program: &Path, args: &[&str]) -> Result<CommandOutput, String>;
    /// Returns `true` if `path` exists and is a regular file.
    fn is_file(&self, path: &Path) -> bool;
    /// Returns `true` if `path` exists and is a directory.
    fn is_dir(&self, path: &Path) -> bool;
    /// Reads a UTF-8 file into a string.
    ///
    /// # Errors
    ///
    /// Returns an error if reading fails.
    fn read_to_string(&self, path: &Path) -> Result<String, String>;
    /// Returns entry file names inside `path`, or empty if unreadable.
    fn read_dir_names(&self, path: &Path) -> Vec<String>;
    /// Canonicalizes a filesystem path, returning `None` on failure.
    fn canonicalize(&self, path: &Path) -> Option<PathBuf>;
    /// What ends the file name of an executable on this host: `.exe` on Windows, else empty.
    fn exe_suffix(&self) -> &'static str;
}

/// Production [`Probe`] backed by the real operating system.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemProbe;

impl Probe for SystemProbe {
    fn env(&self, key: &str) -> Option<String> {
        env::var(key).ok().filter(|value| !value.is_empty())
    }

    fn path_var(&self) -> Option<OsString> {
        env::var_os("PATH")
    }

    fn run(&self, program: &Path, args: &[&str]) -> Result<CommandOutput, String> {
        let output = Command::new(program)
            .args(args)
            .output()
            .map_err(|err| format!("failed to launch {}: {err}", program.display()))?;
        Ok(CommandOutput {
            success: output.status.success(),
            stdout: String::from_utf8_lossy_owned(output.stdout),
            stderr: String::from_utf8_lossy_owned(output.stderr),
        })
    }

    fn is_file(&self, path: &Path) -> bool {
        fs::metadata(path).is_ok_and(|meta| meta.is_file())
    }

    fn is_dir(&self, path: &Path) -> bool {
        fs::metadata(path).is_ok_and(|meta| meta.is_dir())
    }

    fn read_to_string(&self, path: &Path) -> Result<String, String> {
        fs::read_to_string(path).map_err(|err| format!("failed to read {}: {err}", path.display()))
    }

    fn read_dir_names(&self, path: &Path) -> Vec<String> {
        let Ok(entries) = fs::read_dir(path) else {
            return Vec::new();
        };
        entries
            .flatten()
            .filter_map(|entry| entry.file_name().into_string().ok())
            .collect()
    }

    fn canonicalize(&self, path: &Path) -> Option<PathBuf> {
        // Compilers reject the verbatim paths Windows returns, and toolkits are not symlinked there.
        if cfg!(windows) {
            return None;
        }
        fs::canonicalize(path).ok()
    }

    fn exe_suffix(&self) -> &'static str {
        env::consts::EXE_SUFFIX
    }
}

/// Returns the active Rust host triple via `rustc -vV`.
///
/// # Errors
///
/// Returns an error if `rustc` cannot be invoked or does not report a `host:` line.
pub fn rust_host(probe: &dyn Probe) -> Result<String, String> {
    let rustc = probe.env("RUSTC").unwrap_or_else(|| "rustc".to_owned());
    let output = probe
        .run(Path::new(&rustc), &["-vV"])
        .map_err(|err| format!("unable to run '{rustc} -vV' ({err}); install Rust via rustup"))?;
    if !output.success {
        return Err(format!("'{rustc} -vV' failed: {}", output.stderr.trim()));
    }
    output
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("host: ").map(str::trim))
        .filter(|host| !host.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("'{rustc} -vV' output did not include a host triple"))
}

/// Returns the first line of `rustc --version`.
///
/// # Errors
///
/// Returns an error if `rustc` cannot be run.
pub fn rustc_version(probe: &dyn Probe) -> Result<String, String> {
    let rustc = probe.env("RUSTC").unwrap_or_else(|| "rustc".to_owned());
    let output = probe.run(Path::new(&rustc), &["--version"])?;
    if !output.success {
        return Err(format!("'{rustc} --version' failed"));
    }
    Ok(output.stdout.lines().next().unwrap_or("").trim().to_owned())
}

/// Returns the first line of `cargo --version`.
///
/// # Errors
///
/// Returns an error if `cargo` cannot be run.
pub fn cargo_version(probe: &dyn Probe) -> Result<String, String> {
    let cargo = probe.env("CARGO").unwrap_or_else(|| "cargo".to_owned());
    let output = probe.run(Path::new(&cargo), &["--version"])?;
    if !output.success {
        return Err(format!("'{cargo} --version' failed"));
    }
    Ok(output.stdout.lines().next().unwrap_or("").trim().to_owned())
}

/// Returns `true` when `plan` requires `cargo-zigbuild` and `zig`.
#[must_use]
pub fn needs_zig(plan: &Plan<'_>, host: &str, explicit_target: bool) -> bool {
    if !explicit_target {
        return false;
    }
    !(plan.is_windows() || (plan.backend == BACKEND_METAL && host.ends_with("-apple-darwin")))
}

/// Discovers native host prerequisites and environment overrides for `plan`.
pub fn prepare_native(plan: &Plan<'_>, probe: &dyn Probe) -> NativeReport {
    let mut report = NativeReport::default();
    report
        .env_updates
        .push(("INFER_PACKAGE_BUILD".to_owned(), "1".to_owned()));
    if plan.backend == BACKEND_CUDA {
        let toolkit = discover_cuda_toolkit(plan.arch, probe, &mut report);
        discover_nvcc(toolkit.as_deref(), probe, &mut report);
        discover_cmake(probe, &mut report);
        discover_build_tool(probe, &mut report);
        discover_python(probe, &mut report);
        if plan.is_windows() {
            discover_msvc(probe, &mut report);
        } else {
            discover_cxx_compiler(probe, &mut report);
            // Both serve bindgen, which only the Linux-only cuTile build runs.
            discover_c_headers(probe, &mut report);
            discover_libclang(probe, &mut report);
        }
    } else {
        discover_macos_sdk(probe, &mut report);
    }
    report
}

/// Checks whether `cargo-zigbuild` and `zig` are available for cross/glibc-pinned builds.
pub fn check_zig_toolchain(probe: &dyn Probe) -> Vec<CheckEntry> {
    let mut entries = Vec::new();
    match find_cargo_zigbuild(probe) {
        Some(path) => {
            if let Ok(out) = probe.run(&path, &["--version"])
                && out.success
            {
                let version = out.stdout.lines().next().unwrap_or("").trim();
                entries.push(CheckEntry {
                    severity: CheckSeverity::Ok,
                    component: "cargo-zigbuild",
                    detail: format!("{version} ({})", path.display()),
                    fix: None,
                });
            } else {
                entries.push(CheckEntry {
                    severity: CheckSeverity::Error,
                    component: "cargo-zigbuild",
                    detail: format!("{} failed to execute --version", path.display()),
                    fix: Some(
                        "Run 'make setup-build' to reinstall cargo-zigbuild, or use 'make local-build' for a native build without Zig."
                            .to_owned(),
                    ),
                });
            }
        }
        None => entries.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "cargo-zigbuild",
            detail: "cargo-zigbuild not found on PATH or in CARGO_HOME/bin".to_owned(),
            fix: Some(
                "Run 'make setup-build' for cross/package builds, or use 'make local-build' for a native build without Zig."
                    .to_owned(),
            ),
        }),
    }

    let zig_cmd = probe
        .env("CARGO_ZIGBUILD_ZIG_PATH")
        .map_or_else(|| find_on_path("zig", probe), |p| Some(PathBuf::from(p)));
    match zig_cmd {
        Some(path) => {
            if let Ok(out) = probe.run(&path, &["version"])
                && out.success
            {
                let version = out.stdout.trim();
                entries.push(CheckEntry {
                    severity: CheckSeverity::Ok,
                    component: "zig",
                    detail: format!("zig {version} ({})", path.display()),
                    fix: None,
                });
            } else {
                entries.push(CheckEntry {
                    severity: CheckSeverity::Error,
                    component: "zig",
                    detail: format!("{} failed to run 'version'", path.display()),
                    fix: Some(
                        "Install Zig 0.16.0 or set CARGO_ZIGBUILD_ZIG_PATH; native 'make local-build' does not need Zig."
                            .to_owned(),
                    ),
                });
            }
        }
        None => entries.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "zig",
            detail: "zig not found on PATH or CARGO_ZIGBUILD_ZIG_PATH".to_owned(),
            fix: Some(
                "Install Zig (e.g. 'brew install zig' or 'python3 -m pip install ziglang') or use 'make local-build' without Zig."
                    .to_owned(),
            ),
        }),
    }
    entries
}

/// Checks that `target` is installed in `rustup` when cross-compiling (`target != host`).
pub fn check_rustup_target(target: &str, host: &str, probe: &dyn Probe) -> Option<CheckEntry> {
    if target == host {
        return None;
    }
    let rustup = find_on_path("rustup", probe)?;
    let Ok(out) = probe.run(&rustup, &["target", "list", "--installed"]) else {
        return None;
    };
    if !out.success {
        return None;
    }
    let installed: BTreeSet<&str> = out.stdout.lines().map(str::trim).collect();
    if installed.contains(target) {
        Some(CheckEntry {
            severity: CheckSeverity::Ok,
            component: "rustup-target",
            detail: format!("{target} is installed"),
            fix: None,
        })
    } else {
        Some(CheckEntry {
            severity: CheckSeverity::Error,
            component: "rustup-target",
            detail: format!("Rust target '{target}' is not installed in rustup"),
            fix: Some(format!("rustup target add {target}")),
        })
    }
}

fn discover_cuda_toolkit(
    arch: &str,
    probe: &dyn Probe,
    report: &mut NativeReport,
) -> Option<PathBuf> {
    let explicit = ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"]
        .into_iter()
        .find_map(|var| probe.env(var).map(|val| (var, PathBuf::from(val))));

    if let Some((var, root)) = explicit {
        return validate_explicit_cuda_toolkit(var, root, arch, probe, report);
    }

    let candidates = cuda_toolkit_candidates(probe);
    for candidate in candidates {
        if let Some(header) = find_cuda_header(&candidate, arch, probe) {
            record_cuda_header_status(&candidate, &header, CheckSeverity::Auto, probe, report);
            sync_cuda_toolkit_env(&candidate, probe, report);
            return Some(candidate);
        }
    }

    report.checks.push(CheckEntry {
        severity: CheckSeverity::Error,
        component: "cuda-toolkit",
        detail: "no CUDA Toolkit headers (cuda.h) found in CUDA_HOME, PATH, /usr/local/cuda*, /opt/cuda, or /usr/lib/cuda".to_owned(),
        fix: Some(
            "Install CUDA Toolkit 12.4+ (13.2+ for Blackwell/cuda-tile) headers (e.g. cuda-cudart-dev cuda-crt cuda-driver-dev libcurand-dev cuda-nvcc) or set CUDA_HOME"
                .to_owned(),
        ),
    });
    None
}

fn validate_explicit_cuda_toolkit(
    var: &str,
    root: PathBuf,
    arch: &str,
    probe: &dyn Probe,
    report: &mut NativeReport,
) -> Option<PathBuf> {
    if let Some(header) = find_cuda_header(&root, arch, probe) {
        record_cuda_header_status(&root, &header, CheckSeverity::Ok, probe, report);
        sync_cuda_toolkit_env(&root, probe, report);
        return Some(root);
    }
    report.checks.push(CheckEntry {
        severity: CheckSeverity::Error,
        component: "cuda-toolkit",
        detail: format!("{var}={} does not contain cuda.h", root.display()),
        fix: Some(format!(
            "Point {var} to a valid CUDA Toolkit 12.4+ (13.2+ for Blackwell/cuda-tile) directory (containing include/cuda.h) or unset {var} for auto-discovery"
        )),
    });
    None
}

fn record_cuda_header_status(
    root: &Path,
    header: &Path,
    base_severity: CheckSeverity,
    probe: &dyn Probe,
    report: &mut NativeReport,
) {
    let version = probe
        .read_to_string(header)
        .ok()
        .as_deref()
        .and_then(parse_cuda_version);
    let label = if base_severity == CheckSeverity::Auto {
        format!("auto-discovered {}", root.display())
    } else {
        root.display().to_string()
    };
    match version {
        Some(ver) if ver < MIN_CUDA_VERSION => report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "cuda-toolkit",
            detail: format!(
                "{label} is CUDA {} (< 12.4 minimum)",
                format_cuda_version(ver)
            ),
            fix: Some(
                "Install CUDA Toolkit 12.4+ (13.2+ for Blackwell/cuda-tile) and point CUDA_HOME to it"
                    .to_owned(),
            ),
        }),
        Some(ver) if ver < MIN_TILE_CUDA_VERSION => report.checks.push(CheckEntry {
            severity: base_severity,
            component: "cuda-toolkit",
            detail: format!(
                "{label} (CUDA {}; supports sm_75..sm_90a; CUDA 13.2+ needed only for Blackwell/cuda-tile)",
                format_cuda_version(ver)
            ),
            fix: None,
        }),
        Some(ver) => report.checks.push(CheckEntry {
            severity: base_severity,
            component: "cuda-toolkit",
            detail: format!("{label} (CUDA {})", format_cuda_version(ver)),
            fix: None,
        }),
        None => report.checks.push(CheckEntry {
            severity: base_severity,
            component: "cuda-toolkit",
            detail: format!("{label} (found {})", header.display()),
            fix: None,
        }),
    }
}

fn cuda_toolkit_candidates(probe: &dyn Probe) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(nvcc) = probe.env("CUDA_NVCC")
        && let Some(root) = Path::new(&nvcc).parent().and_then(Path::parent)
    {
        push_unique(&mut candidates, root.to_path_buf());
    }
    if let Some(conda) = probe.env("CONDA_PREFIX") {
        push_unique(&mut candidates, PathBuf::from(conda));
    }
    if let Some(nvcc) = find_on_path("nvcc", probe) {
        if let Some(real) = probe.canonicalize(&nvcc)
            && let Some(root) = real.parent().and_then(Path::parent)
        {
            push_unique(&mut candidates, root.to_path_buf());
        }
        if let Some(root) = nvcc.parent().and_then(Path::parent) {
            push_unique(&mut candidates, root.to_path_buf());
        }
    }
    for path in versioned_cuda_roots(probe) {
        push_unique(&mut candidates, path);
    }
    for root in DEFAULT_CUDA_ROOTS {
        push_unique(&mut candidates, PathBuf::from(root));
    }
    candidates
}

fn sync_cuda_toolkit_env(root: &Path, probe: &dyn Probe, report: &mut NativeReport) {
    let value = root.to_string_lossy();
    for var in ["CUDA_HOME", "CUDA_TOOLKIT_PATH"] {
        if probe.env(var).as_deref() != Some(value.as_ref()) {
            report.env_updates.push((var.to_owned(), value.to_string()));
        }
    }
}

fn find_cuda_header(root: &Path, arch: &str, probe: &dyn Probe) -> Option<PathBuf> {
    if let Some(target_dir) = probe.env("CUDA_TOOLKIT_TARGET_DIR") {
        let candidate = root.join("targets").join(target_dir).join("include/cuda.h");
        return probe.is_file(&candidate).then_some(candidate);
    }
    let primary = root.join("include/cuda.h");
    if probe.is_file(&primary) {
        return Some(primary);
    }
    let arch_dirs: &[&str] = if arch == "aarch64" {
        &["sbsa-linux", "aarch64-linux", "x86_64-linux"]
    } else {
        &["x86_64-linux", "sbsa-linux", "aarch64-linux"]
    };
    arch_dirs
        .iter()
        .map(|dir| root.join("targets").join(dir).join("include/cuda.h"))
        .find(|path| probe.is_file(path))
}

fn discover_nvcc(toolkit: Option<&Path>, probe: &dyn Probe, report: &mut NativeReport) {
    if let Some(explicit) = probe.env("CUDA_NVCC") {
        let path = PathBuf::from(&explicit);
        if probe.is_file(&path) {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "nvcc",
                detail: explicit,
                fix: None,
            });
        } else {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Error,
                component: "nvcc",
                detail: format!("CUDA_NVCC points to missing file {}", path.display()),
                fix: Some("Unset CUDA_NVCC or point it to a valid nvcc executable".to_owned()),
            });
        }
        return;
    }

    let mut candidates = Vec::new();
    if let Some(root) = toolkit {
        push_unique(&mut candidates, root.join("bin/nvcc"));
    }
    if let Some(conda) = probe.env("CONDA_PREFIX") {
        push_unique(&mut candidates, PathBuf::from(conda).join("bin/nvcc"));
    }
    if let Some(path_nvcc) = find_on_path("nvcc", probe) {
        push_unique(&mut candidates, path_nvcc);
    }
    for root in versioned_cuda_roots(probe) {
        push_unique(&mut candidates, root.join("bin/nvcc"));
    }
    for root in DEFAULT_CUDA_ROOTS {
        push_unique(&mut candidates, Path::new(root).join("bin/nvcc"));
    }

    let found = candidates
        .into_iter()
        .map(|path| path.with_file_name(format!("nvcc{}", probe.exe_suffix())))
        .find(|path| probe.is_file(path));
    if let Some(found) = found {
        let on_path = find_on_path("nvcc", probe).as_deref() == Some(found.as_path());
        if !on_path {
            report
                .env_updates
                .push(("CUDA_NVCC".to_owned(), found.to_string_lossy().into_owned()));
        }
        report.checks.push(CheckEntry {
            severity: if on_path {
                CheckSeverity::Ok
            } else {
                CheckSeverity::Auto
            },
            component: "nvcc",
            detail: found.display().to_string(),
            fix: None,
        });
    } else {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "nvcc",
            detail:
                "nvcc compiler not found in CUDA_HOME/bin, PATH, /usr/local/cuda*, or /opt/cuda"
                    .to_owned(),
            fix: Some(
                "Install CUDA Toolkit 12.4+ (13.2+ for Blackwell/cuda-tile) or set CUDA_NVCC"
                    .to_owned(),
            ),
        });
    }
}

fn discover_cmake(probe: &dyn Probe, report: &mut NativeReport) {
    let Some(path) = find_on_path("cmake", probe) else {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "cmake",
            detail: "cmake not found on PATH (required to build CUDA fatbins)".to_owned(),
            fix: Some(
                "Install CMake 3.20+ (e.g. 'apt-get install -y cmake' or 'python3 -m pip install cmake')"
                    .to_owned(),
            ),
        });
        return;
    };

    let version = probe
        .run(&path, &["--version"])
        .ok()
        .filter(|out| out.success)
        .and_then(|out| parse_cmake_version(&out.stdout));
    match version {
        Some((major, minor)) if (major, minor) < MIN_CMAKE_VERSION => {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Error,
                component: "cmake",
                detail: format!(
                    "cmake {major}.{minor} at {} (< {}.{} minimum)",
                    path.display(),
                    MIN_CMAKE_VERSION.0,
                    MIN_CMAKE_VERSION.1
                ),
                fix: Some(
                    "Upgrade CMake to 3.20+ (e.g. 'python3 -m pip install --upgrade cmake' or the Kitware APT repository)"
                        .to_owned(),
                ),
            });
        }
        Some((major, minor)) => report.checks.push(CheckEntry {
            severity: CheckSeverity::Ok,
            component: "cmake",
            detail: format!("cmake {major}.{minor} ({})", path.display()),
            fix: None,
        }),
        None => report.checks.push(CheckEntry {
            severity: CheckSeverity::Ok,
            component: "cmake",
            detail: path.display().to_string(),
            fix: None,
        }),
    }
}

fn parse_cmake_version(stdout: &str) -> Option<(u32, u32)> {
    let first = stdout.lines().next()?.trim();
    let version = first.strip_prefix("cmake version ")?;
    let mut parts = version.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor_raw = parts.next()?;
    let minor_digits: String = minor_raw.chars().take_while(char::is_ascii_digit).collect();
    let minor = minor_digits.parse::<u32>().ok()?;
    Some((major, minor))
}

fn discover_build_tool(probe: &dyn Probe, report: &mut NativeReport) {
    if let Some(path) = find_on_path("ninja", probe) {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Ok,
            component: "build-tool",
            detail: format!("ninja ({})", path.display()),
            fix: None,
        });
    } else if let Some(path) = find_on_path("make", probe) {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Ok,
            component: "build-tool",
            detail: format!(
                "make ({}; Unix Makefiles fallback, install ninja-build for faster builds)",
                path.display()
            ),
            fix: None,
        });
    } else {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "build-tool",
            detail: "neither ninja nor make found on PATH (required to build CUDA fatbins)"
                .to_owned(),
            fix: Some(
                "Install Ninja or Make (e.g. 'apt-get install -y ninja-build' or 'apt-get install -y make')"
                    .to_owned(),
            ),
        });
    }
}

/// `nvcc` on Windows accepts no other host compiler than `cl.exe`, and finds it on `PATH`.
fn discover_msvc(probe: &dyn Probe, report: &mut NativeReport) {
    report.checks.push(find_on_path("cl", probe).map_or_else(
        || CheckEntry {
            severity: CheckSeverity::Error,
            component: "cxx-compiler",
            detail: "cl.exe not found on PATH (required by nvcc)".to_owned(),
            fix: Some(
                "Install Visual Studio 2022 with the C++ workload and run from its 'x64 Native Tools Command Prompt'"
                    .to_owned(),
            ),
        },
        |path| CheckEntry {
            severity: CheckSeverity::Ok,
            component: "cxx-compiler",
            detail: path.display().to_string(),
            fix: None,
        },
    ));
}

fn discover_cxx_compiler(probe: &dyn Probe, report: &mut NativeReport) {
    for var in ["CUDAHOSTCXX", "CXX"] {
        if let Some(explicit) = probe.env(var) {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "cxx-compiler",
                detail: format!("{explicit} (from {var})"),
                fix: None,
            });
            return;
        }
    }
    for name in ["g++", "g++-13", "g++-12", "g++-11", "clang++", "c++"] {
        if let Some(path) = find_on_path(name, probe) {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "cxx-compiler",
                detail: path.display().to_string(),
                fix: None,
            });
            return;
        }
    }
    report.checks.push(CheckEntry {
        severity: CheckSeverity::Error,
        component: "cxx-compiler",
        detail: "no host C++ compiler (g++ or clang++) found on PATH (required by nvcc)".to_owned(),
        fix: Some(
            "Install a C++ compiler (e.g. 'apt-get install -y g++') or set CUDAHOSTCXX".to_owned(),
        ),
    });
}

fn discover_python(probe: &dyn Probe, report: &mut NativeReport) {
    // On Windows `python3` is usually the Store's placeholder, which only opens the Store.
    let names = if probe.exe_suffix().is_empty() {
        ["python3", "python"]
    } else {
        ["python", "python3"]
    };
    if let Some(path) = names.iter().find_map(|name| find_on_path(name, probe)) {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Ok,
            component: "python3",
            detail: path.display().to_string(),
            fix: None,
        });
    } else {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "python3",
            detail: "python3 not found on PATH (required to run tools/cuda/nvcc_compile.py)"
                .to_owned(),
            fix: Some("Install Python 3 (e.g. 'apt-get install -y python3')".to_owned()),
        });
    }
}

fn discover_c_headers(probe: &dyn Probe, report: &mut NativeReport) {
    let mut compilers = Vec::new();
    if let Some(cc) = probe.env("CC") {
        compilers.push(cc);
    }
    for name in ["gcc", "cc", "clang"] {
        if !compilers.iter().any(|existing| existing == name) {
            compilers.push(name.to_owned());
        }
    }

    let mut working_compiler = None;
    for compiler in &compilers {
        let Some(include_dir) = probe_compiler_include_dir(compiler, probe) else {
            continue;
        };
        if !include_dir.is_empty() {
            apply_bindgen_include(&include_dir, compiler, probe, report);
            return;
        }
        if working_compiler.is_none() {
            working_compiler = Some(compiler.as_str());
        }
    }

    if let Some(compiler) = working_compiler {
        let existing = probe.env("BINDGEN_EXTRA_CLANG_ARGS").unwrap_or_default();
        if existing.contains("-isystem") || existing.contains("-I") {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "c-headers",
                detail: format!("using BINDGEN_EXTRA_CLANG_ARGS ({existing})"),
                fix: None,
            });
        } else {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Warn,
                component: "c-headers",
                detail: format!(
                    "C compiler '{compiler}' found, but stddef.h include directory could not be auto-detected"
                ),
                fix: Some(
                    "If bindgen fails on stddef.h, set BINDGEN_EXTRA_CLANG_ARGS=\"-isystem /path/to/include\""
                        .to_owned(),
                ),
            });
        }
    } else {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "c-headers",
            detail: "no working C compiler (gcc, cc, or clang) found on PATH".to_owned(),
            fix: Some("Install a C compiler toolchain (e.g. build-essential or clang)".to_owned()),
        });
    }
}

fn probe_compiler_include_dir(compiler: &str, probe: &dyn Probe) -> Option<String> {
    let mut succeeded = false;
    for flag in ["-print-file-name=include", "-print-resource-dir"] {
        let Ok(out) = probe.run(Path::new(compiler), &[flag]) else {
            continue;
        };
        if !out.success {
            continue;
        }
        succeeded = true;
        let trimmed = out.stdout.trim();
        if trimmed.is_empty() {
            continue;
        }
        let dir = if flag == "-print-resource-dir" {
            Path::new(trimmed).join("include")
        } else {
            PathBuf::from(trimmed)
        };
        if probe.is_file(&dir.join("stddef.h")) {
            return Some(dir.to_string_lossy().into_owned());
        }
    }
    succeeded.then(String::new)
}

fn apply_bindgen_include(
    include_dir: &str,
    compiler: &str,
    probe: &dyn Probe,
    report: &mut NativeReport,
) {
    let existing = probe.env("BINDGEN_EXTRA_CLANG_ARGS").unwrap_or_default();
    if existing.contains(include_dir) {
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Ok,
            component: "c-headers",
            detail: format!("{include_dir} (already in BINDGEN_EXTRA_CLANG_ARGS)"),
            fix: None,
        });
        return;
    }
    let updated = if existing.is_empty() {
        format!("-isystem {include_dir}")
    } else {
        format!("{existing} -isystem {include_dir}")
    };
    report
        .env_updates
        .push(("BINDGEN_EXTRA_CLANG_ARGS".to_owned(), updated));
    report.checks.push(CheckEntry {
        severity: CheckSeverity::Auto,
        component: "c-headers",
        detail: format!("added -isystem {include_dir} via {compiler} for bindgen"),
        fix: None,
    });
}

fn discover_libclang(probe: &dyn Probe, report: &mut NativeReport) {
    if let Some(explicit) = probe.env("LIBCLANG_PATH") {
        let path = PathBuf::from(&explicit);
        let valid = probe.is_file(&path) || (probe.is_dir(&path) && dir_has_libclang(&path, probe));
        if valid {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "libclang",
                detail: explicit,
                fix: None,
            });
        } else {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Error,
                component: "libclang",
                detail: format!("LIBCLANG_PATH={} does not contain libclang", path.display()),
                fix: Some(
                    "Install libclang-dev or unset LIBCLANG_PATH for auto-discovery".to_owned(),
                ),
            });
        }
        return;
    }

    if let Some(llvm_dir) = find_llvm_libclang_dir(probe) {
        let display = llvm_dir.display().to_string();
        report
            .env_updates
            .push(("LIBCLANG_PATH".to_owned(), display.clone()));
        report.checks.push(CheckEntry {
            severity: CheckSeverity::Auto,
            component: "libclang",
            detail: display,
            fix: None,
        });
        return;
    }

    for dir in DEFAULT_LLVM_LIB_DIRS {
        let path = Path::new(dir);
        if probe.is_dir(path) && dir_has_libclang(path, probe) {
            report.checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "libclang",
                detail: (*dir).to_owned(),
                fix: None,
            });
            return;
        }
    }

    report.checks.push(CheckEntry {
        severity: CheckSeverity::Warn,
        component: "libclang",
        detail: "libclang.so not found in standard directories (only required for optional --features cuda-tile)"
            .to_owned(),
        fix: Some(
            "Install libclang-dev (Debian/Ubuntu) or clang-libs, or set LIBCLANG_PATH".to_owned(),
        ),
    });
}

fn find_llvm_libclang_dir(probe: &dyn Probe) -> Option<PathBuf> {
    if let Some(llvm_config) = find_on_path("llvm-config", probe)
        && let Ok(out) = probe.run(&llvm_config, &["--libdir"])
        && out.success
    {
        let dir = PathBuf::from(out.stdout.trim());
        if dir_has_libclang(&dir, probe) {
            return Some(dir);
        }
    }
    for major in (MIN_LLVM_MAJOR..=MAX_LLVM_MAJOR).rev() {
        let dir = PathBuf::from(format!("/usr/lib/llvm-{major}/lib"));
        if probe.is_dir(&dir) && dir_has_libclang(&dir, probe) {
            return Some(dir);
        }
    }
    None
}

fn dir_has_libclang(dir: &Path, probe: &dyn Probe) -> bool {
    probe
        .read_dir_names(dir)
        .into_iter()
        .any(|name| name.starts_with("libclang") && name.contains(".so"))
}

fn discover_macos_sdk(probe: &dyn Probe, report: &mut NativeReport) {
    if let Some(sdk_root) = probe.env("SDKROOT") {
        match Plan::validate_macos_sdk_with(Path::new(&sdk_root), |path| probe.is_dir(path)) {
            Ok(()) => report.checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "macos-sdk",
                detail: sdk_root,
                fix: None,
            }),
            Err(err) => report.checks.push(CheckEntry {
                severity: CheckSeverity::Error,
                component: "macos-sdk",
                detail: format!("SDKROOT={sdk_root}: {err}"),
                fix: Some("Run 'xcode-select --install' or unset SDKROOT".to_owned()),
            }),
        }
        return;
    }

    match probe.run(Path::new("xcrun"), &["--sdk", "macosx", "--show-sdk-path"]) {
        Ok(out) if out.success && !out.stdout.trim().is_empty() => {
            let sdk = out.stdout.trim();
            match Plan::validate_macos_sdk_with(Path::new(sdk), |path| probe.is_dir(path)) {
                Ok(()) => report.checks.push(CheckEntry {
                    severity: CheckSeverity::Ok,
                    component: "macos-sdk",
                    detail: sdk.to_owned(),
                    fix: None,
                }),
                Err(err) => report.checks.push(CheckEntry {
                    severity: CheckSeverity::Error,
                    component: "macos-sdk",
                    detail: format!("xcrun returned incomplete SDK at {sdk}: {err}"),
                    fix: Some("Run 'xcode-select --install' or install Xcode".to_owned()),
                }),
            }
        }
        Ok(out) => report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "macos-sdk",
            detail: format!(
                "xcrun --sdk macosx --show-sdk-path failed: {}",
                out.stderr.trim()
            ),
            fix: Some(
                "Run 'xcode-select --install' to install Apple Command Line Tools".to_owned(),
            ),
        }),
        Err(err) => report.checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "macos-sdk",
            detail: format!("cannot run xcrun ({err})"),
            fix: Some("Install Xcode Command Line Tools via 'xcode-select --install'".to_owned()),
        }),
    }
}

fn find_cargo_zigbuild(probe: &dyn Probe) -> Option<PathBuf> {
    if let Some(found) = find_on_path("cargo-zigbuild", probe) {
        return Some(found);
    }
    let cargo_bin = probe
        .env("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            probe
                .env("HOME")
                .map(|home| PathBuf::from(home).join(".cargo"))
        })
        .map(|base| base.join("bin/cargo-zigbuild"));
    cargo_bin.filter(|path| probe.is_file(path))
}

fn find_on_path(binary: &str, probe: &dyn Probe) -> Option<PathBuf> {
    let path_var = probe.path_var()?;
    let file = format!("{binary}{}", probe.exe_suffix());
    env::split_paths(&path_var)
        .map(|dir| dir.join(&file))
        .find(|candidate| probe.is_file(candidate))
}

fn versioned_cuda_roots(probe: &dyn Probe) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for name in probe.read_dir_names(Path::new("/usr/local")) {
        if let Some(version) = parse_cuda_dir_version(&name) {
            found.push((version, PathBuf::from("/usr/local").join(name)));
        }
    }
    found.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1)));
    found.into_iter().map(|(_, path)| path).collect()
}

fn parse_cuda_dir_version(name: &str) -> Option<(u32, u32)> {
    let suffix = name.strip_prefix("cuda-")?;
    let (major, minor) = suffix.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn parse_cuda_version(header: &str) -> Option<u32> {
    header.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next(), parts.next()) {
            (Some("#define"), Some("CUDA_VERSION"), Some(ver)) => ver.parse::<u32>().ok(),
            _ => None,
        }
    })
}

fn format_cuda_version(version: u32) -> String {
    format!(
        "{}.{}",
        version / CUDA_VERSION_MAJOR_DIVISOR,
        (version % CUDA_VERSION_MAJOR_DIVISOR) / CUDA_VERSION_MINOR_DIVISOR
    )
}

fn push_unique(paths: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !paths.contains(&candidate) {
        paths.push(candidate);
    }
}

#[cfg(test)]
mod tests;
