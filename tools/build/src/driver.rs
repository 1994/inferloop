//! High-level build driver for `local-build`, `build`, `check-env`, and `plan`.

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;
use std::process::Command;

use crate::host::{
    CheckEntry, CheckSeverity, NativeReport, Probe, SystemProbe, cargo_version,
    check_rustup_target, check_zig_toolchain, needs_zig, prepare_native, rust_host, rustc_version,
};
use crate::plan::{BACKEND_CUDA, BACKEND_METAL, Plan};

const DEFAULT_PACKAGE: &str = "infer-cli";
const MIN_CUDA_SM: u32 = 75;
const MAX_CUDA_SM: u32 = 999;
const LOGGED_INHERITED_ENV_VARS: &[&str] = &[
    "CUDA_HOME",
    "CUDA_TOOLKIT_PATH",
    "CUDA_PATH",
    "CUDA_NVCC",
    "CUDA_TOOLKIT_TARGET_DIR",
    "CUDAHOSTCXX",
    "INFER_CUDA_HOST_COMPILER",
    "INFER_CUDA_BUILD_PRESET",
    "INFER_CUDA_ARCH",
    "INFER_NVCC_LAUNCHER",
    "CONDA_PREFIX",
    "BINDGEN_EXTRA_CLANG_ARGS",
    "LIBCLANG_PATH",
    "RUSTFLAGS",
    "CARGO_TARGET_DIR",
    "CARGO_BUILD_JOBS",
    "SDKROOT",
    "CARGO_ZIGBUILD_ZIG_PATH",
];

/// Target GPU architecture selection for CUDA fatbin builds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CudaArch {
    /// Multi-architecture release fatbins (default).
    #[default]
    All,
    /// Single native architecture detected via `nvidia-smi` (`dev` preset).
    Native,
    /// Explicit single SM architecture (normalized as `sm_XX` or `sm_XXa`).
    Sm(String),
}

impl CudaArch {
    /// Parses `all`, `native`, or a compute architecture such as `sm_90a`, `90`, or `9.0`.
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` is not a supported architecture selector.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        match trimmed {
            "" | "all" => return Ok(Self::All),
            "native" => return Ok(Self::Native),
            _ => {}
        }
        let body = trimmed.trim_prefix("sm_");
        let compact = body.replace('.', "");
        let (digits, suffix) = compact
            .strip_suffix('a')
            .map_or((compact.as_str(), ""), |stem| (stem, "a"));
        let sm = digits.parse::<u32>().map_err(|_| {
            format!(
                "invalid --cuda-arch '{raw}'; expected 'all', 'native', or an SM such as 'sm_90a', '90', or '9.0'"
            )
        })?;
        if !(MIN_CUDA_SM..=MAX_CUDA_SM).contains(&sm) || digits.is_empty() {
            return Err(format!(
                "invalid --cuda-arch '{raw}'; SM number must be between {MIN_CUDA_SM} and {MAX_CUDA_SM}"
            ));
        }
        Ok(Self::Sm(format!("sm_{sm}{suffix}")))
    }

    /// Short display label used in build summaries.
    #[must_use]
    pub const fn label(&self) -> &str {
        match self {
            Self::All => "all",
            Self::Native => "native",
            Self::Sm(sm) => sm.as_str(),
        }
    }

    fn apply_env(
        &self,
        plan: &Plan<'_>,
        env_updates: &mut Vec<(String, String)>,
    ) -> Result<(), String> {
        if matches!(self, Self::All) {
            return Ok(());
        }
        if plan.backend != BACKEND_CUDA {
            return Err("--cuda-arch is only supported for CUDA builds".to_owned());
        }
        upsert_env(env_updates, "INFER_CUDA_BUILD_PRESET", "dev");
        match self {
            Self::Native => upsert_env(env_updates, "INFER_CUDA_ARCH", ""),
            Self::Sm(sm) => upsert_env(env_updates, "INFER_CUDA_ARCH", sm),
            Self::All => {}
        }
        Ok(())
    }
}

fn upsert_env(env_updates: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some((_, existing)) = env_updates.iter_mut().find(|(k, _)| k == key) {
        value.clone_into(existing);
    } else {
        env_updates.push((key.to_owned(), value.to_owned()));
    }
}

/// Cargo build profile selected by the caller.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum BuildProfile {
    /// `--release` profile (default for `local-build` and `build`).
    #[default]
    Release,
    /// Default Cargo `dev` profile (no `--release` flag).
    Dev,
    /// Custom Cargo profile passed via `--profile <name>`.
    Custom(String),
}

impl BuildProfile {
    /// Parses a profile name (`release`, `dev`, or a custom Cargo profile).
    ///
    /// # Errors
    ///
    /// Returns an error if `name` is empty.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "" => Err("profile name must not be empty".to_owned()),
            "release" => Ok(Self::Release),
            "dev" => Ok(Self::Dev),
            other => Ok(Self::Custom(other.to_owned())),
        }
    }

    fn push_cargo_args(&self, args: &mut Vec<String>) {
        match self {
            Self::Release => args.push("--release".to_owned()),
            Self::Dev => {}
            Self::Custom(name) => {
                args.push("--profile".to_owned());
                args.push(name.clone());
            }
        }
    }

    fn target_subdir(&self) -> String {
        match self {
            Self::Release => "release".to_owned(),
            Self::Dev => "debug".to_owned(),
            Self::Custom(name) => name.clone(),
        }
    }

    fn label(&self) -> String {
        match self {
            Self::Release => "release".to_owned(),
            Self::Dev => "dev".to_owned(),
            Self::Custom(name) => name.clone(),
        }
    }
}

/// Options for `infer-build local-build`.
#[derive(Debug, Clone, Default)]
pub struct LocalBuildOptions {
    /// Cargo profile (`release` by default).
    pub profile: BuildProfile,
    /// Optional `-j` parallelism override.
    pub jobs: Option<usize>,
    /// CUDA fatbin architecture selection (`all` by default).
    pub cuda_arch: CudaArch,
    /// Optional Cargo package name (`infer-cli` by default).
    pub package: Option<String>,
    /// Optional Cargo example binary name to compile.
    pub example: Option<String>,
    /// Print resolved environment and Cargo command without executing Cargo.
    pub dry_run: bool,
    /// Additional flags forwarded to `cargo build`.
    pub extra_args: Vec<String>,
}

/// Options for `infer-build build`.
#[derive(Debug, Clone)]
pub struct TargetBuildOptions {
    /// Platform selector (`auto`, `linux-cuda`, `windows-cuda`, or `macos-metal`).
    pub platform: String,
    /// Optional target triple (with optional `.glibc` baseline).
    pub target: String,
    /// Cargo profile (`release` by default).
    pub profile: BuildProfile,
    /// Optional `-j` parallelism override.
    pub jobs: Option<usize>,
    /// CUDA fatbin architecture selection (`all` by default).
    pub cuda_arch: CudaArch,
    /// Optional Cargo package name (`infer-cli` by default).
    pub package: Option<String>,
    /// Optional Cargo example binary name to compile.
    pub example: Option<String>,
    /// Print resolved environment and Cargo command without executing Cargo.
    pub dry_run: bool,
    /// Additional flags forwarded to Cargo.
    pub extra_args: Vec<String>,
}

impl Default for TargetBuildOptions {
    fn default() -> Self {
        Self {
            platform: "auto".to_owned(),
            target: String::new(),
            profile: BuildProfile::Release,
            jobs: None,
            cuda_arch: CudaArch::All,
            package: None,
            example: None,
            dry_run: false,
            extra_args: Vec::new(),
        }
    }
}

/// Options for `infer-build check-env` and `infer-build plan`.
#[derive(Debug, Clone)]
pub struct TargetQueryOptions {
    /// Platform selector (`auto`, `linux-cuda`, `windows-cuda`, or `macos-metal`).
    pub platform: String,
    /// Optional target triple (with optional `.glibc` baseline).
    pub target: String,
}

impl Default for TargetQueryOptions {
    fn default() -> Self {
        Self {
            platform: "auto".to_owned(),
            target: String::new(),
        }
    }
}

/// Fully resolved Cargo command, environment overrides, and expected binary path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CargoInvocation {
    /// Cargo executable path or name.
    pub program: String,
    /// Arguments passed to Cargo.
    pub args: Vec<String>,
    /// Environment variables to inject.
    pub env: Vec<(String, String)>,
    /// Expected location of the compiled `infer` binary.
    pub binary_path: PathBuf,
    /// One-line human summary of target, backend, features, and linker mode.
    pub summary: String,
}

/// Builds the Cargo invocation and host checks for `local-build`.
///
/// # Errors
///
/// Returns an error if the host target is unsupported or required native prerequisites are missing.
pub fn prepare_local_invocation(
    options: &LocalBuildOptions,
    host: &str,
    probe: &dyn Probe,
) -> Result<(CargoInvocation, Vec<CheckEntry>), String> {
    let plan = Plan::new(host, "auto")?;
    let mut report = prepare_native(&plan, probe);
    if report.has_errors() {
        return Err(format!(
            "native build preflight failed for {host}:\n{}",
            report.format_errors()
        ));
    }
    options
        .cuda_arch
        .apply_env(&plan, &mut report.env_updates)?;
    let package = options.package.as_deref().unwrap_or(DEFAULT_PACKAGE);
    let example = options.example.as_deref();
    let cargo = probe.env("CARGO").unwrap_or_else(|| "cargo".to_owned());
    let mut args = base_cargo_args(
        "build",
        None,
        package,
        example,
        &plan,
        &options.profile,
        options.jobs,
    );
    args.extend(options.extra_args.iter().cloned());
    let binary_path = expected_binary_path(None, example, &options.profile, probe);
    let mut summary = format!(
        "target={} backend={} features={} profile={} linker=native",
        plan.target,
        plan.backend,
        format_features(&plan),
        options.profile.label()
    );
    if plan.backend == BACKEND_CUDA && options.cuda_arch != CudaArch::All {
        summary.push_str(" cuda_arch=");
        summary.push_str(options.cuda_arch.label());
    }
    Ok((
        CargoInvocation {
            program: cargo,
            args,
            env: report.env_updates,
            binary_path,
            summary,
        },
        report.checks,
    ))
}

/// Builds the Cargo invocation and preflight checks for `build`.
///
/// # Errors
///
/// Returns an error if target resolution or toolchain/SDK preflight fails.
pub fn prepare_target_invocation(
    options: &TargetBuildOptions,
    host: &str,
    probe: &dyn Probe,
) -> Result<(CargoInvocation, Vec<CheckEntry>), String> {
    if options.target.is_empty() && options.platform == "auto" {
        let local = LocalBuildOptions {
            profile: options.profile.clone(),
            jobs: options.jobs,
            cuda_arch: options.cuda_arch.clone(),
            package: options.package.clone(),
            example: options.example.clone(),
            dry_run: options.dry_run,
            extra_args: options.extra_args.clone(),
        };
        return prepare_local_invocation(&local, host, probe);
    }

    let requested = if options.target.is_empty() {
        host
    } else {
        options.target.as_str()
    };
    let plan = Plan::new(requested, &options.platform)?;
    let use_zig = needs_zig(&plan, host, !options.target.is_empty());
    let mut prep = collect_target_checks(&plan, host, use_zig, probe)?;
    options.cuda_arch.apply_env(&plan, &mut prep.env_updates)?;

    let package = options.package.as_deref().unwrap_or(DEFAULT_PACKAGE);
    let example = options.example.as_deref();
    let cargo = probe.env("CARGO").unwrap_or_else(|| "cargo".to_owned());
    let subcommand = if use_zig { "zigbuild" } else { "build" };
    let cargo_target = if use_zig {
        plan.zig_target.as_str()
    } else {
        plan.target
    };
    let mut args = base_cargo_args(
        subcommand,
        Some(cargo_target),
        package,
        example,
        &plan,
        &options.profile,
        options.jobs,
    );
    args.extend(options.extra_args.iter().cloned());
    let binary_path = expected_binary_path(Some(plan.target), example, &options.profile, probe);
    let linker = if use_zig { "zigbuild" } else { "native" };
    let mut summary = format!(
        "target={} backend={} features={} profile={} linker={linker}",
        cargo_target,
        plan.backend,
        format_features(&plan),
        options.profile.label()
    );
    if plan.backend == BACKEND_CUDA && options.cuda_arch != CudaArch::All {
        summary.push_str(" cuda_arch=");
        summary.push_str(options.cuda_arch.label());
    }
    Ok((
        CargoInvocation {
            program: cargo,
            args,
            env: prep.env_updates,
            binary_path,
            summary,
        },
        prep.checks,
    ))
}

struct TargetPrep {
    env_updates: Vec<(String, String)>,
    checks: Vec<CheckEntry>,
}

fn collect_target_checks(
    plan: &Plan<'_>,
    host: &str,
    use_zig: bool,
    probe: &dyn Probe,
) -> Result<TargetPrep, String> {
    let mut env_updates = vec![
        ("INFER_PACKAGE_BUILD".to_owned(), "1".to_owned()),
        ("INFER_PACKAGE_TARGET".to_owned(), plan.zig_target.clone()),
    ];
    let mut checks = Vec::new();
    let needs_native_probe = plan.target == host
        || (plan.backend == BACKEND_METAL && host.ends_with("-apple-darwin"))
        || (plan.backend == BACKEND_CUDA && !plan.is_windows() && host.contains("-linux-"));
    if needs_native_probe {
        let native = prepare_native(plan, probe);
        for (key, value) in native.env_updates {
            if !env_updates.iter().any(|(existing, _)| existing == &key) {
                env_updates.push((key, value));
            }
        }
        checks.extend(native.checks);
    } else {
        plan.preflight(host)?;
    }

    if let Some(entry) = check_rustup_target(plan.target, host, probe) {
        checks.push(entry);
    }
    if use_zig {
        checks.extend(check_zig_toolchain(probe));
    }

    let report = NativeReport {
        env_updates: Vec::new(),
        checks: checks.clone(),
    };
    if report.has_errors() {
        return Err(format!(
            "build preflight failed for {}:\n{}",
            plan.zig_target,
            report.format_errors()
        ));
    }
    Ok(TargetPrep {
        env_updates,
        checks,
    })
}

/// Runs `local-build` on the live system.
///
/// # Errors
///
/// Returns an error if host preflight or Cargo compilation fails.
pub fn run_local_build(options: &LocalBuildOptions) -> Result<(), String> {
    let probe = SystemProbe;
    let host = rust_host(&probe)?;
    let (invocation, checks) = prepare_local_invocation(options, &host, &probe)?;
    execute_build(&invocation, &checks, options.dry_run, &probe)
}

/// Runs `build` on the live system.
///
/// # Errors
///
/// Returns an error if target resolution, preflight, or Cargo compilation fails.
pub fn run_target_build(options: &TargetBuildOptions) -> Result<(), String> {
    let probe = SystemProbe;
    let host = rust_host(&probe)?;
    let (invocation, checks) = prepare_target_invocation(options, &host, &probe)?;
    execute_build(&invocation, &checks, options.dry_run, &probe)
}

/// Runs `check-env` and prints a structured host toolchain diagnostic report.
///
/// # Errors
///
/// Returns an error if any required prerequisite for the selected target is missing or invalid.
pub fn run_check_env(options: &TargetQueryOptions) -> Result<(), String> {
    let probe = SystemProbe;
    let host = rust_host(&probe)?;
    let rustc = rustc_version(&probe)?;
    let cargo = cargo_version(&probe)?;
    let requested = if options.target.is_empty() {
        host.as_str()
    } else {
        options.target.as_str()
    };
    let plan = Plan::new(requested, &options.platform)?;
    let use_zig = needs_zig(&plan, &host, !options.target.is_empty());

    println!("infer-build environment check");
    println!("  host:     {host}");
    println!("  rustc:    {rustc}");
    println!("  cargo:    {cargo}");
    println!(
        "  plan:     target={} backend={} features={}",
        plan.zig_target,
        plan.backend,
        format_features(&plan)
    );
    println!();

    let mut checks = gather_env_checks(&plan, &host, use_zig, &probe);
    if !use_zig {
        for entry in check_zig_toolchain(&probe) {
            checks.push(downgrade_optional_zig(entry));
        }
    }

    for entry in &checks {
        print_check_entry(entry);
    }

    let report = NativeReport {
        env_updates: Vec::new(),
        checks,
    };
    if report.has_errors() {
        return Err(
            "environment check failed; resolve the [FAIL] items above and retry".to_owned(),
        );
    }
    println!("\nEnvironment OK for {} ({})", plan.target, plan.backend);
    Ok(())
}

/// Prints the schema-2 JSON plan for the requested or host target.
///
/// # Errors
///
/// Returns an error if `rustc` host detection or target plan validation fails.
pub fn run_plan(options: &TargetQueryOptions) -> Result<(), String> {
    let probe = SystemProbe;
    let host = rust_host(&probe)?;
    let requested = if options.target.is_empty() {
        host.as_str()
    } else {
        options.target.as_str()
    };
    let plan = Plan::new(requested, &options.platform)?;
    println!("{}", plan.json());
    Ok(())
}

fn gather_env_checks(
    plan: &Plan<'_>,
    host: &str,
    use_zig: bool,
    probe: &dyn Probe,
) -> Vec<CheckEntry> {
    let mut checks = Vec::new();
    let probe_native = plan.target == host
        || (plan.backend == BACKEND_METAL && host.ends_with("-apple-darwin"))
        || (plan.backend == BACKEND_CUDA && !plan.is_windows() && host.contains("-linux-"));
    if probe_native {
        checks.extend(prepare_native(plan, probe).checks);
    } else if plan.is_windows() {
        checks.push(CheckEntry {
            severity: CheckSeverity::Error,
            component: "windows-host",
            detail: plan.preflight(host).err().unwrap_or_default(),
            fix: Some("Run this on Windows with Visual Studio 2022 and a CUDA Toolkit".to_owned()),
        });
    } else if plan.backend == BACKEND_METAL {
        match plan.preflight(host) {
            Ok(()) => checks.push(CheckEntry {
                severity: CheckSeverity::Ok,
                component: "macos-sdk",
                detail: probe
                    .env("SDKROOT")
                    .unwrap_or_else(|| "configured".to_owned()),
                fix: None,
            }),
            Err(err) => checks.push(CheckEntry {
                severity: CheckSeverity::Error,
                component: "macos-sdk",
                detail: err,
                fix: Some("Set SDKROOT=/path/to/MacOSX.sdk for cross-building Metal".to_owned()),
            }),
        }
    } else if plan.backend == BACKEND_CUDA {
        checks.push(CheckEntry {
            severity: CheckSeverity::Info,
            component: "cuda-cross",
            detail: "cross-building Linux CUDA; ensure CUDA headers match target arch (CUDA_TOOLKIT_TARGET_DIR)"
                .to_owned(),
            fix: None,
        });
    }

    if let Some(entry) = check_rustup_target(plan.target, host, probe) {
        checks.push(entry);
    }
    if use_zig {
        checks.extend(check_zig_toolchain(probe));
    }
    checks
}

fn downgrade_optional_zig(entry: CheckEntry) -> CheckEntry {
    if entry.severity == CheckSeverity::Error {
        CheckEntry {
            severity: CheckSeverity::Info,
            component: entry.component,
            detail: format!(
                "{} (optional; not required for native 'make local-build')",
                entry.detail
            ),
            fix: None,
        }
    } else {
        entry
    }
}

pub(crate) fn effective_build_env(
    injected: &[(String, String)],
    probe: &dyn Probe,
) -> Vec<(String, String)> {
    let mut merged = BTreeMap::new();
    for key in LOGGED_INHERITED_ENV_VARS {
        if let Some(value) = probe.env(key) {
            merged.insert((*key).to_owned(), value);
        }
    }
    for (key, value) in injected {
        merged.insert(key.clone(), value.clone());
    }
    merged.into_iter().collect()
}

fn execute_build(
    invocation: &CargoInvocation,
    checks: &[CheckEntry],
    dry_run: bool,
    probe: &dyn Probe,
) -> Result<(), String> {
    println!("infer-build: {}", invocation.summary);
    for entry in checks {
        print_check_entry(entry);
    }
    let env_label = if dry_run { "dry-run env:" } else { "env:" };
    println!("{env_label}");
    for (key, value) in effective_build_env(&invocation.env, probe) {
        println!("  {key}={value}");
    }
    if dry_run {
        println!(
            "dry-run cmd: {} {}",
            invocation.program,
            invocation.args.join(" ")
        );
        println!("dry-run bin: {}", invocation.binary_path.display());
        return Ok(());
    }

    println!("+ {} {}", invocation.program, invocation.args.join(" "));
    let mut cmd = Command::new(&invocation.program);
    cmd.args(&invocation.args);
    for (key, value) in &invocation.env {
        cmd.env(key, value);
    }
    let status = cmd
        .status()
        .map_err(|err| format!("failed to launch {}: {err}", invocation.program))?;
    if !status.success() {
        return Err(format!(
            "{} exited with {status}; run 'make check-env' to inspect host prerequisites",
            invocation.program
        ));
    }
    println!("Built binary: {}", invocation.binary_path.display());
    Ok(())
}

fn base_cargo_args(
    subcommand: &str,
    target: Option<&str>,
    package: &str,
    example: Option<&str>,
    plan: &Plan<'_>,
    profile: &BuildProfile,
    jobs: Option<usize>,
) -> Vec<String> {
    let mut args = vec![subcommand.to_owned(), "--locked".to_owned()];
    if let Some(triple) = target {
        args.push("--target".to_owned());
        args.push(triple.to_owned());
    }
    args.extend([
        "-p".to_owned(),
        package.to_owned(),
        "--no-default-features".to_owned(),
    ]);
    if let Some(example_name) = example {
        args.push("--example".to_owned());
        args.push(example_name.to_owned());
    }
    let features = plan.features();
    if !features.is_empty() {
        args.push("--features".to_owned());
        args.push(features.join(","));
    }
    profile.push_cargo_args(&mut args);
    if let Some(count) = jobs {
        args.push("--jobs".to_owned());
        args.push(count.to_string());
    }
    args
}

fn expected_binary_path(
    target: Option<&str>,
    example: Option<&str>,
    profile: &BuildProfile,
    probe: &dyn Probe,
) -> PathBuf {
    let base = probe
        .env("CARGO_TARGET_DIR")
        .map_or_else(|| PathBuf::from("target"), PathBuf::from);
    let mut path = base;
    if let Some(triple) = target {
        path.push(triple);
    }
    path.push(profile.target_subdir());
    if let Some(example_name) = example {
        path.push("examples");
        let file = if env::consts::OS == "windows" {
            format!("{example_name}.exe")
        } else {
            example_name.to_owned()
        };
        path.push(file);
        return path;
    }
    path.push(if env::consts::OS == "windows" {
        "infer.exe"
    } else {
        "infer"
    });
    path
}

fn format_features(plan: &Plan<'_>) -> String {
    let features = plan.features();
    if features.is_empty() {
        "none".to_owned()
    } else {
        features.join(",")
    }
}

fn print_check_entry(entry: &CheckEntry) {
    println!(
        "  [{:>4}] {:<14} {}",
        entry.severity.tag(),
        entry.component,
        entry.detail
    );
    if let Some(fix) = &entry.fix {
        println!("         fix: {fix}");
    }
}

#[cfg(test)]
mod tests;
