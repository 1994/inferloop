//! Zero-dependency CLI argument parser and dispatcher for `infer-build`.

use crate::driver::{
    BuildProfile, CudaArch, LocalBuildOptions, TargetBuildOptions, TargetQueryOptions,
    run_check_env, run_local_build, run_plan, run_target_build,
};

const HELP_TEXT: &str = "\
infer-build: native and cross-platform build driver for infer-cli

USAGE:
  infer-build local-build [--profile <release|dev|NAME>] [--jobs <N>] [--cuda-arch <all|native|sm_XX[a]>] [--package <PKG>] [--example <NAME>] [--dry-run] [-- <cargo-args>...]
  infer-build build [--platform <auto|linux-cuda|windows-cuda|macos-metal>] [--target <TRIPLE[.GLIBC]>] [--profile <NAME>] [--jobs <N>] [--cuda-arch <all|native|sm_XX[a]>] [--package <PKG>] [--example <NAME>] [--dry-run] [-- <cargo-args>...]
  infer-build check-env [--target <TRIPLE[.GLIBC]>] [--platform <auto|linux-cuda|windows-cuda|macos-metal>]
  infer-build plan [--target <TRIPLE[.GLIBC]>] [--platform <auto|linux-cuda|windows-cuda|macos-metal>]
  infer-build help

NOTES:
  - 'local-build' and native 'build' do not require zig or cargo-zigbuild.
  - Linux CUDA fatbin compilation requires CUDA Toolkit 12.4+, CMake 3.20+, Ninja (or Make), host C++ compiler, and Python 3 (verified by check-env).
  - Linux CUDA builds auto-discover CUDA_HOME, CUDA_NVCC, CONDA_PREFIX, C stddef.h headers, and LIBCLANG_PATH.
  - Use '--cuda-arch native' or '--cuda-arch sm_90a' for fast single-architecture local CUDA builds (or set INFER_CUDA_ARCH directly with cargo).
  - macOS Metal builds auto-discover SDKROOT via xcrun when unset.";

/// Parsed CLI command ready for execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Native release (or custom profile) build for the current host.
    LocalBuild {
        /// Build profile.
        profile: BuildProfile,
        /// Optional job count.
        jobs: Option<usize>,
        /// CUDA fatbin architecture selection.
        cuda_arch: CudaArch,
        /// Optional Cargo package override.
        package: Option<String>,
        /// Optional Cargo example binary override.
        example: Option<String>,
        /// Print plan and command without running Cargo.
        dry_run: bool,
        /// Extra arguments passed through to Cargo.
        extra_args: Vec<String>,
    },
    /// Native or cross-target build.
    Build {
        /// Platform selector (`auto`, `linux-cuda`, `windows-cuda`, `macos-metal`).
        platform: String,
        /// Target triple with optional `.glibc`.
        target: String,
        /// Build profile.
        profile: BuildProfile,
        /// Optional job count.
        jobs: Option<usize>,
        /// CUDA fatbin architecture selection.
        cuda_arch: CudaArch,
        /// Optional Cargo package override.
        package: Option<String>,
        /// Optional Cargo example binary override.
        example: Option<String>,
        /// Print plan and command without running Cargo.
        dry_run: bool,
        /// Extra arguments passed through to Cargo.
        extra_args: Vec<String>,
    },
    /// Validate and display host/target toolchain diagnostics.
    CheckEnv {
        /// Platform selector.
        platform: String,
        /// Optional target triple.
        target: String,
    },
    /// Print schema-2 JSON build plan.
    Plan {
        /// Platform selector.
        platform: String,
        /// Optional target triple.
        target: String,
    },
    /// Print CLI usage help.
    Help,
}

/// Parses CLI arguments (excluding `argv[0]`).
///
/// # Errors
///
/// Returns an actionable usage error when a subcommand or flag is invalid.
pub fn parse<I, S>(args: I) -> Result<Command, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut iter = args.into_iter().map(Into::into);
    let Some(subcommand) = iter.next() else {
        return Ok(Command::Help);
    };
    let rest: Vec<String> = iter.collect();
    match subcommand.as_str() {
        "local-build" => parse_local_build(&rest),
        "build" => parse_build(&rest),
        "check-env" => parse_query(&rest, true),
        "plan" => parse_query(&rest, false),
        "help" | "-h" | "--help" => Ok(Command::Help),
        other => Err(format!(
            "unknown subcommand '{other}'; run 'infer-build --help' for usage"
        )),
    }
}

/// Parses CLI arguments and executes the selected subcommand.
///
/// # Errors
///
/// Returns an error if parsing, preflight, or the underlying Cargo command fails.
pub fn run<I, S>(args: I) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    match parse(args)? {
        Command::Help => {
            println!("{HELP_TEXT}");
            Ok(())
        }
        Command::LocalBuild {
            profile,
            jobs,
            cuda_arch,
            package,
            example,
            dry_run,
            extra_args,
        } => run_local_build(&LocalBuildOptions {
            profile,
            jobs,
            cuda_arch,
            package,
            example,
            dry_run,
            extra_args,
        }),
        Command::Build {
            platform,
            target,
            profile,
            jobs,
            cuda_arch,
            package,
            example,
            dry_run,
            extra_args,
        } => run_target_build(&TargetBuildOptions {
            platform,
            target,
            profile,
            jobs,
            cuda_arch,
            package,
            example,
            dry_run,
            extra_args,
        }),
        Command::CheckEnv { platform, target } => {
            run_check_env(&TargetQueryOptions { platform, target })
        }
        Command::Plan { platform, target } => run_plan(&TargetQueryOptions { platform, target }),
    }
}

fn parse_local_build(args: &[String]) -> Result<Command, String> {
    let mut profile = BuildProfile::Release;
    let mut jobs = None;
    let mut cuda_arch = CudaArch::All;
    let mut package = None;
    let mut example = None;
    let mut dry_run = false;
    let mut extra_args = Vec::new();
    let mut index = 0;

    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--" {
            extra_args.extend(args[index + 1..].iter().cloned());
            break;
        }
        match arg {
            "-h" | "--help" => return Ok(Command::Help),
            "--dry-run" => dry_run = true,
            "--profile" => {
                profile = BuildProfile::parse(next_value(args, &mut index, "--profile")?)?;
            }
            "--jobs" | "-j" => jobs = Some(parse_jobs(next_value(args, &mut index, arg)?)?),
            "--cuda-arch" => {
                cuda_arch = CudaArch::parse(next_value(args, &mut index, "--cuda-arch")?)?;
            }
            "--package" | "-p" => {
                package = Some(parse_non_empty(next_value(args, &mut index, arg)?, arg)?);
            }
            "--example" => {
                example = Some(parse_non_empty(
                    next_value(args, &mut index, "--example")?,
                    "--example",
                )?);
            }
            other => {
                return Err(format!(
                    "unknown flag '{other}' for 'local-build'; pass Cargo flags after '--' or run 'infer-build --help'"
                ));
            }
        }
        index += 1;
    }

    Ok(Command::LocalBuild {
        profile,
        jobs,
        cuda_arch,
        package,
        example,
        dry_run,
        extra_args,
    })
}

fn parse_build(args: &[String]) -> Result<Command, String> {
    let mut platform = "auto".to_owned();
    let mut target = String::new();
    let mut profile = BuildProfile::Release;
    let mut jobs = None;
    let mut cuda_arch = CudaArch::All;
    let mut package = None;
    let mut example = None;
    let mut dry_run = false;
    let mut extra_args = Vec::new();
    let mut index = 0;

    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--" {
            extra_args.extend(args[index + 1..].iter().cloned());
            break;
        }
        match arg {
            "-h" | "--help" => return Ok(Command::Help),
            "--dry-run" => dry_run = true,
            "--platform" => next_value(args, &mut index, "--platform")?.clone_into(&mut platform),
            "--target" => next_value(args, &mut index, "--target")?.clone_into(&mut target),
            "--profile" => {
                profile = BuildProfile::parse(next_value(args, &mut index, "--profile")?)?;
            }
            "--jobs" | "-j" => jobs = Some(parse_jobs(next_value(args, &mut index, arg)?)?),
            "--cuda-arch" => {
                cuda_arch = CudaArch::parse(next_value(args, &mut index, "--cuda-arch")?)?;
            }
            "--package" | "-p" => {
                package = Some(parse_non_empty(next_value(args, &mut index, arg)?, arg)?);
            }
            "--example" => {
                example = Some(parse_non_empty(
                    next_value(args, &mut index, "--example")?,
                    "--example",
                )?);
            }
            other => {
                return Err(format!(
                    "unknown flag '{other}' for 'build'; pass Cargo flags after '--' or run 'infer-build --help'"
                ));
            }
        }
        index += 1;
    }

    Ok(Command::Build {
        platform,
        target,
        profile,
        jobs,
        cuda_arch,
        package,
        example,
        dry_run,
        extra_args,
    })
}

fn parse_query(args: &[String], is_check_env: bool) -> Result<Command, String> {
    let mut platform = "auto".to_owned();
    let mut target = String::new();
    let mut index = 0;

    while index < args.len() {
        match args[index].as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "--platform" => next_value(args, &mut index, "--platform")?.clone_into(&mut platform),
            "--target" => next_value(args, &mut index, "--target")?.clone_into(&mut target),
            other => {
                return Err(format!(
                    "unknown flag '{other}'; run 'infer-build --help' for usage"
                ));
            }
        }
        index += 1;
    }

    if is_check_env {
        Ok(Command::CheckEnv { platform, target })
    } else {
        Ok(Command::Plan { platform, target })
    }
}

fn next_value<'a>(args: &'a [String], index: &mut usize, flag: &str) -> Result<&'a str, String> {
    *index += 1;
    args.get(*index)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for '{flag}'"))
}

fn parse_non_empty(raw: &str, flag: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("value for '{flag}' must not be empty"));
    }
    Ok(trimmed.to_owned())
}

fn parse_jobs(raw: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("invalid --jobs value '{raw}'; expected a positive integer"))?;
    if parsed == 0 {
        return Err("--jobs must be at least 1".to_owned());
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests;
