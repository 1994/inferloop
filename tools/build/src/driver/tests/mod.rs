use super::*;
use crate::host::CommandOutput;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsString;
use std::path::Path;

#[derive(Default)]
struct DriverProbe {
    envs: BTreeMap<String, String>,
    path_entries: Vec<PathBuf>,
    files: BTreeMap<PathBuf, String>,
    dirs: BTreeSet<PathBuf>,
    dir_listings: BTreeMap<PathBuf, Vec<String>>,
    commands: BTreeMap<(String, Vec<String>), Result<CommandOutput, String>>,
}

impl DriverProbe {
    fn linux_cuda_ready() -> Self {
        let mut probe = Self::default();
        probe.files.insert(
            PathBuf::from("/usr/local/cuda-13.2/include/cuda.h"),
            "#define CUDA_VERSION 13020\n".to_owned(),
        );
        probe.files.insert(
            PathBuf::from("/usr/local/cuda-13.2/bin/nvcc"),
            String::new(),
        );
        probe
            .dir_listings
            .insert(PathBuf::from("/usr/local"), vec!["cuda-13.2".to_owned()]);
        probe.files.insert(
            PathBuf::from("/usr/lib/gcc/x86_64-linux-gnu/14/include/stddef.h"),
            String::new(),
        );
        probe.commands.insert(
            (
                "gcc".to_owned(),
                vec!["-print-file-name=include".to_owned()],
            ),
            Ok(CommandOutput {
                success: true,
                stdout: "/usr/lib/gcc/x86_64-linux-gnu/14/include\n".to_owned(),
                stderr: String::new(),
            }),
        );
        probe.files.insert(
            PathBuf::from("/usr/lib/llvm-19/lib/libclang.so"),
            String::new(),
        );
        probe.dirs.insert(PathBuf::from("/usr/lib/llvm-19/lib"));
        probe.dir_listings.insert(
            PathBuf::from("/usr/lib/llvm-19/lib"),
            vec!["libclang.so".to_owned()],
        );
        probe
            .files
            .insert(PathBuf::from("/usr/bin/cmake"), String::new());
        probe
            .files
            .insert(PathBuf::from("/usr/bin/ninja"), String::new());
        probe
            .files
            .insert(PathBuf::from("/usr/bin/python3"), String::new());
        probe
            .files
            .insert(PathBuf::from("/usr/bin/g++"), String::new());
        probe.path_entries.push(PathBuf::from("/usr/bin"));
        probe.commands.insert(
            ("/usr/bin/cmake".to_owned(), vec!["--version".to_owned()]),
            Ok(CommandOutput {
                success: true,
                stdout: "cmake version 3.28.3\n".to_owned(),
                stderr: String::new(),
            }),
        );
        probe
    }

    fn macos_metal_ready() -> Self {
        let mut probe = Self::default();
        let sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
        probe.dirs.insert(PathBuf::from(format!(
            "{sdk}/System/Library/Frameworks/Metal.framework"
        )));
        probe.dirs.insert(PathBuf::from(format!(
            "{sdk}/System/Library/Frameworks/Foundation.framework"
        )));
        probe.commands.insert(
            (
                "xcrun".to_owned(),
                vec![
                    "--sdk".to_owned(),
                    "macosx".to_owned(),
                    "--show-sdk-path".to_owned(),
                ],
            ),
            Ok(CommandOutput {
                success: true,
                stdout: format!("{sdk}\n"),
                stderr: String::new(),
            }),
        );
        probe
    }
}

impl Probe for DriverProbe {
    fn env(&self, key: &str) -> Option<String> {
        self.envs.get(key).filter(|v| !v.is_empty()).cloned()
    }

    fn path_var(&self) -> Option<OsString> {
        (!self.path_entries.is_empty())
            .then(|| env::join_paths(&self.path_entries).expect("join path"))
    }

    fn run(&self, program: &Path, args: &[&str]) -> Result<CommandOutput, String> {
        let key = (
            program.to_string_lossy().replace('\\', "/"),
            args.iter().map(|s| (*s).to_owned()).collect(),
        );
        self.commands
            .get(&key)
            .cloned()
            .unwrap_or_else(|| Err(format!("missing command: {}", program.display())))
    }

    fn is_file(&self, path: &Path) -> bool {
        self.files.contains_key(path)
    }

    fn is_dir(&self, path: &Path) -> bool {
        self.dirs.contains(path)
    }

    fn read_to_string(&self, path: &Path) -> Result<String, String> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| format!("missing file: {}", path.display()))
    }

    fn read_dir_names(&self, path: &Path) -> Vec<String> {
        self.dir_listings.get(path).cloned().unwrap_or_default()
    }

    fn canonicalize(&self, _path: &Path) -> Option<PathBuf> {
        None
    }

    fn exe_suffix(&self) -> &'static str {
        ""
    }
}

/// Environment values with `/` in paths, which the code under test joins with the host's separator.
fn posix(env: Vec<(String, String)>) -> BTreeMap<String, String> {
    env.into_iter()
        .map(|(key, value)| (key, value.replace('\\', "/")))
        .collect()
}

#[test]
fn local_build_linux_cuda_does_not_require_zig_or_target() {
    let probe = DriverProbe::linux_cuda_ready();
    let options = LocalBuildOptions {
        profile: BuildProfile::Release,
        jobs: Some(8),
        dry_run: true,
        extra_args: vec!["--offline".to_owned()],
        ..LocalBuildOptions::default()
    };
    let (inv, _) =
        prepare_local_invocation(&options, "x86_64-unknown-linux-gnu", &probe).expect("prepare");
    assert_eq!(inv.program, "cargo");
    assert_eq!(
        inv.args,
        vec![
            "build",
            "--locked",
            "-p",
            "infer-cli",
            "--no-default-features",
            "--features",
            "cuda",
            "--release",
            "--jobs",
            "8",
            "--offline",
        ]
    );
    assert_eq!(inv.binary_path, PathBuf::from("target/release/infer"));
    let envs = posix(inv.env);
    assert_eq!(
        envs.get("INFER_PACKAGE_BUILD").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        envs.get("CUDA_HOME").map(String::as_str),
        Some("/usr/local/cuda-13.2")
    );
    assert_eq!(
        envs.get("BINDGEN_EXTRA_CLANG_ARGS").map(String::as_str),
        Some("-isystem /usr/lib/gcc/x86_64-linux-gnu/14/include")
    );
}

#[test]
fn local_build_macos_metal_uses_native_cargo_without_features() {
    let mut probe = DriverProbe::macos_metal_ready();
    probe
        .envs
        .insert("CARGO_TARGET_DIR".to_owned(), "custom-target".to_owned());
    let options = LocalBuildOptions {
        profile: BuildProfile::Dev,
        ..LocalBuildOptions::default()
    };
    let (inv, _) =
        prepare_local_invocation(&options, "aarch64-apple-darwin", &probe).expect("prepare");
    assert_eq!(
        inv.args,
        vec![
            "build",
            "--locked",
            "-p",
            "infer-cli",
            "--no-default-features",
        ]
    );
    assert_eq!(inv.binary_path, PathBuf::from("custom-target/debug/infer"));
}

#[test]
fn target_build_macos_cross_uses_apple_linker_without_zig() {
    let mut probe = DriverProbe::macos_metal_ready();
    probe
        .files
        .insert(PathBuf::from("/usr/bin/rustup"), String::new());
    probe.path_entries.push(PathBuf::from("/usr/bin"));
    probe.commands.insert(
        (
            "/usr/bin/rustup".to_owned(),
            vec![
                "target".to_owned(),
                "list".to_owned(),
                "--installed".to_owned(),
            ],
        ),
        Ok(CommandOutput {
            success: true,
            stdout: "aarch64-apple-darwin\nx86_64-apple-darwin\n".to_owned(),
            stderr: String::new(),
        }),
    );

    let options = TargetBuildOptions {
        platform: "macos-metal".to_owned(),
        target: "x86_64-apple-darwin".to_owned(),
        ..TargetBuildOptions::default()
    };
    let (inv, _) =
        prepare_target_invocation(&options, "aarch64-apple-darwin", &probe).expect("prepare");
    assert_eq!(inv.args[0], "build");
    assert!(inv.args.contains(&"x86_64-apple-darwin".to_owned()));
    assert_eq!(
        inv.binary_path,
        PathBuf::from("target/x86_64-apple-darwin/release/infer")
    );
}

#[test]
fn target_build_linux_explicit_requires_zig_and_uses_zigbuild() {
    let mut probe = DriverProbe::linux_cuda_ready();
    let missing = TargetBuildOptions {
        platform: "linux-cuda".to_owned(),
        target: "x86_64-unknown-linux-gnu.2.28".to_owned(),
        ..TargetBuildOptions::default()
    };
    let err = prepare_target_invocation(&missing, "x86_64-unknown-linux-gnu", &probe)
        .expect_err("no zig");
    assert!(err.contains("cargo-zigbuild"), "{err}");
    assert!(err.contains("zig"), "{err}");

    probe
        .files
        .insert(PathBuf::from("/bin/cargo-zigbuild"), String::new());
    probe.files.insert(PathBuf::from("/bin/zig"), String::new());
    probe.path_entries.push(PathBuf::from("/bin"));
    probe.commands.insert(
        (
            "/bin/cargo-zigbuild".to_owned(),
            vec!["--version".to_owned()],
        ),
        Ok(CommandOutput {
            success: true,
            stdout: "cargo-zigbuild 0.23.4\n".to_owned(),
            stderr: String::new(),
        }),
    );
    probe.commands.insert(
        ("/bin/zig".to_owned(), vec!["version".to_owned()]),
        Ok(CommandOutput {
            success: true,
            stdout: "0.16.0\n".to_owned(),
            stderr: String::new(),
        }),
    );

    let (inv, _) =
        prepare_target_invocation(&missing, "x86_64-unknown-linux-gnu", &probe).expect("with zig");
    assert_eq!(inv.args[0], "zigbuild");
    assert!(
        inv.args
            .contains(&"x86_64-unknown-linux-gnu.2.28".to_owned())
    );
}

#[test]
fn local_build_cuda_arch_native_and_explicit_sm_set_dev_preset_env() {
    let probe = DriverProbe::linux_cuda_ready();
    let native_opts = LocalBuildOptions {
        cuda_arch: CudaArch::Native,
        dry_run: true,
        ..LocalBuildOptions::default()
    };
    let (native_inv, _) =
        prepare_local_invocation(&native_opts, "x86_64-unknown-linux-gnu", &probe).expect("native");
    let native_envs = posix(native_inv.env);
    assert_eq!(
        native_envs
            .get("INFER_CUDA_BUILD_PRESET")
            .map(String::as_str),
        Some("dev")
    );
    assert_eq!(
        native_envs.get("INFER_CUDA_ARCH").map(String::as_str),
        Some("")
    );
    assert!(native_inv.summary.contains("cuda_arch=native"));

    let sm_opts = LocalBuildOptions {
        cuda_arch: CudaArch::parse("9.0a").expect("parse 9.0a"),
        dry_run: true,
        ..LocalBuildOptions::default()
    };
    let (sm_inv, _) =
        prepare_local_invocation(&sm_opts, "x86_64-unknown-linux-gnu", &probe).expect("sm_90a");
    let sm_envs = posix(sm_inv.env);
    assert_eq!(
        sm_envs.get("INFER_CUDA_BUILD_PRESET").map(String::as_str),
        Some("dev")
    );
    assert_eq!(
        sm_envs.get("INFER_CUDA_ARCH").map(String::as_str),
        Some("sm_90a")
    );
    assert!(sm_inv.summary.contains("cuda_arch=sm_90a"));
}

#[test]
fn local_build_package_and_example_target_hopper_attention_check() {
    let probe = DriverProbe::linux_cuda_ready();
    let options = LocalBuildOptions {
        cuda_arch: CudaArch::Sm("sm_90a".to_owned()),
        package: Some("infer-backend-cuda".to_owned()),
        example: Some("hopper-attention-check".to_owned()),
        dry_run: true,
        ..LocalBuildOptions::default()
    };
    let (inv, _) =
        prepare_local_invocation(&options, "x86_64-unknown-linux-gnu", &probe).expect("prepare");
    assert_eq!(
        inv.args,
        vec![
            "build",
            "--locked",
            "-p",
            "infer-backend-cuda",
            "--no-default-features",
            "--example",
            "hopper-attention-check",
            "--features",
            "cuda",
            "--release",
        ]
    );
    assert_eq!(
        inv.binary_path,
        PathBuf::from("target/release/examples/hopper-attention-check")
    );
}

#[test]
fn local_build_rejects_cuda_arch_on_macos_metal() {
    let probe = DriverProbe::macos_metal_ready();
    let options = LocalBuildOptions {
        cuda_arch: CudaArch::Native,
        ..LocalBuildOptions::default()
    };
    let err = prepare_local_invocation(&options, "aarch64-apple-darwin", &probe)
        .expect_err("cuda-arch on metal");
    assert!(err.contains("--cuda-arch"), "{err}");
}

#[test]
fn target_build_linux_cross_arch_cuda_uses_zigbuild_and_host_cuda() {
    let mut probe = DriverProbe::linux_cuda_ready();
    probe
        .files
        .insert(PathBuf::from("/usr/bin/rustup"), String::new());
    probe
        .files
        .insert(PathBuf::from("/usr/bin/cargo-zigbuild"), String::new());
    probe
        .files
        .insert(PathBuf::from("/usr/bin/zig"), String::new());
    probe.commands.insert(
        (
            "/usr/bin/rustup".to_owned(),
            vec![
                "target".to_owned(),
                "list".to_owned(),
                "--installed".to_owned(),
            ],
        ),
        Ok(CommandOutput {
            success: true,
            stdout: "x86_64-unknown-linux-gnu\naarch64-unknown-linux-gnu\n".to_owned(),
            stderr: String::new(),
        }),
    );
    probe.commands.insert(
        (
            "/usr/bin/cargo-zigbuild".to_owned(),
            vec!["--version".to_owned()],
        ),
        Ok(CommandOutput {
            success: true,
            stdout: "cargo-zigbuild 0.23.4\n".to_owned(),
            stderr: String::new(),
        }),
    );
    probe.commands.insert(
        ("/usr/bin/zig".to_owned(), vec!["version".to_owned()]),
        Ok(CommandOutput {
            success: true,
            stdout: "0.16.0\n".to_owned(),
            stderr: String::new(),
        }),
    );

    let options = TargetBuildOptions {
        platform: "linux-cuda".to_owned(),
        target: "aarch64-unknown-linux-gnu.2.28".to_owned(),
        cuda_arch: CudaArch::Sm("sm_90a".to_owned()),
        package: Some("infer-backend-cuda".to_owned()),
        example: Some("hopper-attention-check".to_owned()),
        dry_run: true,
        ..TargetBuildOptions::default()
    };
    let (inv, _) =
        prepare_target_invocation(&options, "x86_64-unknown-linux-gnu", &probe).expect("cross");
    assert_eq!(inv.args[0], "zigbuild");
    assert!(inv.args.contains(&"infer-backend-cuda".to_owned()));
    assert!(inv.args.contains(&"hopper-attention-check".to_owned()));
    assert_eq!(
        inv.binary_path,
        PathBuf::from("target/aarch64-unknown-linux-gnu/release/examples/hopper-attention-check")
    );
    let envs = posix(inv.env);
    assert_eq!(
        envs.get("CUDA_HOME").map(String::as_str),
        Some("/usr/local/cuda-13.2")
    );
    assert_eq!(
        envs.get("CUDA_TOOLKIT_PATH").map(String::as_str),
        Some("/usr/local/cuda-13.2")
    );
    assert_eq!(
        envs.get("INFER_CUDA_BUILD_PRESET").map(String::as_str),
        Some("dev")
    );
    assert_eq!(
        envs.get("INFER_CUDA_ARCH").map(String::as_str),
        Some("sm_90a")
    );
}

#[test]
fn effective_build_env_merges_allowlisted_vars_and_excludes_secrets() {
    let mut probe = DriverProbe::default();
    probe
        .envs
        .insert("CUDA_HOME".to_owned(), "/old/cuda".to_owned());
    probe
        .envs
        .insert("RUSTFLAGS".to_owned(), "-C target-cpu=native".to_owned());
    probe
        .envs
        .insert("API_SECRET".to_owned(), "do-not-print".to_owned());
    probe
        .envs
        .insert("GITHUB_TOKEN".to_owned(), "ghp_secret".to_owned());

    let injected = vec![
        ("CUDA_HOME".to_owned(), "/opt/cuda".to_owned()),
        ("INFER_PACKAGE_BUILD".to_owned(), "1".to_owned()),
    ];
    let merged: BTreeMap<_, _> = effective_build_env(&injected, &probe).into_iter().collect();
    assert_eq!(
        merged.get("CUDA_HOME").map(String::as_str),
        Some("/opt/cuda")
    );
    assert_eq!(
        merged.get("RUSTFLAGS").map(String::as_str),
        Some("-C target-cpu=native")
    );
    assert_eq!(
        merged.get("INFER_PACKAGE_BUILD").map(String::as_str),
        Some("1")
    );
    assert!(!merged.contains_key("API_SECRET"));
    assert!(!merged.contains_key("GITHUB_TOKEN"));
}
