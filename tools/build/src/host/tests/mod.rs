use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct FakeProbe {
    exe_suffix: &'static str,
    envs: BTreeMap<String, String>,
    path_entries: Vec<PathBuf>,
    files: BTreeMap<PathBuf, String>,
    dirs: BTreeSet<PathBuf>,
    dir_listings: BTreeMap<PathBuf, Vec<String>>,
    canonical: BTreeMap<PathBuf, PathBuf>,
    commands: BTreeMap<(String, Vec<String>), Result<CommandOutput, String>>,
}

impl FakeProbe {
    fn add_file(&mut self, path: impl Into<PathBuf>, content: impl Into<String>) {
        let path = path.into();
        if let Some(parent) = path.parent() {
            self.dirs.insert(parent.to_path_buf());
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                self.dir_listings
                    .entry(parent.to_path_buf())
                    .or_default()
                    .push(name.to_owned());
            }
        }
        self.files.insert(path, content.into());
    }

    fn add_dir(&mut self, path: impl Into<PathBuf>) {
        self.dirs.insert(path.into());
    }

    fn set_cmd(&mut self, prog: &str, args: &[&str], result: Result<CommandOutput, String>) {
        self.commands.insert(
            (
                prog.to_owned(),
                args.iter().map(|s| (*s).to_owned()).collect(),
            ),
            result,
        );
    }

    fn ok_cmd(&mut self, prog: &str, args: &[&str], stdout: &str) {
        self.set_cmd(
            prog,
            args,
            Ok(CommandOutput {
                success: true,
                stdout: stdout.to_owned(),
                stderr: String::new(),
            }),
        );
    }

    fn add_fatbin_tools(&mut self) {
        self.add_file("/usr/bin/cmake", "");
        self.add_file("/usr/bin/ninja", "");
        self.add_file("/usr/bin/python3", "");
        self.add_file("/usr/bin/g++", "");
        if !self.path_entries.contains(&PathBuf::from("/usr/bin")) {
            self.path_entries.push(PathBuf::from("/usr/bin"));
        }
        self.ok_cmd(
            "/usr/bin/cmake",
            &["--version"],
            "cmake version 3.28.3\nCMake suite maintained and supported by Kitware.\n",
        );
    }
}

impl Probe for FakeProbe {
    fn env(&self, key: &str) -> Option<String> {
        self.envs.get(key).filter(|v| !v.is_empty()).cloned()
    }

    fn path_var(&self) -> Option<OsString> {
        (!self.path_entries.is_empty())
            .then(|| env::join_paths(&self.path_entries).expect("join path entries"))
    }

    fn run(&self, program: &Path, args: &[&str]) -> Result<CommandOutput, String> {
        let key = (
            program.to_string_lossy().replace('\\', "/"),
            args.iter().map(|s| (*s).to_owned()).collect(),
        );
        self.commands
            .get(&key)
            .cloned()
            .unwrap_or_else(|| Err(format!("not found: {}", program.display())))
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
            .ok_or_else(|| format!("missing: {}", path.display()))
    }

    fn read_dir_names(&self, path: &Path) -> Vec<String> {
        self.dir_listings.get(path).cloned().unwrap_or_default()
    }

    fn canonicalize(&self, path: &Path) -> Option<PathBuf> {
        self.canonical.get(path).cloned()
    }

    fn exe_suffix(&self) -> &'static str {
        self.exe_suffix
    }
}

/// Environment values with `/` in paths, which the code under test joins with the host's separator.
fn posix(env: Vec<(String, String)>) -> BTreeMap<String, String> {
    env.into_iter()
        .map(|(key, value)| (key, value.replace('\\', "/")))
        .collect()
}

#[test]
fn prepare_native_linux_cuda_auto_discovers_toolkit_nvcc_headers_and_libclang() {
    let mut probe = FakeProbe::default();
    probe.add_file(
        "/usr/local/cuda-13.2/include/cuda.h",
        "#define CUDA_VERSION 13020\n",
    );
    probe.add_file("/usr/local/cuda-13.2/bin/nvcc", "");
    probe
        .dir_listings
        .insert(PathBuf::from("/usr/local"), vec!["cuda-13.2".to_owned()]);
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/14/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/14/include\n",
    );
    probe.add_file("/usr/lib/llvm-19/lib/libclang.so", "");
    probe.add_fatbin_tools();

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());

    let envs = posix(report.env_updates);
    assert_eq!(
        envs.get("INFER_PACKAGE_BUILD").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        envs.get("CUDA_HOME").map(String::as_str),
        Some("/usr/local/cuda-13.2")
    );
    assert_eq!(
        envs.get("CUDA_NVCC").map(String::as_str),
        Some("/usr/local/cuda-13.2/bin/nvcc")
    );
    assert_eq!(
        envs.get("BINDGEN_EXTRA_CLANG_ARGS").map(String::as_str),
        Some("-isystem /usr/lib/gcc/x86_64-linux-gnu/14/include")
    );
    assert_eq!(
        envs.get("LIBCLANG_PATH").map(String::as_str),
        Some("/usr/lib/llvm-19/lib")
    );
}

#[test]
fn prepare_native_linux_cuda_falls_back_to_clang_when_gcc_is_absent() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CUDA_HOME".to_owned(), "/opt/cuda".to_owned());
    probe
        .envs
        .insert("BINDGEN_EXTRA_CLANG_ARGS".to_owned(), "-DFOO=1".to_owned());
    probe.add_file("/opt/cuda/include/cuda.h", "#define CUDA_VERSION 13040\n");
    probe.add_file("/opt/cuda/bin/nvcc", "");
    probe.path_entries.push(PathBuf::from("/opt/cuda/bin"));
    probe.add_file("/usr/lib/clang/19/include/stddef.h", "");
    probe.ok_cmd("clang", &["-print-resource-dir"], "/usr/lib/clang/19\n");
    probe.add_file("/usr/lib/x86_64-linux-gnu/libclang-19.so.1", "");
    probe.add_fatbin_tools();

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());

    let envs = posix(report.env_updates);
    assert!(!envs.contains_key("CUDA_HOME"));
    assert_eq!(
        envs.get("CUDA_TOOLKIT_PATH").map(String::as_str),
        Some("/opt/cuda")
    );
    assert!(!envs.contains_key("CUDA_NVCC"));
    assert_eq!(
        envs.get("BINDGEN_EXTRA_CLANG_ARGS").map(String::as_str),
        Some("-DFOO=1 -isystem /usr/lib/clang/19/include")
    );
    assert!(!envs.contains_key("LIBCLANG_PATH"));
}

#[test]
fn prepare_native_linux_cuda_syncs_cuda_home_and_toolkit_path() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CUDA_TOOLKIT_PATH".to_owned(), "/opt/cuda-12.8".to_owned());
    probe.add_file(
        "/opt/cuda-12.8/targets/x86_64-linux/include/cuda.h",
        "#define CUDA_VERSION 12080\n",
    );
    probe.add_file("/opt/cuda-12.8/bin/nvcc", "");
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/12/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/12/include\n",
    );
    probe.add_fatbin_tools();

    let plan = Plan::new("aarch64-unknown-linux-gnu", "auto").expect("aarch64 plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());
    let envs = posix(report.env_updates);
    assert_eq!(
        envs.get("CUDA_HOME").map(String::as_str),
        Some("/opt/cuda-12.8")
    );
    assert!(!envs.contains_key("CUDA_TOOLKIT_PATH"));
}

#[test]
fn prepare_native_linux_cuda_propagates_cuda_path_to_cuda_home() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CUDA_PATH".to_owned(), "/opt/cuda-13.2".to_owned());
    probe.add_file(
        "/opt/cuda-13.2/include/cuda.h",
        "#define CUDA_VERSION 13020\n",
    );
    probe.add_file("/opt/cuda-13.2/bin/nvcc", "");
    probe.path_entries.push(PathBuf::from("/opt/cuda-13.2/bin"));
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/14/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/14/include\n",
    );
    probe.add_file("/usr/lib/x86_64-linux-gnu/libclang-19.so.1", "");
    probe.add_fatbin_tools();

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());

    let envs = posix(report.env_updates);
    assert_eq!(
        envs.get("CUDA_HOME").map(String::as_str),
        Some("/opt/cuda-13.2")
    );
}

#[test]
fn prepare_native_linux_cuda_reports_actionable_errors_when_missing() {
    let probe = FakeProbe::default();
    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(report.has_errors());
    let text = report.format_errors();
    assert!(text.contains("cuda-toolkit"), "{text}");
    assert!(text.contains("nvcc"), "{text}");
    assert!(text.contains("cmake"), "{text}");
    assert!(text.contains("build-tool"), "{text}");
    assert!(text.contains("python3"), "{text}");
    assert!(text.contains("cxx-compiler"), "{text}");
    assert!(text.contains("c-headers"), "{text}");
}

#[test]
fn prepare_native_linux_cuda_accepts_cuda_12_4_without_warnings_or_errors() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CUDA_HOME".to_owned(), "/usr/local/cuda-12.4".to_owned());
    probe.add_file(
        "/usr/local/cuda-12.4/include/cuda.h",
        "#define CUDA_VERSION 12040\n",
    );
    probe.add_file("/usr/local/cuda-12.4/bin/nvcc", "");
    probe
        .path_entries
        .push(PathBuf::from("/usr/local/cuda-12.4/bin"));
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/12/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/12/include\n",
    );
    probe.add_file("/usr/lib/x86_64-linux-gnu/libclang-18.so.1", "");
    probe.add_fatbin_tools();

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());
    assert!(
        report
            .checks
            .iter()
            .all(|entry| entry.severity != CheckSeverity::Warn),
        "{:?}",
        report.checks
    );
    assert!(
        report
            .checks
            .iter()
            .any(|entry| entry.component == "cuda-toolkit" && entry.detail.contains("12.4"))
    );
}

#[test]
fn prepare_native_linux_cuda_rejects_cuda_below_12_4() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CUDA_HOME".to_owned(), "/usr/local/cuda-12.2".to_owned());
    probe.add_file(
        "/usr/local/cuda-12.2/include/cuda.h",
        "#define CUDA_VERSION 12020\n",
    );
    probe.add_file("/usr/local/cuda-12.2/bin/nvcc", "");
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/12/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/12/include\n",
    );
    probe.add_fatbin_tools();

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(report.has_errors());
    let text = report.format_errors();
    assert!(
        text.contains("cuda-toolkit") && text.contains("12.2"),
        "{text}"
    );
}

#[test]
fn prepare_native_linux_cuda_accepts_cmake_3_22_and_make_fallback() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CUDA_HOME".to_owned(), "/usr/local/cuda-12.4".to_owned());
    probe.add_file(
        "/usr/local/cuda-12.4/include/cuda.h",
        "#define CUDA_VERSION 12040\n",
    );
    probe.add_file("/usr/local/cuda-12.4/bin/nvcc", "");
    probe.add_file("/usr/bin/cmake", "");
    probe.add_file("/usr/bin/make", "");
    probe.add_file("/usr/bin/python3", "");
    probe.add_file("/usr/bin/g++", "");
    probe.path_entries.push(PathBuf::from("/usr/bin"));
    probe.ok_cmd("/usr/bin/cmake", &["--version"], "cmake version 3.22.1\n");
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/11/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/11/include\n",
    );

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());
    assert!(
        report
            .checks
            .iter()
            .any(|entry| entry.component == "build-tool" && entry.detail.contains("make"))
    );
}

#[test]
fn prepare_native_linux_cuda_discovers_conda_prefix() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CONDA_PREFIX".to_owned(), "/opt/conda/envs/cuda".to_owned());
    probe.add_file(
        "/opt/conda/envs/cuda/include/cuda.h",
        "#define CUDA_VERSION 12060\n",
    );
    probe.add_file("/opt/conda/envs/cuda/bin/nvcc", "");
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/12/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/12/include\n",
    );
    probe.add_fatbin_tools();

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());
    let envs = posix(report.env_updates);
    assert_eq!(
        envs.get("CUDA_HOME").map(String::as_str),
        Some("/opt/conda/envs/cuda")
    );
    assert_eq!(
        envs.get("CUDA_NVCC").map(String::as_str),
        Some("/opt/conda/envs/cuda/bin/nvcc")
    );
}

#[test]
fn prepare_native_linux_cuda_rejects_old_cmake_and_missing_tools() {
    let mut probe = FakeProbe::default();
    probe
        .envs
        .insert("CUDA_HOME".to_owned(), "/usr/local/cuda-12.8".to_owned());
    probe.add_file(
        "/usr/local/cuda-12.8/include/cuda.h",
        "#define CUDA_VERSION 12080\n",
    );
    probe.add_file("/usr/local/cuda-12.8/bin/nvcc", "");
    probe.add_file("/usr/bin/cmake", "");
    probe.path_entries.push(PathBuf::from("/usr/bin"));
    probe.ok_cmd("/usr/bin/cmake", &["--version"], "cmake version 3.19.0\n");
    probe.add_file("/usr/lib/gcc/x86_64-linux-gnu/12/include/stddef.h", "");
    probe.ok_cmd(
        "gcc",
        &["-print-file-name=include"],
        "/usr/lib/gcc/x86_64-linux-gnu/12/include\n",
    );

    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let report = prepare_native(&plan, &probe);
    assert!(report.has_errors());
    let text = report.format_errors();
    assert!(text.contains("cmake 3.19"), "{text}");
    assert!(text.contains("build-tool"), "{text}");
    assert!(text.contains("python3"), "{text}");
    assert!(text.contains("cxx-compiler"), "{text}");
}

#[test]
fn prepare_native_macos_metal_never_probes_gcc_or_cuda() {
    let mut probe = FakeProbe::default();
    let sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
    probe.add_dir(format!("{sdk}/System/Library/Frameworks/Metal.framework"));
    probe.add_dir(format!(
        "{sdk}/System/Library/Frameworks/Foundation.framework"
    ));
    probe.ok_cmd(
        "xcrun",
        &["--sdk", "macosx", "--show-sdk-path"],
        &format!("{sdk}\n"),
    );

    let plan = Plan::new("aarch64-apple-darwin", "auto").expect("mac plan");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());
    let envs = posix(report.env_updates);
    assert_eq!(
        envs.get("INFER_PACKAGE_BUILD").map(String::as_str),
        Some("1")
    );
    assert!(!envs.contains_key("BINDGEN_EXTRA_CLANG_ARGS"));
    assert!(!envs.contains_key("CUDA_HOME"));
    assert!(
        report
            .checks
            .iter()
            .all(|entry| entry.component == "macos-sdk")
    );
}

#[test]
fn needs_zig_only_for_cross_or_glibc_targets() {
    let mac = Plan::new("x86_64-apple-darwin", "auto").expect("mac");
    assert!(!needs_zig(&mac, "aarch64-apple-darwin", false));
    assert!(!needs_zig(&mac, "aarch64-apple-darwin", true));
    assert!(needs_zig(&mac, "x86_64-unknown-linux-gnu", true));

    let linux = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux");
    assert!(!needs_zig(&linux, "x86_64-unknown-linux-gnu", false));
    assert!(needs_zig(&linux, "x86_64-unknown-linux-gnu", true));
}

#[test]
fn zig_toolchain_reports_clear_fix_hints_when_absent() {
    let probe = FakeProbe::default();
    let checks = check_zig_toolchain(&probe);
    assert_eq!(checks.len(), 2);
    assert!(checks.iter().all(|c| c.severity == CheckSeverity::Error));
    assert!(
        checks[0]
            .fix
            .as_deref()
            .unwrap_or("")
            .contains("make setup-build")
    );
    assert!(
        checks[1]
            .fix
            .as_deref()
            .unwrap_or("")
            .contains("make local-build")
    );
}

#[test]
fn prepare_native_windows_finds_exe_tools_and_needs_msvc_but_no_bindgen_or_zig() {
    let mut probe = FakeProbe {
        exe_suffix: ".exe",
        ..FakeProbe::default()
    };
    probe
        .envs
        .insert("CUDA_PATH".to_owned(), "/cuda".to_owned());
    probe.add_file("/cuda/include/cuda.h", "#define CUDA_VERSION 13020\n");
    probe.add_file("/cuda/bin/nvcc.exe", "");
    for tool in ["cmake.exe", "ninja.exe", "python.exe"] {
        probe.add_file(Path::new("/tools").join(tool), "");
    }
    probe.path_entries.push(PathBuf::from("/tools"));

    let plan = Plan::new("x86_64-pc-windows-msvc", "auto").expect("windows plan");
    assert!(!needs_zig(&plan, "x86_64-pc-windows-msvc", true));
    let report = prepare_native(&plan, &probe);
    assert!(report.format_errors().contains("cl.exe"));

    probe.add_file("/tools/cl.exe", "");
    let report = prepare_native(&plan, &probe);
    assert!(!report.has_errors(), "{}", report.format_errors());
    let envs = posix(report.env_updates);
    assert_eq!(
        envs.get("CUDA_NVCC").map(PathBuf::from),
        Some(Path::new("/cuda").join("bin/nvcc.exe"))
    );
    assert!(!envs.contains_key("LIBCLANG_PATH"));
}

#[test]
fn windows_executables_on_a_linux_path_are_not_tools() {
    let mut probe = FakeProbe::default();
    for tool in ["cmake.exe", "ninja.exe", "python.exe", "nvcc.exe"] {
        probe.add_file(Path::new("/mnt/c/tools").join(tool), "");
    }
    probe.path_entries.push(PathBuf::from("/mnt/c/tools"));
    let plan = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("linux plan");
    let errors = prepare_native(&plan, &probe).format_errors();
    for tool in ["cmake", "python3", "nvcc"] {
        assert!(errors.contains(tool), "{errors}");
    }
}
