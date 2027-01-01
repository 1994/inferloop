//! Thin Cargo build script orchestrating the `CMake` + Ninja CUDA fatbin build.
//!
//! All compiler flags, multi-architecture targets (`sm_75`..`sm_121`, `sm_90a`/`sm_100a`/`sm_120a`),
//! header depfiles, and `ptxas` zero-spill verification live in `CMakeLists.txt` and
//! `tools/cuda/nvcc_compile.py`. Builds for other systems than Linux and Windows, and non-`fatbin`
//! (`aot`) builds, require no CUDA toolkit.

use std::borrow::Cow;
use std::env;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::result::Result as StdResult;

type BuildResult<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

const NVCC_BIN: &str = "nvcc";
const CMAKE_BIN: &str = "cmake";
const NINJA_BIN: &str = "ninja";
const MAKE_BIN: &str = "make";
const PYTHON_BIN: &str = "python3";
const KERNELS_DIR: &str = "kernels";
const INCLUDE_DIR: &str = "../kernel-api/include";
const THIRD_PARTY_DIR: &str = "third_party";
/// Vendored header libraries and one header each that proves its snapshot is present.
const VENDORED: [(&str, &str); 4] = [
    ("flash-attention-3", "hopper/flash_fwd_kernel_sm90.h"),
    ("flashinfer", "include/flashinfer/attention/prefill.cuh"),
    (
        "deepgemm",
        "deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh",
    ),
    (
        "cutlass",
        "examples/41_fused_multi_head_attention/kernel_forward.h",
    ),
];
const NVCC_COMPILE_REL: &str = "../../../tools/cuda/nvcc_compile.py";
const DEFAULT_PRESET: &str = "release";

fn main() -> BuildResult<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=CMakeLists.txt");
    println!("cargo:rerun-if-changed=CMakePresets.json");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_FATBIN");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);

    let wants_fatbins = env::var_os("CARGO_FEATURE_FATBIN").is_some();
    let target_os = env::var("CARGO_CFG_TARGET_OS")?;
    println!("cargo:rustc-check-cfg=cfg(fatbin_kernels)");
    if !wants_fatbins || !matches!(target_os.as_str(), "linux" | "windows") {
        return Ok(());
    }
    println!("cargo:rustc-cfg=fatbin_kernels");

    for var in [
        "CUDA_NVCC",
        "CUDA_TOOLKIT_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_TOOLKIT_TARGET_DIR",
        "CONDA_PREFIX",
        "CUDAHOSTCXX",
        "INFER_CUDA_HOST_COMPILER",
        "INFER_CUDA_BUILD_PRESET",
        "INFER_CUDA_ARCH",
        "INFER_NVCC_LAUNCHER",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let third_party = manifest_dir.join(THIRD_PARTY_DIR);
    ensure_vendored_headers(&third_party)?;
    emit_rerun_sources(&manifest_dir, &third_party)?;

    let cmake = find_tool(CMAKE_BIN, "Install CMake 3.20+ to build CUDA fatbins.")?;
    let (generator, make_program) = select_build_generator()?;
    let python = find_python(&manifest_dir)?;
    let nvcc = find_nvcc()?;
    let cuda_include = find_cuda_include_dir(&nvcc);

    let build_dir = out_dir.join("cmake-build");
    reset_if_generator_changed(&build_dir, generator)?;
    configure_cmake(&CmakeBuild {
        cmake: &cmake,
        generator,
        make_program: &make_program,
        nvcc: &nvcc,
        cuda_include: cuda_include.as_deref(),
        python: &python,
        source_dir: &manifest_dir,
        build_dir: &build_dir,
        out_dir: &out_dir,
    })?;
    build_cmake(&cmake, generator, &build_dir)?;
    emit_fatbin_digests(&build_dir, &out_dir)
}

/// FNV-1a 128-bit offset basis and prime.
const FNV_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

/// Digest of a byte stream; the build only needs to tell builds apart, not resist an attacker.
struct Fnv(u128);

impl Fnv {
    fn absorb(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u128::from(byte)).wrapping_mul(FNV_PRIME);
        }
    }

    /// Absorb `bytes` behind their length, so adjacent fields cannot run together.
    fn absorb_framed(&mut self, bytes: &[u8]) -> BuildResult<()> {
        self.absorb(&u64::try_from(bytes.len())?.to_le_bytes());
        self.absorb(bytes);
        Ok(())
    }
}

/// Write `fatbin_digests.rs` into `out_dir`: the digest of every fatbin the `CMake` build declares,
/// by artifact name, so a tuning key can name exactly the kernel binaries it measured.
fn emit_fatbin_digests(build_dir: &Path, out_dir: &Path) -> BuildResult<()> {
    let manifest = build_dir.join("fatbins.txt");
    let listed = fs::read_to_string(&manifest)
        .map_err(|err| format!("failed to read {}: {err}", manifest.display()))?;
    let mut rows = String::new();
    for line in listed.lines().filter(|line| !line.is_empty()) {
        let path = Path::new(line);
        let name = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| format!("fatbin manifest entry without a UTF-8 name: {line}"))?;
        let bytes =
            fs::read(path).map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        let mut digest = Fnv(FNV_OFFSET);
        digest.absorb_framed(&bytes)?;
        writeln!(rows, "    ({name:?}, \"{:032x}\"),", digest.0)?;
    }
    if rows.is_empty() {
        return Err(format!("{} lists no fatbins", manifest.display()).into());
    }
    let source = format!(
        "/// Digest of each fatbin of this build, by artifact name.\n\
         pub(crate) const FATBIN_DIGESTS: &[(&str, &str)] = &[\n{rows}];\n"
    );
    fs::write(out_dir.join("fatbin_digests.rs"), source)?;
    Ok(())
}

fn emit_rerun_sources(manifest_dir: &Path, third_party: &Path) -> BuildResult<()> {
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join(NVCC_COMPILE_REL).display()
    );
    emit_rerun_tree(&manifest_dir.join(INCLUDE_DIR))?;
    emit_rerun_tree(&manifest_dir.join(KERNELS_DIR))?;
    emit_rerun_tree(third_party)?;
    Ok(())
}

fn emit_rerun_tree(dir: &Path) -> BuildResult<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|err| format!("failed to scan {}: {err}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|item| item.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            emit_rerun_tree(&path)?;
        } else if path.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    Ok(())
}

fn select_build_generator() -> BuildResult<(&'static str, PathBuf)> {
    if let Some(ninja) = find_in_path(NINJA_BIN) {
        return Ok(("Ninja", ninja));
    }
    if let Some(make) = find_in_path(MAKE_BIN) {
        return Ok(("Unix Makefiles", make));
    }
    Err("required build tool `ninja` or `make` was not found in PATH. Install ninja-build or make to build CUDA fatbins.".into())
}

fn reset_if_generator_changed(build_dir: &Path, generator: &str) -> BuildResult<()> {
    let cache = build_dir.join("CMakeCache.txt");
    if !is_file(&cache) {
        return Ok(());
    }
    let contents = fs::read_to_string(&cache)?;
    let previous = contents
        .lines()
        .find_map(|line| line.strip_prefix("CMAKE_GENERATOR:INTERNAL="))
        .map(str::trim);
    if let Some(prev) = previous
        && prev != generator
    {
        fs::remove_dir_all(build_dir)?;
    }
    Ok(())
}

/// `path` as `CMake` wants it on every host: a backslash in a cache value is an escape.
fn cmake_path(path: &Path) -> Cow<'_, str> {
    let text = path.to_string_lossy();
    if cfg!(windows) {
        Cow::Owned(text.replace('\\', "/"))
    } else {
        text
    }
}

struct CmakeBuild<'a> {
    cmake: &'a Path,
    generator: &'a str,
    make_program: &'a Path,
    nvcc: &'a Path,
    cuda_include: Option<&'a Path>,
    python: &'a Path,
    source_dir: &'a Path,
    build_dir: &'a Path,
    out_dir: &'a Path,
}

fn configure_cmake(cfg: &CmakeBuild<'_>) -> BuildResult<()> {
    let (arch_mode, arch) = resolve_arch_settings()?;
    let host_compiler = env::var("INFER_CUDA_HOST_COMPILER").unwrap_or_default();
    let cuda_include = cfg
        .cuda_include
        .map_or_else(String::new, |path| cmake_path(path).into_owned());
    let mut cmd = Command::new(cfg.cmake);
    cmd.arg("-S")
        .arg(cfg.source_dir)
        .arg("-B")
        .arg(cfg.build_dir)
        .arg("-G")
        .arg(cfg.generator)
        .arg(format!(
            "-DCMAKE_MAKE_PROGRAM={}",
            cmake_path(cfg.make_program)
        ))
        .arg(format!("-DINFER_NVCC={}", cmake_path(cfg.nvcc)))
        .arg(format!("-DINFER_CUDA_INCLUDE_DIR={cuda_include}"))
        .arg(format!("-DINFER_PYTHON={}", cmake_path(cfg.python)))
        .arg(format!(
            "-DINFER_FATBIN_OUT_DIR={}",
            cmake_path(cfg.out_dir)
        ))
        .arg(format!("-DINFER_CUDA_ARCH_MODE={arch_mode}"))
        // Always pass cache strings so switching back to native/release clears stale entries.
        .arg(format!("-DINFER_CUDA_ARCH={arch}"))
        .arg(format!("-DINFER_CUDA_HOST_COMPILER={host_compiler}"));

    if let Some(launcher) = env::var_os("INFER_NVCC_LAUNCHER") {
        cmd.arg(format!(
            "-DINFER_NVCC_LAUNCHER={}",
            cmake_path(Path::new(&launcher))
        ));
    }
    run_checked(&mut cmd, "CMake configure for infer-cuda-kernels")
}

fn find_cuda_include_dir(nvcc: &Path) -> Option<PathBuf> {
    let mut roots = Vec::new();
    for var in ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = env::var_os(var).filter(|val| !val.is_empty()) {
            push_unique(&mut roots, PathBuf::from(root));
        }
    }
    // Toolkits are not symlinked on Windows, and compilers reject the verbatim paths it returns.
    if cfg!(not(windows))
        && let Ok(real) = fs::canonicalize(nvcc)
        && let Some(root) = real.parent().and_then(Path::parent)
    {
        push_unique(&mut roots, root.to_path_buf());
    }
    if let Some(root) = nvcc.parent().and_then(Path::parent) {
        push_unique(&mut roots, root.to_path_buf());
    }
    if let Some(conda) = env::var_os("CONDA_PREFIX").filter(|val| !val.is_empty()) {
        push_unique(&mut roots, PathBuf::from(conda));
    }
    for root in ["/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda"] {
        push_unique(&mut roots, PathBuf::from(root));
    }
    for nvcc_path in versioned_cuda_nvccs() {
        if let Some(root) = nvcc_path.parent().and_then(Path::parent) {
            push_unique(&mut roots, root.to_path_buf());
        }
    }

    let explicit_target = env::var("CUDA_TOOLKIT_TARGET_DIR")
        .ok()
        .filter(|val| !val.trim().is_empty());
    let arch_targets: &[&str] = if env::consts::ARCH == "aarch64" {
        &["sbsa-linux", "aarch64-linux", "x86_64-linux"]
    } else {
        &["x86_64-linux", "sbsa-linux", "aarch64-linux"]
    };
    for root in roots {
        if let Some(target) = &explicit_target {
            let dir = root.join("targets").join(target.trim()).join("include");
            if is_file(&dir.join("cuda.h")) {
                return Some(dir);
            }
        }
        let primary = root.join("include");
        if is_file(&primary.join("cuda.h")) {
            return Some(primary);
        }
        for target in arch_targets {
            let dir = root.join("targets").join(target).join("include");
            if is_file(&dir.join("cuda.h")) {
                return Some(dir);
            }
        }
    }
    None
}

fn build_cmake(cmake: &Path, generator: &str, build_dir: &Path) -> BuildResult<()> {
    let mut cmd = Command::new(cmake);
    cmd.arg("--build").arg(build_dir);
    if let Ok(jobs) = env::var("NUM_JOBS")
        && jobs.trim().parse::<u32>().is_ok()
    {
        cmd.arg("--parallel").arg(jobs.trim());
    }
    cmd.args(["--", "-k", "0"]); // TEMPORARY: report every failing kernel
    run_checked(&mut cmd, &format!("CMake + {generator} CUDA fatbin build"))
}

fn run_checked(cmd: &mut Command, stage: &str) -> BuildResult<()> {
    let output = cmd
        .output()
        .map_err(|err| format!("{stage} failed to launch: {err}"))?;
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{stage} failed ({}):\n{}{}", output.status, stdout, stderr).into());
    }
    Ok(())
}

fn resolve_arch_settings() -> BuildResult<(&'static str, String)> {
    let raw_preset = env::var("INFER_CUDA_BUILD_PRESET").unwrap_or_default();
    let raw_arch = env::var("INFER_CUDA_ARCH").unwrap_or_default();
    let preset = raw_preset.trim();
    let arch = raw_arch.trim();
    match preset {
        "dev" => {
            let normalized = if arch == "native" {
                String::new()
            } else {
                arch.to_owned()
            };
            Ok(("dev", normalized))
        }
        "release" => Ok((DEFAULT_PRESET, String::new())),
        "" => match arch {
            "" | "all" => Ok((DEFAULT_PRESET, String::new())),
            "native" => Ok(("dev", String::new())),
            other => Ok(("dev", other.to_owned())),
        },
        other => Err(format!(
            "unsupported INFER_CUDA_BUILD_PRESET `{other}`; expected `release` or `dev`"
        )
        .into()),
    }
}

fn ensure_vendored_headers(third_party: &Path) -> BuildResult<()> {
    for (library, sentinel) in VENDORED {
        let path = third_party.join(library).join(sentinel);
        if !is_file(&path) {
            return Err(format!(
                "missing vendored {library} headers (expected {}); run `make update-vendored LIBRARY={library} REV=<tag>`",
                path.display()
            )
            .into());
        }
    }
    Ok(())
}

fn find_tool(bin: &str, hint: &str) -> BuildResult<PathBuf> {
    find_in_path(bin)
        .ok_or_else(|| format!("required build tool `{bin}` was not found in PATH. {hint}").into())
}

fn find_python(manifest_dir: &Path) -> BuildResult<PathBuf> {
    let _ = manifest_dir;
    // On Windows `python3` is usually the Store's placeholder, which only opens the Store.
    let names = if cfg!(windows) {
        ["python", PYTHON_BIN]
    } else {
        [PYTHON_BIN, "python"]
    };
    names.into_iter().find_map(find_in_path).ok_or_else(|| {
        "required build tool `python3` was not found in PATH to run `tools/cuda/nvcc_compile.py`"
            .into()
    })
}

/// File name of the host executable `bin`.
fn executable(bin: &str) -> String {
    format!("{bin}{}", env::consts::EXE_SUFFIX)
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_env = env::var_os("PATH")?;
    let file = executable(bin);
    env::split_paths(&path_env)
        .map(|dir| dir.join(&file))
        .find(|candidate| is_file(candidate))
}

fn find_nvcc() -> BuildResult<PathBuf> {
    if let Some(explicit) = env::var_os("CUDA_NVCC") {
        let path = PathBuf::from(explicit);
        if is_file(&path) {
            return Ok(path);
        }
        return Err(format!("CUDA_NVCC points to missing file {}", path.display()).into());
    }
    let mut candidates = Vec::new();
    let nvcc_file = executable(NVCC_BIN);
    for var in [
        "CUDA_TOOLKIT_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CONDA_PREFIX",
    ] {
        if let Some(root) = env::var_os(var) {
            push_unique(
                &mut candidates,
                PathBuf::from(root).join("bin").join(&nvcc_file),
            );
        }
    }
    if let Some(path_env) = env::var_os("PATH") {
        for dir in env::split_paths(&path_env) {
            push_unique(&mut candidates, dir.join(&nvcc_file));
        }
    }
    for root in ["/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda"] {
        push_unique(&mut candidates, Path::new(root).join("bin").join(NVCC_BIN));
    }
    for path in versioned_cuda_nvccs() {
        push_unique(&mut candidates, path);
    }
    candidates
        .into_iter()
        .find(|path| is_file(path))
        .ok_or_else(|| {
            concat!(
                "CUDA compiler `nvcc` was not found in CUDA_NVCC, CUDA_TOOLKIT_PATH, CUDA_HOME, ",
                "CUDA_PATH, PATH, /usr/local/cuda*, or /opt/cuda; install CUDA Toolkit 12.4+ to ",
                "build `infer-cuda-kernels` with feature `fatbin`",
            )
            .into()
        })
}

fn versioned_cuda_nvccs() -> Vec<PathBuf> {
    let mut discovered = Vec::new();
    if let Ok(entries) = fs::read_dir("/usr/local") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(version) = parse_cuda_dir_version(&name.to_string_lossy()) {
                discovered.push((version, entry.path().join("bin").join(NVCC_BIN)));
            }
        }
    }
    discovered.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1)));
    discovered.into_iter().map(|(_, path)| path).collect()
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

fn is_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file())
}
