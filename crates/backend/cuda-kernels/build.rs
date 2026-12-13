//! Thin Cargo build script orchestrating the `CMake` + Ninja CUDA fatbin build on Linux.
//!
//! All compiler flags, multi-architecture targets (`sm_75`..`sm_121`, `sm_90a`/`sm_100a`/`sm_120a`),
//! header depfiles, and `ptxas` zero-spill verification live in `CMakeLists.txt` and
//! `tools/cuda/nvcc_compile.py`. Non-Linux and non-`fatbin` (`aot`) builds require no CUDA toolkit.

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::result::Result as StdResult;

type BuildResult<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

const NVCC_BIN: &str = "nvcc";
const CMAKE_BIN: &str = "cmake";
const NINJA_BIN: &str = "ninja";
const PYTHON_BIN: &str = "python3";
const KERNELS_DIR: &str = "kernels";
const INCLUDE_DIR: &str = "../kernel-api/include";
const FLASHINFER_INCLUDE_DIR: &str = "third_party/flashinfer/include";
const FLASHINFER_MANIFEST: &str = "third_party/flashinfer/upstream.json";
const NVCC_COMPILE_REL: &str = "../../../tools/cuda/nvcc_compile.py";
const DEFAULT_PRESET: &str = "release";

fn main() -> BuildResult<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=CMakeLists.txt");
    println!("cargo:rerun-if-changed=CMakePresets.json");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_FATBIN");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    emit_flashinfer_metadata(&manifest_dir)?;

    let wants_fatbins = env::var_os("CARGO_FEATURE_FATBIN").is_some();
    if env::var("CARGO_CFG_TARGET_OS")? != "linux" || !wants_fatbins {
        return Ok(());
    }

    for var in [
        "CUDA_NVCC",
        "CUDA_TOOLKIT_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "INFER_CUDA_BUILD_PRESET",
        "INFER_CUDA_ARCH",
        "INFER_NVCC_LAUNCHER",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let flashinfer_include = manifest_dir.join(FLASHINFER_INCLUDE_DIR);
    ensure_flashinfer_headers(&flashinfer_include)?;
    emit_rerun_sources(&manifest_dir, &flashinfer_include)?;

    let cmake = find_tool(CMAKE_BIN, "Install CMake 3.24+ to build CUDA fatbins.")?;
    let ninja = find_tool(NINJA_BIN, "Install Ninja to build CUDA fatbins.")?;
    let python = find_python(&manifest_dir)?;
    let nvcc = find_nvcc()?;

    let build_dir = out_dir.join("cmake-build");
    configure_cmake(
        &cmake,
        &ninja,
        &nvcc,
        &python,
        &manifest_dir,
        &build_dir,
        &out_dir,
    )?;
    build_cmake(&cmake, &build_dir)?;
    Ok(())
}

fn emit_rerun_sources(manifest_dir: &Path, flashinfer_include: &Path) -> BuildResult<()> {
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join(NVCC_COMPILE_REL).display()
    );
    emit_rerun_tree(&manifest_dir.join(INCLUDE_DIR))?;
    emit_rerun_tree(&manifest_dir.join(KERNELS_DIR))?;
    emit_rerun_tree(flashinfer_include)?;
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

fn configure_cmake(
    cmake: &Path,
    ninja: &Path,
    nvcc: &Path,
    python: &Path,
    source_dir: &Path,
    build_dir: &Path,
    out_dir: &Path,
) -> BuildResult<()> {
    let arch_mode = resolve_arch_mode()?;
    let mut cmd = Command::new(cmake);
    cmd.arg("-S")
        .arg(source_dir)
        .arg("-B")
        .arg(build_dir)
        .arg("-G")
        .arg("Ninja")
        .arg(format!("-DCMAKE_MAKE_PROGRAM={}", ninja.display()))
        .arg(format!("-DINFER_NVCC={}", nvcc.display()))
        .arg(format!("-DINFER_PYTHON={}", python.display()))
        .arg(format!("-DINFER_FATBIN_OUT_DIR={}", out_dir.display()))
        .arg(format!("-DINFER_CUDA_ARCH_MODE={arch_mode}"));

    if let Some(arch) = env::var_os("INFER_CUDA_ARCH") {
        cmd.arg(format!(
            "-DINFER_CUDA_ARCH={}",
            PathBuf::from(arch).display()
        ));
    }
    if let Some(launcher) = env::var_os("INFER_NVCC_LAUNCHER") {
        cmd.arg(format!(
            "-DINFER_NVCC_LAUNCHER={}",
            PathBuf::from(launcher).display()
        ));
    }
    run_checked(&mut cmd, "CMake configure for infer-cuda-kernels")
}

fn build_cmake(cmake: &Path, build_dir: &Path) -> BuildResult<()> {
    let mut cmd = Command::new(cmake);
    cmd.arg("--build").arg(build_dir);
    if let Ok(jobs) = env::var("NUM_JOBS")
        && jobs.trim().parse::<u32>().is_ok()
    {
        cmd.arg("--parallel").arg(jobs.trim());
    }
    run_checked(&mut cmd, "CMake + Ninja CUDA fatbin build")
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

fn resolve_arch_mode() -> BuildResult<&'static str> {
    env::var("INFER_CUDA_BUILD_PRESET").map_or_else(
        |_| Ok(DEFAULT_PRESET),
        |value| match value.trim() {
            "release" | "" => Ok(DEFAULT_PRESET),
            "dev" => Ok("dev"),
            other => Err(format!(
                "unsupported INFER_CUDA_BUILD_PRESET `{other}`; expected `release` or `dev`"
            )
            .into()),
        },
    )
}

fn emit_flashinfer_metadata(manifest_dir: &Path) -> BuildResult<()> {
    let manifest_path = manifest_dir.join(FLASHINFER_MANIFEST);
    println!("cargo:rerun-if-changed={}", manifest_path.display());
    let contents = fs::read_to_string(&manifest_path)
        .map_err(|err| format!("failed to read {}: {err}", manifest_path.display()))?;
    let rev = extract_json_string(&contents, "rev")
        .ok_or_else(|| format!("missing FlashInfer `rev` in {}", manifest_path.display()))?;
    let commit = extract_json_string(&contents, "commit")
        .ok_or_else(|| format!("missing FlashInfer `commit` in {}", manifest_path.display()))?;
    println!("cargo:rustc-env=INFER_FLASHINFER_REV={rev}");
    println!("cargo:rustc-env=INFER_FLASHINFER_COMMIT={commit}");
    Ok(())
}

fn ensure_flashinfer_headers(include_dir: &Path) -> BuildResult<()> {
    let sentinel = include_dir.join("flashinfer/attention/prefill.cuh");
    if !is_file(&sentinel) {
        return Err(format!(
            "missing vendored FlashInfer headers at {} (expected {}); run `make update-flashinfer FLASHINFER_REV=v0.7.7`",
            include_dir.display(),
            sentinel.display()
        )
        .into());
    }
    Ok(())
}

fn extract_json_string<'a>(contents: &'a str, key: &str) -> Option<&'a str> {
    let marker = format!("\"{key}\"");
    let (_, after_key) = contents.split_once(&marker)?;
    let (_, after_colon) = after_key.split_once(':')?;
    let (_, after_open_quote) = after_colon.split_once('"')?;
    let (value, _) = after_open_quote.split_once('"')?;
    Some(value)
}

fn find_tool(bin: &str, hint: &str) -> BuildResult<PathBuf> {
    find_in_path(bin)
        .ok_or_else(|| format!("required build tool `{bin}` was not found in PATH. {hint}").into())
}

fn find_python(manifest_dir: &Path) -> BuildResult<PathBuf> {
    let _ = manifest_dir;
    find_in_path(PYTHON_BIN)
        .or_else(|| find_in_path("python"))
        .ok_or_else(|| {
            "required build tool `python3` was not found in PATH to run `tools/cuda/nvcc_compile.py`"
                .into()
        })
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_env = env::var_os("PATH")?;
    env::split_paths(&path_env)
        .map(|dir| dir.join(bin))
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
    for var in ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = env::var_os(var) {
            push_unique(
                &mut candidates,
                PathBuf::from(root).join("bin").join(NVCC_BIN),
            );
        }
    }
    if let Some(path_env) = env::var_os("PATH") {
        for dir in env::split_paths(&path_env) {
            push_unique(&mut candidates, dir.join(NVCC_BIN));
        }
    }
    for root in ["/usr/local/cuda", "/opt/cuda"] {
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
                "CUDA_PATH, PATH, /usr/local/cuda*, or /opt/cuda; install CUDA Toolkit 13.2+ to ",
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
