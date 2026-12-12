//! Compile the active hand-written CUDA C++ kernel sources to PTX during Linux `tile` builds.
//! Only the PTX virtual ISA is emitted here; the GPU driver JIT-compiles it for the active device.

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::result::Result as StdResult;
use std::thread;

type BuildResult<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

const NVCC_BIN: &str = "nvcc";
const INCLUDE_DIR: &str = "../kernel-api/include";
const SHARED_HEADER: &str = "../kernel-api/include/infer_math.h";
const OPT_FLAGS: [&str; 5] = [
    "-O3",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
];

struct KernelTarget {
    source: &'static str,
    arch_flag: &'static str,
    output: &'static str,
    no_cluster: bool,
    needs_include: bool,
}

const KERNEL_TARGETS: [KernelTarget; 10] = [
    KernelTarget {
        source: "../cuda/kernels/grouped-int-dot/grouped_int_dot.cu",
        arch_flag: "-arch=compute_75",
        output: "grouped-int-dot-sm75.ptx",
        no_cluster: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/inkling-ops/inkling_ops.cu",
        arch_flag: "-arch=compute_90",
        output: "inkling-ops-sm90.ptx",
        no_cluster: false,
        needs_include: true,
    },
    KernelTarget {
        source: "../cuda/kernels/inkling-ops/inkling_ops.cu",
        arch_flag: "-arch=compute_75",
        output: "inkling-ops-sm75.ptx",
        no_cluster: true,
        needs_include: true,
    },
    KernelTarget {
        source: "../cuda/kernels/expert-ops/expert_ops.cu",
        arch_flag: "-arch=compute_90",
        output: "expert-ops-sm90.ptx",
        no_cluster: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/expert-ops/expert_ops.cu",
        arch_flag: "-arch=compute_80",
        output: "expert-ops-sm80.ptx",
        no_cluster: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/hyper-ops/hyper_ops.cu",
        arch_flag: "-arch=compute_90",
        output: "hyper-ops-sm90.ptx",
        no_cluster: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/hyper-ops/hyper_ops.cu",
        arch_flag: "-arch=compute_75",
        output: "hyper-ops-sm75.ptx",
        no_cluster: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/dense-gemv/dense_gemv.cu",
        arch_flag: "-arch=compute_90",
        output: "dense-gemv-sm90.ptx",
        no_cluster: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/dense-gemv/dense_gemv.cu",
        arch_flag: "-arch=compute_80",
        output: "dense-gemv-sm80.ptx",
        no_cluster: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/encoder-ops/encoder_ops.cu",
        arch_flag: "-arch=compute_80",
        output: "encoder-ops-sm80.ptx",
        no_cluster: false,
        needs_include: false,
    },
];

fn main() -> StdResult<(), Box<dyn Error>> {
    if env::var("CARGO_CFG_TARGET_OS")? != "linux" || env::var_os("CARGO_FEATURE_TILE").is_none() {
        return Ok(());
    }
    println!("cargo:rerun-if-changed=build.rs");
    for var in [
        "CUDA_NVCC",
        "CUDA_TOOLKIT_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let include_dir = manifest_dir.join(INCLUDE_DIR);
    emit_rerun_sources(&manifest_dir);

    let nvcc = find_nvcc().map_err(|err| -> Box<dyn Error> { err })?;
    let results: Vec<BuildResult<()>> =
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(KERNEL_TARGETS.len());
            for target in &KERNEL_TARGETS {
                let nvcc = &nvcc;
                let manifest_dir = &manifest_dir;
                let out_dir = &out_dir;
                let include_dir = &include_dir;
                handles.push(scope.spawn(move || {
                    compile_target(nvcc, manifest_dir, out_dir, include_dir, target)
                }));
            }
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err("nvcc build thread terminated unexpectedly".into()))
                })
                .collect()
        });
    for result in results {
        result.map_err(|err| -> Box<dyn Error> { err })?;
    }
    Ok(())
}

fn emit_rerun_sources(manifest_dir: &Path) {
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join(SHARED_HEADER).display()
    );
    let mut seen = Vec::new();
    for target in KERNEL_TARGETS {
        if !seen.contains(&target.source) {
            seen.push(target.source);
            println!(
                "cargo:rerun-if-changed={}",
                manifest_dir.join(target.source).display()
            );
        }
    }
}

fn compile_target(
    nvcc: &Path,
    manifest_dir: &Path,
    out_dir: &Path,
    include_dir: &Path,
    target: &KernelTarget,
) -> BuildResult<()> {
    let source = manifest_dir.join(target.source);
    let output = out_dir.join(target.output);
    let mut command = Command::new(nvcc);
    command.arg("--ptx").arg(target.arch_flag);
    if target.no_cluster {
        command.arg("-DINFER_NO_CLUSTER");
    }
    if target.needs_include {
        command.arg("-I").arg(include_dir);
    }
    for flag in OPT_FLAGS {
        command.arg(flag);
    }
    command.arg(&source).arg("-o").arg(&output);
    let result = command.output().map_err(|err| {
        format!(
            "failed to launch {} for {}: {err}",
            nvcc.display(),
            target.output
        )
    })?;
    if !result.status.success() {
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        return Err(format!(
            "nvcc failed compiling {} -> {} ({}):\n{}{}",
            source.display(),
            output.display(),
            result.status,
            stdout,
            stderr
        )
        .into());
    }
    Ok(())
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
                "build `infer-cuda-kernels` with feature `tile`",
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
