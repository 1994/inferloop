//! Compile the active hand-written CUDA C++ kernel sources into compressed multi-architecture
//! fatbins during Linux `tile` builds.
//!
//! Each fatbin embeds precompiled native SASS cubins for supported SM architectures (eliminating
//! runtime JIT latency on Turing through Blackwell) alongside portable PTX for forward
//! compatibility on unlisted and future GPUs.

use std::collections::BTreeSet;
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
const OPT_FLAGS: [&str; 8] = [
    "-O3",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "--fatbin",
    "--compress-mode=size",
    "--threads=0",
];
/// Preferred native SASS cubin targets embedded in each fatbin, intersected with what the active
/// `nvcc` reports via `--list-gpu-code`.
const TARGET_SMS: [u32; 7] = [75, 80, 86, 89, 90, 100, 120];
/// Architecture version introducing Hopper features (PDL and thread-block clusters).
const SM90: u32 = 90;

struct KernelTarget {
    source: &'static str,
    output: &'static str,
    min_sm: u32,
    sm90_ptx: bool,
    cap_virtual_arch_sm90: bool,
    needs_include: bool,
}

const KERNEL_TARGETS: [KernelTarget; 11] = [
    KernelTarget {
        source: "../cuda/kernels/grouped-int-dot/grouped_int_dot.cu",
        output: "grouped-int-dot.fatbin",
        min_sm: 75,
        sm90_ptx: false,
        cap_virtual_arch_sm90: true,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/inkling-ops/inkling_ops.cu",
        output: "inkling-ops.fatbin",
        min_sm: 75,
        sm90_ptx: true,
        cap_virtual_arch_sm90: true,
        needs_include: true,
    },
    KernelTarget {
        source: "../cuda/kernels/expert-ops/expert_ops.cu",
        output: "expert-ops.fatbin",
        min_sm: 80,
        sm90_ptx: true,
        cap_virtual_arch_sm90: true,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/hyper-ops/hyper_ops.cu",
        output: "hyper-ops.fatbin",
        min_sm: 75,
        sm90_ptx: true,
        cap_virtual_arch_sm90: true,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/dense-gemv/dense_gemv.cu",
        output: "dense-gemv.fatbin",
        min_sm: 80,
        sm90_ptx: true,
        cap_virtual_arch_sm90: true,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/encoder-ops/encoder_ops.cu",
        output: "encoder-ops.fatbin",
        min_sm: 80,
        sm90_ptx: false,
        cap_virtual_arch_sm90: true,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/image-preprocess/preprocess_batch.cu",
        output: "image-preprocess.fatbin",
        min_sm: 75,
        sm90_ptx: false,
        cap_virtual_arch_sm90: true,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/simt-attention/simt_attention.cu",
        output: "simt-attention.fatbin",
        min_sm: 80,
        sm90_ptx: true,
        cap_virtual_arch_sm90: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/shared-attention/shared_attention.cu",
        output: "shared-attention.fatbin",
        min_sm: 80,
        sm90_ptx: true,
        cap_virtual_arch_sm90: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/vector-attention/vector_attention.cu",
        output: "vector-attention.fatbin",
        min_sm: 80,
        sm90_ptx: true,
        cap_virtual_arch_sm90: false,
        needs_include: false,
    },
    KernelTarget {
        source: "../cuda/kernels/vector-attention-combined/v-combined.cu",
        output: "vector-attention-combined.fatbin",
        min_sm: 80,
        sm90_ptx: true,
        cap_virtual_arch_sm90: false,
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
    let supported_sms = supported_gpu_codes(&nvcc).map_err(|err| -> Box<dyn Error> { err })?;
    if !supported_sms.contains(&SM90) {
        return Err(format!(
            "{} does not report sm_{SM90} in `--list-gpu-code`; install CUDA Toolkit 13.2+",
            nvcc.display()
        )
        .into());
    }

    let results: Vec<BuildResult<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(KERNEL_TARGETS.len());
        for target in &KERNEL_TARGETS {
            let nvcc = &nvcc;
            let manifest_dir = &manifest_dir;
            let out_dir = &out_dir;
            let include_dir = &include_dir;
            let supported_sms = &supported_sms;
            handles.push(scope.spawn(move || {
                compile_target(
                    nvcc,
                    manifest_dir,
                    out_dir,
                    include_dir,
                    supported_sms,
                    target,
                )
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
    for target in KERNEL_TARGETS {
        println!(
            "cargo:rerun-if-changed={}",
            manifest_dir.join(target.source).display()
        );
    }
}

fn supported_gpu_codes(nvcc: &Path) -> BuildResult<BTreeSet<u32>> {
    let output = Command::new(nvcc)
        .arg("--list-gpu-code")
        .output()
        .map_err(|err| format!("failed to launch {} --list-gpu-code: {err}", nvcc.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "{} --list-gpu-code failed ({}): {stderr}",
            nvcc.display(),
            output.status
        )
        .into());
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut codes = BTreeSet::new();
    for line in stdout.lines() {
        if let Some(rest) = line.trim().strip_prefix("sm_")
            && let Ok(code) = rest.parse::<u32>()
        {
            codes.insert(code);
        }
    }
    Ok(codes)
}

fn gencode_specs(target: &KernelTarget, supported_sms: &BTreeSet<u32>) -> BuildResult<Vec<String>> {
    let cubins: Vec<u32> = TARGET_SMS
        .into_iter()
        .filter(|&sm| sm >= target.min_sm && supported_sms.contains(&sm))
        .collect();
    let Some(&lowest) = cubins.first() else {
        return Err(format!(
            "nvcc supports no target SM >= {} for {}",
            target.min_sm, target.output
        )
        .into());
    };
    let mut specs = Vec::with_capacity(cubins.len());
    for sm in cubins {
        // Capping Blackwell cubins to `compute_90` avoids cicc's register inflation on
        // `dense_gemv`/`expert_ops`/`hyper_ops`, while the SIMT FP8 attention kernels compile
        // directly from their native virtual arch (`compute_120` on SM120) to match their
        // validated SASS schedules alongside SM90 PTX for unlisted future GPUs.
        let virtual_arch = if target.cap_virtual_arch_sm90 {
            sm.min(SM90)
        } else {
            sm
        };
        let emit_ptx = sm == lowest || (target.sm90_ptx && sm == SM90);
        if emit_ptx {
            specs.push(format!(
                "arch=compute_{virtual_arch},code=[sm_{sm},compute_{virtual_arch}]"
            ));
        } else {
            specs.push(format!("arch=compute_{virtual_arch},code=sm_{sm}"));
        }
    }
    Ok(specs)
}

fn compile_target(
    nvcc: &Path,
    manifest_dir: &Path,
    out_dir: &Path,
    include_dir: &Path,
    supported_sms: &BTreeSet<u32>,
    target: &KernelTarget,
) -> BuildResult<()> {
    let source = manifest_dir.join(target.source);
    let output = out_dir.join(target.output);
    let specs = gencode_specs(target, supported_sms)?;
    let mut command = Command::new(nvcc);
    for flag in OPT_FLAGS {
        command.arg(flag);
    }
    for spec in &specs {
        command.arg("-gencode").arg(spec);
    }
    if target.needs_include {
        command.arg("-I").arg(include_dir);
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
