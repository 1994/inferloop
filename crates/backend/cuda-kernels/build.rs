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
const KERNELS_DIR: &str = "kernels";
const INCLUDE_DIR: &str = "../kernel-api/include";
const SHARED_HEADER: &str = "../kernel-api/include/infer_math.h";
const FLASHINFER_INCLUDE_DIR: &str = "third_party/flashinfer/include";
const FLASHINFER_MANIFEST: &str = "third_party/flashinfer/upstream.json";
const COMMON_FLAGS: [&str; 4] = ["-O3", "--fatbin", "--compress-mode=size", "--threads=0"];
const STRICT_FP_FLAGS: [&str; 4] = [
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
];
const FLASHINFER_FLAGS: [&str; 2] = ["-std=c++17", "--use_fast_math"];
/// Preferred native SASS cubin targets embedded in each fatbin, intersected with what the active
/// `nvcc` reports via `--list-gpu-code`.
const TARGET_SMS: [u32; 7] = [75, 80, 86, 89, 90, 100, 120];
/// Architecture version introducing Turing tensor/INT8 instructions.
const SM75: u32 = 75;
/// Architecture version introducing Ampere async copy and BF16 instructions.
const SM80: u32 = 80;
/// Architecture version introducing Hopper features (PDL and thread-block clusters).
const SM90: u32 = 90;

#[derive(Clone, Copy)]
enum VirtualArch {
    /// Compile Blackwell cubins from `compute_90` to avoid cicc register inflation.
    CapSm90,
    /// Compile each cubin from its matching virtual ISA (`compute_<sm>`).
    Native,
}

#[derive(Clone, Copy)]
struct KernelTarget {
    name: &'static str,
    source: &'static str,
    min_sm: u32,
    sm90_ptx: bool,
    virtual_arch: VirtualArch,
    needs_include: bool,
    flashinfer: bool,
}

impl KernelTarget {
    const fn new(name: &'static str, source: &'static str, min_sm: u32) -> Self {
        Self {
            name,
            source,
            min_sm,
            sm90_ptx: false,
            virtual_arch: VirtualArch::CapSm90,
            needs_include: false,
            flashinfer: false,
        }
    }

    const fn with_sm90_ptx(mut self) -> Self {
        self.sm90_ptx = true;
        self
    }

    const fn with_native_arch(mut self) -> Self {
        self.virtual_arch = VirtualArch::Native;
        self
    }

    const fn with_include(mut self) -> Self {
        self.needs_include = true;
        self
    }

    const fn with_flashinfer(mut self) -> Self {
        self.flashinfer = true;
        self
    }

    fn source_path(self, kernels_dir: &Path) -> PathBuf {
        kernels_dir.join(self.name).join(self.source)
    }

    fn output_path(self, out_dir: &Path) -> PathBuf {
        out_dir.join(format!("{}.fatbin", self.name))
    }
}

const KERNEL_TARGETS: [KernelTarget; 19] = [
    KernelTarget::new("grouped-int-dot", "grouped_int_dot.cu", SM75),
    KernelTarget::new("inkling-ops", "inkling_ops.cu", SM75)
        .with_sm90_ptx()
        .with_include(),
    KernelTarget::new("expert-ops", "expert_ops.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("hyper-ops", "hyper_ops.cu", SM75).with_sm90_ptx(),
    KernelTarget::new("dense-gemv", "dense_gemv.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("core-ops", "core_ops.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("vision-ops", "vision_ops.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("draft-ops", "draft_ops.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("attention-ops", "attention_ops.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("recurrent-ops", "recurrent_ops.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("projection-ops", "projection_ops.cu", SM80).with_sm90_ptx(),
    KernelTarget::new("encoder-ops", "encoder_ops.cu", SM80),
    KernelTarget::new("image-preprocess", "preprocess_batch.cu", SM75),
    KernelTarget::new("simt-attention", "simt_attention.cu", SM80)
        .with_sm90_ptx()
        .with_native_arch(),
    KernelTarget::new("shared-attention", "shared_attention.cu", SM80)
        .with_sm90_ptx()
        .with_native_arch(),
    KernelTarget::new("vector-attention", "vector_attention.cu", SM80)
        .with_sm90_ptx()
        .with_native_arch(),
    KernelTarget::new("vector-attention-combined", "v-combined.cu", SM80)
        .with_sm90_ptx()
        .with_native_arch(),
    KernelTarget::new("flashinfer-prefill", "flashinfer_prefill.cu", SM80)
        .with_sm90_ptx()
        .with_native_arch()
        .with_flashinfer(),
    KernelTarget::new("flashinfer-qsa", "flashinfer_qsa.cu", SM80)
        .with_sm90_ptx()
        .with_native_arch()
        .with_flashinfer(),
];

fn main() -> BuildResult<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_TILE");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_FATBIN");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    emit_flashinfer_metadata(&manifest_dir)?;
    let wants_fatbins = env::var_os("CARGO_FEATURE_TILE").is_some()
        || env::var_os("CARGO_FEATURE_FATBIN").is_some();
    if env::var("CARGO_CFG_TARGET_OS")? != "linux" || !wants_fatbins {
        return Ok(());
    }
    for var in [
        "CUDA_NVCC",
        "CUDA_TOOLKIT_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let kernels_dir = manifest_dir.join(KERNELS_DIR);
    let include_dir = manifest_dir.join(INCLUDE_DIR);
    let flashinfer_include = manifest_dir.join(FLASHINFER_INCLUDE_DIR);
    ensure_flashinfer_headers(&flashinfer_include)?;
    emit_rerun_sources(&manifest_dir, &kernels_dir, &flashinfer_include)?;

    let nvcc = find_nvcc()?;
    let supported_sms = supported_gpu_codes(&nvcc)?;
    if !supported_sms.contains(&SM90) {
        return Err(format!(
            "{} does not report sm_{SM90} in `--list-gpu-code`; install CUDA Toolkit 13.2+",
            nvcc.display()
        )
        .into());
    }

    let results: Vec<BuildResult<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(KERNEL_TARGETS.len());
        for target in KERNEL_TARGETS {
            let nvcc = &nvcc;
            let kernels_dir = &kernels_dir;
            let out_dir = &out_dir;
            let include_dir = &include_dir;
            let flashinfer_include = &flashinfer_include;
            let supported_sms = &supported_sms;
            handles.push(scope.spawn(move || {
                compile_target(
                    nvcc,
                    kernels_dir,
                    out_dir,
                    include_dir,
                    flashinfer_include,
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
        result?;
    }
    Ok(())
}

fn emit_rerun_sources(
    manifest_dir: &Path,
    kernels_dir: &Path,
    flashinfer_include: &Path,
) -> BuildResult<()> {
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join(SHARED_HEADER).display()
    );
    emit_rerun_tree(flashinfer_include)?;
    for target in KERNEL_TARGETS {
        println!(
            "cargo:rerun-if-changed={}",
            target.source_path(kernels_dir).display()
        );
    }
    Ok(())
}

fn emit_rerun_tree(dir: &Path) -> BuildResult<()> {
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

fn gencode_specs(target: KernelTarget, supported_sms: &BTreeSet<u32>) -> BuildResult<Vec<String>> {
    let cubins: Vec<u32> = TARGET_SMS
        .into_iter()
        .filter(|&sm| sm >= target.min_sm && supported_sms.contains(&sm))
        .collect();
    let Some(&lowest) = cubins.first() else {
        return Err(format!(
            "nvcc supports no target SM >= {} for {}",
            target.min_sm, target.name
        )
        .into());
    };
    let mut specs = Vec::with_capacity(cubins.len());
    for sm in cubins {
        let virtual_arch = match target.virtual_arch {
            VirtualArch::CapSm90 => sm.min(SM90),
            VirtualArch::Native => sm,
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
    kernels_dir: &Path,
    out_dir: &Path,
    include_dir: &Path,
    flashinfer_include: &Path,
    supported_sms: &BTreeSet<u32>,
    target: KernelTarget,
) -> BuildResult<()> {
    let source = target.source_path(kernels_dir);
    let output = target.output_path(out_dir);
    let specs = gencode_specs(target, supported_sms)?;
    let mut command = Command::new(nvcc);
    for flag in COMMON_FLAGS {
        command.arg(flag);
    }
    if target.flashinfer {
        for flag in FLASHINFER_FLAGS {
            command.arg(flag);
        }
        command.arg("-I").arg(flashinfer_include);
    } else {
        for flag in STRICT_FP_FLAGS {
            command.arg(flag);
        }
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
            target.name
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
