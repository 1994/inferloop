//! Hopper `sm_90a` WGMMA kernel loaders and `LaunchSpec` builders for FA3 and CUTLASS FMHA.
use super::catalog;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{
    Argument, Function, LaunchSpec, Module, cutlass_fmha_sm90a_image, flashinfer_fa3_sm90a_image,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16,
};
use std::sync::Arc;

/// Paged KV block sizes supported by Hopper `sm_90a` FA3 kernels.
const PAGE_16: usize = 16;
const PAGE_32: usize = 32;
/// Head dimensions instantiated by Hopper `sm_90a` CUTLASS FMHA kernels.
const HEAD_DIM_192: usize = 192;
/// Warpgroup thread count for FA3 (`1` warpgroup = `128` threads).
pub const FA3_THREADS: u32 = 128;
/// Query tile rows per FA3 CTA.
pub const FA3_CTA_Q: u32 = 64;
/// Cooperative thread count for CUTLASS FMHA `sm_90a` (`2` warpgroups = `256` threads).
pub const CUTLASS_THREADS: u32 = 256;
/// Query tile rows per CUTLASS FMHA `sm_90a` CTA.
pub const CUTLASS_CTA_Q: u32 = 128;

/// Loaded Hopper `sm_90a` FA3 paged prefill kernels (`page_size = 16` and `32`).
#[derive(Clone)]
pub struct Fa3Kernels {
    bf16_d64_p16: Arc<Function>,
    bf16_d64_p32: Arc<Function>,
    bf16_d128_p16: Arc<Function>,
    bf16_d128_p32: Arc<Function>,
    bf16_d256_p16: Arc<Function>,
    bf16_d256_p32: Arc<Function>,
    fp8_d128_p16: Arc<Function>,
    fp8_d128_p32: Arc<Function>,
    fp8_d256_p16: Arc<Function>,
    fp8_d256_p32: Arc<Function>,
}

/// Loaded Hopper `sm_90a` CUTLASS FMHA kernels for `(64,64)`, `(128,128)`, and `(192,128)`.
#[derive(Clone)]
pub struct CutlassFmhaKernels {
    qk64_vo64: Arc<Function>,
    qk128_vo128: Arc<Function>,
    qk192_vo128: Arc<Function>,
}

/// Operands passed to any Hopper `sm_90a` paged attention launch.
#[derive(Clone, Copy, Debug)]
pub struct PagedLaunchArgs {
    pub q_ptr: u64,
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub page_table_ptr: u64,
    pub o_ptr: u64,
    pub lse_ptr: u64,
    pub used_ptr: u64,
    pub capacity: u32,
    pub lanes: u32,
    pub heads: i32,
    pub kv_heads: i32,
    pub window_left: i32,
    pub sm_scale: f32,
}

fn load_fn(module: &Module, name: &str, smem_bytes: u32) -> Result<Arc<Function>> {
    module
        .function_with_shared_memory(name, smem_bytes)
        .map(Arc::new)
        .map_err(device_error)
}

impl Fa3Kernels {
    /// Load the `sm_90a` FA3 fatbin when running on Hopper (`sm_90`).
    ///
    /// # Errors
    /// Returns an error if the fatbin fails to load or resolve symbols on `sm_90`.
    pub fn load(device: &CudaDevice) -> Result<Option<Self>> {
        if !device.target().admits(&ATTENTION_PREFILL_FA3_BF16) {
            return Ok(None);
        }
        let Some(image) = flashinfer_fa3_sm90a_image() else {
            return Ok(None);
        };
        let module = device.tile().load_image(image).map_err(device_error)?;
        Ok(Some(Self {
            bf16_d64_p16: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_bf16_d64_p16",
                catalog::FA3_BF16_SMEM_D64,
            )?,
            bf16_d64_p32: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_bf16_d64_p32",
                catalog::FA3_BF16_SMEM_D64,
            )?,
            bf16_d128_p16: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_bf16_d128_p16",
                catalog::FA3_BF16_SMEM_D128,
            )?,
            bf16_d128_p32: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_bf16_d128_p32",
                catalog::FA3_BF16_SMEM_D128,
            )?,
            bf16_d256_p16: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_bf16_d256_p16",
                catalog::FA3_BF16_SMEM_D256,
            )?,
            bf16_d256_p32: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_bf16_d256_p32",
                catalog::FA3_BF16_SMEM_D256,
            )?,
            fp8_d128_p16: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_fp8_d128_p16",
                catalog::FA3_FP8_SMEM_D128,
            )?,
            fp8_d128_p32: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_fp8_d128_p32",
                catalog::FA3_FP8_SMEM_D128,
            )?,
            fp8_d256_p16: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_fp8_d256_p16",
                catalog::FA3_FP8_SMEM_D256,
            )?,
            fp8_d256_p32: load_fn(
                &module,
                "fa3_sm90a_prefill_paged_fp8_d256_p32",
                catalog::FA3_FP8_SMEM_D256,
            )?,
        }))
    }

    /// Build a BF16 FA3 `LaunchSpec` for `dim` in `{64, 128, 256}` and `page_size` in `{16, 32}`.
    ///
    /// # Errors
    /// Rejects unsupported `(dim, page_size)` or invalid head counts.
    pub fn build_bf16_launch(
        &self,
        stream: usize,
        dim: usize,
        page_size: usize,
        args: PagedLaunchArgs,
    ) -> Result<LaunchSpec> {
        let (func, smem) = match (dim, page_size) {
            (catalog::HEAD_DIM_64, PAGE_16) => (&self.bf16_d64_p16, catalog::FA3_BF16_SMEM_D64),
            (catalog::HEAD_DIM_64, PAGE_32) => (&self.bf16_d64_p32, catalog::FA3_BF16_SMEM_D64),
            (catalog::HEAD_DIM_128, PAGE_16) => (&self.bf16_d128_p16, catalog::FA3_BF16_SMEM_D128),
            (catalog::HEAD_DIM_128, PAGE_32) => (&self.bf16_d128_p32, catalog::FA3_BF16_SMEM_D128),
            (catalog::HEAD_DIM_256, PAGE_16) => (&self.bf16_d256_p16, catalog::FA3_BF16_SMEM_D256),
            (catalog::HEAD_DIM_256, PAGE_32) => (&self.bf16_d256_p32, catalog::FA3_BF16_SMEM_D256),
            _ => {
                return Err(Error::unsupported(format!(
                    "FA3 BF16 does not support dim={dim}, page_size={page_size}"
                )));
            }
        };
        build_spec(func, FA3_CTA_Q, FA3_THREADS, smem, stream, args)
    }

    /// Build an FP8 FA3 `LaunchSpec` for `dim` in `{128, 256}` and `page_size` in `{16, 32}`.
    ///
    /// # Errors
    /// Rejects unsupported `(dim, page_size)` or invalid head counts.
    pub fn build_fp8_launch(
        &self,
        stream: usize,
        dim: usize,
        page_size: usize,
        args: PagedLaunchArgs,
    ) -> Result<LaunchSpec> {
        let (func, smem) = match (dim, page_size) {
            (catalog::HEAD_DIM_128, PAGE_16) => (&self.fp8_d128_p16, catalog::FA3_FP8_SMEM_D128),
            (catalog::HEAD_DIM_128, PAGE_32) => (&self.fp8_d128_p32, catalog::FA3_FP8_SMEM_D128),
            (catalog::HEAD_DIM_256, PAGE_16) => (&self.fp8_d256_p16, catalog::FA3_FP8_SMEM_D256),
            (catalog::HEAD_DIM_256, PAGE_32) => (&self.fp8_d256_p32, catalog::FA3_FP8_SMEM_D256),
            _ => {
                return Err(Error::unsupported(format!(
                    "FA3 FP8 does not support dim={dim}, page_size={page_size}"
                )));
            }
        };
        build_spec(func, FA3_CTA_Q, FA3_THREADS, smem, stream, args)
    }
}

impl CutlassFmhaKernels {
    /// Load the `sm_90a` CUTLASS FMHA fatbin when running on Hopper (`sm_90`).
    ///
    /// # Errors
    /// Returns an error if the fatbin fails to load or resolve symbols on `sm_90`.
    pub fn load(device: &CudaDevice) -> Result<Option<Self>> {
        if !device
            .target()
            .admits(&ATTENTION_PREFILL_CUTLASS_FMHA_SM90A)
        {
            return Ok(None);
        }
        let Some(image) = cutlass_fmha_sm90a_image() else {
            return Ok(None);
        };
        let module = device.tile().load_image(image).map_err(device_error)?;
        Ok(Some(Self {
            qk64_vo64: load_fn(
                &module,
                "cutlass_fmha_sm90a_paged_bf16_qk64_vo64",
                catalog::CUTLASS_SMEM_64_64,
            )?,
            qk128_vo128: load_fn(
                &module,
                "cutlass_fmha_sm90a_paged_bf16_qk128_vo128",
                catalog::CUTLASS_SMEM_128_128,
            )?,
            qk192_vo128: load_fn(
                &module,
                "cutlass_fmha_sm90a_paged_bf16_qk192_vo128",
                catalog::CUTLASS_SMEM_192_128,
            )?,
        }))
    }

    /// Build a CUTLASS FMHA `LaunchSpec` for `(qk_dim, vo_dim)` in `{(64,64),(128,128),(192,128)}`.
    ///
    /// # Errors
    /// Rejects unsupported dimension pairs or invalid head counts.
    pub fn build_launch(
        &self,
        stream: usize,
        qk_dim: usize,
        vo_dim: usize,
        args: PagedLaunchArgs,
    ) -> Result<LaunchSpec> {
        let (func, smem) = match (qk_dim, vo_dim) {
            (catalog::HEAD_DIM_64, catalog::HEAD_DIM_64) => {
                (&self.qk64_vo64, catalog::CUTLASS_SMEM_64_64)
            }
            (catalog::HEAD_DIM_128, catalog::HEAD_DIM_128) => {
                (&self.qk128_vo128, catalog::CUTLASS_SMEM_128_128)
            }
            (HEAD_DIM_192, catalog::HEAD_DIM_128) => {
                (&self.qk192_vo128, catalog::CUTLASS_SMEM_192_128)
            }
            _ => {
                return Err(Error::unsupported(format!(
                    "CUTLASS FMHA sm_90a does not support ({qk_dim}, {vo_dim})"
                )));
            }
        };
        build_spec(func, CUTLASS_CTA_Q, CUTLASS_THREADS, smem, stream, args)
    }
}

fn build_spec(
    func: &Arc<Function>,
    cta_q: u32,
    threads: u32,
    smem_bytes: u32,
    stream: usize,
    args: PagedLaunchArgs,
) -> Result<LaunchSpec> {
    if args.heads <= 0 || args.kv_heads <= 0 || args.heads % args.kv_heads != 0 {
        return Err(Error::invalid("invalid Hopper attention head counts"));
    }
    let group_size = u32::try_from(args.heads / args.kv_heads)
        .map_err(|_| Error::invalid("group size overflow"))?;
    let grid_z = u32::try_from(args.kv_heads).map_err(|_| Error::invalid("kv_heads overflow"))?;
    let grid_x = args.lanes.saturating_mul(group_size).div_ceil(cta_q).max(1);
    Ok(LaunchSpec::new(
        Arc::clone(func),
        (grid_x, 1, grid_z),
        (threads, 1, 1),
        vec![
            Argument::Address(args.q_ptr),
            Argument::Address(args.k_ptr),
            Argument::Address(args.v_ptr),
            Argument::Address(args.page_table_ptr),
            Argument::Address(args.o_ptr),
            Argument::Address(args.lse_ptr),
            Argument::Address(args.used_ptr),
            Argument::U32(args.capacity),
            Argument::I32(args.heads),
            Argument::I32(args.kv_heads),
            Argument::I32(args.window_left),
            Argument::F32(args.sm_scale),
        ],
    )
    .pinned_to_stream(stream)
    .with_shared_mem(smem_bytes))
}
