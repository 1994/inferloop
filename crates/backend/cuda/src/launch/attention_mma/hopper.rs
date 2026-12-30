//! Hopper `sm_90a` WGMMA kernel loaders and `LaunchSpec` builders for FA3 and CUTLASS FMHA.
use super::catalog;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{
    Argument, Function, LaunchSpec, Module, cutlass_fmha_sm90a_image, encode_tensor_map,
    flash_attention_3_sm90a_image, flashinfer_fa3_sm90a_image,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16, ATTENTION_PREFILL_FA3_WIDE,
};
use infer_cuda_kernels::contract::fa3::{Fa3Kernel, Fa3Operands, Fa3Precision};
use infer_cuda_kernels::contract::fa3_wide::{
    CacheRows, FA3_WIDE_HEAD_DIM, Fa3WideKernel, GatherOperands,
};
use std::sync::Arc;

/// Head dimensions instantiated by Hopper `sm_90a` CUTLASS FMHA kernels.
const HEAD_DIM_192: usize = 192;
/// Cooperative thread count for CUTLASS FMHA `sm_90a` (`2` warpgroups = `256` threads).
pub const CUTLASS_THREADS: u32 = 256;
/// Query tile rows per CUTLASS FMHA `sm_90a` CTA.
pub const CUTLASS_CTA_Q: u32 = 128;

/// `FlashInfer`'s FA3 paged prefill kernels, each with the function loaded for it.
#[derive(Clone)]
pub struct Fa3Kernels {
    kernels: Vec<(Fa3Kernel, Arc<Function>)>,
    multiprocessors: u32,
}

/// The wide-tile FA3 prefill kernels, causal and windowed, over a paged and over a gathered cache.
#[derive(Clone)]
pub struct Fa3WideKernels {
    kernels: Vec<(Fa3WideKernel, Arc<Function>)>,
    gather: Arc<Function>,
    multiprocessors: u32,
}

/// Contiguous rows a launch may overwrite with the cache it attends.
#[derive(Clone, Copy, Debug)]
pub struct GatheredCache {
    pub keys: u64,
    pub values: u64,
    /// Rows each KV head holds.
    pub capacity: u32,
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

/// Every precision and head dimension FA3 is instantiated for.
const FA3_SHAPES: [(Fa3Precision, usize); 5] = [
    (Fa3Precision::Bf16, catalog::HEAD_DIM_64),
    (Fa3Precision::Bf16, catalog::HEAD_DIM_128),
    (Fa3Precision::Bf16, catalog::HEAD_DIM_256),
    (Fa3Precision::Fp8, catalog::HEAD_DIM_128),
    (Fa3Precision::Fp8, catalog::HEAD_DIM_256),
];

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
        let kernels = FA3_SHAPES
            .into_iter()
            .flat_map(|(precision, dim)| [(precision, dim, false), (precision, dim, true)])
            .filter_map(|(precision, dim, windowed)| Fa3Kernel::new(precision, dim, windowed))
            .map(|kernel| {
                let function = load_fn(&module, &kernel.symbol(), kernel.shared_memory())?;
                Ok((kernel, function))
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            kernels,
            multiprocessors: device.profile()?.multiprocessors,
        }))
    }

    /// Build the launch of upstream's paged prefill at head dimension `dim` over pages of
    /// the catalog's KV page size. Call it while the recording that takes the launch is open: encoding
    /// the query copy needs the device context.
    ///
    /// # Errors
    /// Rejects dimensions no kernel covers, invalid head counts, or a failed encoding.
    pub fn build_launch(
        &self,
        stream: usize,
        precision: Fa3Precision,
        dim: usize,
        args: PagedLaunchArgs,
    ) -> Result<LaunchSpec> {
        let wanted = Fa3Kernel::new(precision, dim, args.window_left >= 0);
        let (kernel, function) = self
            .kernels
            .iter()
            .find(|(kernel, _)| Some(*kernel) == wanted)
            .ok_or_else(|| Error::unsupported(format!("no FA3 {precision:?} kernel for {dim}")))?;
        let operands = Fa3Operands {
            lse: 0,
            ..args.operands()?
        };
        let descriptor = encode_tensor_map(&kernel.query_map(&operands))?;
        let grid = kernel.grid(self.multiprocessors, args.lanes, operands.heads);
        let launch = LaunchSpec::grid_1d(Arc::clone(function), grid, kernel.threads(), Vec::new())
            .pinned_to_stream(stream)
            .with_shared_mem(kernel.shared_memory());
        Ok(kernel
            .parameters(&operands, &descriptor)
            .into_iter()
            .fold(launch, LaunchSpec::with_struct_argument))
    }
}

impl Fa3WideKernels {
    /// Load the wide-tile fatbin when running on Hopper (`sm_90`).
    ///
    /// # Errors
    /// Returns an error if the fatbin fails to load or resolve symbols on `sm_90`.
    pub fn load(device: &CudaDevice) -> Result<Option<Self>> {
        if !device.target().admits(&ATTENTION_PREFILL_FA3_WIDE) {
            return Ok(None);
        }
        let Some(image) = flash_attention_3_sm90a_image() else {
            return Ok(None);
        };
        let module = device.tile().load_image(image).map_err(device_error)?;
        let kernels = [CacheRows::Paged, CacheRows::Gathered]
            .into_iter()
            .flat_map(|rows| [false, true].map(|windowed| Fa3WideKernel::new(windowed, rows)))
            .map(|kernel| {
                let function = load_fn(&module, kernel.symbol(), kernel.shared_memory())?;
                Ok((kernel, function))
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            kernels,
            gather: module
                .function(GatherOperands::SYMBOL)
                .map(Arc::new)
                .map_err(device_error)?,
            multiprocessors: device.profile()?.multiprocessors,
        }))
    }

    /// Build the launches that gather the attended rows of a paged BF16 cache into `gathered` and
    /// attend them there. Call it while the recording that takes the launches is open: encoding the
    /// cache copies needs the device context.
    ///
    /// # Errors
    /// Rejects what [`Self::build_launch`] rejects, or a failed encoding.
    pub fn build_gathered_launches(
        &self,
        stream: usize,
        dim: usize,
        args: PagedLaunchArgs,
        gathered: GatheredCache,
    ) -> Result<[LaunchSpec; 2]> {
        let operands = GatherOperands {
            source_capacity: args.capacity,
            capacity: gathered.capacity,
            kv_heads: args.head_counts()?.1,
        };
        let gather = LaunchSpec::grid_1d(
            Arc::clone(&self.gather),
            operands.grid(self.multiprocessors),
            GatherOperands::THREADS,
            vec![
                Argument::Address(args.k_ptr),
                Argument::Address(args.v_ptr),
                Argument::Address(args.page_table_ptr),
                Argument::Address(args.used_ptr),
                Argument::Address(gathered.keys),
                Argument::Address(gathered.values),
                Argument::U32(operands.source_capacity),
                Argument::U32(operands.capacity),
                Argument::U32(operands.kv_heads),
                Argument::I32(args.window_left),
            ],
        )
        .pinned_to_stream(stream);
        let contiguous = PagedLaunchArgs {
            k_ptr: gathered.keys,
            v_ptr: gathered.values,
            page_table_ptr: 0,
            capacity: gathered.capacity,
            ..args
        };
        let attend = self.build(stream, dim, contiguous, CacheRows::Gathered)?;
        Ok([gather, attend])
    }

    /// Build the launch over a BF16 cache in pages of the catalog's KV page size.
    ///
    /// # Errors
    /// Rejects other head dimensions, invalid head counts, and a missing log-sum-exp buffer,
    /// which these kernels always write.
    pub fn build_launch(
        &self,
        stream: usize,
        dim: usize,
        args: PagedLaunchArgs,
    ) -> Result<LaunchSpec> {
        self.build(stream, dim, args, CacheRows::Paged)
    }

    fn build(
        &self,
        stream: usize,
        dim: usize,
        args: PagedLaunchArgs,
        rows: CacheRows,
    ) -> Result<LaunchSpec> {
        if dim != FA3_WIDE_HEAD_DIM {
            return Err(Error::unsupported(format!("no wide FA3 kernel for {dim}")));
        }
        if args.lse_ptr == 0 {
            return Err(Error::invalid("wide FA3 needs a log-sum-exp buffer"));
        }
        let operands = args.operands()?;
        let wanted = Fa3WideKernel::new(args.window_left >= 0, rows);
        let (kernel, function) = self
            .kernels
            .iter()
            .find(|(kernel, _)| *kernel == wanted)
            .ok_or_else(|| Error::invariant("a wide FA3 kernel was not loaded"))?;
        let copies = match kernel.cache_maps(&operands) {
            Some([keys, values]) => Some([encode_tensor_map(&keys)?, encode_tensor_map(&values)?]),
            None => None,
        };
        let grid = kernel.grid(self.multiprocessors, &operands);
        Ok(
            LaunchSpec::grid_1d(Arc::clone(function), grid, kernel.threads(), Vec::new())
                .pinned_to_stream(stream)
                .with_shared_mem(kernel.shared_memory())
                .with_struct_argument(kernel.parameters(&operands, copies.as_ref())),
        )
    }
}

impl PagedLaunchArgs {
    fn operands(&self) -> Result<Fa3Operands> {
        let (heads, kv_heads) = self.head_counts()?;
        Ok(Fa3Operands {
            query: self.q_ptr,
            keys: self.k_ptr,
            values: self.v_ptr,
            pages: self.page_table_ptr,
            output: self.o_ptr,
            lse: self.lse_ptr,
            used: self.used_ptr,
            lanes: self.lanes,
            heads,
            kv_heads,
            capacity: self.capacity,
            window_left: self.window_left,
            sm_scale: self.sm_scale,
        })
    }

    /// Query and KV head counts, with every KV head serving a whole group of query heads.
    fn head_counts(&self) -> Result<(u32, u32)> {
        if self.heads <= 0 || self.kv_heads <= 0 || self.heads % self.kv_heads != 0 {
            return Err(Error::invalid("invalid Hopper attention head counts"));
        }
        let convert = |value| u32::try_from(value).map_err(|_| Error::invalid("head count"));
        Ok((convert(self.heads)?, convert(self.kv_heads)?))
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
    let (heads, grid_z) = args.head_counts()?;
    let grid_x = args
        .lanes
        .saturating_mul(heads / grid_z)
        .div_ceil(cta_q)
        .max(1);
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
