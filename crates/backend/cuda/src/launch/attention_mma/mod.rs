//! In-repo `FlashInfer` FA2 prefill: GPU page gathering, Tensor-Core MMA, then F32 readout.
//!
//! The BF16 and FP16 profiles are distinct from canonical F32 exact attention.
pub mod catalog;
pub mod f16;
pub mod hopper;
pub mod ragged;
mod scratch;
use super::attention_oxide::{Geometry, owners};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{
    Allocation, Argument, Function, LaunchSpec, Module, cutlass_fmha_sm90a_image,
    flash_attention_3_sm90a_image, flashinfer_fa3_sm90a_image, flashinfer_prefill_image,
};
use catalog::Variant;
use infer_core::digest::lower_hex;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_FLASHINFER_BF16, ATTENTION_PREFILL_FLASHINFER_F16,
};
use infer_cuda_kernels::contract::fa3::Fa3Precision;
use infer_cuda_kernels::contract::{DecodeBf16Buffers, Owner};
use infer_cuda_kernels::contract::{DecodeBuffers, KvBuffers, Recording};
use infer_ir::DType;
use infer_ir::KvCacheEncoding;
use infer_ir::NVFP4_KV_BLOCK;
use infer_ir::kernel_catalog::KernelCell;
use std::iter::once;
use std::sync::Arc;

const THREADS: u32 = 256;
const RESIDENT_BLOCKS_PER_SM: u32 = 8;
const CTA_TILE_Q: u32 = 64;
const PREFILL_WARPS_Q: u32 = 4;
const WARP_THREADS: u32 = 32;
/// BF16 elements zeroed per 128-bit `uint4` store in `zero_fi_inactive_bf16`.
const ZERO_INACTIVE_VEC_ELEMS: usize = 8;
/// Maximum launches emitted by one direct-BF16 prefill recording (`prepare_used`,
/// the gather of a gathered prefill, `prefill`, `zero_inactive`).
const BF16_MAX_LAUNCHES: usize = 4;
/// Version of the `FlashInfer` host launch contract.
const HOST_CONTRACT: &str = "flashinfer-prefill-launch-v4";
/// Version of the F32-cache bridge contract.
const F32_HOST_CONTRACT: &str = "flashinfer-prefill-f32-launch-v1";

/// Arithmetic of one `FlashInfer` attention support instance. The draft program stays on BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arithmetic {
    Bf16,
    F16,
}

/// Whether [`Support::record_bf16`] launches `prepare_fi_used` or reuses the `used` header
/// already populated earlier in the same graph capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsedHeader {
    /// Emit `prepare_fi_used` immediately before the prefill kernel.
    Emit,
    /// Reuse `scratch.used` already written for the same `(metadata, rows, lanes)` in this graph.
    Prepared,
}

impl Arithmetic {
    /// The `FlashInfer` prefill cell computing in this arithmetic.
    #[must_use]
    pub const fn cell(self) -> &'static KernelCell {
        match self {
            Self::Bf16 => &ATTENTION_PREFILL_FLASHINFER_BF16,
            Self::F16 => &ATTENTION_PREFILL_FLASHINFER_F16,
        }
    }
}

#[derive(Clone)]
struct PagedBf16Kernels {
    prepare_q: Arc<Function>,
    prepare_used: Arc<Function>,
    zero_inactive: Arc<Function>,
    prefill_d64: Arc<Function>,
    prefill_d128: Arc<Function>,
    prefill_d256: Arc<Function>,
}

#[derive(Clone)]
struct PagedFp8Kernels {
    prepare_q: Arc<Function>,
    /// Quantizes Q and decodes an NVFP4 cache into FP8 staging pages.
    prepare_nvfp4: Arc<Function>,
    finish_scaled: Arc<Function>,
    prefill_d128: Arc<Function>,
    prefill_d256: Arc<Function>,
}

impl PagedFp8Kernels {
    fn load(
        module: &Module,
        arithmetic: Arithmetic,
        supports_fp8_mma: bool,
    ) -> Result<Option<Self>> {
        if arithmetic != Arithmetic::Bf16 || !supports_fp8_mma {
            return Ok(None);
        }
        Ok(Some(Self {
            prepare_q: Arc::new(module.function("prepare_fi_q_fp8").map_err(device_error)?),
            prepare_nvfp4: Arc::new(
                module
                    .function("prepare_fi_nvfp4_fp8")
                    .map_err(device_error)?,
            ),
            finish_scaled: Arc::new(
                module
                    .function("finish_fi_bf16_scaled")
                    .map_err(device_error)?,
            ),
            prefill_d128: Arc::new(
                module
                    .function_with_shared_memory(
                        "fi_prefill_paged_fp8_d128",
                        catalog::SMEM_FP8_D128_BYTES,
                    )
                    .map_err(device_error)?,
            ),
            prefill_d256: Arc::new(
                module
                    .function_with_shared_memory(
                        "fi_prefill_paged_fp8_d256",
                        catalog::SMEM_FP8_D256_BYTES,
                    )
                    .map_err(device_error)?,
            ),
        }))
    }
}

pub struct Support {
    arithmetic: Arithmetic,
    prepare_fp8: Arc<Function>,
    prepare_f32: Option<Arc<Function>>,
    prepare_bf16: Option<Arc<Function>>,
    finish: Arc<Function>,
    prefill_d64: Arc<Function>,
    prefill_d128: Arc<Function>,
    prefill_d256: Arc<Function>,
    paged_bf16: Option<PagedBf16Kernels>,
    paged_fp8: Option<PagedFp8Kernels>,
    hopper: HopperKernels,
    ragged: Option<ragged::RaggedKernels>,
    /// Page `i` maps to page `i`: the table of NVFP4 caches staged at logical positions.
    staged_pages: Option<Allocation<i32>>,
    scratch: scratch::Scratch,
    stream: usize,
    grid: u32,
    capacity: usize,
    lanes: usize,
    q_width: usize,
    kv_width: usize,
}

/// What the NVFP4 staging kernel divides decoded values by, matching `NVFP4_STAGE_DIVISOR` in
/// `flashinfer_prefill.cu`: the paged FP8 launch multiplies its scales back by it.
const NVFP4_STAGE_DIVISOR: f32 = 8.0;

fn rejected() -> Error {
    device_error("selected MMA cannot record these operands")
}

impl Support {
    /// Load `flashinfer-prefill.fatbin` and allocate shared Q/K/V/O staging buffers.
    pub fn load(
        device: &CudaDevice,
        capacity: usize,
        lanes: usize,
        q_width: usize,
        kv_width: usize,
        arithmetic: Arithmetic,
    ) -> Result<Self> {
        if capacity == 0
            || !capacity.is_multiple_of(KV_BLOCK_TOKENS)
            || q_width == 0
            || kv_width == 0
            || i32::try_from(capacity).is_err()
            || i32::try_from(lanes).is_err()
        {
            return Err(Error::invalid("MMA scratch dimensions"));
        }
        let image = flashinfer_prefill_image()
            .ok_or_else(|| Error::unsupported("FlashInfer prefill fatbin requires tile build"))?;
        catalog::workspace_bytes_for(arithmetic, capacity, lanes, q_width, kv_width)?;
        let module = device.tile().load_image(image).map_err(device_error)?;
        let (prepare_fp8_name, finish_name, d64_name, d128_name, d256_name) = match arithmetic {
            Arithmetic::Bf16 => (
                "prepare_fi_fp8_bf16",
                "finish_fi_bf16",
                "fi_prefill_bf16_d64",
                "fi_prefill_bf16_d128",
                "fi_prefill_bf16_d256",
            ),
            Arithmetic::F16 => (
                "prepare_fi_fp8_f16",
                "finish_fi_f16",
                "fi_prefill_f16_d64",
                "fi_prefill_f16_d128",
                "fi_prefill_f16_d256",
            ),
        };
        let prepare_bf16 = match arithmetic {
            Arithmetic::Bf16 => Some(Arc::new(
                module
                    .function("prepare_fi_bf16_bf16")
                    .map_err(device_error)?,
            )),
            Arithmetic::F16 => None,
        };
        let load_prefill = |name, bytes| -> Result<Arc<Function>> {
            Ok(Arc::new(
                module
                    .function_with_shared_memory(name, bytes)
                    .map_err(device_error)?,
            ))
        };
        let paged_bf16 = match arithmetic {
            Arithmetic::Bf16 => Some(PagedBf16Kernels {
                prepare_q: Arc::new(module.function("prepare_fi_q_bf16").map_err(device_error)?),
                prepare_used: Arc::new(module.function("prepare_fi_used").map_err(device_error)?),
                zero_inactive: Arc::new(
                    module
                        .function("zero_fi_inactive_bf16")
                        .map_err(device_error)?,
                ),
                prefill_d64: load_prefill("fi_prefill_paged_bf16_d64", catalog::SMEM_D64_BYTES)?,
                prefill_d128: load_prefill("fi_prefill_paged_bf16_d128", catalog::SMEM_D128_BYTES)?,
                prefill_d256: load_prefill("fi_prefill_paged_bf16_d256", catalog::SMEM_D256_BYTES)?,
            }),
            Arithmetic::F16 => None,
        };
        let supports_fp8_mma = device.target().supports_compute(DType::Fp8E4M3);
        let paged_fp8 = PagedFp8Kernels::load(&module, arithmetic, supports_fp8_mma)?;
        let hopper = HopperKernels::load(device, arithmetic)?;
        let ragged = ragged::RaggedKernels::load(&module, arithmetic, supports_fp8_mma)?;
        let staged_pages = if paged_fp8.is_some() {
            let pages = i32::try_from(capacity / KV_BLOCK_TOKENS).map_err(device_error)?;
            Some(device.runtime().upload((0..pages).collect())?)
        } else {
            None
        };
        let sms = device.profile()?.multiprocessors;
        Ok(Self {
            arithmetic,
            prepare_fp8: Arc::new(module.function(prepare_fp8_name).map_err(device_error)?),
            prepare_f32: None,
            prepare_bf16,
            finish: Arc::new(module.function(finish_name).map_err(device_error)?),
            prefill_d64: load_prefill(d64_name, catalog::SMEM_D64_BYTES)?,
            prefill_d128: load_prefill(d128_name, catalog::SMEM_D128_BYTES)?,
            prefill_d256: load_prefill(d256_name, catalog::SMEM_D256_BYTES)?,
            paged_bf16,
            paged_fp8,
            hopper,
            ragged,
            staged_pages,
            scratch: scratch::Scratch::new(device, capacity, lanes, q_width, kv_width, arithmetic)?,
            stream: device.tile().stream_id(),
            grid: sms.saturating_mul(RESIDENT_BLOCKS_PER_SM).max(1),
            capacity,
            lanes,
            q_width,
            kv_width,
        })
    }

    pub fn prepare_float_cache(&mut self, device: &CudaDevice) -> Result<()> {
        if self.arithmetic != Arithmetic::Bf16 {
            return Err(Error::invalid(
                "FP16 target attention has no F32-cache bridge",
            ));
        }
        if self.prepare_f32.is_none() {
            let image = flashinfer_prefill_image().ok_or_else(|| {
                Error::unsupported("FlashInfer prefill fatbin requires tile build")
            })?;
            let module = device.tile().load_image(image).map_err(device_error)?;
            self.prepare_f32 = Some(Arc::new(
                module
                    .function("prepare_fi_f32_bf16")
                    .map_err(device_error)?,
            ));
        }
        Ok(())
    }

    pub fn prepare_variant(device: &CudaDevice, variant: Variant) -> Result<()> {
        if !Variant::candidates(&device.profile()?.architecture).contains(&variant) {
            return Err(Error::invalid("MMA variant architecture mismatch"));
        }
        // Its load failure leaves the other kernels usable, so only this check reports it.
        if matches!(variant, Variant::Fa3Wide | Variant::Fa3Gathered)
            && hopper::Fa3WideKernels::load(device)?.is_none()
        {
            return Err(Error::unsupported("wide FA3 kernels are not built"));
        }
        Ok(())
    }

    fn shape_valid(
        &self,
        cache_rows: Option<usize>,
        (heads, kv_heads, dim, lanes, capacity): Geometry,
        window: i32,
    ) -> bool {
        let Ok(win) = usize::try_from(window) else {
            return false;
        };
        catalog::geometry(heads, kv_heads, dim, lanes, win)
            && lanes <= self.lanes
            && heads * dim <= self.q_width
            && kv_heads * dim <= self.kv_width
            && cache_rows.is_some_and(|rows| capacity.min(rows) == self.capacity)
    }

    fn operands_valid(&self, b: &DecodeBuffers<'_>, shape: Geometry, window: i32) -> bool {
        let (heads, kv_heads, dim, lanes, capacity) = shape;
        self.shape_valid(b.cache.rows(), shape, window)
            && b.query.len() == lanes * heads * dim
            && (b.cache.groups, b.cache.dim) == (kv_heads, dim)
            && b.output.len() == lanes * heads * dim
            && b.metadata.len() >= catalog::METADATA_FIELDS
            && b.table.len() >= capacity / KV_BLOCK_TOKENS
    }

    /// Pure shape, cache encoding, and capacity check matching [`Self::accepts`] without
    /// inspecting live device buffers.
    #[must_use]
    pub fn accepts_shape(
        &self,
        encoding: KvCacheEncoding,
        scales: [f32; 2],
        cache_rows: Option<usize>,
        shape: Geometry,
        window: i32,
    ) -> bool {
        let (_, _, dim, _, _) = shape;
        let bridge = match (self.arithmetic, encoding) {
            (_, KvCacheEncoding::Fp8E4m3) => true,
            // Decoded into FP8 staging pages for the paged FP8 kernel, the only reader.
            (_, KvCacheEncoding::NvFp4) => {
                self.paged_fp8.is_some()
                    && self.staged_pages.is_some()
                    && catalog::fp8_paged_launch_params(dim).is_some()
            }
            (Arithmetic::Bf16, KvCacheEncoding::F32) => {
                self.prepare_f32.is_some() && scales.iter().all(|v| v.to_bits() == 1.0f32.to_bits())
            }
            (Arithmetic::Bf16, KvCacheEncoding::Bf16) => {
                self.prepare_bf16.is_some()
                    && scales.iter().all(|v| v.to_bits() == 1.0f32.to_bits())
            }
            (Arithmetic::F16, KvCacheEncoding::F32 | KvCacheEncoding::Bf16)
            | (_, KvCacheEncoding::F16) => false,
        };
        bridge
            && scales.iter().all(|v| v.is_finite() && *v > 0.0)
            && self.shape_valid(cache_rows, shape, window)
    }

    #[must_use]
    pub fn accepts(&self, b: &DecodeBuffers<'_>, shape: Geometry, window: i32) -> bool {
        self.accepts_shape(
            b.cache.buffers.encoding(),
            b.cache.scales,
            b.cache.rows(),
            shape,
            window,
        ) && self.operands_valid(b, shape, window)
    }

    /// Pure shape, cache encoding, and capacity check matching [`Self::accepts_bf16`] without
    /// inspecting live device buffers.
    #[must_use]
    pub fn accepts_bf16_shape(
        &self,
        encoding: KvCacheEncoding,
        scales: [f32; 2],
        cache_rows: Option<usize>,
        shape: Geometry,
        window: i32,
    ) -> bool {
        let (_, _, dim, _, _) = shape;
        let Some(rows) = cache_rows else {
            return false;
        };
        self.arithmetic == Arithmetic::Bf16
            && encoding == KvCacheEncoding::Bf16
            && scales.iter().all(|v| v.to_bits() == 1.0f32.to_bits())
            && self.shape_valid(Some(rows), shape, window)
            && rows
                .checked_mul(dim)
                .and_then(|value| u32::try_from(value).ok())
                .is_some()
    }

    pub fn accepts_bf16(&self, b: &DecodeBf16Buffers<'_>, shape: Geometry, window: i32) -> bool {
        let (heads, kv_heads, dim, lanes, capacity) = shape;
        self.accepts_bf16_shape(
            b.cache.buffers.encoding(),
            b.cache.scales,
            b.cache.rows(),
            shape,
            window,
        ) && b.query.len() == lanes * heads * dim
            && (b.cache.groups, b.cache.dim) == (kv_heads, dim)
            && b.output.len() == lanes * heads * dim
            && b.metadata.len() >= catalog::METADATA_FIELDS
            && b.table.len() >= capacity / KV_BLOCK_TOKENS
    }

    fn prefill_kernel(&self, dim: usize) -> Result<(&Arc<Function>, u32)> {
        let smem = catalog::shared_memory_bytes(dim)
            .ok_or_else(|| device_error("unsupported head dim"))?;
        let kernel = match dim {
            catalog::HEAD_DIM_64 => &self.prefill_d64,
            catalog::HEAD_DIM_128 => &self.prefill_d128,
            catalog::HEAD_DIM_256 => &self.prefill_d256,
            _ => return Err(device_error("unsupported head dim")),
        };
        Ok((kernel, smem))
    }

    fn build_prepare_launch(
        &self,
        b: &DecodeBuffers<'_>,
        (heads, kv_heads, dim, lanes, _capacity): Geometry,
        rows: usize,
        [q_ptr, k_ptr, v_ptr, _, used_ptr]: [u64; catalog::OPERANDS],
    ) -> Result<LaunchSpec> {
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let [keys, values] = b.cache.buffers.addresses();
        let [key_scale, value_scale] = b.cache.scales;
        let (prepare_fn, has_scales) = match (self.arithmetic, b.cache.buffers) {
            (_, KvBuffers::Fp8 { .. }) => (&self.prepare_fp8, true),
            (Arithmetic::Bf16, KvBuffers::F32 { .. }) => (
                self.prepare_f32
                    .as_ref()
                    .ok_or_else(|| device_error("F32 cache preparation missing"))?,
                false,
            ),
            (Arithmetic::Bf16, KvBuffers::Bf16 { .. }) => (
                self.prepare_bf16
                    .as_ref()
                    .ok_or_else(|| device_error("BF16 cache preparation missing"))?,
                false,
            ),
            _ => return Err(rejected()),
        };
        let mut args = vec![
            Argument::buffer(b.query),
            Argument::Address(keys),
            Argument::Address(values),
            Argument::buffer(b.metadata),
            Argument::buffer(b.table),
            Argument::Address(q_ptr),
            Argument::Address(k_ptr),
            Argument::Address(v_ptr),
            Argument::Address(used_ptr),
            Argument::U32(u32_of(rows)?),
            Argument::U32(u32_of(lanes)?),
            Argument::U32(u32_of(heads)?),
            Argument::U32(u32_of(kv_heads)?),
            Argument::U32(u32_of(dim)?),
        ];
        if has_scales {
            args.push(Argument::F32(key_scale));
            args.push(Argument::F32(value_scale));
        }
        Ok(
            LaunchSpec::grid_1d(Arc::clone(prepare_fn), self.grid, THREADS, args)
                .pinned_to_stream(self.stream),
        )
    }

    fn paged_prefill_kernel(paged: &PagedBf16Kernels, dim: usize) -> Result<(&Arc<Function>, u32)> {
        let smem = catalog::shared_memory_bytes(dim)
            .ok_or_else(|| device_error("unsupported head dim"))?;
        let kernel = match dim {
            catalog::HEAD_DIM_64 => &paged.prefill_d64,
            catalog::HEAD_DIM_128 => &paged.prefill_d128,
            catalog::HEAD_DIM_256 => &paged.prefill_d256,
            _ => return Err(device_error("unsupported head dim")),
        };
        Ok((kernel, smem))
    }

    fn build_paged_bf16_pair(
        &self,
        paged: &PagedBf16Kernels,
        b: &DecodeBuffers<'_>,
        shape: Geometry,
        rows: usize,
        (window_left, sm_scale): (i32, f32),
        ([q_ptr, _, _, o_ptr, used_ptr], [k_addr, v_addr]): ([u64; catalog::OPERANDS], [u64; 2]),
    ) -> Result<(LaunchSpec, LaunchSpec)> {
        let (heads, kv_heads, dim, lanes, _capacity) = shape;
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let i32_of = |value: usize| i32::try_from(value).map_err(device_error);
        let q_pairs = lanes * heads * (dim / 2);
        let prepare_grid = u32_of(q_pairs.div_ceil(THREADS as usize))?
            .min(self.grid)
            .max(1);
        let prepare = LaunchSpec::grid_1d(
            Arc::clone(&paged.prepare_q),
            prepare_grid,
            THREADS,
            vec![
                Argument::buffer(b.query),
                Argument::buffer(b.metadata),
                Argument::Address(q_ptr),
                Argument::Address(used_ptr),
                Argument::U32(u32_of(rows)?),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream);
        let (prefill_fn, smem_bytes) = Self::paged_prefill_kernel(paged, dim)?;
        let group_size = u32_of(heads / kv_heads)?;
        let prefill_grid_x = u32_of(lanes)?
            .saturating_mul(group_size)
            .div_ceil(CTA_TILE_Q);
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (prefill_grid_x.max(1), 1, u32_of(kv_heads)?),
            (WARP_THREADS, PREFILL_WARPS_Q, 1),
            vec![
                Argument::Address(q_ptr),
                Argument::Address(k_addr),
                Argument::Address(v_addr),
                Argument::buffer(b.table),
                Argument::Address(o_ptr),
                Argument::Address(used_ptr),
                Argument::U32(u32_of(rows)?),
                Argument::I32(i32_of(heads)?),
                Argument::I32(i32_of(kv_heads)?),
                Argument::I32(window_left),
                Argument::F32(sm_scale),
            ],
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        Ok((prepare, prefill))
    }

    fn paged_fp8_prefill_kernel(
        paged: &PagedFp8Kernels,
        dim: usize,
    ) -> Result<(&Arc<Function>, u32, u32, u32)> {
        let (tile_q, warps_kv, smem) = catalog::fp8_paged_launch_params(dim)
            .ok_or_else(|| device_error("unsupported head dim"))?;
        let kernel = match dim {
            catalog::HEAD_DIM_128 => &paged.prefill_d128,
            catalog::HEAD_DIM_256 => &paged.prefill_d256,
            _ => return Err(device_error("unsupported head dim")),
        };
        Ok((kernel, tile_q, warps_kv, smem))
    }

    fn build_paged_fp8_pair(
        &self,
        paged: &PagedFp8Kernels,
        b: &DecodeBuffers<'_>,
        shape: Geometry,
        rows: usize,
        (window_left, sm_scale): (i32, f32),
        ([q_ptr, _, _, o_ptr, used_ptr], [k_addr, v_addr]): ([u64; catalog::OPERANDS], [u64; 2]),
    ) -> Result<(LaunchSpec, LaunchSpec)> {
        let (heads, kv_heads, dim, lanes, _capacity) = shape;
        let [key_scale, _value_scale] = b.cache.scales;
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let i32_of = |value: usize| i32::try_from(value).map_err(device_error);
        let q_pairs = lanes * heads * (dim / 2);
        let prepare_grid = u32_of(q_pairs.div_ceil(THREADS as usize))?
            .min(self.grid)
            .max(1);
        let prepare = LaunchSpec::grid_1d(
            Arc::clone(&paged.prepare_q),
            prepare_grid,
            THREADS,
            vec![
                Argument::buffer(b.query),
                Argument::buffer(b.metadata),
                Argument::Address(q_ptr),
                Argument::Address(used_ptr),
                Argument::U32(u32_of(rows)?),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream);
        let (prefill_fn, tile_q, warps_kv, smem_bytes) =
            Self::paged_fp8_prefill_kernel(paged, dim)?;
        let group_size = u32_of(heads / kv_heads)?;
        let prefill_grid_x = u32_of(lanes)?.saturating_mul(group_size).div_ceil(tile_q);
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (prefill_grid_x.max(1), 1, u32_of(kv_heads)?),
            (WARP_THREADS, 1, warps_kv),
            vec![
                Argument::Address(q_ptr),
                Argument::Address(k_addr),
                Argument::Address(v_addr),
                Argument::buffer(b.table),
                Argument::Address(o_ptr),
                Argument::Address(used_ptr),
                Argument::U32(u32_of(rows)?),
                Argument::I32(i32_of(heads)?),
                Argument::I32(i32_of(kv_heads)?),
                Argument::I32(window_left),
                Argument::F32(sm_scale * key_scale),
            ],
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        Ok((prepare, prefill))
    }

    /// Decode the NVFP4 cache into FP8 staging pages and run the paged FP8 kernel over them.
    fn build_staged_nvfp4_pair(
        &self,
        paged: &PagedFp8Kernels,
        b: &DecodeBuffers<'_>,
        shape: Geometry,
        rows: usize,
        (window_left, sm_scale): (i32, f32),
        [q_ptr, k_ptr, v_ptr, o_ptr, used_ptr]: [u64; catalog::OPERANDS],
    ) -> Result<(LaunchSpec, LaunchSpec)> {
        let (heads, kv_heads, dim, lanes, _capacity) = shape;
        let staged_pages = self.staged_pages.as_ref().ok_or_else(rejected)?;
        let [key_scale, _value_scale] = b.cache.scales;
        let [keys, values] = b.cache.buffers.addresses();
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let i32_of = |value: usize| i32::try_from(value).map_err(device_error);
        let work = (lanes * heads * (dim / 2)).max(kv_heads * self.capacity * dim / NVFP4_KV_BLOCK);
        let prepare = LaunchSpec::grid_1d(
            Arc::clone(&paged.prepare_nvfp4),
            u32_of(work.div_ceil(THREADS as usize))?
                .min(self.grid)
                .max(1),
            THREADS,
            vec![
                Argument::buffer(b.query),
                Argument::Address(keys),
                Argument::Address(values),
                Argument::buffer(b.metadata),
                Argument::buffer(b.table),
                Argument::Address(q_ptr),
                Argument::Address(k_ptr),
                Argument::Address(v_ptr),
                Argument::Address(used_ptr),
                Argument::U32(u32_of(rows)?),
                Argument::U32(u32_of(self.capacity)?),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(kv_heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream);
        let (prefill_fn, tile_q, warps_kv, smem_bytes) =
            Self::paged_fp8_prefill_kernel(paged, dim)?;
        let group_size = u32_of(heads / kv_heads)?;
        let prefill_grid_x = u32_of(lanes)?.saturating_mul(group_size).div_ceil(tile_q);
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (prefill_grid_x.max(1), 1, u32_of(kv_heads)?),
            (WARP_THREADS, 1, warps_kv),
            vec![
                Argument::Address(q_ptr),
                Argument::Address(k_ptr),
                Argument::Address(v_ptr),
                Argument::Address(staged_pages.buffer().address()),
                Argument::Address(o_ptr),
                Argument::Address(used_ptr),
                Argument::U32(u32_of(self.capacity)?),
                Argument::I32(i32_of(heads)?),
                Argument::I32(i32_of(kv_heads)?),
                Argument::I32(window_left),
                Argument::F32(sm_scale * key_scale * NVFP4_STAGE_DIVISOR),
            ],
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        Ok((prepare, prefill))
    }

    fn record_legacy_contiguous(
        &self,
        b: &DecodeBuffers<'_>,
        shape: Geometry,
        rows: usize,
        window_left: i32,
        sm_scale: f32,
        pointers: [u64; catalog::OPERANDS],
    ) -> Result<(LaunchSpec, LaunchSpec)> {
        let (heads, kv_heads, dim, lanes, _capacity) = shape;
        let [q_ptr, k_ptr, v_ptr, o_ptr, used_ptr] = pointers;
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let i32_of = |value: usize| i32::try_from(value).map_err(device_error);
        let prepare = self.build_prepare_launch(b, shape, rows, pointers)?;
        let (prefill_fn, smem_bytes) = self.prefill_kernel(dim)?;
        let group_size = u32_of(heads / kv_heads)?;
        let prefill_grid_x = u32_of(lanes)?
            .saturating_mul(group_size)
            .div_ceil(CTA_TILE_Q);
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (prefill_grid_x.max(1), 1, u32_of(kv_heads)?),
            (WARP_THREADS, PREFILL_WARPS_Q, 1),
            vec![
                Argument::Address(q_ptr),
                Argument::Address(k_ptr),
                Argument::Address(v_ptr),
                Argument::Address(o_ptr),
                Argument::Address(used_ptr),
                Argument::I32(i32_of(heads)?),
                Argument::I32(i32_of(kv_heads)?),
                Argument::I32(window_left),
                Argument::F32(sm_scale),
            ],
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        Ok((prepare, prefill))
    }

    /// Record direct BF16 paged prefill without the F32 Q/O bridge.
    ///
    /// Pass [`UsedHeader::Prepared`] only when an earlier layer in the same captured graph already
    /// launched `prepare_fi_used` for identical `(metadata, cache.rows(), lanes)` without an
    /// intervening overwrite of `scratch.used`.
    /// # Errors
    /// Rejects operands the direct BF16 path does not cover or a capture failure.
    pub fn record_bf16(
        &self,
        recording: &Recording<'_>,
        b: DecodeBf16Buffers<'_>,
        shape: Geometry,
        window: i32,
        variant: Variant,
        used_header: UsedHeader,
    ) -> Result<()> {
        if !self.accepts_bf16(&b, shape, window) || self.paged_bf16.is_none() {
            return Err(rejected());
        }
        let (heads, kv_heads, dim, lanes, _capacity) = shape;
        let rows = b.cache.rows().ok_or_else(rejected)?;
        let paged = self.paged_bf16.as_ref().ok_or_else(rejected)?;
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let i32_of = |value: usize| i32::try_from(value).map_err(device_error);
        let [_, _, _, _, used_ptr] = self.scratch.pointers();
        let window_left = if window > 0 { window - 1 } else { -1 };
        let sm_scale = 1.0f32 / f32::from(u16::try_from(dim).map_err(device_error)?).sqrt();
        let (prefill_fn, smem_bytes) = Self::paged_prefill_kernel(paged, dim)?;
        let group_size = u32_of(heads / kv_heads)?;
        let prefill_grid_x = u32_of(lanes)?
            .saturating_mul(group_size)
            .div_ceil(CTA_TILE_Q);
        let [k_addr, v_addr] = b.cache.buffers.addresses();
        let hopper_prefill = self.build_hopper_bf16_spec(
            variant,
            &b,
            shape,
            rows,
            used_ptr,
            (window_left, sm_scale),
        )?;
        let prefill = if let Some(specs) = hopper_prefill {
            specs
        } else {
            vec![
                LaunchSpec::new(
                    Arc::clone(prefill_fn),
                    (prefill_grid_x.max(1), 1, u32_of(kv_heads)?),
                    (WARP_THREADS, PREFILL_WARPS_Q, 1),
                    vec![
                        Argument::buffer(b.query),
                        Argument::Address(k_addr),
                        Argument::Address(v_addr),
                        Argument::buffer(b.table),
                        Argument::buffer(b.output),
                        Argument::Address(used_ptr),
                        Argument::U32(u32_of(rows)?),
                        Argument::I32(i32_of(heads)?),
                        Argument::I32(i32_of(kv_heads)?),
                        Argument::I32(window_left),
                        Argument::F32(sm_scale),
                    ],
                )
                .pinned_to_stream(self.stream)
                .with_shared_mem(smem_bytes),
            ]
        };
        let zero_inactive = self.build_zero_inactive_launch(paged, &b, (lanes, heads, dim))?;
        let mut launches = Vec::with_capacity(BF16_MAX_LAUNCHES);
        if used_header == UsedHeader::Emit {
            launches.push(self.build_prepare_used_launch(paged, &b, used_ptr, rows, lanes)?);
        }
        launches.extend(prefill);
        launches.push(zero_inactive);
        let [keys, values] = b.cache.buffers.owners();
        let keep: Vec<Owner> = [
            b.output.owner(),
            b.query.owner(),
            keys,
            values,
            b.metadata.owner(),
            b.table.owner(),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .chain(self.scratch.owners())
        .collect();
        LaunchSpec::record_sequence(launches, recording, keep).map_err(device_error)
    }

    fn build_prepare_used_launch(
        &self,
        paged: &PagedBf16Kernels,
        b: &DecodeBf16Buffers<'_>,
        used_ptr: u64,
        rows: usize,
        lanes: usize,
    ) -> Result<LaunchSpec> {
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        Ok(LaunchSpec::grid_1d(
            Arc::clone(&paged.prepare_used),
            1,
            1,
            vec![
                Argument::buffer(b.metadata),
                Argument::Address(used_ptr),
                Argument::U32(u32_of(rows)?),
                Argument::U32(u32_of(lanes)?),
            ],
        )
        .pinned_to_stream(self.stream))
    }

    fn build_zero_inactive_launch(
        &self,
        paged: &PagedBf16Kernels,
        b: &DecodeBf16Buffers<'_>,
        (lanes, heads, dim): (usize, usize, usize),
    ) -> Result<LaunchSpec> {
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let total_elems = lanes * heads * dim;
        let vec_elems = if total_elems.is_multiple_of(ZERO_INACTIVE_VEC_ELEMS) {
            total_elems / ZERO_INACTIVE_VEC_ELEMS
        } else {
            total_elems
        };
        let grid = u32_of(vec_elems.div_ceil(THREADS as usize))?
            .min(self.grid)
            .max(1);
        Ok(LaunchSpec::grid_1d(
            Arc::clone(&paged.zero_inactive),
            grid,
            THREADS,
            vec![
                Argument::buffer(b.output),
                Argument::buffer(b.metadata),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream))
    }

    fn build_finish_launch(
        &self,
        b: &DecodeBuffers<'_>,
        (heads, _kv_heads, dim, lanes, _capacity): Geometry,
        o_ptr: u64,
        value_scale: Option<f32>,
    ) -> Result<LaunchSpec> {
        let u32_of = |value: usize| u32::try_from(value).map_err(device_error);
        let (finish_fn, finish_args) =
            if let (Some(vs), Some(paged)) = (value_scale, &self.paged_fp8) {
                (
                    Arc::clone(&paged.finish_scaled),
                    vec![
                        Argument::Address(o_ptr),
                        Argument::buffer(b.output),
                        Argument::buffer(b.metadata),
                        Argument::U32(u32_of(lanes)?),
                        Argument::U32(u32_of(heads)?),
                        Argument::U32(u32_of(dim)?),
                        Argument::F32(vs),
                    ],
                )
            } else {
                (
                    Arc::clone(&self.finish),
                    vec![
                        Argument::Address(o_ptr),
                        Argument::buffer(b.output),
                        Argument::buffer(b.metadata),
                        Argument::U32(u32_of(lanes)?),
                        Argument::U32(u32_of(heads)?),
                        Argument::U32(u32_of(dim)?),
                    ],
                )
            };
        Ok(LaunchSpec::grid_1d(
            finish_fn,
            u32_of((lanes * heads * dim).div_ceil(THREADS as usize))?,
            THREADS,
            finish_args,
        )
        .pinned_to_stream(self.stream))
    }

    fn build_hopper_bf16_spec(
        &self,
        variant: Variant,
        b: &DecodeBf16Buffers<'_>,
        shape: Geometry,
        rows: usize,
        used_ptr: u64,
        (window_left, sm_scale): (i32, f32),
    ) -> Result<Option<Vec<LaunchSpec>>> {
        let (heads, kv_heads, dim, lanes, _capacity) = shape;
        let [k_ptr, v_ptr] = b.cache.buffers.addresses();
        let args = hopper::PagedLaunchArgs {
            q_ptr: b.query.address(),
            k_ptr,
            v_ptr,
            page_table_ptr: b.table.address(),
            o_ptr: b.output.address(),
            lse_ptr: self.scratch.lse_ptr(),
            used_ptr,
            capacity: u32::try_from(rows).map_err(device_error)?,
            lanes: u32::try_from(lanes).map_err(device_error)?,
            heads: i32::try_from(heads).map_err(device_error)?,
            kv_heads: i32::try_from(kv_heads).map_err(device_error)?,
            window_left,
            sm_scale,
        };
        self.build_hopper_prefill_spec(variant, dim, args, Fa3Precision::Bf16)
    }

    /// The launches of `variant`, in order, or `None` where the portable prefill stands in.
    fn build_hopper_prefill_spec(
        &self,
        variant: Variant,
        dim: usize,
        args: hopper::PagedLaunchArgs,
        precision: Fa3Precision,
    ) -> Result<Option<Vec<LaunchSpec>>> {
        match (variant, precision) {
            (Variant::FlashInferFa3, _) => self
                .hopper
                .fa3
                .as_ref()
                .map(|k| Ok(vec![k.build_launch(self.stream, precision, dim, args)?]))
                .transpose(),
            // Never `None`: the caller would record another kernel under this one's name.
            (Variant::Fa3Wide | Variant::Fa3Gathered, Fa3Precision::Bf16) => {
                let wide = self
                    .hopper
                    .wide
                    .as_ref()
                    .ok_or_else(|| Error::unsupported("wide FA3 kernels are not loaded"))?;
                if variant == Variant::Fa3Wide {
                    return Ok(Some(vec![wide.build_launch(self.stream, dim, args)?]));
                }
                let [_, keys, values, _, _] = self.scratch.pointers();
                let gathered = hopper::GatheredCache {
                    keys,
                    values,
                    capacity: u32::try_from(self.capacity).map_err(device_error)?,
                };
                let launches = wide.build_gathered_launches(self.stream, dim, args, gathered)?;
                Ok(Some(launches.into()))
            }
            (Variant::CutlassFmha, Fa3Precision::Bf16) => self
                .hopper
                .cutlass
                .as_ref()
                .filter(|_| variant.supports_geometry(dim))
                .map(|k| Ok(vec![k.build_launch(self.stream, dim, dim, args)?]))
                .transpose(),
            _ => Ok(None),
        }
    }

    fn maybe_replace_with_hopper(
        &self,
        variant: Variant,
        b: &DecodeBuffers<'_>,
        shape: Geometry,
        rows: usize,
        (window_left, sm_scale): (i32, f32),
        pointers: [u64; catalog::OPERANDS],
    ) -> Result<Option<Vec<LaunchSpec>>> {
        let (heads, kv_heads, dim, lanes, _capacity) = shape;
        let direct = b.cache.buffers.addresses();
        let table = b.table.address();
        let fp8_dim = catalog::fp8_paged_launch_params(dim).is_some();
        let (precision, [k_ptr, v_ptr], page_table_ptr, capacity, sm_scale) = match b.cache.buffers
        {
            KvBuffers::Bf16 { .. } => (Fa3Precision::Bf16, direct, table, rows, sm_scale),
            KvBuffers::Fp8 { .. } if fp8_dim => {
                let scale = sm_scale * b.cache.scales[0];
                (Fa3Precision::Fp8, direct, table, rows, scale)
            }
            KvBuffers::NvFp4 { .. } if fp8_dim => {
                let staged = self.staged_pages.as_ref().ok_or_else(rejected)?;
                let scale = sm_scale * b.cache.scales[0] * NVFP4_STAGE_DIVISOR;
                let keys_values = [pointers[1], pointers[2]];
                let table = staged.buffer().address();
                (Fa3Precision::Fp8, keys_values, table, self.capacity, scale)
            }
            _ => return Ok(None),
        };
        let args = hopper::PagedLaunchArgs {
            q_ptr: pointers[0],
            k_ptr,
            v_ptr,
            page_table_ptr,
            o_ptr: pointers[3],
            lse_ptr: self.scratch.lse_ptr(),
            used_ptr: pointers[4],
            capacity: u32::try_from(capacity).map_err(device_error)?,
            lanes: u32::try_from(lanes).map_err(device_error)?,
            heads: i32::try_from(heads).map_err(device_error)?,
            kv_heads: i32::try_from(kv_heads).map_err(device_error)?,
            window_left,
            sm_scale,
        };
        self.build_hopper_prefill_spec(variant, dim, args, precision)
    }

    /// Record gather, `FlashInfer` FA2/FA3 or CUTLASS FMHA prefill, and F32 readout into `recording`.
    /// # Errors
    /// Rejects operands [`Self::accepts`] refuses or returns a capture failure.
    pub fn record(
        &self,
        recording: &Recording<'_>,
        b: DecodeBuffers<'_>,
        shape: Geometry,
        window: i32,
        mut variant: Variant,
    ) -> Result<()> {
        let (heads, kv_heads, dim, lanes, capacity) = shape;
        if !self.accepts(&b, shape, window) {
            return Err(rejected());
        }
        let rows = b.cache.rows().ok_or_else(rejected)?;
        let pointers = self.scratch.pointers();
        let [_, _, _, o_ptr, _] = pointers;
        let window_left = if window > 0 { window - 1 } else { -1 };
        let sm_scale = 1.0f32 / f32::from(u16::try_from(dim).map_err(device_error)?).sqrt();
        let mut value_scale = None;
        let (prepare, portable) = match (
            &self.paged_fp8,
            &self.paged_bf16,
            b.cache.buffers,
            rows.checked_mul(dim).and_then(|v| u32::try_from(v).ok()),
        ) {
            (Some(paged), _, KvBuffers::Fp8 { .. }, Some(_))
                if catalog::fp8_paged_launch_params(dim).is_some() =>
            {
                value_scale = Some(b.cache.scales[1]);
                self.build_paged_fp8_pair(
                    paged,
                    &b,
                    shape,
                    rows,
                    (window_left, sm_scale),
                    (pointers, b.cache.buffers.addresses()),
                )?
            }
            (Some(paged), _, KvBuffers::NvFp4 { .. }, Some(_))
                if catalog::fp8_paged_launch_params(dim).is_some() =>
            {
                value_scale = Some(b.cache.scales[1] * NVFP4_STAGE_DIVISOR);
                self.build_staged_nvfp4_pair(
                    paged,
                    &b,
                    shape,
                    rows,
                    (window_left, sm_scale),
                    pointers,
                )?
            }
            (_, Some(paged), KvBuffers::Bf16 { .. }, Some(_)) => self.build_paged_bf16_pair(
                paged,
                &b,
                shape,
                rows,
                (window_left, sm_scale),
                (pointers, b.cache.buffers.addresses()),
            )?,
            _ => {
                variant = Variant::FlashInfer;
                self.record_legacy_contiguous(&b, shape, rows, window_left, sm_scale, pointers)?
            }
        };
        let prefill = self
            .maybe_replace_with_hopper(variant, &b, shape, rows, (window_left, sm_scale), pointers)?
            .unwrap_or_else(|| vec![portable]);
        let finish = self.build_finish_launch(&b, shape, o_ptr, value_scale)?;
        if self.arithmetic == Arithmetic::F16 {
            tracing::debug!(
                target: "infer::attention",
                attention_profile = "fp16",
                profile = f16::PROFILE,
                variant = f16::VARIANT,
                lanes,
                capacity,
                heads,
                kv_heads,
                dim,
                window,
                "FlashInfer F16 prefill recorded"
            );
        }
        let mut keep = owners(&b);
        keep.extend(self.scratch.owners());
        keep.extend(
            self.staged_pages
                .iter()
                .filter_map(|pages| pages.buffer().owner().cloned()),
        );
        let launches = once(prepare).chain(prefill).chain(once(finish)).collect();
        LaunchSpec::record_sequence(launches, recording, keep).map_err(device_error)
    }
}

/// The `sm_90a` prefill kernels of a BF16 program on Hopper; empty anywhere else.
#[derive(Default)]
struct HopperKernels {
    fa3: Option<hopper::Fa3Kernels>,
    wide: Option<hopper::Fa3WideKernels>,
    cutlass: Option<hopper::CutlassFmhaKernels>,
}

impl HopperKernels {
    fn load(device: &CudaDevice, arithmetic: Arithmetic) -> Result<Self> {
        if arithmetic != Arithmetic::Bf16 {
            return Ok(Self::default());
        }
        // An optional kernel: without it the default still serves, and selecting it is an error.
        let wide = hopper::Fa3WideKernels::load(device).unwrap_or_else(|error| {
            tracing::warn!(target:"infer::attention",%error,"wide FA3 attention unavailable");
            None
        });
        Ok(Self {
            fa3: hopper::Fa3Kernels::load(device)?,
            wide,
            cutlass: hopper::CutlassFmhaKernels::load(device)?,
        })
    }
}

#[must_use]
pub fn artifact_identity() -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(flashinfer_prefill_image().unwrap_or(b"aot-unavailable"));
    hash.update(flashinfer_fa3_sm90a_image().unwrap_or(b"fa3-unavailable"));
    hash.update(flash_attention_3_sm90a_image().unwrap_or(b"fa3-wide-unavailable"));
    hash.update(cutlass_fmha_sm90a_image().unwrap_or(b"cutlass-sm90a-unavailable"));
    hash.update(catalog::PROFILE);
    hash.update(HOST_CONTRACT);
    hash.update(format!("{THREADS}:{RESIDENT_BLOCKS_PER_SM}"));
    lower_hex(&hash.finalize())
}

#[must_use]
pub fn f32_artifact_identity() -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(artifact_identity());
    hash.update(F32_HOST_CONTRACT);
    lower_hex(&hash.finalize())
}

#[cfg(test)]
mod tests;
