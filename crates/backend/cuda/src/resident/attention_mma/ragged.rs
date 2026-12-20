//! Ragged direct paged `FlashInfer` prefill launchers for heterogeneous batches.
use super::catalog;
use super::{
    Arithmetic, NVFP4_STAGE_DIVISOR, PREFILL_WARPS_Q, Support, THREADS, WARP_THREADS, rejected,
};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::device_error;
use crate::kernel_source::runtime::{Argument, Function, LaunchSpec, Module};
use crate::resident::capture;
use crate::resident::ragged_batch::{RAGGED_HEADER_WORDS, RAGGED_META_STRIDE};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::FLASHINFER_LANE_MULTIPLE;
use infer_cuda_kernels::contract::{Bf16, Buffer, KvBuffers, KvCache, Owner, Recording};
use infer_ir::NVFP4_KV_BLOCK;
use std::sync::Arc;

/// Device-resident ragged descriptor arrays packed by [`crate::resident::ragged_batch::pack_into`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
#[derive(Clone, Copy, Debug)]
pub struct RaggedDescriptor<'a> {
    /// Launch header: `[total_ctas, num_segments, max_kv_len, total_tokens]`.
    pub header: Buffer<'a, i32>,
    /// Per-row metadata (`lanes * RAGGED_META_STRIDE`): `[token_id, slot_id, position, role]`.
    pub row_meta: Buffer<'a, i32>,
    /// CSR query row offsets (`num_segments + 1`).
    pub q_indptr: Buffer<'a, i32>,
    /// CSR KV page offsets (`num_segments + 1`).
    pub kv_indptr: Buffer<'a, i32>,
    /// Concatenated physical page indices for all active segments.
    pub kv_indices: Buffer<'a, i32>,
    /// Valid token count inside each segment's final KV page (`num_segments`).
    pub kv_last_page_len: Buffer<'a, i32>,
    /// Total visible KV length per segment (`num_segments`).
    pub kv_len_arr: Buffer<'a, i32>,
    /// Segment index executed by each scheduled CTA (`max_ctas`).
    pub request_indices: Buffer<'a, i32>,
    /// Query tile index executed by each scheduled CTA (`max_ctas`).
    pub qo_tile_indices: Buffer<'a, i32>,
    /// KV tile index executed by each scheduled CTA (`max_ctas`).
    pub kv_tile_indices: Buffer<'a, i32>,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
impl RaggedDescriptor<'_> {
    fn owners(&self) -> Vec<Owner> {
        [
            self.header.owner(),
            self.row_meta.owner(),
            self.q_indptr.owner(),
            self.kv_indptr.owner(),
            self.kv_indices.owner(),
            self.kv_last_page_len.owner(),
            self.kv_len_arr.owner(),
            self.request_indices.owner(),
            self.qo_tile_indices.owner(),
            self.kv_tile_indices.owner(),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect()
    }

    fn validate(&self, lanes: usize) -> Result<u32> {
        let meta_min = lanes
            .checked_mul(RAGGED_META_STRIDE)
            .ok_or_else(|| Error::invalid("ragged row_meta size overflow"))?;
        let cta_cap = self.request_indices.len();
        if cta_cap == 0
            || self.qo_tile_indices.len() != cta_cap
            || self.kv_tile_indices.len() != cta_cap
            || self.header.len() < RAGGED_HEADER_WORDS
            || self.row_meta.len() < meta_min
            || self.q_indptr.len() < 2
            || self.kv_indptr.len() != self.q_indptr.len()
            || self.kv_last_page_len.len() + 1 != self.q_indptr.len()
            || self.kv_len_arr.len() + 1 != self.q_indptr.len()
        {
            return Err(Error::invalid("ragged attention descriptor invalid"));
        }
        u32::try_from(cta_cap).map_err(capture::error)
    }
}

/// F32 query/output ragged paged attention operands.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
#[derive(Clone, Copy, Debug)]
pub struct RaggedBuffers<'a> {
    pub output: Buffer<'a, f32>,
    pub query: Buffer<'a, f32>,
    pub cache: KvCache<'a>,
    pub descriptor: RaggedDescriptor<'a>,
}

/// Direct BF16 query/output ragged paged attention operands.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
#[derive(Clone, Copy, Debug)]
pub struct RaggedBf16Buffers<'a> {
    pub output: Buffer<'a, Bf16>,
    pub query: Buffer<'a, Bf16>,
    pub cache: KvCache<'a>,
    pub descriptor: RaggedDescriptor<'a>,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
#[derive(Clone)]
struct RaggedFp8Kernels {
    prepare_q: Arc<Function>,
    prepare_nvfp4: Arc<Function>,
    finish_scaled: Arc<Function>,
    prefill_d128: Arc<Function>,
    prefill_d256: Arc<Function>,
}

impl RaggedFp8Kernels {
    fn load(module: &Module) -> Result<Self> {
        Ok(Self {
            prepare_q: Arc::new(
                module
                    .function("prepare_fi_ragged_q_fp8")
                    .map_err(device_error)?,
            ),
            prepare_nvfp4: Arc::new(
                module
                    .function("prepare_fi_ragged_nvfp4_fp8")
                    .map_err(device_error)?,
            ),
            finish_scaled: Arc::new(
                module
                    .function("finish_fi_ragged_bf16_scaled")
                    .map_err(device_error)?,
            ),
            prefill_d128: Arc::new(
                module
                    .function_with_shared_memory(
                        "fi_prefill_ragged_paged_fp8_d128",
                        catalog::SMEM_FP8_D128_BYTES,
                    )
                    .map_err(device_error)?,
            ),
            prefill_d256: Arc::new(
                module
                    .function_with_shared_memory(
                        "fi_prefill_ragged_paged_fp8_d256",
                        catalog::SMEM_FP8_D256_BYTES,
                    )
                    .map_err(device_error)?,
            ),
        })
    }
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
#[derive(Clone)]
pub(super) struct RaggedKernels {
    prepare_q_bf16: Arc<Function>,
    finish_bf16: Arc<Function>,
    zero_inactive_bf16: Arc<Function>,
    prefill_d64: Arc<Function>,
    prefill_d128: Arc<Function>,
    prefill_d256: Arc<Function>,
    fp8: Option<RaggedFp8Kernels>,
}

impl RaggedKernels {
    pub(super) fn load(
        module: &Module,
        arithmetic: Arithmetic,
        supports_fp8_mma: bool,
    ) -> Result<Option<Self>> {
        if arithmetic != Arithmetic::Bf16 {
            return Ok(None);
        }
        let load_prefill = |name, bytes| -> Result<Arc<Function>> {
            Ok(Arc::new(
                module
                    .function_with_shared_memory(name, bytes)
                    .map_err(device_error)?,
            ))
        };
        let fp8 = if supports_fp8_mma {
            Some(RaggedFp8Kernels::load(module)?)
        } else {
            None
        };
        Ok(Some(Self {
            prepare_q_bf16: Arc::new(
                module
                    .function("prepare_fi_ragged_q_bf16")
                    .map_err(device_error)?,
            ),
            finish_bf16: Arc::new(
                module
                    .function("finish_fi_ragged_bf16")
                    .map_err(device_error)?,
            ),
            zero_inactive_bf16: Arc::new(
                module
                    .function("zero_fi_ragged_inactive_bf16")
                    .map_err(device_error)?,
            ),
            prefill_d64: load_prefill("fi_prefill_ragged_paged_bf16_d64", catalog::SMEM_D64_BYTES)?,
            prefill_d128: load_prefill(
                "fi_prefill_ragged_paged_bf16_d128",
                catalog::SMEM_D128_BYTES,
            )?,
            prefill_d256: load_prefill(
                "fi_prefill_ragged_paged_bf16_d256",
                catalog::SMEM_D256_BYTES,
            )?,
            fp8,
        }))
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Wired into unified ragged execution in A1-2 (#508)"
        )
    )]
    fn bf16_prefill_kernel(&self, dim: usize) -> Result<(&Arc<Function>, u32)> {
        let smem = catalog::shared_memory_bytes(dim)
            .ok_or_else(|| capture::error("unsupported ragged BF16 head dim"))?;
        let kernel = match dim {
            catalog::HEAD_DIM_64 => &self.prefill_d64,
            catalog::HEAD_DIM_128 => &self.prefill_d128,
            catalog::HEAD_DIM_256 => &self.prefill_d256,
            _ => return Err(capture::error("unsupported ragged BF16 head dim")),
        };
        Ok((kernel, smem))
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Wired into unified ragged execution in A1-2 (#508)"
        )
    )]
    fn fp8_prefill_kernel(
        fp8: &RaggedFp8Kernels,
        dim: usize,
    ) -> Result<(&Arc<Function>, u32, u32)> {
        let (_tile_q, warps_kv, smem) = catalog::fp8_paged_launch_params(dim)
            .ok_or_else(|| capture::error("unsupported ragged FP8 head dim"))?;
        let kernel = match dim {
            catalog::HEAD_DIM_128 => &fp8.prefill_d128,
            catalog::HEAD_DIM_256 => &fp8.prefill_d256,
            _ => return Err(capture::error("unsupported ragged FP8 head dim")),
        };
        Ok((kernel, warps_kv, smem))
    }
}

/// Device scratch pointers forwarded into the NVFP4 ragged prepare and prefill launches:
/// `[q_ptr, k_ptr, v_ptr, o_ptr]`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
const NVFP4_SCRATCH_POINTERS: usize = 4;

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
fn u32_of(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(capture::error)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
fn i32_of(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(capture::error)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
fn validate_ragged_shape(
    support: &Support,
    (heads, kv_heads, dim, lanes): (usize, usize, usize, usize),
    cache: KvCache<'_>,
    window: i32,
) -> Result<usize> {
    let rows = cache.rows().ok_or_else(rejected)?;
    let valid_window = usize::try_from(window)
        .is_ok_and(|win| catalog::geometry(heads, kv_heads, dim, FLASHINFER_LANE_MULTIPLE, win));
    if !valid_window
        || lanes == 0
        || lanes > support.lanes
        || i32::try_from(lanes).is_err()
        || heads * dim > support.q_width
        || kv_heads * dim > support.kv_width
        || (cache.groups, cache.dim) != (kv_heads, dim)
        || cache.scales.iter().any(|s| !s.is_finite() || *s <= 0.0)
        || rows
            .checked_mul(dim)
            .and_then(|v| u32::try_from(v).ok())
            .is_none()
    {
        return Err(rejected());
    }
    Ok(rows)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Builds the FlashInfer ragged paged launch argument list directly from the kernel ABI"
)]
fn build_prefill_args(
    q_arg: Argument,
    k_addr: u64,
    v_addr: u64,
    o_arg: Argument,
    descriptor: &RaggedDescriptor<'_>,
    kv_indices_arg: Argument,
    cache_rows: usize,
    (heads, kv_heads): (usize, usize),
    (window_left, sm_scale): (i32, f32),
) -> Result<Vec<Argument>> {
    Ok(vec![
        q_arg,
        Argument::Address(k_addr),
        Argument::Address(v_addr),
        o_arg,
        Argument::buffer(descriptor.header),
        Argument::buffer(descriptor.q_indptr),
        Argument::buffer(descriptor.kv_indptr),
        kv_indices_arg,
        Argument::buffer(descriptor.kv_last_page_len),
        Argument::buffer(descriptor.kv_len_arr),
        Argument::buffer(descriptor.request_indices),
        Argument::buffer(descriptor.qo_tile_indices),
        Argument::buffer(descriptor.kv_tile_indices),
        Argument::U32(u32_of(cache_rows)?),
        Argument::I32(i32_of(heads)?),
        Argument::I32(i32_of(kv_heads)?),
        Argument::I32(window_left),
        Argument::F32(sm_scale),
    ])
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Wired into unified ragged execution in A1-2 (#508)"
    )
)]
impl Support {
    /// Record ragged direct paged `FlashInfer` prefill with F32 query/output buffers.
    ///
    /// Supports `KvBuffers::Bf16` (`d = 64, 128, 256`) and, when FP8 MMA is available,
    /// `KvBuffers::Fp8` and `KvBuffers::NvFp4` (`d = 128, 256`).
    ///
    /// # Errors
    /// Returns an error if the ragged kernels are unavailable, operands fail validation, or
    /// CUDA graph capture fails.
    pub fn record_ragged(
        &self,
        recording: &Recording<'_>,
        b: &RaggedBuffers<'_>,
        (heads, kv_heads, dim, lanes): (usize, usize, usize, usize),
        window: i32,
    ) -> Result<()> {
        let ragged = self.ragged.as_ref().ok_or_else(rejected)?;
        let rows = validate_ragged_shape(self, (heads, kv_heads, dim, lanes), b.cache, window)?;
        let qo_elems = lanes
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(dim))
            .ok_or_else(rejected)?;
        if b.query.len() != qo_elems || b.output.len() != qo_elems {
            return Err(rejected());
        }
        let grid_x = b.descriptor.validate(lanes)?;
        let window_left = if window > 0 { window - 1 } else { -1 };
        let sm_scale = 1.0f32 / f32::from(u16::try_from(dim).map_err(capture::error)?).sqrt();
        let [q_ptr, k_ptr, v_ptr, o_ptr, _] = self.scratch.pointers();
        let (prepare, prefill, value_scale) = match b.cache.buffers {
            KvBuffers::Bf16 { .. } => {
                if !b
                    .cache
                    .scales
                    .iter()
                    .all(|v| v.to_bits() == 1.0f32.to_bits())
                {
                    return Err(rejected());
                }
                let (prepare, prefill) = self.build_ragged_bf16_pair(
                    ragged,
                    b,
                    (heads, kv_heads, dim, lanes),
                    rows,
                    grid_x,
                    (window_left, sm_scale),
                    (q_ptr, o_ptr),
                )?;
                (prepare, prefill, None)
            }
            KvBuffers::Fp8 { .. } => {
                let fp8 = ragged.fp8.as_ref().ok_or_else(rejected)?;
                let (prepare, prefill) = self.build_ragged_fp8_pair(
                    fp8,
                    b,
                    (heads, kv_heads, dim, lanes),
                    rows,
                    grid_x,
                    (window_left, sm_scale * b.cache.scales[0]),
                    (q_ptr, o_ptr),
                )?;
                (prepare, prefill, Some(b.cache.scales[1]))
            }
            KvBuffers::NvFp4 { .. } => {
                let fp8 = ragged.fp8.as_ref().ok_or_else(rejected)?;
                let max_pages = self.capacity / KV_BLOCK_TOKENS;
                if b.descriptor.kv_indices.len() > max_pages {
                    return Err(Error::invalid(
                        "ragged NVFP4 staging capacity exceeded by kv_indices",
                    ));
                }
                let (prepare, prefill) = self.build_ragged_nvfp4_pair(
                    fp8,
                    b,
                    (heads, kv_heads, dim, lanes),
                    rows,
                    grid_x,
                    (
                        window_left,
                        sm_scale * b.cache.scales[0] * NVFP4_STAGE_DIVISOR,
                    ),
                    [q_ptr, k_ptr, v_ptr, o_ptr],
                )?;
                (
                    prepare,
                    prefill,
                    Some(b.cache.scales[1] * NVFP4_STAGE_DIVISOR),
                )
            }
            KvBuffers::F32 { .. } | KvBuffers::F16 { .. } => return Err(rejected()),
        };
        let finish =
            self.build_ragged_finish(ragged, b, (heads, dim, lanes), o_ptr, value_scale)?;
        let keep = self.collect_ragged_owners(b);
        LaunchSpec::record_sequence(vec![prepare, prefill, finish], recording, keep)
            .map_err(capture::error)
    }

    /// Record direct BF16 ragged paged `FlashInfer` prefill without F32 Q/O conversion.
    ///
    /// # Errors
    /// Returns an error if the ragged BF16 kernels are unavailable, operands fail validation, or
    /// CUDA graph capture fails.
    pub fn record_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        b: &RaggedBf16Buffers<'_>,
        (heads, kv_heads, dim, lanes): (usize, usize, usize, usize),
        window: i32,
    ) -> Result<()> {
        let ragged = self.ragged.as_ref().ok_or_else(rejected)?;
        if !matches!(b.cache.buffers, KvBuffers::Bf16 { .. })
            || !b
                .cache
                .scales
                .iter()
                .all(|v| v.to_bits() == 1.0f32.to_bits())
        {
            return Err(rejected());
        }
        let rows = validate_ragged_shape(self, (heads, kv_heads, dim, lanes), b.cache, window)?;
        let qo_elems = lanes
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(dim))
            .ok_or_else(rejected)?;
        if b.query.len() != qo_elems || b.output.len() != qo_elems {
            return Err(rejected());
        }
        let grid_x = b.descriptor.validate(lanes)?;
        let window_left = if window > 0 { window - 1 } else { -1 };
        let sm_scale = 1.0f32 / f32::from(u16::try_from(dim).map_err(capture::error)?).sqrt();
        let (prefill_fn, smem_bytes) = ragged.bf16_prefill_kernel(dim)?;
        let [k_addr, v_addr] = b.cache.buffers.addresses();
        let args = build_prefill_args(
            Argument::buffer(b.query),
            k_addr,
            v_addr,
            Argument::buffer(b.output),
            &b.descriptor,
            Argument::buffer(b.descriptor.kv_indices),
            rows,
            (heads, kv_heads),
            (window_left, sm_scale),
        )?;
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (grid_x, 1, u32_of(kv_heads)?),
            (WARP_THREADS, PREFILL_WARPS_Q, 1),
            args,
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        let zero_inactive = LaunchSpec::grid_1d(
            Arc::clone(&ragged.zero_inactive_bf16),
            u32_of(qo_elems.div_ceil(THREADS as usize))?,
            THREADS,
            vec![
                Argument::buffer(b.output),
                Argument::buffer(b.descriptor.header),
                Argument::buffer(b.descriptor.row_meta),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream);
        let [keys, values] = b.cache.buffers.owners();
        let mut keep: Vec<Owner> = [b.output.owner(), b.query.owner(), keys, values]
            .into_iter()
            .flatten()
            .cloned()
            .collect();
        keep.extend(b.descriptor.owners());
        keep.extend(self.scratch.owners());
        LaunchSpec::record_sequence(vec![prefill, zero_inactive], recording, keep)
            .map_err(capture::error)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards ragged BF16 prepare and prefill launch parameters"
    )]
    fn build_ragged_bf16_pair(
        &self,
        ragged: &RaggedKernels,
        b: &RaggedBuffers<'_>,
        (heads, kv_heads, dim, lanes): (usize, usize, usize, usize),
        rows: usize,
        grid_x: u32,
        (window_left, sm_scale): (i32, f32),
        (q_ptr, o_ptr): (u64, u64),
    ) -> Result<(LaunchSpec, LaunchSpec)> {
        let q_pairs = lanes * heads * (dim / 2);
        let prepare = LaunchSpec::grid_1d(
            Arc::clone(&ragged.prepare_q_bf16),
            u32_of(q_pairs.div_ceil(THREADS as usize))?
                .min(self.grid)
                .max(1),
            THREADS,
            vec![
                Argument::buffer(b.query),
                Argument::buffer(b.descriptor.header),
                Argument::Address(q_ptr),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream);
        let (prefill_fn, smem_bytes) = ragged.bf16_prefill_kernel(dim)?;
        let [k_addr, v_addr] = b.cache.buffers.addresses();
        let args = build_prefill_args(
            Argument::Address(q_ptr),
            k_addr,
            v_addr,
            Argument::Address(o_ptr),
            &b.descriptor,
            Argument::buffer(b.descriptor.kv_indices),
            rows,
            (heads, kv_heads),
            (window_left, sm_scale),
        )?;
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (grid_x, 1, u32_of(kv_heads)?),
            (WARP_THREADS, PREFILL_WARPS_Q, 1),
            args,
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        Ok((prepare, prefill))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards ragged FP8 prepare and prefill launch parameters"
    )]
    fn build_ragged_fp8_pair(
        &self,
        fp8: &RaggedFp8Kernels,
        b: &RaggedBuffers<'_>,
        (heads, kv_heads, dim, lanes): (usize, usize, usize, usize),
        rows: usize,
        grid_x: u32,
        (window_left, sm_scale): (i32, f32),
        (q_ptr, o_ptr): (u64, u64),
    ) -> Result<(LaunchSpec, LaunchSpec)> {
        let q_pairs = lanes * heads * (dim / 2);
        let prepare = LaunchSpec::grid_1d(
            Arc::clone(&fp8.prepare_q),
            u32_of(q_pairs.div_ceil(THREADS as usize))?
                .min(self.grid)
                .max(1),
            THREADS,
            vec![
                Argument::buffer(b.query),
                Argument::buffer(b.descriptor.header),
                Argument::Address(q_ptr),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream);
        let (prefill_fn, warps_kv, smem_bytes) = RaggedKernels::fp8_prefill_kernel(fp8, dim)?;
        let [k_addr, v_addr] = b.cache.buffers.addresses();
        let args = build_prefill_args(
            Argument::Address(q_ptr),
            k_addr,
            v_addr,
            Argument::Address(o_ptr),
            &b.descriptor,
            Argument::buffer(b.descriptor.kv_indices),
            rows,
            (heads, kv_heads),
            (window_left, sm_scale),
        )?;
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (grid_x, 1, u32_of(kv_heads)?),
            (WARP_THREADS, 1, warps_kv),
            args,
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        Ok((prepare, prefill))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Forwards ragged NVFP4 staging and FP8 prefill launch parameters"
    )]
    fn build_ragged_nvfp4_pair(
        &self,
        fp8: &RaggedFp8Kernels,
        b: &RaggedBuffers<'_>,
        (heads, kv_heads, dim, lanes): (usize, usize, usize, usize),
        rows: usize,
        grid_x: u32,
        (window_left, sm_scale): (i32, f32),
        [q_ptr, k_ptr, v_ptr, o_ptr]: [u64; NVFP4_SCRATCH_POINTERS],
    ) -> Result<(LaunchSpec, LaunchSpec)> {
        let staged_pages = self.staged_pages.as_ref().ok_or_else(rejected)?;
        let [keys, values] = b.cache.buffers.addresses();
        let staged_cap = b.descriptor.kv_indices.len() * KV_BLOCK_TOKENS;
        let work = (lanes * heads * (dim / 2)).max(kv_heads * staged_cap * dim / NVFP4_KV_BLOCK);
        let prepare = LaunchSpec::grid_1d(
            Arc::clone(&fp8.prepare_nvfp4),
            u32_of(work.div_ceil(THREADS as usize))?
                .min(self.grid)
                .max(1),
            THREADS,
            vec![
                Argument::buffer(b.query),
                Argument::Address(keys),
                Argument::Address(values),
                Argument::buffer(b.descriptor.header),
                Argument::buffer(b.descriptor.kv_indptr),
                Argument::buffer(b.descriptor.kv_indices),
                Argument::Address(q_ptr),
                Argument::Address(k_ptr),
                Argument::Address(v_ptr),
                Argument::U32(u32_of(rows)?),
                Argument::U32(u32_of(self.capacity)?),
                Argument::U32(u32_of(lanes)?),
                Argument::U32(u32_of(heads)?),
                Argument::U32(u32_of(kv_heads)?),
                Argument::U32(u32_of(dim)?),
            ],
        )
        .pinned_to_stream(self.stream);
        let (prefill_fn, warps_kv, smem_bytes) = RaggedKernels::fp8_prefill_kernel(fp8, dim)?;
        let args = build_prefill_args(
            Argument::Address(q_ptr),
            k_ptr,
            v_ptr,
            Argument::Address(o_ptr),
            &b.descriptor,
            Argument::Address(staged_pages.buffer().address()),
            self.capacity,
            (heads, kv_heads),
            (window_left, sm_scale),
        )?;
        let prefill = LaunchSpec::new(
            Arc::clone(prefill_fn),
            (grid_x, 1, u32_of(kv_heads)?),
            (WARP_THREADS, 1, warps_kv),
            args,
        )
        .pinned_to_stream(self.stream)
        .with_shared_mem(smem_bytes);
        Ok((prepare, prefill))
    }

    fn build_ragged_finish(
        &self,
        ragged: &RaggedKernels,
        b: &RaggedBuffers<'_>,
        (heads, dim, lanes): (usize, usize, usize),
        o_ptr: u64,
        value_scale: Option<f32>,
    ) -> Result<LaunchSpec> {
        let (finish_fn, args) = if let (Some(vs), Some(fp8)) = (value_scale, &ragged.fp8) {
            (
                Arc::clone(&fp8.finish_scaled),
                vec![
                    Argument::Address(o_ptr),
                    Argument::buffer(b.output),
                    Argument::buffer(b.descriptor.header),
                    Argument::buffer(b.descriptor.row_meta),
                    Argument::U32(u32_of(lanes)?),
                    Argument::U32(u32_of(heads)?),
                    Argument::U32(u32_of(dim)?),
                    Argument::F32(vs),
                ],
            )
        } else {
            (
                Arc::clone(&ragged.finish_bf16),
                vec![
                    Argument::Address(o_ptr),
                    Argument::buffer(b.output),
                    Argument::buffer(b.descriptor.header),
                    Argument::buffer(b.descriptor.row_meta),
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
            args,
        )
        .pinned_to_stream(self.stream))
    }

    fn collect_ragged_owners(&self, b: &RaggedBuffers<'_>) -> Vec<Owner> {
        let [keys, values] = b.cache.buffers.owners();
        let mut keep: Vec<Owner> = [b.output.owner(), b.query.owner(), keys, values]
            .into_iter()
            .flatten()
            .cloned()
            .collect();
        keep.extend(b.descriptor.owners());
        keep.extend(self.scratch.owners());
        keep.extend(
            self.staged_pages
                .iter()
                .filter_map(|pages| pages.buffer().owner().cloned()),
        );
        keep
    }
}
