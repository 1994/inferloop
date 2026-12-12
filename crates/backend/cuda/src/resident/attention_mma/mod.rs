//! In-repo `FlashInfer` FA2 prefill: GPU page gathering, Tensor-Core MMA, then F32 readout.
//!
//! The BF16 and FP16 profiles are distinct from canonical F32 exact attention.
pub mod catalog;
pub mod f16;
mod workspace;
use super::attention_oxide::{Geometry, owners};
use super::capture;
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Argument, Function, KernelLaunch, flashinfer_prefill_image};
use catalog::Variant;
use infer_core::digest::lower_hex;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{DecodeBuffers, Foreign, KvBuffers, Recording};
use std::ffi::c_void;
use std::sync::Arc;
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use workspace::eligible_with_role;
pub use workspace::{Workspace, eligible, node_eligible};

const THREADS: u32 = 256;
const RESIDENT_BLOCKS_PER_SM: u32 = 8;
const CTA_TILE_Q: u32 = 64;
const PREFILL_WARPS_Q: u32 = 4;
const WARP_THREADS: u32 = 32;
/// Pipeline stages per `FlashInfer` prefill launch (`prepare`, `prefill`, `finish`).
const LAUNCH_STAGES: usize = 3;
/// Version of the `FlashInfer` host launch contract.
const HOST_CONTRACT: &str = "flashinfer-prefill-launch-v1";
/// Version of the F32-cache bridge contract.
const F32_HOST_CONTRACT: &str = "flashinfer-prefill-f32-launch-v1";

/// Arithmetic of one `FlashInfer` attention support instance. The draft program stays on BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arithmetic {
    Bf16,
    F16,
}

struct LaunchTriple([KernelLaunch; LAUNCH_STAGES]);

impl Foreign for LaunchTriple {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        for launch in self.0 {
            launch.enqueue_on(stream)?;
        }
        Ok(())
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
    scratch: workspace::Scratch,
    stream: usize,
    grid: u32,
    capacity: usize,
    lanes: usize,
    q_width: usize,
    kv_width: usize,
}

fn rejected() -> Error {
    capture::error("selected MMA cannot record these operands")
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
        catalog::workspace_bytes_for(capacity, lanes, q_width, kv_width)?;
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
            scratch: workspace::Scratch::new(
                device, capacity, lanes, q_width, kv_width, arithmetic,
            )?,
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
        Ok(())
    }

    fn operands_valid(
        &self,
        b: &DecodeBuffers<'_>,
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
            && b.cache
                .rows()
                .is_some_and(|rows| capacity.min(rows) == self.capacity)
            && b.query.len() == lanes * heads * dim
            && (b.cache.groups, b.cache.dim) == (kv_heads, dim)
            && b.output.len() == lanes * heads * dim
            && b.metadata.len() >= catalog::METADATA_FIELDS
            && b.table.len() >= capacity / KV_BLOCK_TOKENS
    }

    #[must_use]
    pub fn accepts(&self, b: &DecodeBuffers<'_>, shape: Geometry, window: i32) -> bool {
        let scales = b.cache.scales;
        let bridge = match (self.arithmetic, b.cache.buffers) {
            (_, KvBuffers::Fp8 { .. }) => true,
            (Arithmetic::Bf16, KvBuffers::F32 { .. }) => {
                self.prepare_f32.is_some() && scales.iter().all(|v| v.to_bits() == 1.0f32.to_bits())
            }
            (Arithmetic::Bf16, KvBuffers::Bf16 { .. }) => {
                self.prepare_bf16.is_some()
                    && scales.iter().all(|v| v.to_bits() == 1.0f32.to_bits())
            }
            (Arithmetic::F16, KvBuffers::F32 { .. } | KvBuffers::Bf16 { .. })
            | (_, KvBuffers::F16 { .. }) => false,
        };
        bridge
            && scales.iter().all(|v| v.is_finite() && *v > 0.0)
            && self.operands_valid(b, shape, window)
    }

    fn prefill_kernel(&self, dim: usize) -> Result<(&Arc<Function>, u32)> {
        let smem = catalog::shared_memory_bytes(dim)
            .ok_or_else(|| capture::error("unsupported head dim"))?;
        let kernel = match dim {
            catalog::HEAD_DIM_64 => &self.prefill_d64,
            catalog::HEAD_DIM_128 => &self.prefill_d128,
            catalog::HEAD_DIM_256 => &self.prefill_d256,
            _ => return Err(capture::error("unsupported head dim")),
        };
        Ok((kernel, smem))
    }

    #[expect(
        unsafe_code,
        reason = "Checked operand extents and scratch buffers match the fatbin entry-point ABIs"
    )]
    fn build_prepare_launch(
        &self,
        b: &DecodeBuffers<'_>,
        (heads, kv_heads, dim, lanes, _capacity): Geometry,
        rows: usize,
        [q_ptr, k_ptr, v_ptr, _, used_ptr]: [u64; catalog::OPERANDS],
    ) -> Result<KernelLaunch> {
        let u32_of = |value: usize| u32::try_from(value).map_err(capture::error);
        let [keys, values] = b.cache.buffers.addresses();
        let [key_scale, value_scale] = b.cache.scales;
        let (prepare_fn, has_scales) = match (self.arithmetic, b.cache.buffers) {
            (_, KvBuffers::Fp8 { .. }) => (&self.prepare_fp8, true),
            (Arithmetic::Bf16, KvBuffers::F32 { .. }) => (
                self.prepare_f32
                    .as_ref()
                    .ok_or_else(|| capture::error("F32 cache preparation missing"))?,
                false,
            ),
            (Arithmetic::Bf16, KvBuffers::Bf16 { .. }) => (
                self.prepare_bf16
                    .as_ref()
                    .ok_or_else(|| capture::error("BF16 cache preparation missing"))?,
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
        // SAFETY: `prepare_fi_*` arguments match `flashinfer_prefill.cu` parameter order and extents.
        Ok(unsafe {
            KernelLaunch::new(
                Arc::clone(prepare_fn),
                self.stream,
                self.grid,
                THREADS,
                args,
            )
        })
    }

    /// Record gather, `FlashInfer` FA2 prefill, and F32 readout into `recording`.
    /// # Errors
    /// Rejects operands [`Self::accepts`] refuses or returns a capture failure.
    #[expect(
        unsafe_code,
        reason = "Checked operand extents and scratch buffers match the fatbin entry-point ABIs"
    )]
    pub fn record(
        &self,
        recording: &Recording<'_>,
        b: DecodeBuffers<'_>,
        shape: Geometry,
        window: i32,
        _variant: Variant,
    ) -> Result<()> {
        let (heads, kv_heads, dim, lanes, capacity) = shape;
        if !self.accepts(&b, shape, window) {
            return Err(rejected());
        }
        let rows = b.cache.rows().ok_or_else(rejected)?;
        let pointers = self.scratch.pointers();
        let [q_ptr, k_ptr, v_ptr, o_ptr, used_ptr] = pointers;
        let u32_of = |value: usize| u32::try_from(value).map_err(capture::error);
        let i32_of = |value: usize| i32::try_from(value).map_err(capture::error);
        let prepare = self.build_prepare_launch(&b, shape, rows, pointers)?;
        let (prefill_fn, smem_bytes) = self.prefill_kernel(dim)?;
        let group_size = u32_of(heads / kv_heads)?;
        let prefill_grid_x = u32_of(lanes)?
            .saturating_mul(group_size)
            .div_ceil(CTA_TILE_Q);
        let window_left = if window > 0 { window - 1 } else { -1 };
        let sm_scale = 1.0f32 / f32::from(u16::try_from(dim).map_err(capture::error)?).sqrt();
        // SAFETY: `fi_prefill_*` arguments match `flashinfer_prefill.cu` parameter order and extents.
        let prefill = unsafe {
            KernelLaunch::new(
                Arc::clone(prefill_fn),
                self.stream,
                1,
                1,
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
        }
        .with_grid_3d((prefill_grid_x.max(1), 1, u32_of(kv_heads)?))
        .with_threads_3d((WARP_THREADS, PREFILL_WARPS_Q, 1))
        .with_shared_mem(smem_bytes);
        // SAFETY: `finish_fi_*` arguments match `flashinfer_prefill.cu` parameter order and extents.
        let finish = unsafe {
            KernelLaunch::new(
                Arc::clone(&self.finish),
                self.stream,
                u32_of((lanes * heads * dim).div_ceil(THREADS as usize))?,
                THREADS,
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
        if self.arithmetic == Arithmetic::F16 {
            tracing::info!(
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
        keep.extend([prepare.owner(), prefill.owner(), finish.owner()]);
        recording
            .foreign(LaunchTriple([prepare, prefill, finish]), keep)
            .map_err(capture::error)
    }
}

#[must_use]
pub fn artifact_identity() -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(flashinfer_prefill_image().unwrap_or(b"aot-unavailable"));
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
