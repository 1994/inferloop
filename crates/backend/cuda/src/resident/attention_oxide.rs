//! Exact F32 prefill attention built into a portable SM80+ multi-arch CUDA fatbin.
use super::capture;
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Argument, Function, LaunchSpec, simt_attention_image};
use infer_core::Result;
use infer_core::digest::lower_hex;
use infer_cuda_kernels::contract::catalog::{
    SIMT_HEAD_DIM, SIMT_KV_HEADS, SIMT_LANES, SIMT_QUERY_HEADS,
};
use infer_cuda_kernels::contract::{DecodeBuffers, KvBuffers, Owner, Recording};
use infer_ir::{DataflowGraph, TensorOp};
#[cfg(test)]
use std::cell::Cell;
use std::sync::Arc;
use std::sync::OnceLock;
mod shared;
mod vector;

const HEADS: usize = SIMT_QUERY_HEADS;
const KV_HEADS: usize = SIMT_KV_HEADS;
const DIM: usize = SIMT_HEAD_DIM;
const THREADS: u32 = 256;
const REQUIRED_METADATA_FIELDS: usize = 3;
const HOST_CONTRACT: &str = "simt-attention-launch-v1";

pub struct Support {
    function: Arc<Function>,
    stream: usize,
    threads: u32,
    rows_per_cta: usize,
    lanes: &'static [usize],
}

/// Geometry of one prefill attention launch: query heads, KV heads, head dimension, lanes and
/// the sequence capacity the table covers.
pub type Geometry = (usize, usize, usize, usize, usize);

/// What a graph replaying an attention launch over `buffers` must keep alive.
pub(super) fn owners(buffers: &DecodeBuffers<'_>) -> Vec<Owner> {
    let [keys, values] = buffers.cache.buffers.owners();
    [
        buffers.output.owner(),
        buffers.query.owner(),
        keys,
        values,
        buffers.metadata.owner(),
        buffers.table.owner(),
    ]
    .into_iter()
    .flatten()
    .cloned()
    .collect()
}

impl Support {
    pub(super) fn eligible(device: &CudaDevice, graph: &DataflowGraph) -> bool {
        #[cfg(test)]
        if DISABLED.get() {
            return false;
        }
        simt_attention_image().is_some()
            && device.target().has_simt_artifacts()
            && graph.nodes.iter().any(|node| {
                matches!(
                    node.op,
                    TensorOp::Attention {
                        query_heads: HEADS,
                        kv_heads: KV_HEADS,
                        head_dim: DIM,
                        sparse: None,
                        ..
                    }
                )
            })
    }

    pub fn load(device: &CudaDevice) -> Result<Option<Self>> {
        if !device.target().has_simt_artifacts() {
            return Ok(None);
        }
        let Some(image) = simt_attention_image() else {
            return Ok(None);
        };
        let module = device.tile().load_image(image).map_err(device_error)?;
        Ok(Some(Self {
            function: Arc::new(module.function("attention_fp8_256").map_err(device_error)?),
            stream: device.tile().stream_id(),
            threads: THREADS,
            rows_per_cta: 1,
            lanes: SIMT_LANES,
        }))
    }

    pub fn load_vector(device: &CudaDevice) -> Result<Option<Self>> {
        vector::load(device)
    }

    pub fn load_shared(device: &CudaDevice) -> Result<Option<Self>> {
        shared::load(device)
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn load_test_ptx(device: &CudaDevice, ptx: &str) -> Result<Self> {
        let module = device.tile().load_ptx(ptx).map_err(device_error)?;
        Ok(Self {
            function: Arc::new(module.function("attention_fp8_256").map_err(device_error)?),
            stream: device.tile().stream_id(),
            threads: THREADS,
            rows_per_cta: 1,
            lanes: SIMT_LANES,
        })
    }
    /// Whether this kernel's fixed layout fits these operands. A pool whose shared pages outnumber
    /// a slot's capacity does not, so the caller takes its next path.
    #[must_use]
    pub fn accepts(
        &self,
        buffers: &DecodeBuffers<'_>,
        (heads, kv_heads, dim, lanes, capacity): Geometry,
    ) -> bool {
        let cache = &buffers.cache;
        (heads, kv_heads, dim) == (HEADS, KV_HEADS, DIM)
            && self.lanes.contains(&lanes)
            && matches!(cache.buffers, KvBuffers::Fp8 { .. })
            && (cache.groups, cache.dim) == (KV_HEADS, DIM)
            && capacity != 0
            && capacity.is_multiple_of(KV_BLOCK_TOKENS)
            && cache.scales.iter().all(|x| x.is_finite() && *x > 0.0)
            && cache.rows() == Some(capacity)
            && buffers.query.len() == lanes * HEADS * DIM
            && buffers.output.len() == lanes * HEADS * DIM
            && buffers.metadata.len() >= REQUIRED_METADATA_FIELDS
            && !buffers.table.is_empty()
    }

    /// Record the kernel over `buffers`; the graph keeps every owned buffer and the module alive.
    /// # Errors
    /// Rejects operands [`Self::accepts`] refuses, or returns a capture failure.
    pub fn record(
        &self,
        recording: &Recording<'_>,
        buffers: DecodeBuffers<'_>,
        geometry: Geometry,
        window: i32,
    ) -> Result<()> {
        if !self.accepts(&buffers, geometry) {
            return Err(capture::error(
                "selected SIMT attention cannot record these operands",
            ));
        }
        let (_, _, _, lanes, capacity) = geometry;
        let [keys, values] = buffers.cache.buffers.addresses();
        let [key_scale, value_scale] = buffers.cache.scales;
        let grid =
            u32::try_from((lanes * HEADS).div_ceil(self.rows_per_cta)).map_err(capture::error)?;
        let keep = owners(&buffers);
        LaunchSpec::grid_1d(
            Arc::clone(&self.function),
            grid,
            self.threads,
            vec![
                Argument::buffer(buffers.query),
                Argument::Address(keys),
                Argument::Address(values),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::buffer(buffers.output),
                Argument::U32(u32::try_from(capacity).map_err(capture::error)?),
                Argument::I32(window),
                Argument::F32(key_scale),
                Argument::F32(value_scale),
            ],
        )
        .pinned_to_stream(self.stream)
        .record(recording, keep)
        .map_err(capture::error)?;
        #[cfg(test)]
        CAPTURES.set(CAPTURES.get() + 1);
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    static DISABLED: Cell<bool> = const { Cell::new(false) };
    static CAPTURES: Cell<usize> = const { Cell::new(0) };
}
#[cfg(test)]
pub fn disabled() -> bool {
    DISABLED.get()
}
#[cfg(test)]
pub fn captures() -> usize {
    CAPTURES.get()
}
#[cfg(test)]
pub fn without_oxide<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            DISABLED.set(self.0);
        }
    }
    let guard = Reset(DISABLED.replace(true));
    let result = f();
    drop(guard);
    result
}

pub fn artifact_identity() -> &'static str {
    use sha2::{Digest, Sha256};
    static IDENTITY: OnceLock<String> = OnceLock::new();
    IDENTITY.get_or_init(|| {
        let source = include_str!("../../../cuda-kernels/kernels/simt-attention/simt_attention.cu");
        let image = simt_attention_image().unwrap_or(b"aot-unavailable");
        let launch = format!("{HOST_CONTRACT}:{THREADS}:{SIMT_LANES:?}");
        format!(
            "{}:{}:{}",
            lower_hex(&Sha256::digest(image)),
            lower_hex(&Sha256::digest(source)),
            lower_hex(&Sha256::digest(launch)),
        )
    })
}

pub fn shared_identity() -> &'static str {
    shared::artifact_identity()
}

pub fn vector_identity() -> &'static str {
    vector::artifact_identity()
}

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
mod tests;
