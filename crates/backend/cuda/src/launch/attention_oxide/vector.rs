//! Aligned128bit shared-key loads preserve all canonical F32 arithmetic.
use super::{Support, device_error};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::vector_attention_image;
use infer_core::Result;
use infer_core::digest::lower_hex;
use infer_cuda_kernels::contract::catalog::VECTOR_LANES as LANES;
use std::sync::{Arc, OnceLock};
const THREADS: u32 = 384;
const ROWS_PER_CTA: usize = 12;
/// Version of the host launch contract: the kernel parameters, their order and the grid. A
/// measured choice stays valid across host refactors, so bump this only when a launch of the
/// same artifact would run differently; the launch constants above are hashed on their own.
const HOST_CONTRACT: &str = "vector-attention-launch-v1";
pub(super) fn load(device: &CudaDevice) -> Result<Option<Support>> {
    if !device.target().has_simt_artifacts() {
        return Ok(None);
    }
    let Some(image) = vector_attention_image() else {
        return Ok(None);
    };
    let module = device.tile().load_image(image).map_err(device_error)?;
    Ok(Some(Support {
        function: Arc::new(
            module
                .function("attention_fp8_256_vec_k")
                .map_err(device_error)?,
        ),
        stream: device.tile().stream_id(),
        threads: THREADS,
        rows_per_cta: ROWS_PER_CTA,
        lanes: LANES,
    }))
}
pub(super) fn artifact_identity() -> &'static str {
    use sha2::{Digest, Sha256};
    static IDENTITY: OnceLock<String> = OnceLock::new();
    IDENTITY.get_or_init(|| {
        let source =
            include_str!("../../../../cuda-kernels/kernels/vector-attention/vector_attention.cu");
        let image = vector_attention_image().unwrap_or(b"aot-unavailable");
        let launch = format!("{HOST_CONTRACT}:{THREADS}:{ROWS_PER_CTA}:{LANES:?}");
        format!(
            "{}:{}:{}",
            lower_hex(&Sha256::digest(image)),
            lower_hex(&Sha256::digest(source)),
            lower_hex(&Sha256::digest(launch)),
        )
    })
}
