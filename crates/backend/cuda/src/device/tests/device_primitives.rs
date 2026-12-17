//! The shared device conformance suite against a CUDA stream.
use super::super::CudaDevice;
use infer_backend_conformance::device::suite;
use infer_core::Result;

#[test]
#[ignore = "cuda-device: requires CUDA; run release serially inside safe-run"]
fn cuda_device_passes_the_device_suite() -> Result<()> {
    // Two opens share the GPU but not the stream, so each rejects the other's handles.
    suite(&CudaDevice::new(0)?, &CudaDevice::new(0)?)
}
