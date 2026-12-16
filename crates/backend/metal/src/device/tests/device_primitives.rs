//! The shared device conformance suite against the Metal queue.
use super::super::MetalDevice;
use infer_backend_conformance::device::suite;
use infer_core::Result;
use metal::Device;
use objc::rc::autoreleasepool;

#[test]
fn metal_device_passes_the_device_suite() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    // Two opens share the GPU but not the queue, so each rejects the other's fences.
    autoreleasepool(|| suite(&MetalDevice::open()?, &MetalDevice::open()?))
}
