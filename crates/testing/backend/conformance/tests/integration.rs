//! The device suite against the host double, so the suite itself is exercised on every host.
use infer_backend_conformance::device::suite;
use infer_backend_conformance::host_device::HostDevice;
use infer_core::Result;
use infer_gpu_api::{BufferCopy, CopyRun, Device, FenceStatus};

#[test]
fn host_device_passes_the_device_suite() -> Result<()> {
    suite(&HostDevice::default(), &HostDevice::default())
}

#[test]
fn a_host_copy_stays_pending_until_the_owner_polls() -> Result<()> {
    let device = HostDevice::default();
    let (source, destination) = (device.allocate(8)?, device.allocate(8)?);
    device.write(&source, 0, &[7; 8])?;
    let run = [CopyRun {
        source_offset: 0,
        destination_offset: 0,
        bytes: 8,
    }];
    let first = device.copy(
        &[BufferCopy {
            source: &source,
            destination: &destination,
            runs: &run,
        }],
        None,
    )?;
    let second = device.copy(
        &[BufferCopy {
            source: &destination,
            destination: &source,
            runs: &run,
        }],
        None,
    )?;
    // Submissions complete in order: polling the second runs only the first.
    assert_eq!(device.poll(&second)?, FenceStatus::Pending);
    assert_eq!(device.poll(&first)?, FenceStatus::Complete);
    device.wait(&second)?;
    Ok(())
}
