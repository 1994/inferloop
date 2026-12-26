//! External rows reach their lanes whichever subset of them a step supplies.
use super::ExternalRows;
use crate::device::CudaDevice;
use std::error::Error;
use std::iter;
use std::result::Result;

const WIDTH: usize = 8;

fn row(value: f32) -> Vec<f32> {
    vec![value; WIDTH]
}

/// One copy spans rows the step does not supply: they keep what they held, also when a later
/// upload overtakes the first in the ring and when a slot moved in between.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn external_rows_keep_the_lanes_between_supplied_ones() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::new(0)?;
    let mut rows = ExternalRows::allocate(&device, true, 4, WIDTH)?;
    let [one, two, three, four] = [1.0, 2.0, 3.0, 4.0].map(row);
    rows.upload(&device, [(0, &*one), (1, &*two), (3, &*three)].into_iter())?;
    assert!(rows.supplied(1) && !rows.supplied(2) && !rows.supplied(4));
    rows.relocate(&device, (3, 2, 1))?;
    assert!(rows.supplied(2) && !rows.supplied(3));
    // Lanes 1 and 2 lie inside this span and are not supplied again.
    rows.upload(&device, [(3, &*one), (0, &*four)].into_iter())?;
    let held = device.runtime().read(&rows.memory)?;
    assert_eq!(held, [four, two.clone(), three, one.clone()].concat());
    rows.relocate(&device, (3, 2, 1))?;
    assert!(
        rows.upload(&device, [(3, &*one), (4, &*one)].into_iter())
            .is_err()
    );
    assert!(
        !rows.supplied(3),
        "a refused step supplies none of its lanes"
    );
    assert!(rows.upload(&device, iter::once((0, &one[1..]))).is_err());
    let mut fixed = ExternalRows::allocate(&device, false, 4, WIDTH)?;
    assert!(fixed.upload(&device, iter::once((0, &*two))).is_err());
    assert!(!fixed.has_device_hidden(0));
    Ok(())
}

/// A pool whose decode takes external rows keeps the register bank beside the rows, and its
/// quote covers both.
#[test]
fn the_quote_covers_the_register_bank() -> Result<(), Box<dyn Error>> {
    let row_bytes = (WIDTH * size_of::<f32>()) as u64;
    assert_eq!(
        ExternalRows::required_bytes(false, 4, WIDTH)?,
        4 * row_bytes
    );
    assert_eq!(ExternalRows::required_bytes(true, 4, WIDTH)?, 8 * row_bytes);
    assert!(ExternalRows::required_bytes(true, usize::MAX, WIDTH).is_err());
    Ok(())
}

/// Device-resident per-slot hidden registers stay off the host across latch/stage/relocate, and
/// `copy_from_device` enforces width and bounds.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn device_hidden_registers_latch_stage_relocate_and_clear() -> Result<(), Box<dyn Error>> {
    use crate::device::asynchronous::block_on;

    let device = CudaDevice::new(0)?;
    let mut rows = ExternalRows::allocate(&device, true, 4, WIDTH)?;
    let [one, two, three, four] = [1.0, 2.0, 3.0, 4.0].map(row);
    let source_data = [one, two.clone(), three.clone(), four.clone()].concat();
    let source = device.runtime().upload(source_data)?;
    assert!(!rows.has_device_hidden(0));
    rows.latch_slot_hidden(&device, &source, WIDTH, &[(0, 2), (3, 1)])?;
    assert!(rows.has_device_hidden(0) && !rows.has_device_hidden(1) && rows.has_device_hidden(3));
    // Host upload for lane 1 must run before staging device-ready lanes 0 and 3 so the
    // contiguous upload span 1..=1 never overwrites device-register rows.
    rows.upload(&device, iter::once((1, &*four)))?;
    rows.stage_from_slot_hidden(&device, &[0, 3])?;
    assert!(rows.supplied(0) && rows.supplied(1) && rows.supplied(3));
    let held = device.runtime().read(&rows.memory)?;
    assert_eq!(held, [three.clone(), four, vec![0.0; WIDTH], two].concat());
    assert_eq!(block_on(rows.read_slot_hidden_async(&device, 0))?, three);
    rows.relocate(&device, (0, 2, 1))?;
    assert!(!rows.has_device_hidden(0) && rows.has_device_hidden(2));
    assert_eq!(block_on(rows.read_slot_hidden_async(&device, 2))?, three);
    rows.clear_device_hidden(2);
    assert!(!rows.has_device_hidden(2));
    assert!(rows.stage_from_slot_hidden(&device, &[2]).is_err());
    assert!(
        rows.copy_from_device(&device, &source, WIDTH - 1, &[(0, 0)])
            .is_err()
    );
    assert!(
        rows.copy_from_device(&device, &source, WIDTH, &[(0, 4)])
            .is_err()
    );
    Ok(())
}
