//! External rows reach their lanes whichever subset of them a step supplies.
use super::super::external::ExternalRows;
use crate::device::CudaDevice;
use std::error::Error;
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
    assert!(rows.upload(&device, [(4, &*one)].into_iter()).is_err());
    assert!(rows.upload(&device, [(0, &one[1..])].into_iter()).is_err());
    let mut fixed = ExternalRows::allocate(&device, false, 4, WIDTH)?;
    assert!(fixed.upload(&device, [(0, &*two)].into_iter()).is_err());
    Ok(())
}
