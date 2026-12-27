//! Reset must clear every byte of rank-1 and recurrent state, including a partial tile.
pub(super) use super::super::reset::buffer;
use crate::device::{CudaDevice, device_error};
use std::error::Error;

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn captured_reset_clears_every_state_shape() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let kernels = device.kernels();
    for shape in [vec![257], vec![2, 128, 128], vec![1, 64, 128]] {
        let elements = shape.iter().product();
        let tensor = runtime.zeros::<f32>(elements)?;
        let source = runtime.upload(vec![7.25f32; elements])?;
        let reset = device.tile().capture(|scope| {
            kernels
                .state
                .clear(scope, buffer(&tensor)?)
                .map_err(|error| device_error(error.to_string()))
        })?;
        for _ in 0..2 {
            runtime.enqueue(|transfers| transfers.copy(tensor.buffer(), source.buffer()))?;
            runtime.sync(reset.launch())?;
            let values = runtime.read(&tensor)?;
            assert_eq!(values.len(), elements);
            assert!(values.iter().all(|value| value.to_bits() == 0));
        }
    }
    Ok(())
}
