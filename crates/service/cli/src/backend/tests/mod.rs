#[cfg(any(test, cuda_backend))]
mod defaults;
#[cfg(cuda_backend)]
mod device_shortage;
#[cfg(native_backend)]
#[cfg(all(test, metal_backend))]
mod selected_readout;
#[cfg(any(test, cuda_backend))]
mod speculation;

use super::*;
#[test]
fn automatic_selection_requires_a_gpu_and_never_selects_a_test_backend() {
    assert!(resolve(BackendChoice::Auto, false, false).is_err());
    assert_eq!(
        resolve(BackendChoice::Auto, false, true).unwrap(),
        BackendChoice::Metal
    );
    assert_eq!(
        resolve(BackendChoice::Auto, true, true).unwrap(),
        BackendChoice::Cuda
    );
    assert_eq!(
        resolve(BackendChoice::Cuda, false, true).unwrap(),
        BackendChoice::Cuda
    );
}
