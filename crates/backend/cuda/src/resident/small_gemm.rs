//! Small batched projections using tensor cores with a two-term BF16 input.
//! Retaining the input residual avoids reducing F32 activations to one BF16 value.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::projection::small_gemm as kernels;
#[cfg(test)]
use std::cell::Cell;
#[cfg(test)]
use std::mem::DropGuard;

/// Internal A/B selection; failed candidates cannot be enabled in a production build.
#[cfg(test)]
pub(super) fn precise_dense_enabled() -> bool {
    !pool_f32_enabled() && PRECISE_DENSE.get()
}

#[cfg(test)]
thread_local! {
    static PRECISE_DENSE: Cell<bool> = const { Cell::new(false) };
}
#[cfg(test)]
pub fn with_precise_dense<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    let _restore = DropGuard::new(PRECISE_DENSE.replace(enabled), |prev| {
        PRECISE_DENSE.set(prev);
    });
    run()
}

/// Internal four-slot experiment; never dispatched by a production build.
#[cfg(test)]
pub(super) fn pool_f32_enabled() -> bool {
    POOL_F32.get()
}
#[cfg(test)]
thread_local! { static POOL_F32: Cell<bool> = const { Cell::new(false) }; }
#[cfg(test)]
pub fn with_pool_f32<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    let _restore = DropGuard::new(POOL_F32.replace(enabled), |prev| POOL_F32.set(prev));
    run()
}

#[cfg(test)]
thread_local! { static POOL_RECORDS: Cell<usize> = const { Cell::new(0) }; }
#[cfg(test)]
pub(super) fn note_pool_record() {
    POOL_RECORDS.update(|count| count.saturating_add(1));
}
#[cfg(test)]
pub fn pool_f32_capture_records() -> usize {
    POOL_RECORDS.get()
}
