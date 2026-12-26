//! The device timer of the step this thread is polling. The owner rebinds it around every poll, so
//! code anywhere below the executor can report to it without being handed a timer.
use super::CudaDevice;
use super::device_timer::DeviceTimer;
use infer_core::Result;
use infer_ir::{IdleCause, TimedSegment};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A step's device timer and the device whose stream it records on, bound per poll.
#[derive(Clone)]
pub struct TimerBinding {
    pub device: CudaDevice,
    pub timer: Arc<Mutex<DeviceTimer>>,
    pub sampling: Arc<AtomicBool>,
}

thread_local! {
    static ACTIVE: RefCell<Option<TimerBinding>> = const { RefCell::new(None) };
}

/// Make `timer` the active one, returning the binding it replaces.
pub fn bind_timer(timer: Option<TimerBinding>) -> Option<TimerBinding> {
    ACTIVE.with(|slot| slot.replace(timer))
}

/// Apply one transition to the bound timer. Timing is diagnostic: a failure is logged and the
/// step continues unmeasured rather than failing the request.
pub fn transition(change: impl FnOnce(&mut DeviceTimer, &CudaDevice) -> Result<()>) {
    ACTIVE.with(|slot| {
        let Some(binding) = slot.borrow().clone() else {
            return;
        };
        match binding.timer.lock() {
            Ok(mut timer) => {
                if let Err(error) = change(&mut timer, &binding.device) {
                    tracing::warn!(target: "infer::profile", %error, "device phase timing skipped");
                }
            }
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "device timer poisoned");
            }
        }
    });
}

/// Forward measured per-node graph segments to the active step timer when sampling.
pub fn record_node_segments(segments: Vec<TimedSegment>) {
    if segments.is_empty() {
        return;
    }
    ACTIVE.with(|slot| {
        let Some(binding) = slot.borrow().clone() else {
            return;
        };
        match binding.timer.lock() {
            Ok(mut timer) => timer.record_segments(segments),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "device timer poisoned");
            }
        }
    });
}

/// Charge `elapsed` device idle time of the sampled step to `cause`.
pub fn record_idle_cause(cause: IdleCause, elapsed: Duration) {
    ACTIVE.with(|slot| {
        let Some(binding) = slot.borrow().clone() else {
            return;
        };
        if !binding.sampling.load(Ordering::Relaxed) {
            return;
        }
        match binding.timer.lock() {
            Ok(mut timer) => timer.record_idle_cause(cause, elapsed),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "device timer poisoned");
            }
        }
    });
}

/// Whether the active step is being sampled; free of locks, so callers may ask every time.
pub fn sampling_active() -> bool {
    ACTIVE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|binding| binding.sampling.load(Ordering::Relaxed))
    })
}
