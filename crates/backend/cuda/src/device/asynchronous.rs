//! Explicit stream futures for execution; synchronous adapters are diagnostic compatibility.
use super::CudaDevice;
use infer_core::Result;
use infer_executor::FAULT_PROBE_INTERVAL;
use std::{
    future::Future,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    thread::{self, Thread},
};

impl CudaDevice {
    /// Wait for everything queued on this device's stream.
    /// # Errors
    /// Returns device failures.
    pub(crate) async fn fence(&self) -> Result<()> {
        self.runtime.fence().await
    }
}

struct ThreadWake(Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}
/// Drive synchronous diagnostic APIs using the same async implementation. The provider
/// never calls this adapter: its owner polls the stored execution future instead.
pub fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            // A wait that relies on a driver callback may never wake this thread after a fault.
            Poll::Pending => thread::park_timeout(FAULT_PROBE_INTERVAL),
        }
    }
}
